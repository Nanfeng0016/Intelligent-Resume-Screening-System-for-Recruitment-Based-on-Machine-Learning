# -*- coding: utf-8 -*-
"""正式版模型训练与评估入口：python train.py

流程：
1. 读取 pipeline.dataset 清洗后的基准数据集 data/benchmark/resumes.csv；
2. 每类岗位按 60% / 20% / 20% 分层划分训练/验证/测试集；
3. 在验证集上为 4 种候选模型做参数选择，并按验证集 F1/AUC 选择主模型，
   再用训练+验证集重训并在独立测试集上做最终评估；
4. 统一测试集上对比 TF-IDF / 词频特征与类别加权方案；
5. 计算排序命中率（Hit@10%/20%/30%）与字段抽取准确率；
6. 保存 models/model_<category>.joblib 与 models/summary.json。

注意：数据集为程序合成脱敏简历（带字段真值与拟合度标签），指标用于建立可复现
基线，不代表真实招聘场景的泛化性能。
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import (CountVectorizer,  # noqa: E402
                                             TfidfVectorizer)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402
from sklearn.model_selection import ParameterGrid, train_test_split  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from pipeline.common import (CATEGORIES, CATEGORY_ORDER, DEFAULT_WEIGHTS,  # noqa: E402
                             MODEL_DIR, build_job_config, normalize_text)
from pipeline.dataset import (DEFAULT_POSITIVE_RATE, DEFAULT_SEED,  # noqa: E402
                              load_dataset_stats, load_or_build_dataset)
from pipeline.features import (HAND_FEATURE_NAMES, build_hand_features,  # noqa: E402
                               hand_matrix, profile_from_record, tokenize)
from pipeline.parser_eval import evaluate_extraction, evaluate_sample_files  # noqa: E402
from services.screening import RULE_WEIGHTS  # noqa: E402

SEED = DEFAULT_SEED
POSITIVE_RATE = DEFAULT_POSITIVE_RATE
EXTRACTION_PER_CATEGORY = 80
TEST_RATIO = 0.20
VAL_RATIO_OF_TRAINVAL = 0.25  # 总样本的 20%

MODEL_LABELS = {
    "LogisticRegression": "逻辑回归",
    "CalibratedLinearSVC": "线性 SVM",
    "MultinomialNB": "朴素贝叶斯",
    "RandomForest": "随机森林",
}

PARAM_GRIDS = {
    "LogisticRegression": {"C": [0.2, 0.5, 1.0, 2.0]},
    "CalibratedLinearSVC": {"C": [0.25, 0.5, 1.0]},
    "MultinomialNB": {"alpha": [0.2, 0.5, 1.0]},
    "RandomForest": {"n_estimators": [200], "max_depth": [None, 16]},
}


def _metrics(y_true, y_pred, y_score=None):
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    try:
        out["auc"] = round(float(roc_auc_score(y_true, y_score)), 4) \
            if y_score is not None else None
    except Exception:
        out["auc"] = None
    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        out["confusion_matrix"] = {
            "tn": int(cm[0][0]), "fp": int(cm[0][1]),
            "fn": int(cm[1][0]), "tp": int(cm[1][1]),
        }
    except Exception:
        out["confusion_matrix"] = None
    return out


def _proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(X).astype(float)


def _balanced_sample_weight(y):
    classes, counts = np.unique(y, return_counts=True)
    weight_map = {c: len(y) / float(len(classes) * count)
                  for c, count in zip(classes, counts)}
    return np.array([weight_map[v] for v in y], dtype=float)


def _vec_names(vectorizer):
    try:
        return np.array(vectorizer.get_feature_names_out())
    except Exception:
        return np.array(vectorizer.get_feature_names())


def _explain_words(model, vectorizer, n=25):
    names = _vec_names(vectorizer)
    coef = None
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
    elif isinstance(model, MultinomialNB):
        coef = (model.feature_log_prob_[1] - model.feature_log_prob_[0]).reshape(1, -1)
    elif isinstance(model, CalibratedClassifierCV):
        ccs = getattr(model, "calibrated_classifiers_", [])
        if ccs:
            base = getattr(ccs[0], "base_estimator", None) or \
                getattr(ccs[0], "estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coef = np.asarray(base.coef_)
    if coef is None:
        return []
    coef = coef[0] if coef.ndim > 1 else coef
    if len(coef) > len(names):
        coef = coef[:len(names)]
    order = np.argsort(coef)[::-1][:n]
    return [str(names[i]) for i in order]


def _precision_at_k(y_true, scores, k):
    k = max(1, min(int(k), len(y_true)))
    order = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[order]))


def _ranking_block(y_true, scores):
    base_rate = float(np.mean(y_true))
    n_test = len(y_true)
    block = {"base_rate": round(base_rate, 4), "n_test": int(n_test)}
    for pct in (10, 20, 30):
        k = max(1, int(round(n_test * pct / 100.0)))
        p_at_k = _precision_at_k(y_true, scores, k)
        block["hit_at_{}pct".format(pct)] = round(p_at_k, 4)
        block["lift_at_{}pct".format(pct)] = round(
            p_at_k / base_rate, 4) if base_rate > 0 else None
        block["k_at_{}pct".format(pct)] = int(k)
    return block


def _build_model(name, params, seed=SEED):
    if name == "LogisticRegression":
        return LogisticRegression(
            max_iter=3000, class_weight="balanced",
            C=float(params.get("C", 1.0)), random_state=seed)
    if name == "CalibratedLinearSVC":
        return CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", max_iter=8000,
                      C=float(params.get("C", 0.5)), random_state=seed),
            cv=3, method="sigmoid")
    if name == "MultinomialNB":
        return MultinomialNB(alpha=float(params.get("alpha", 0.5)))
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth"),
            class_weight="balanced", random_state=seed, n_jobs=-1)
    raise ValueError("unknown model: {}".format(name))


def _fit_model(name, model, X, y, X_dense):
    if name == "RandomForest":
        model.fit(X_dense, y)
    elif name == "MultinomialNB":
        model.fit(X, y, sample_weight=_balanced_sample_weight(y))
    else:
        model.fit(X, y)
    return model


def _predict(name, model, X, X_dense):
    if name == "RandomForest":
        return model.predict(X_dense), model.predict_proba(X_dense)[:, 1]
    return model.predict(X), _proba(model, X)


def _build_features(train_texts, eval_texts, train_hand, eval_hand):
    """以训练文本拟合 TF-IDF 与 SVD，返回稀疏/稠密模型输入。"""
    tfidf = TfidfVectorizer(
        tokenizer=tokenize, lowercase=False, token_pattern=None,
        ngram_range=(1, 2), min_df=2, max_features=8000)
    X_train_tfidf = tfidf.fit_transform(train_texts)
    X_eval_tfidf = tfidf.transform(eval_texts)
    X_train = hstack([X_train_tfidf, csr_matrix(train_hand)]).tocsr()
    X_eval = hstack([X_eval_tfidf, csr_matrix(eval_hand)]).tocsr()
    n_components = max(1, min(60, X_train_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=SEED)
    X_train_dense = np.hstack([svd.fit_transform(X_train_tfidf), train_hand])
    X_eval_dense = np.hstack([svd.transform(X_eval_tfidf), eval_hand])
    return {
        "tfidf": tfidf, "svd": svd,
        "X_train": X_train, "X_eval": X_eval,
        "X_train_dense": X_train_dense, "X_eval_dense": X_eval_dense,
        "X_train_tfidf": X_train_tfidf, "X_eval_tfidf": X_eval_tfidf,
    }


def train_dataset(frame, job):
    """在给定基准数据集上完成调参、测试集评估与模型包构造。"""
    frame = frame.reset_index(drop=True)
    rows = frame.to_dict("records")
    texts = [str(r["text"]) for r in rows]
    labels = np.array([int(r["label"]) for r in rows], dtype=int)
    profiles = [profile_from_record(r) for r in rows]
    hand = hand_matrix(profiles, job)

    idx = np.arange(len(rows))
    trainval_idx, test_idx = train_test_split(
        idx, test_size=TEST_RATIO, random_state=SEED, stratify=labels)
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=VAL_RATIO_OF_TRAINVAL, random_state=SEED,
        stratify=labels[trainval_idx])
    train_texts = [texts[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    trainval_texts = [texts[i] for i in trainval_idx]
    test_texts = [texts[i] for i in test_idx]
    y_train, y_val = labels[train_idx], labels[val_idx]
    y_trainval, y_test = labels[trainval_idx], labels[test_idx]
    hand_train, hand_val = hand[train_idx], hand[val_idx]
    hand_trainval, hand_test = hand[trainval_idx], hand[test_idx]

    tuning_features = _build_features(train_texts, val_texts, hand_train, hand_val)
    final_features = _build_features(trainval_texts, test_texts,
                                     hand_trainval, hand_test)

    metrics, validation, fitted, selected_params = {}, {}, {}, {}
    for name, grid in PARAM_GRIDS.items():
        best_key = None
        best_params = None
        best_val_metric = None
        for params in ParameterGrid(grid):
            model = _build_model(name, params)
            _fit_model(name, model, tuning_features["X_train"], y_train,
                       tuning_features["X_train_dense"])
            pred_val, score_val = _predict(
                name, model, tuning_features["X_eval"],
                tuning_features["X_eval_dense"])
            valve = _metrics(y_val, pred_val, score_val)
            key = (valve["f1"], valve["auc"] or 0.0)
            if best_key is None or key > best_key:
                best_key, best_params, best_val_metric = key, params, valve

        model = _build_model(name, best_params)
        _fit_model(name, model, final_features["X_train"], y_trainval,
                   final_features["X_train_dense"])
        pred_test, score_test = _predict(name, model, final_features["X_eval"],
                                         final_features["X_eval_dense"])
        metrics[name] = _metrics(y_test, pred_test, score_test)
        selected_params[name] = best_params
        validation[name] = best_val_metric
        fitted[name] = (model, pred_test, score_test)

    # ---------- 统一测试集上的特征方案与类别加权对比（逻辑回归） ----------
    comparisons = {}
    lr_params = selected_params["LogisticRegression"]
    lr = _build_model("LogisticRegression", lr_params)
    lr.fit(final_features["X_train"], y_trainval)
    comparisons["tfidf_with_hand"] = _metrics(
        y_test, lr.predict(final_features["X_eval"]),
        lr.predict_proba(final_features["X_eval"])[:, 1])

    count_vec = CountVectorizer(
        tokenizer=tokenize, lowercase=False, token_pattern=None,
        ngram_range=(1, 2), min_df=2, max_features=8000)
    C_train = count_vec.fit_transform(trainval_texts)
    C_test = count_vec.transform(test_texts)
    C_train_full = hstack([C_train, csr_matrix(hand_trainval)]).tocsr()
    C_test_full = hstack([C_test, csr_matrix(hand_test)]).tocsr()
    lr_count = _build_model("LogisticRegression", lr_params)
    lr_count.fit(C_train_full, y_trainval)
    comparisons["count_with_hand"] = _metrics(
        y_test, lr_count.predict(C_test_full),
        lr_count.predict_proba(C_test_full)[:, 1])

    lr_no_hand = _build_model("LogisticRegression", lr_params)
    lr_no_hand.fit(final_features["X_train_tfidf"], y_trainval)
    comparisons["tfidf_no_hand"] = _metrics(
        y_test, lr_no_hand.predict(final_features["X_eval_tfidf"]),
        lr_no_hand.predict_proba(final_features["X_eval_tfidf"])[:, 1])

    lr_unweighted = LogisticRegression(
        max_iter=3000, class_weight=None,
        C=float(lr_params.get("C", 1.0)), random_state=SEED)
    lr_unweighted.fit(final_features["X_train"], y_trainval)
    comparisons["tfidf_unweighted"] = _metrics(
        y_test, lr_unweighted.predict(final_features["X_eval"]),
        lr_unweighted.predict_proba(final_features["X_eval"])[:, 1])

    # ---------- 选择主模型：验证集 F1 优先，AUC 次之；测试集只做最终评估 ----------
    selected = max(validation.keys(),
                   key=lambda n: (validation[n]["f1"],
                                  validation[n]["auc"] or 0.0))
    selected_model, _, selected_proba = fitted[selected]
    selected_feature = final_features

    ranking = _ranking_block(y_test, selected_proba)

    # 与线上筛选保持一致的三路综合匹配度（默认岗位权重，未叠加硬性门槛过滤）：
    # 100 × (w_model×模型概率 + w_similarity×TF-IDF余弦 + w_rule×规则评分)
    job_text_parts = [job.get("title", ""), job.get("category_name", ""),
                      job.get("description", "")]
    for key in ("must_skills", "required_skills", "preferred_skills", "majors"):
        job_text_parts.extend(job.get(key) or [])
    job_text = normalize_text(" ".join(str(p) for p in job_text_parts if p))
    tfidf = selected_feature["tfidf"]
    job_vec = tfidf.transform([job_text])
    test_vec = tfidf.transform(test_texts)
    similarities = cosine_similarity(job_vec, test_vec).ravel()
    similarities = np.clip(similarities, 0.0, 1.0)
    rule_scores = np.clip(hand_test.dot(RULE_WEIGHTS), 0.0, 1.0)
    norm_weights = dict(DEFAULT_WEIGHTS)
    weight_total = sum(norm_weights.values()) or 1.0
    match_scores = (
        norm_weights["model"] / weight_total * selected_proba
        + norm_weights["similarity"] / weight_total * similarities
        + norm_weights["rule"] / weight_total * rule_scores
    )
    ranking["match"] = _ranking_block(y_test, match_scores)
    ranking["match_weights"] = {
        "model": round(norm_weights["model"] / weight_total, 4),
        "similarity": round(norm_weights["similarity"] / weight_total, 4),
        "rule": round(norm_weights["rule"] / weight_total, 4),
    }

    use_svd = selected == "RandomForest"
    bundle = {
        "category": job["category"],
        "model_name": selected,
        "model_label": MODEL_LABELS.get(selected, selected),
        "model": selected_model,
        "vectorizer": selected_feature["tfidf"],
        "svd": selected_feature["svd"] if use_svd else None,
        "use_svd": use_svd,
        "hand_names": list(HAND_FEATURE_NAMES),
        "threshold": 0.5,
        "explain_words": _explain_words(selected_model, selected_feature["tfidf"]),
        "metrics": metrics[selected],
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "job_config": job,
        "selected_params": selected_params[selected],
    }
    return {
        "bundle": bundle,
        "metrics": metrics,
        "validation": validation,
        "selected_params": selected_params,
        "comparisons": comparisons,
        "ranking": ranking,
        "selected": selected,
        "selected_proba": selected_proba,
        "y_test": y_test,
        "split": {
            "train": int(len(train_idx)), "val": int(len(val_idx)),
            "test": int(len(test_idx)),
            "positive_train": int(np.sum(y_train)),
            "positive_val": int(np.sum(y_val)),
            "positive_test": int(np.sum(y_test)),
        },
    }


def main():
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_or_build_dataset()
    stats = load_dataset_stats()
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary_version": 2,
        "data": {
            "source": stats.get("source", "合成脱敏简历（非真实简历）"),
            "per_category": stats.get("n_per_category"),
            "positive_rate": stats.get("positive_rate"),
            "seed": stats.get("seed"),
            "raw_rows": stats.get("raw_rows"),
            "clean_rows": stats.get("clean_rows"),
            "positive": stats.get("label_counts", {}).get("positive"),
            "negative": stats.get("label_counts", {}).get("negative"),
            "duplicates_removed": stats.get("duplicates_removed"),
            "layouts": list(stats.get("by_layout", {}).keys()),
            "layout_labels": stats.get("layouts", []),
            "label_definition": stats.get("label_definition", ""),
            "dataset_version": stats.get("dataset_version"),
            "note": "训练/测试数据为程序合成脱敏简历，指标不代表真实招聘场景效果",
        },
        "dataset_stats": stats,
        "models": {},
        "extraction": None,
        "document_extraction": None,
        "imbalance_handling": (
            "逻辑回归/线性SVM/随机森林使用 class_weight='balanced'；"
            "朴素贝叶斯使用类别均衡样本权重；并对比逻辑回归加权与不加权结果"),
        "feature_settings": {
            "text": "TF-IDF（jieba 分词，1-2gram，min_df=2，max_features=8000）",
            "hand": list(HAND_FEATURE_NAMES),
            "weights": dict(DEFAULT_WEIGHTS),
        },
        "training_config": {
            "split": "每类按 60%/20%/20% 分层划分训练/验证/测试集",
            "tuning": "在各模型专属网格上用验证集按 F1 优先、AUC 次之选参，再用训练+验证集重训并在测试集评估",
            "selection_rule": "验证集 F1 优先，AUC 次之；测试集仅用于最终评估",
            "param_grids": PARAM_GRIDS,
            "seed": SEED,
        },
    }

    for cat in CATEGORY_ORDER:
        cat_frame = frame[frame["category"] == cat].reset_index(drop=True)
        if len(cat_frame) == 0:
            raise RuntimeError("类别 {} 无可用训练数据".format(cat))
        job = dict(CATEGORIES[cat], category=cat)
        job.update(build_job_config(cat))
        print("[train] {}：{} 条，开始调参与评估…".format(cat, len(cat_frame)))
        result = train_dataset(cat_frame, job)
        joblib.dump(result["bundle"],
                    str(MODEL_DIR / "model_{}.joblib".format(cat)), compress=3)
        summary["models"][cat] = {
            "selected": result["selected"],
            "selected_label": MODEL_LABELS.get(result["selected"], result["selected"]),
            "metrics": result["metrics"],
            "validation": result["validation"],
            "selected_params": result["selected_params"],
            "comparisons": result["comparisons"],
            "ranking": result["ranking"],
            "split": result["split"],
        }
        best = result["metrics"][result["selected"]]
        print("[train] {}: selected={} (params={}) test_f1={:.3f} auc={:.3f} hit@20%={:.3f}".format(
            cat, result["selected"], result["selected_params"][result["selected"]],
            best["f1"], best["auc"] or 0.0, result["ranking"]["hit_at_20pct"]))

    print("[train] 评估字段抽取（四布局合成标注集）…")
    summary["extraction"] = evaluate_extraction(
        n_per_category=EXTRACTION_PER_CATEGORY, seed=SEED + 7)
    print("[train] 检查示例文件文本抽取（TXT/DOCX/PDF）…")
    summary["document_extraction"] = evaluate_sample_files()

    summary_path = MODEL_DIR / "summary.json"
    with open(str(summary_path), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("[train] 完成，耗时 {:.1f}s，产物在 {}".format(time.time() - t0, MODEL_DIR))
    return summary


if __name__ == "__main__":
    main()
