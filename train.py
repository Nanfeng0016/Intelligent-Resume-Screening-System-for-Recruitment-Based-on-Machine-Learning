# -*- coding: utf-8 -*-
"""训练与评估脚本。

运行：python train.py
产物：models/model_<category>.joblib、models/summary.json

流程：
1. 每类生成 500 条合成脱敏简历（布局 A/B/C），按“综合拟合度”前 23% 标注为通过初筛；
2. 对比 4 个分类模型（LR / 线性 SVM / 朴素贝叶斯 / 随机森林）；
3. 对比 TF-IDF 与词频特征、加权与不加权；
4. 计算前 N% 排序命中率；
5. 将自动抽取结果与生成时的标注对比，给出字段级准确率。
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
from sklearn.metrics import (accuracy_score, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from pipeline.common import (CATEGORIES, CATEGORY_ORDER, DEFAULT_WEIGHTS,  # noqa: E402
                             MODEL_DIR, build_job_config)
from pipeline.data_gen import (generate_dataset,  # noqa: E402
                               generate_extraction_samples)
from pipeline.features import (HAND_FEATURE_NAMES, build_hand_features,  # noqa: E402
                               hand_matrix, profile_from_record, tokenize)
from services.resume_parser import parse_resume  # noqa: E402

N_PER_CATEGORY = 500
POSITIVE_RATE = 0.23
SEED = 42
EXTRACTION_PER_CATEGORY = 60

MODEL_LABELS = {
    "LogisticRegression": "逻辑回归",
    "CalibratedLinearSVC": "线性 SVM",
    "MultinomialNB": "朴素贝叶斯",
    "RandomForest": "随机森林",
}


def _vec_names(vectorizer):
    try:
        return np.array(vectorizer.get_feature_names_out())
    except Exception:
        return np.array(vectorizer.get_feature_names())


def _metrics(y_true, y_pred, y_score=None):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        try:
            out["auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            out["auc"] = None
    else:
        out["auc"] = None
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
    weight_map = {c: len(y) / float(len(classes) * count) for c, count in zip(classes, counts)}
    return np.array([weight_map[v] for v in y], dtype=float)


def _explain_words(model, vectorizer, n=25):
    names = _vec_names(vectorizer)
    coef = None
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
    elif isinstance(model, MultinomialNB):
        diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        coef = diff.reshape(1, -1)
    elif isinstance(model, CalibratedClassifierCV):
        ccs = getattr(model, "calibrated_classifiers_", [])
        if ccs:
            base = getattr(ccs[0], "base_estimator", None) or getattr(ccs[0], "estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coef = np.asarray(base.coef_)
    if coef is None:
        return []
    coef = coef[0] if coef.ndim > 1 else coef
    # 模型输入 = TF-IDF 文本特征 + 手工特征，这里只取文本部分用于解释
    if len(coef) > len(names):
        coef = coef[:len(names)]
    order = np.argsort(coef)[::-1][:n]
    return [str(names[i]) for i in order]


def _precision_at_k(y_true, scores, k):
    k = max(1, min(int(k), len(y_true)))
    order = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[order]))


def _build_model_set(seed=SEED):
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", C=1.0, random_state=seed),
        "CalibratedLinearSVC": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", max_iter=5000, C=0.5, random_state=seed),
            cv=3, method="sigmoid"),
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1),
    }


def train_dataset(rows, job):
    """在给定数据集上训练全部模型并评估，返回结果 dict。"""
    texts = [r["text"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    profiles = [profile_from_record(r) for r in rows]
    hand = hand_matrix(profiles, job)

    idx = np.arange(len(rows))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=labels)
    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]
    hand_train, hand_test = hand[train_idx], hand[test_idx]

    tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                            ngram_range=(1, 2), min_df=2, max_features=8000)
    X_train_tfidf = tfidf.fit_transform(train_texts)
    X_test_tfidf = tfidf.transform(test_texts)

    X_train = hstack([X_train_tfidf, csr_matrix(hand_train)]).tocsr()
    X_test = hstack([X_test_tfidf, csr_matrix(hand_test)]).tocsr()

    # 随机森林需要稠密输入：TF-IDF 降维到 60 维 + 手工特征
    svd = TruncatedSVD(n_components=min(60, X_train_tfidf.shape[1] - 1), random_state=SEED)
    X_train_svd = svd.fit_transform(X_train_tfidf)
    X_test_svd = svd.transform(X_test_tfidf)
    X_train_dense = np.hstack([X_train_svd, hand_train])
    X_test_dense = np.hstack([X_test_svd, hand_test])

    models = _build_model_set()
    metrics, probs = {}, {}
    fitted = {}
    for name, model in models.items():
        if name == "RandomForest":
            model.fit(X_train_dense, y_train)
            pred = model.predict(X_test_dense)
            score = model.predict_proba(X_test_dense)[:, 1]
        elif name == "MultinomialNB":
            model.fit(X_train, y_train, sample_weight=_balanced_sample_weight(y_train))
            pred = model.predict(X_test)
            score = model.predict_proba(X_test)[:, 1]
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            score = _proba(model, X_test)
        metrics[name] = _metrics(y_test, pred, score)
        probs[name] = score
        fitted[name] = model

    # ---------- 特征与不平衡处理对比（以逻辑回归为统一模型） ----------
    comparisons = {}
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
    lr.fit(X_train, y_train)
    comparisons["tfidf_with_hand"] = _metrics(y_test, lr.predict(X_test), lr.predict_proba(X_test)[:, 1])

    count_vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                ngram_range=(1, 2), min_df=2, max_features=8000)
    C_train = count_vec.fit_transform(train_texts)
    C_test = count_vec.transform(test_texts)
    C_train_full = hstack([C_train, csr_matrix(hand_train)]).tocsr()
    C_test_full = hstack([C_test, csr_matrix(hand_test)]).tocsr()
    lr_count = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
    lr_count.fit(C_train_full, y_train)
    comparisons["count_with_hand"] = _metrics(
        y_test, lr_count.predict(C_test_full), lr_count.predict_proba(C_test_full)[:, 1])

    lr_unweighted = LogisticRegression(max_iter=2000, class_weight=None, C=1.0, random_state=SEED)
    lr_unweighted.fit(X_train, y_train)
    comparisons["tfidf_unweighted"] = _metrics(
        y_test, lr_unweighted.predict(X_test), lr_unweighted.predict_proba(X_test)[:, 1])

    # ---------- 选择主模型：F1 最高，其次 AUC ----------
    selected = max(metrics.keys(), key=lambda n: (metrics[n]["f1"], metrics[n]["auc"] or 0.0))
    selected_model = fitted[selected]
    selected_proba = probs[selected]

    # ---------- 排序命中率 ----------
    n_test = len(y_test)
    base_rate = float(np.mean(y_test))
    ranking = {"base_rate": base_rate, "n_test": int(n_test)}
    for pct in (10, 20, 30):
        k = max(1, int(round(n_test * pct / 100.0)))
        p_at_k = _precision_at_k(y_test, selected_proba, k)
        ranking["hit_at_{}pct".format(pct)] = p_at_k
        ranking["lift_at_{}pct".format(pct)] = p_at_k / base_rate if base_rate > 0 else None

    # ---------- 保存模型包 ----------
    use_svd = selected == "RandomForest"
    bundle = {
        "category": job["category"],
        "model_name": selected,
        "model_label": MODEL_LABELS.get(selected, selected),
        "model": selected_model,
        "vectorizer": tfidf,
        "svd": svd if use_svd else None,
        "use_svd": use_svd,
        "hand_names": list(HAND_FEATURE_NAMES),
        "threshold": 0.5,
        "explain_words": _explain_words(selected_model, tfidf),
        "metrics": metrics[selected],
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "job_config": job,
    }
    return {
        "bundle": bundle,
        "metrics": metrics,
        "comparisons": comparisons,
        "ranking": ranking,
        "selected": selected,
        "selected_proba": selected_proba,
        "y_test": y_test,
        "split": {"train": int(len(train_idx)), "test": int(len(test_idx)),
                  "positive_train": int(np.sum(y_train)), "positive_test": int(np.sum(y_test))},
    }


def extraction_accuracy():
    """自动抽取字段 vs 合成数据标注，给出字段级与排版级准确率。"""
    fields = ["name", "education", "school", "major", "years", "skills", "projects", "certs"]
    overall_hits = {f: 0 for f in fields}
    total = 0
    by_layout = {"A": {"total": 0, "hits": {f: 0 for f in fields}},
                 "B": {"total": 0, "hits": {f: 0 for f in fields}},
                 "C": {"total": 0, "hits": {f: 0 for f in fields}}}
    per_category = {}
    for cat in CATEGORY_ORDER:
        rows = generate_extraction_samples(cat, n=EXTRACTION_PER_CATEGORY, seed=SEED + 7)
        cat_hits = {f: 0 for f in fields}
        for rec in rows:
            parsed = parse_resume(rec["text"])
            checks = {
                "name": parsed["name"] == rec["name"],
                "education": parsed["education"] == rec["education"],
                "school": parsed["school"] == rec["school"],
                "major": parsed["major"] == rec["major"],
                "years": abs(float(parsed["years"]) - float(rec["years"])) < 0.51,
                "skills": set(parsed["skills"]) == set(rec["skills"]),
                "projects": parsed["project_count"] == len(rec["projects"]),
                "certs": parsed["cert_count"] == len(rec["certs"]),
            }
            layout = rec["layout"]
            total += 1
            by_layout[layout]["total"] += 1
            for f in fields:
                if checks[f]:
                    overall_hits[f] += 1
                    cat_hits[f] += 1
                    by_layout[layout]["hits"][f] += 1
        per_category[cat] = {f: (cat_hits[f] / float(len(rows))) for f in fields}
    return {
        "fields": fields,
        "overall": {f: (overall_hits[f] / float(total)) for f in fields},
        "by_layout": {
            layout: {
                "n": info["total"],
                "accuracy": {f: (info["hits"][f] / float(info["total"])) for f in fields},
            }
            for layout, info in by_layout.items()
        },
        "by_category": per_category,
        "total_samples": total,
        "layouts": ["A 标准标题式", "B 方括号标签式", "C 技能前置式"],
    }


def main():
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data": {
            "source": "合成脱敏简历（非真实简历）",
            "per_category": N_PER_CATEGORY,
            "positive_rate": POSITIVE_RATE,
            "seed": SEED,
            "layouts": ["A 标准标题式", "B 方括号标签式", "C 技能前置式"],
            "note": "通过初筛标签 = 综合拟合度排名前 23%",
        },
        "models": {},
        "extraction": None,
        "imbalance_handling": "逻辑回归/线性SVM/随机森林使用 class_weight='balanced'；朴素贝叶斯使用类别均衡样本权重",
        "feature_settings": {
            "text": "TF-IDF（jieba 分词，1-2gram，min_df=2，max_features=8000）",
            "hand": list(HAND_FEATURE_NAMES),
            "weights": dict(DEFAULT_WEIGHTS),
        },
    }

    for cat in CATEGORY_ORDER:
        print("[train] 生成 {} 数据…".format(cat))
        rows = generate_dataset(cat, n=N_PER_CATEGORY, seed=SEED, positive_rate=POSITIVE_RATE)
        job_cfg = build_job_config(cat)
        job = dict(CATEGORIES[cat], category=cat)
        job.update(job_cfg)
        result = train_dataset(rows, job)
        bundle = result["bundle"]
        joblib.dump(bundle, str(MODEL_DIR / "model_{}.joblib".format(cat)), compress=3)
        summary["models"][cat] = {
            "selected": result["selected"],
            "selected_label": MODEL_LABELS.get(result["selected"], result["selected"]),
            "metrics": result["metrics"],
            "comparisons": result["comparisons"],
            "ranking": result["ranking"],
            "split": result["split"],
        }
        best = result["metrics"][result["selected"]]
        print("[train] {}: selected={} f1={:.3f} auc={:.3f} hit@20%={:.3f}".format(
            cat, result["selected"], best["f1"], best["auc"] or 0.0,
            result["ranking"]["hit_at_20pct"]))

    print("[train] 评估字段抽取…")
    summary["extraction"] = extraction_accuracy()
    with open(str(MODEL_DIR / "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("[train] 完成，耗时 {:.1f}s，产物在 {}".format(time.time() - t0, MODEL_DIR))
    return summary


if __name__ == "__main__":
    main()
