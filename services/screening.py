# -*- coding: utf-8 -*-
"""候选人筛选打分：硬性条件过滤 + 模型概率 + 文本相似度 + 规则评分。

最终匹配度 = 100 * (w_model*模型概率 + w_similarity*TF-IDF余弦相似度 + w_rule*规则评分)，
权重来自岗位配置（未配置时使用 DEFAULT_WEIGHTS，并自动归一化）。
"""
import math

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity

from pipeline.common import (CATEGORY_ORDER, DEFAULT_WEIGHTS, EDU_RANK, MODEL_DIR,
                             edu_rank_of, normalize_text)
from pipeline.features import (HAND_FEATURE_NAMES, build_hand_features,
                               canonicalize_skills, education_score, job_for_model,
                               major_relevance, profile_from_parsed, skill_overlap,
                               years_score)

MODEL_LABELS = {
    "LogisticRegression": "逻辑回归",
    "CalibratedLinearSVC": "线性 SVM",
    "MultinomialNB": "朴素贝叶斯",
    "RandomForest": "随机森林",
}

# 规则评分权重：技能覆盖为主，其余特征作为补充
RULE_WEIGHTS = np.array([0.35, 0.15, 0.15, 0.10, 0.10, 0.10, 0.05], dtype=np.float64)

# 匹配度判定阈值（百分制）
RECOMMEND_THRESHOLD = 70.0
REVIEW_THRESHOLD = 50.0

WEIGHT_KEYS = ("model", "similarity", "rule")

_BUNDLE_CACHE = {}


class ModelNotFoundError(Exception):
    """模型文件不存在时抛出。"""


def load_bundle(category):
    path = MODEL_DIR / "model_{}.joblib".format(category)
    if not path.exists():
        raise ModelNotFoundError(
            "未找到岗位类别 {} 的模型文件 {}，请先运行 python train.py".format(category, path))
    mtime = path.stat().st_mtime
    cached = _BUNDLE_CACHE.get(category)
    if cached and cached[0] == mtime:
        return cached[1]
    bundle = joblib.load(str(path))
    _BUNDLE_CACHE[category] = (mtime, bundle)
    return bundle


def clear_model_cache():
    _BUNDLE_CACHE.clear()


def ensure_models():
    """缺少任一类别模型时自动调用训练脚本生成。"""
    missing = [c for c in CATEGORY_ORDER
               if not (MODEL_DIR / "model_{}.joblib".format(c)).exists()]
    if not missing:
        return False
    import train as train_module
    train_module.main()
    clear_model_cache()
    return True


def _normalized_weights(job):
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(job.get("weights") or {})
    out = {}
    for key in WEIGHT_KEYS:
        try:
            out[key] = max(0.0, float(weights.get(key, 0) or 0))
        except (TypeError, ValueError):
            out[key] = float(DEFAULT_WEIGHTS[key])
    total = sum(out.values())
    if total <= 0:
        out = dict(DEFAULT_WEIGHTS)
        total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def hard_filter(profile, job):
    """硬性条件过滤，返回 (是否通过, 未通过原因列表, 缺失必备技能列表)。"""
    reasons = []
    cur_edu, _ = edu_rank_of(profile.get("education", ""))
    min_edu = job.get("min_edu") or "本科"
    if not cur_edu:
        reasons.append("学历未识别，无法确认满足“{}及以上”要求".format(min_edu))
    elif EDU_RANK.get(cur_edu, -1) < EDU_RANK.get(min_edu, 0):
        reasons.append("学历不满足：要求{}及以上，当前为{}".format(min_edu, cur_edu))

    min_years = float(job.get("min_years", 0) or 0)
    years = float(profile.get("years", 0) or 0)
    if years < min_years:
        reasons.append("工作年限不满足：要求 {} 年以上，当前识别为 {} 年".format(min_years, years))

    must = canonicalize_skills(job.get("must_skills", []))
    have = set(profile.get("skills", []))
    missing_must = [s for s in must if s not in have]
    if missing_must:
        reasons.append("缺少必备技能：{}".format("、".join(missing_must)))
    return len(reasons) == 0, reasons, missing_must


def _model_probability(model, X):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0, 1])
    if hasattr(model, "decision_function"):
        score = float(model.decision_function(X)[0])
        return 1.0 / (1.0 + math.exp(-score))
    return float(model.predict(X)[0])


def _job_text(job):
    parts = [job.get("title", ""), job.get("category_name", ""), job.get("description", "")]
    for key in ("must_skills", "required_skills", "preferred_skills", "majors"):
        parts.extend(job.get(key) or [])
    return normalize_text(" ".join(str(p) for p in parts if p))


def score_candidate(job, parsed, bundle=None):
    """对单份简历打分，返回可直接写入 screens 表的结果 dict。"""
    category = job.get("category") or "ml"
    if bundle is None:
        bundle = load_bundle(category)
    profile = profile_from_parsed(parsed)
    job_model = job_for_model(dict(job, category=category))

    hand = np.clip(build_hand_features(profile, job_model), 0.0, 1.0)
    vectorizer = bundle["vectorizer"]
    X_text = vectorizer.transform([parsed.get("text") or ""])
    if bundle.get("use_svd"):
        X = np.hstack([bundle["svd"].transform(X_text), hand.reshape(1, -1)])
    else:
        X = hstack([X_text, csr_matrix(hand.reshape(1, -1))]).tocsr()
    model_score = _model_probability(bundle["model"], X)

    job_vector = vectorizer.transform([_job_text(job)])
    similarity = float(np.clip(cosine_similarity(job_vector, X_text)[0, 0], 0.0, 1.0))

    hard_pass, reasons, missing_must = hard_filter(profile, job_model)
    rule_score = float(np.dot(RULE_WEIGHTS, hand)) if hard_pass else 0.0

    weights = _normalized_weights(job)
    match_score = 100.0 * (
        weights["model"] * model_score
        + weights["similarity"] * similarity
        + weights["rule"] * rule_score
    )

    if not hard_pass:
        verdict = "未通过硬性条件"
    elif match_score >= RECOMMEND_THRESHOLD:
        verdict = "推荐进入面试"
    elif match_score >= REVIEW_THRESHOLD:
        verdict = "建议进一步查看"
    else:
        verdict = "暂不推荐"

    matched_req, missing_req, req_cov = skill_overlap(
        profile.get("skills", []), job_model.get("required_skills", []))
    matched_pref, missing_pref, pref_cov = skill_overlap(
        profile.get("skills", []), job_model.get("preferred_skills", []))

    resume_lower = (parsed.get("text") or "").lower()
    evidence_words = [w for w in bundle.get("explain_words", [])
                      if w and str(w).lower() in resume_lower][:10]

    description = {
        "hard": {"pass": hard_pass, "reasons": reasons, "missing_must": missing_must},
        "tiers": {
            "model": {"score": model_score, "weight": weights["model"]},
            "similarity": {"score": similarity, "weight": weights["similarity"]},
            "rule": {"score": rule_score, "weight": weights["rule"]},
        },
        "hand": dict(zip(HAND_FEATURE_NAMES, [float(v) for v in hand])),
        "matched_required": matched_req,
        "missing_required": missing_req,
        "matched_preferred": matched_pref,
        "missing_preferred": missing_pref,
        "required_coverage": req_cov,
        "preferred_coverage": pref_cov,
        "major_score": float(major_relevance(profile.get("major", ""), job_model.get("majors", []))),
        "edu_score": float(education_score(profile, job_model)),
        "years_score": float(years_score(profile, job_model)),
        "evidence_words": evidence_words,
        "profile": {
            "skills": profile.get("skills", []),
            "major": profile.get("major", ""),
            "education": profile.get("education", ""),
            "years": profile.get("years", 0),
        },
    }

    return {
        "hard_pass": hard_pass,
        "hard_fail_reasons": reasons,
        "model_score": float(model_score),
        "similarity": float(similarity),
        "rule_score": float(rule_score),
        "match_score": float(match_score),
        "verdict": verdict,
        "description": description,
        "model_name": bundle.get("model_label") or MODEL_LABELS.get(
            bundle.get("model_name", ""), bundle.get("model_name", "")),
        "model_trained_at": bundle.get("trained_at", ""),
    }


def screen_candidate(job, candidate):
    """candidate 为 storage 中的候选人 dict（含解析出的字段）。"""
    parsed = {
        "name": candidate.get("name", ""),
        "education": candidate.get("education", ""),
        "school": candidate.get("school", ""),
        "major": candidate.get("major", ""),
        "years": candidate.get("years", 0),
        "skills": candidate.get("skills", []),
        "skills_all": candidate.get("skills", []),
        "skills_section": candidate.get("skills_section", []),
        "projects": candidate.get("projects", []),
        "project_count": candidate.get("project_count", 0),
        "certs": candidate.get("certs", []),
        "cert_count": candidate.get("cert_count", 0),
        "warnings": candidate.get("warnings", []),
        "text": candidate.get("text", ""),
    }
    return score_candidate(job, parsed)
