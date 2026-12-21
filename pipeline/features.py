# -*- coding: utf-8 -*-
"""特征工程：分词、手工匹配特征、模型输入构造。

训练（train.py）与线上匹配（services/screening.py）共用这里的实现，
保证离线评估与演示时的特征口径一致。
"""
import re

import numpy as np

from .common import (CATEGORIES, EDU_RANK, SKILLS, edu_rank_of,
                     extract_skills, major_relevance, normalize_text)

HAND_FEATURE_NAMES = [
    "技能覆盖率", "加分技能覆盖率", "专业相关度", "学历匹配度",
    "年限匹配度", "项目经历", "证书数量",
]


def tokenize(text):
    """jieba 分词；jieba 不可用时退化为按中英文切分。返回小写词列表。"""
    text = normalize_text(text or "").lower()
    try:
        import jieba
        raw_tokens = list(jieba.cut(text))
    except Exception:
        raw_tokens = re.findall(r"[a-z0-9+#.]+|[\u4e00-\u9fa5]", text)
    tokens = []
    for tok in raw_tokens:
        tok = tok.strip()
        if tok and re.search(r"[a-z0-9\u4e00-\u9fa5]", tok):
            tokens.append(tok)
    return tokens or ["__empty__"]


def canonicalize_skill(name):
    """把岗位配置中手写的技能名归一为词典规范名；无法识别的原样保留。"""
    if not name:
        return ""
    n = str(name).strip()
    low = n.lower()
    for skill, aliases in SKILLS.items():
        if low == skill.lower() or low in [a.lower() for a in aliases]:
            return skill
    return n


def canonicalize_skills(items):
    out = []
    for item in items or []:
        name = canonicalize_skill(item)
        if name and name not in out:
            out.append(name)
    return out


def profile_from_record(rec):
    """把 data_gen 生成的一条样本转成统一 profile。"""
    return {
        "text": rec.get("text", ""),
        "education": rec.get("education", ""),
        "major": rec.get("major", ""),
        "years": float(rec.get("years", 0) or 0),
        "skills": list(rec.get("skills", [])),
        "project_count": len(rec.get("projects", []) or []),
        "cert_count": len(rec.get("certs", []) or []),
    }


def profile_from_parsed(parsed):
    """把模块解析结果转成统一 profile。"""
    edu = parsed.get("education")
    if not edu:
        edu, _ = edu_rank_of(parsed.get("text", ""))
    skills = parsed.get("skills_all") or parsed.get("skills") or extract_skills(parsed.get("text", ""))
    return {
        "text": parsed.get("text", ""),
        "education": edu or "",
        "major": parsed.get("major") or "",
        "years": float(parsed.get("years") or 0),
        "skills": list(skills),
        "project_count": len(parsed.get("projects", []) or []),
        "cert_count": len(parsed.get("certs", []) or []),
    }


def skill_overlap(profile_skills, target_skills):
    present = set(profile_skills or [])
    targets = canonicalize_skills(target_skills)
    matched = [s for s in targets if s in present]
    missing = [s for s in targets if s not in present]
    cov = len(matched) / float(len(targets)) if targets else 1.0
    return matched, missing, cov


def education_score(profile, job):
    cur, _ = edu_rank_of(profile.get("education", ""))
    if cur is None:
        return 0.0
    cur_rank = EDU_RANK[cur]
    min_rank = EDU_RANK.get(job.get("min_edu", "本科"), 2)
    if cur_rank >= min_rank:
        return 1.0
    return max(0.0, cur_rank / float(max(1, min_rank)) * 0.6)


def years_score(profile, job):
    min_years = float(job.get("min_years", 0) or 0)
    years = float(profile.get("years", 0) or 0)
    if min_years <= 0:
        return 1.0
    if years >= min_years:
        return 1.0
    return max(0.0, years / min_years * 0.6)


def build_hand_features(profile, job):
    """返回与 HAND_FEATURE_NAMES 对应的 7 维手工特征（取值 0~1）。"""
    _, _, skill_cov = skill_overlap(profile.get("skills", []), job.get("required_skills", []))
    _, _, pref_cov = skill_overlap(profile.get("skills", []), job.get("preferred_skills", []))
    major_sc = major_relevance(profile.get("major", ""), job.get("majors", []))
    edu_sc = education_score(profile, job)
    yr_sc = years_score(profile, job)
    proj = min(int(profile.get("project_count", 0) or 0), 4) / 4.0
    cert = min(int(profile.get("cert_count", 0) or 0), 3) / 3.0
    return np.asarray([skill_cov, pref_cov, major_sc, edu_sc, yr_sc, proj, cert], dtype=np.float64)


def hand_matrix(profiles, job):
    if not profiles:
        return np.zeros((0, len(HAND_FEATURE_NAMES)), dtype=np.float64)
    return np.vstack([build_hand_features(p, job) for p in profiles])


def job_for_model(job_config):
    """训练时使用的岗位模板（与 CATEGORIES 对齐）。"""
    cat = job_config.get("category")
    if cat in CATEGORIES:
        job = dict(CATEGORIES[cat])
    else:
        job = dict(CATEGORIES["ml"])
    job.update(job_config or {})
    return job
