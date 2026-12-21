# -*- coding: utf-8 -*-
"""岗位需求解析：把一段招聘描述拆成可编辑的岗位配置。"""
import re

from pipeline.common import (CATEGORIES, DEFAULT_WEIGHTS, MAJOR_KEYWORDS,
                             detect_majors, extract_skills, normalize_text)

EDU_NORMALIZE = {"博士": "博士", "硕士": "硕士", "研究生": "硕士", "本科": "本科",
                 "大专": "大专", "专科": "大专"}

MAJOR_HINTS = [
    ("计算机", "计算机科学与技术"), ("软件", "软件工程"), ("人工智能", "人工智能"),
    ("数据科学", "数据科学与大数据技术"), ("大数据", "数据科学与大数据技术"),
    ("统计", "统计学"), ("数学", "数学与应用数学"),
    ("信息管理", "信息管理与信息系统"), ("网络工程", "网络工程"),
    ("信息安全", "信息安全"), ("网络安全", "信息安全"), ("物联网", "物联网工程"),
    ("电子信息", "电子信息工程"), ("通信", "通信工程"), ("自动化", "自动化"),
    ("电子商务", "电子商务"), ("会计", "会计学"), ("市场营销", "市场营销"),
    ("机械", "机械工程"), ("汉语言", "汉语言文学"), ("英语", "英语"),
    ("工商管理", "工商管理"),
]

CATEGORY_HINTS = {
    "ml": ["机器学习", "深度学习", "算法工程师", "模型训练", "特征工程", "NLP", "nlp",
           "计算机视觉", "推荐系统", "大模型", "算法"],
    "backend": ["后端", "服务端", "Java", "Spring", "微服务", "接口", "高并发", "分布式"],
    "data": ["数据分析", "数据分析师", "指标体系", "报表", "数据可视化", "Excel",
             "Tableau", "Power BI", "统计分析", "数据提取"],
    "frontend": ["前端", "页面开发", "Vue", "React", "JavaScript", "HTML", "CSS",
                 "小程序", "Web 端"],
}

REQUIRED_WORDS = ["熟悉", "掌握", "精通", "具备", "必须", "会使用", "要求"]
PREFERRED_WORDS = ["优先", "了解", "加分", "最好"]


def detect_category(text):
    low = (text or "").lower()
    scores = {}
    for cat, words in CATEGORY_HINTS.items():
        scores[cat] = sum(1 for w in words if w.lower() in low)
    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else "ml"


def _detect_min_edu(text):
    for pat in [r"(博士|硕士|研究生|本科|大专|专科)\s*研究生?\s*(?:学历)?\s*(?:及以上|以上)",
                r"(?:学历|学位)[^。\n；;]{0,8}?(博士|硕士|研究生|本科|大专|专科)"]:
        m = re.search(pat, text)
        if m:
            return EDU_NORMALIZE.get(m.group(1))
    for m in re.finditer(r"(博士|硕士|研究生|本科|大专|专科)", text):
        after = text[m.end():m.end() + 6]
        if "优先" in after:
            continue
        return EDU_NORMALIZE.get(m.group(1))
    return None


def _detect_min_years(text):
    patterns = [
        r"(\d+)\s*年(?:及以上|以上)?[^。\n；;]{0,12}?经验",
        r"(?:工作|相关|项目)经验[^。\n；;]{0,8}?(\d+)\s*年",
        r"(\d+)\s*年以上",
        r"经验[^。\n；;]{0,4}?(\d+)\s*年",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return int(m.group(1))
    if "不限" in text or "应届" in text or "无经验" in text:
        return 0
    return None


def _detect_title(text, tpl):
    m = re.search(r"(?:岗位名称|职位名称|招聘岗位|岗位)\s*[:：]\s*([^\n]{2,30})", text)
    if m:
        return m.group(1).strip()
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if any(k in s for k in ("岗位职责", "任职要求", "工作内容", "职位描述", "招聘")):
            continue
        if len(s) <= 30:
            return s
        break
    return tpl["title"]


def _detect_majors(text):
    found = []
    # 先匹配完整专业名
    for major in MAJOR_KEYWORDS:
        if major in text and major not in found:
            found.append(major)
    # 再用简称补全
    for hint, major in MAJOR_HINTS:
        if hint in text and major not in found:
            # 仅当附近出现“专业”或“相关”时采纳，避免把技术词误当专业
            idx = text.find(hint)
            window = text[max(0, idx - 25): idx + 25]
            if "专业" in window or "毕业" in window or "相关" in window:
                found.append(major)
    return found


def _detect_skills(text):
    required, preferred = [], []
    segments = re.split(r"[,，；;。\n\r]+", text)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        skills = extract_skills(seg)
        if not skills:
            continue
        if any(w in seg for w in PREFERRED_WORDS):
            target = preferred
        elif any(w in seg for w in REQUIRED_WORDS):
            target = required
        else:
            continue
        for s in skills:
            if s not in target:
                target.append(s)
    # 同时出现在两边的技能，按硬性要求处理
    preferred = [s for s in preferred if s not in required]
    return required, preferred


def parse_job_description(text, category_key=None):
    """解析岗位描述，返回完整的岗位配置（缺失项用类别模板补齐）。"""
    text = normalize_text(text)
    cat = category_key if category_key in CATEGORIES else detect_category(text)
    tpl = CATEGORIES[cat]
    required, preferred = _detect_skills(text)
    min_years = _detect_min_years(text)
    return {
        "category": cat,
        "category_name": tpl["name"],
        "title": _detect_title(text, tpl),
        "description": text,
        "min_edu": _detect_min_edu(text) or tpl["min_edu"],
        "min_years": min_years if min_years is not None else tpl["min_years"],
        "majors": _detect_majors(text) or list(tpl["majors"]),
        "must_skills": [],
        "required_skills": required or list(tpl["required_skills"]),
        "preferred_skills": preferred or list(tpl["preferred_skills"]),
        "weights": dict(DEFAULT_WEIGHTS),
    }
