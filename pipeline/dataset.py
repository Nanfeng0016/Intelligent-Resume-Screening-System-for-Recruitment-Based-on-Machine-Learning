# -*- coding: utf-8 -*-
"""基准数据集构建与清洗（pandas 数据处理管线）。

流程：合成带字段真值的原始简历 → 写入 raw_resumes.csv → 去空文本、去重、
缺失值填充、JSON 字段校验与统计 → 写入 resumes.csv 与 dataset_stats.json。
所有样本均为程序合成脱敏数据，不含真实个人信息。
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline.common import (CATEGORY_ORDER, DATA_DIR, normalize_text)  # noqa: E402
from pipeline.data_gen import LAYOUTS, generate_dataset  # noqa: E402

DATASET_DIR = DATA_DIR / "benchmark"
RAW_PATH = DATASET_DIR / "raw_resumes.csv"
CLEAN_PATH = DATASET_DIR / "resumes.csv"
STATS_PATH = DATASET_DIR / "dataset_stats.json"
DATASET_VERSION = "benchmark-v1"

DEFAULT_N_PER_CATEGORY = 500
DEFAULT_POSITIVE_RATE = 0.23
DEFAULT_SEED = 42
DEFAULT_DUPLICATE_RATIO = 0.01

LAYOUT_LABELS = {
    "A": "A 标准标题式",
    "B": "B 方括号标签式",
    "C": "C 技能前置式",
    "D": "D 竖线表格式",
}

TRUTH_COLUMNS = [
    "sample_id", "record_id", "category", "layout", "name", "education",
    "school", "major", "grad_year", "years", "skills", "projects", "certs",
    "text", "fit", "label", "text_length",
    "skills_count", "projects_count", "certs_count",
    "skills_json", "projects_json", "certs_json",
]


def records_to_frame(rows):
    """把生成器产出的结构化记录转为 DataFrame。"""
    records = []
    for row in rows:
        records.append({
            "category": row["category"],
            "layout": row["layout"],
            "name": row["name"],
            "education": row["education"],
            "school": row["school"],
            "major": row["major"],
            "grad_year": int(row["grad_year"]),
            "years": float(row["years"]),
            "skills_json": json.dumps(row.get("skills", []), ensure_ascii=False),
            "projects_json": json.dumps(row.get("projects", []), ensure_ascii=False),
            "certs_json": json.dumps(row.get("certs", []), ensure_ascii=False),
            "text": row["text"],
            "fit": round(float(row["fit"]), 6),
            "label": int(row["label"]),
        })
    return pd.DataFrame(records)


def build_raw_dataset(n_per_category=DEFAULT_N_PER_CATEGORY,
                      positive_rate=DEFAULT_POSITIVE_RATE,
                      seed=DEFAULT_SEED,
                      duplicate_ratio=DEFAULT_DUPLICATE_RATIO,
                      write=True):
    """生成原始数据集，并注入少量重复样本来覆盖去重清洗步骤。"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, category in enumerate(CATEGORY_ORDER):
        rows.extend(generate_dataset(
            category, n=n_per_category, seed=seed + index * 1001,
            positive_rate=positive_rate))
    frame = records_to_frame(rows)
    duplicate_count = max(1, int(round(len(frame) * duplicate_ratio)))
    duplicates = frame.sample(n=duplicate_count, random_state=seed).copy()
    raw = pd.concat([frame, duplicates], ignore_index=True)
    raw = raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    raw.insert(0, "record_id", ["RAW%05d" % (i + 1) for i in range(len(raw))])
    if write:
        raw.to_csv(str(RAW_PATH), index=False, encoding="utf-8")
    return raw


def _count_json(value):
    try:
        parsed = json.loads(value) if isinstance(value, str) and value.strip() else []
        return len(parsed) if isinstance(parsed, list) else 0
    except (TypeError, ValueError):
        return 0


def _json_list(value):
    """把 JSON 字符串安全解析为列表；非法值回退为空列表。"""
    try:
        parsed = json.loads(value) if isinstance(value, str) and value.strip() else []
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def clean_dataset(raw):
    """清洗原始 DataFrame，返回 (clean_df, diagnostics)。"""
    diagnostics = {
        "raw_rows": int(len(raw)),
        "missing_before": {},
        "invalid_json_before": 0,
    }
    text_columns = ["text", "name", "education", "school", "major", "category", "layout"]
    for column in text_columns:
        if column not in raw.columns:
            raw[column] = ""
        diagnostics["missing_before"][column] = int(raw[column].isna().sum())
    for column in ["grad_year", "years", "fit", "label"]:
        if column not in raw.columns:
            raw[column] = 0
        diagnostics["missing_before"][column] = int(raw[column].isna().sum())

    for column in ["skills_json", "projects_json", "certs_json"]:
        if column not in raw.columns:
            raw[column] = "[]"
        diagnostics["missing_before"][column] = int(raw[column].isna().sum())
        blanks = raw[column].fillna("").astype(str).str.strip().isin(["", "null", "[]"])
        invalid = 0
        for value in raw[column].fillna("").astype(str):
            try:
                parsed = json.loads(value) if value.strip() else []
                if not isinstance(parsed, list):
                    invalid += 1
            except ValueError:
                invalid += 1
        diagnostics["invalid_json_before"] += invalid
        diagnostics["missing_before"][column] = max(
            diagnostics["missing_before"][column], int(blanks.sum()))

    frame = raw.copy()
    for column in ["text", "name", "education", "school", "major", "category", "layout"]:
        frame[column] = frame[column].fillna("").astype(str)
        if column == "text":
            frame[column] = frame[column].map(normalize_text)
        else:
            frame[column] = frame[column].str.strip()

    empty_text = int((frame["text"].str.len() == 0).sum())
    frame = frame[frame["text"].str.len() > 0].copy()
    before_dedup = len(frame)
    frame = frame.drop_duplicates(subset=["text"], keep="first").copy()
    duplicates_removed = before_dedup - len(frame)

    for column in ["grad_year", "years", "fit", "label"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)
    frame["grad_year"] = frame["grad_year"].clip(lower=0).astype(int)
    frame["years"] = frame["years"].clip(lower=0).astype(float)
    frame["fit"] = frame["fit"].astype(float)
    frame["label"] = frame["label"].astype(int)
    invalid_labels = int((~frame["label"].isin([0, 1])).sum())
    frame = frame[frame["label"].isin([0, 1])].copy()

    for column, object_column in [("skills_json", "skills"),
                                  ("projects_json", "projects"),
                                  ("certs_json", "certs")]:
        parsed = frame[column].fillna("[]").astype(str).map(_json_list)
        frame[object_column] = parsed
        frame[column] = parsed.map(lambda value: json.dumps(value, ensure_ascii=False))

    frame["skills_count"] = frame["skills"].map(len)
    frame["projects_count"] = frame["projects"].map(len)
    frame["certs_count"] = frame["certs"].map(len)
    frame["skills"] = frame["skills"].map(lambda value: [str(item) for item in value])
    frame["text_length"] = frame["text"].str.len().astype(int)
    frame = frame.reset_index(drop=True)
    frame.insert(0, "sample_id", ["S%05d" % (i + 1) for i in range(len(frame))])

    diagnostics["empty_text_removed"] = empty_text
    diagnostics["duplicates_removed"] = int(duplicates_removed)
    diagnostics["invalid_labels_removed"] = invalid_labels
    diagnostics["clean_rows"] = int(len(frame))
    diagnostics["missing_after"] = {
        column: int(frame[column].isna().sum())
        for column in text_columns + ["grad_year", "years", "fit", "label"]
    }
    return frame, diagnostics


def _group_stats(frame, column):
    out = {}
    for key, group in frame.groupby(column, sort=False):
        positives = int(group["label"].sum())
        out[str(key)] = {
            "n": int(len(group)),
            "positive": positives,
            "negative": int(len(group) - positives),
            "positive_rate": round(positives / float(len(group)), 4) if len(group) else 0.0,
            "mean_text_length": round(float(group["text_length"].mean()), 1),
        }
    return out


def _ordered_group_stats(frame, column, preferred_order):
    """按业务顺序输出分组统计，未知取值排在最后。"""
    groups = _group_stats(frame, column)
    ordered = {key: groups[key] for key in preferred_order if key in groups}
    for key in groups:
        if key not in ordered:
            ordered[key] = groups[key]
    return ordered


def dataset_statistics(frame, diagnostics, seed=DEFAULT_SEED,
                       n_per_category=DEFAULT_N_PER_CATEGORY,
                       positive_rate=DEFAULT_POSITIVE_RATE):
    """生成可写入文档和模型页面展示的数据集统计。"""
    positive = int(frame["label"].sum())
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_version": DATASET_VERSION,
        "source": "合成脱敏简历（程序生成，非真实简历）",
        "label_definition": "按综合拟合度排序，前 {} 记为正样本".format(positive_rate),
        "seed": seed,
        "n_per_category": n_per_category,
        "positive_rate": positive_rate,
        "layouts": [LAYOUT_LABELS[key] for key in LAYOUTS],
        "raw_rows": diagnostics["raw_rows"],
        "clean_rows": int(len(frame)),
        "duplicates_removed": diagnostics["duplicates_removed"],
        "empty_text_removed": diagnostics["empty_text_removed"],
        "invalid_labels_removed": diagnostics["invalid_labels_removed"],
        "invalid_json_before": diagnostics["invalid_json_before"],
        "missing_before": diagnostics["missing_before"],
        "missing_after": diagnostics["missing_after"],
        "label_counts": {
            "positive": positive,
            "negative": int(len(frame) - positive),
            "positive_rate": round(positive / float(len(frame)), 4) if len(frame) else 0.0,
        },
        "by_category": _ordered_group_stats(frame, "category", CATEGORY_ORDER),
        "by_layout": _ordered_group_stats(frame, "layout", LAYOUTS),
        "text_length": {
            "mean": round(float(frame["text_length"].mean()), 1),
            "median": round(float(frame["text_length"].median()), 1),
            "min": int(frame["text_length"].min()),
            "max": int(frame["text_length"].max()),
        },
        "columns": list(frame.columns),
    }


def build_dataset(rebuild_raw=True, n_per_category=DEFAULT_N_PER_CATEGORY,
                  positive_rate=DEFAULT_POSITIVE_RATE, seed=DEFAULT_SEED,
                  duplicate_ratio=DEFAULT_DUPLICATE_RATIO):
    """构建并保存清洗后的数据集与统计文件。"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if rebuild_raw or not RAW_PATH.exists():
        raw = build_raw_dataset(n_per_category=n_per_category,
                                positive_rate=positive_rate,
                                seed=seed,
                                duplicate_ratio=duplicate_ratio,
                                write=True)
    else:
        raw = pd.read_csv(str(RAW_PATH))
    clean, diagnostics = clean_dataset(raw)
    clean.to_csv(str(CLEAN_PATH), index=False, encoding="utf-8")
    stats = dataset_statistics(clean, diagnostics, seed=seed,
                               n_per_category=n_per_category,
                               positive_rate=positive_rate)
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    return clean, stats


def load_or_build_dataset():
    """读取清洗后的数据集；不存在时自动构建。"""
    if not CLEAN_PATH.exists():
        build_dataset(rebuild_raw=True)
    frame = pd.read_csv(str(CLEAN_PATH))
    for column, object_column in [("skills_json", "skills"),
                                  ("projects_json", "projects"),
                                  ("certs_json", "certs")]:
        if column not in frame.columns:
            frame[column] = "[]"
        parsed = frame[column].fillna("[]").astype(str).map(_json_list)
        frame[object_column] = parsed
        frame[column] = parsed.map(lambda value: json.dumps(value, ensure_ascii=False))
    for column in ["grad_year", "years", "fit", "label"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)
    if "category" in frame.columns:
        frame["category"] = frame["category"].fillna("").astype(str)
    return frame


def load_dataset_stats():
    if not STATS_PATH.exists():
        build_dataset(rebuild_raw=True)
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


def main():
    frame, stats = build_dataset()
    print("[dataset] 原始 {} 行，清洗后 {} 行（去重 {}，空文本 {}）".format(
        stats["raw_rows"], stats["clean_rows"],
        stats["duplicates_removed"], stats["empty_text_removed"]))
    print("[dataset] 正例 {} / 负例 {}（正例率 {:.2%}）".format(
        stats["label_counts"]["positive"], stats["label_counts"]["negative"],
        stats["label_counts"]["positive_rate"]))
    print("[dataset] 输出：{}、{}".format(CLEAN_PATH, STATS_PATH))
    return frame, stats


if __name__ == "__main__":
    main()
