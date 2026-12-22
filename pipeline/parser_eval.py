# -*- coding: utf-8 -*-
"""简历解析字段抽取评测。

评测集为程序生成、带字段级真值的合成脱敏简历，覆盖 A/B/C/D 四种排版；
评测结果只说明解析规则与合成模板的对齐程度，不代表真实简历上的准确率。
另对 sample_resumes 下的 TXT/DOCX/PDF 示例文件执行文本抽取可用性检查。
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline.common import CATEGORY_ORDER, SAMPLE_DIR, ALLOWED_EXTENSIONS  # noqa: E402
from pipeline.data_gen import generate_extraction_samples  # noqa: E402
from services.resume_parser import extract_text, mask_text, parse_resume  # noqa: E402
from pipeline.dataset import LAYOUT_LABELS  # noqa: E402

FIELDS = ["name", "education", "school", "major", "years", "skills", "projects", "certs"]
SAMPLES_PER_CATEGORY = 80
SEED = 49  # 与数据生成/训练主种子区分，避免仅评估到生成时的同一批样本


def _check_record(parsed, rec):
    return {
        "name": parsed.get("name") == rec["name"],
        "education": parsed.get("education") == rec["education"],
        "school": parsed.get("school") == rec["school"],
        "major": parsed.get("major") == rec["major"],
        "years": abs(float(parsed.get("years") or 0) - float(rec["years"])) < 0.51,
        "skills": set(parsed.get("skills") or []) == set(rec.get("skills") or []),
        "projects": int(parsed.get("project_count") or 0) == len(rec.get("projects") or []),
        "certs": int(parsed.get("cert_count") or 0) == len(rec.get("certs") or []),
    }


def evaluate_extraction(n_per_category=SAMPLES_PER_CATEGORY, seed=SEED):
    """在合成标注集上评估 8 个字段的抽取准确率。"""
    layouts = list(LAYOUT_LABELS.keys())
    overall_hits = {field: 0 for field in FIELDS}
    by_layout = {
        layout: {"total": 0, "hits": {field: 0 for field in FIELDS}}
        for layout in layouts
    }
    by_category = {}
    total = 0
    for cat in CATEGORY_ORDER:
        rows = generate_extraction_samples(cat, n=n_per_category, seed=seed)
        cat_hits = {field: 0 for field in FIELDS}
        for rec in rows:
            parsed = parse_resume(mask_text(rec["text"])[0])
            checks = _check_record(parsed, rec)
            layout = rec.get("layout", "")
            if layout not in by_layout:
                by_layout[layout] = {"total": 0, "hits": {field: 0 for field in FIELDS}}
            total += 1
            by_layout[layout]["total"] += 1
            for field in FIELDS:
                if checks[field]:
                    overall_hits[field] += 1
                    cat_hits[field] += 1
                    by_layout[layout]["hits"][field] += 1
        by_category[cat] = {
            field: round(cat_hits[field] / float(len(rows)), 4) for field in FIELDS
        }
    return {
        "fields": FIELDS,
        "overall": {
            field: round(overall_hits[field] / float(total), 4) for field in FIELDS
        },
        "by_layout": {
            layout: {
                "n": info["total"],
                "accuracy": {
                    field: round(info["hits"][field] / float(info["total"]), 4)
                    if info["total"] else 0.0
                    for field in FIELDS
                },
            }
            for layout, info in by_layout.items()
        },
        "by_category": by_category,
        "total_samples": int(total),
        "layouts": [LAYOUT_LABELS[key] for key in layouts],
        "evaluation_set": "程序合成、带字段真值的脱敏基准样本（非人工标注的真实简历）",
    }


def evaluate_sample_files():
    """检查示例文件中 PDF / DOCX / TXT 的文本抽取与核心字段覆盖情况。"""
    stats = {}
    total = 0
    extracted_ok = 0
    parsed_ok = 0
    core_fields = ("name", "education", "school", "major", "skills")
    for category in CATEGORY_ORDER:
        folder = SAMPLE_DIR / category
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            ext = path.suffix.lower().lstrip(".")
            bucket = stats.setdefault(ext, {"total": 0, "text_extracted": 0,
                                            "fields_present": 0})
            bucket["total"] += 1
            total += 1
            try:
                text = extract_text(path.name, path.read_bytes())
            except Exception:
                text = ""
            if text.strip():
                bucket["text_extracted"] += 1
                extracted_ok += 1
                parsed = parse_resume(mask_text(text)[0])
                present = sum(1 for field in core_fields if parsed.get(field))
                if present == len(core_fields):
                    bucket["fields_present"] += 1
                    parsed_ok += 1
    return {
        "total_files": total,
        "text_extracted": extracted_ok,
        "core_fields_present": parsed_ok,
        "core_fields": list(core_fields),
        "by_format": stats,
        "note": "示例文件检查文本抽取与 5 个核心字段（姓名、学历、院校、专业、技能）"
                "非空，不等同于人工标注准确率；项目/证书为可选经历，不纳入本项",
    }


def main():
    import json
    result = evaluate_extraction()
    print(json.dumps(result["overall"], ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
