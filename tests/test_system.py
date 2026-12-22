# -*- coding: utf-8 -*-
"""正式版自动化回归测试：python -m unittest discover -s tests -v"""
import io
import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import app as app_module  # noqa: E402
from pipeline.common import MODEL_DIR, SAMPLE_DIR  # noqa: E402
from pipeline.data_gen import generate_resume  # noqa: E402
from pipeline.parser_eval import (evaluate_extraction,  # noqa: E402
                                  evaluate_sample_files)
from services import storage  # noqa: E402
from services.resume_parser import mask_text, parse_resume  # noqa: E402
from services.screening import score_candidate  # noqa: E402

app = app_module.app


def _record_checks(rec):
    text = rec["text"]
    parsed = parse_resume(mask_text(text)[0])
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


class DatasetAndParserTest(unittest.TestCase):
    def test_dataset_artifacts(self):
        path = BASE_DIR / "data" / "benchmark" / "resumes.csv"
        stats_path = BASE_DIR / "data" / "benchmark" / "dataset_stats.json"
        self.assertTrue(path.exists())
        self.assertTrue(stats_path.exists())
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["clean_rows"], 2000)
        self.assertEqual(stats["raw_rows"], 2020)
        self.assertEqual(stats["label_counts"]["positive"], 460)
        self.assertEqual(stats["n_per_category"], 500)
        self.assertEqual(len(stats["by_layout"]), 4)
        with open(str(path), "r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 2000)

    def test_four_layouts_parse(self):
        for cat in ("ml", "backend", "data", "frontend"):
            for layout in ("A", "B", "C", "D"):
                rec = generate_resume(cat, random.Random(123), layout=layout)
                checks = _record_checks(rec)
                self.assertTrue(all(checks.values()),
                                "{} {} failed: {}".format(cat, layout, checks))

    def test_extraction_evaluation(self):
        result = evaluate_extraction(n_per_category=4, seed=101)
        self.assertEqual(result["total_samples"], 16)
        self.assertEqual(set(result["by_layout"]), {"A", "B", "C", "D"})
        for field, value in result["overall"].items():
            self.assertEqual(value, 1.0, field)

    def test_sample_file_evaluation(self):
        result = evaluate_sample_files()
        self.assertEqual(result["total_files"], 32)
        self.assertEqual(result["text_extracted"], 32)
        self.assertEqual(result["core_fields_present"], 32)
        self.assertIn("txt", result["by_format"])
        self.assertIn("docx", result["by_format"])
        self.assertIn("pdf", result["by_format"])


class ModelArtifactsTest(unittest.TestCase):
    def test_summary_v2(self):
        path = MODEL_DIR / "summary.json"
        self.assertTrue(path.exists())
        summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["summary_version"], 2)
        self.assertEqual(summary["data"]["clean_rows"], 2000)
        self.assertEqual(summary["data"]["positive"], 460)
        self.assertEqual(summary["data"]["duplicates_removed"], 20)
        self.assertEqual(len(summary["data"]["layouts"]), 4)
        self.assertEqual(summary["extraction"]["total_samples"], 320)
        self.assertEqual(set(summary["extraction"]["by_layout"]),
                         {"A", "B", "C", "D"})
        self.assertEqual(summary["document_extraction"]["total_files"], 32)
        self.assertEqual(summary["document_extraction"]["core_fields_present"], 32)
        self.assertEqual(set(summary["models"]),
                         {"ml", "backend", "data", "frontend"})
        for cat, info in summary["models"].items():
            self.assertIn(info["selected"], info["metrics"])
            self.assertEqual(len(info["metrics"]), 4)
            validation = info["validation"]
            best_by_validation = max(
                validation, key=lambda name: (validation[name]["f1"],
                                              validation[name]["auc"] or 0.0))
            self.assertEqual(info["selected"], best_by_validation, cat)
            self.assertIn("验证集", summary["training_config"]["selection_rule"])
            self.assertIn("测试集仅用于最终评估",
                          summary["training_config"]["selection_rule"])
            self.assertIn("tfidf_no_hand", info["comparisons"])
            self.assertIn("tfidf_unweighted", info["comparisons"])
            self.assertIn("match", info["ranking"])
            self.assertIn("hit_at_20pct", info["ranking"]["match"])
            self.assertTrue((MODEL_DIR / "model_{}.joblib".format(cat)).exists())

    def test_score_candidate_smoke(self):
        job = {
            "id": 1, "title": "机器学习工程师", "category": "ml",
            "category_name": "机器学习工程师",
            "description": "负责机器学习模型训练与部署，熟悉 Python、SQL、PyTorch。",
            "min_edu": "本科", "min_years": 1.0,
            "majors": ["计算机科学与技术", "软件工程", "人工智能"],
            "must_skills": [], "required_skills": ["Python", "机器学习", "深度学习", "SQL"],
            "preferred_skills": ["PyTorch", "TensorFlow", "Linux"],
            "weights": {"model": 0.5, "similarity": 0.25, "rule": 0.25},
        }
        rec = generate_resume("ml", random.Random(7), layout="A")
        parsed = parse_resume(mask_text(rec["text"])[0])
        result = score_candidate(job, parsed)
        self.assertGreaterEqual(result["match_score"], 0.0)
        self.assertLessEqual(result["match_score"], 100.0)
        self.assertIn(result["verdict"], ("推荐进入面试", "建议进一步查看",
                                          "暂不推荐", "未通过硬性条件"))
        self.assertIn("tiers", result["description"])
        self.assertEqual(len(result["description"]["hand"]), 7)


class WebFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_db = storage.DB_PATH
        cls._tmp = tempfile.TemporaryDirectory()
        storage.DB_PATH = Path(cls._tmp.name) / "test_app.db"
        storage.init_db()
        app.config["TESTING"] = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        storage.DB_PATH = cls._orig_db
        cls._tmp.cleanup()

    def test_pages_and_model_page(self):
        paths = ["/", "/jobs", "/jobs/new", "/model", "/guide"]
        for path in paths:
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, path)
            self.assertIn(b"<!doctype html>", resp.data.lower())
        model_html = self.client.get("/model").data.decode("utf-8")
        for needle in ("D 竖线表格式", "综合匹配度排序", "混淆矩阵",
                       "示例文件文本抽取检查", "TF-IDF（无手工特征）"):
            self.assertIn(needle, model_html)
        self.assertIn("B 方括号标签式 · 539 条", model_html)
        self.assertNotIn("{'n'", model_html)
        self.assertEqual(self.client.get("/jobs/999999").status_code, 404)

    def test_create_job_upload_export(self):
        resp = self.client.post("/jobs/save", data={
            "title": "测试机器学习岗位", "category": "ml",
            "description": "负责模型训练、特征工程与线上部署，熟悉 Python、SQL。",
            "min_edu": "本科", "min_years": "1",
            "majors": "计算机科学与技术,软件工程,人工智能",
            "must_skills": "", "required_skills": "Python,机器学习,深度学习,SQL",
            "preferred_skills": "PyTorch,TensorFlow",
            "weight_model": "0.5", "weight_similarity": "0.25", "weight_rule": "0.25",
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        jobs = storage.list_jobs()
        self.assertEqual(len(jobs), 1)
        job_id = jobs[0]["id"]

        sample = SAMPLE_DIR / "ml" / "sample_ml_01.txt"
        resp = self.client.post(
            "/upload/{}".format(job_id),
            data={"files": (io.BytesIO(sample.read_bytes()), sample.name)},
            content_type="multipart/form-data", follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        candidates = storage.list_candidates(job_id)
        screens = storage.screens_for_job(job_id)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(len(screens), 1)
        self.assertTrue(candidates[0]["name"])
        detail = self.client.get("/candidate/{}".format(candidates[0]["id"]))
        self.assertEqual(detail.status_code, 200)
        self.assertIn("综合评分", detail.data.decode("utf-8"))

        csv_resp = self.client.get("/export/{}".format(job_id))
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("sample_ml_01.txt", csv_resp.data.decode("utf-8-sig"))

        bad = self.client.post(
            "/upload/{}".format(job_id),
            data={"files": (io.BytesIO(b"not a resume"), "bad.exe")},
            content_type="multipart/form-data", follow_redirects=True)
        self.assertEqual(bad.status_code, 200)
        self.assertEqual(len(storage.list_candidates(job_id)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
