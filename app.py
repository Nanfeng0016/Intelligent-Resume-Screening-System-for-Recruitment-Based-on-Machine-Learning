# -*- coding: utf-8 -*-
"""招聘简历智能筛选系统 · 正式版（Flask）。

启动：python app.py
浏览器访问：http://127.0.0.1:5000
"""
import csv
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_file, url_for)

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline.common import (ALLOWED_EXTENSIONS, CATEGORIES, CATEGORY_ORDER,  # noqa: E402
                             DEFAULT_WEIGHTS, MODEL_DIR, SAMPLE_DIR,
                             MAX_CONTENT_LENGTH, MAX_FILES_PER_UPLOAD,
                             build_job_config, category_display)
from services import storage  # noqa: E402
from services.jd_parser import parse_job_description  # noqa: E402
from services.resume_parser import (ResumeParseError, extract_text,  # noqa: E402
                                    mask_text, parse_resume, validate_upload)
from services.screening import (MODEL_LABELS, ModelNotFoundError,  # noqa: E402
                                RECOMMEND_THRESHOLD, REVIEW_THRESHOLD,
                                clear_model_cache, ensure_models, screen_candidate)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["JSON_AS_ASCII"] = False
app.secret_key = "resume-screening-demo-local-only"
try:
    app.json.ensure_ascii = False
except Exception:
    pass

storage.init_db()

_SUMMARY_CACHE = {}


# ---------------------------------------------------------------- 工具函数
def load_summary():
    path = MODEL_DIR / "summary.json"
    if not path.exists():
        return {}
    mtime = path.stat().st_mtime
    cached = _SUMMARY_CACHE.get("summary")
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    _SUMMARY_CACHE["summary"] = (mtime, data)
    return data


def split_list(value):
    if isinstance(value, list):
        return value
    return [x.strip() for x in re.split(r"[,，;；\n]+", value or "") if x.strip()]


def job_form_data(form):
    weights = {}
    for key in ("model", "similarity", "rule"):
        raw = form.get("weight_" + key, "")
        try:
            weights[key] = float(raw) if str(raw).strip() != "" else float(DEFAULT_WEIGHTS[key])
        except ValueError:
            weights[key] = float(DEFAULT_WEIGHTS[key])
    try:
        min_years = float(form.get("min_years") or 0)
    except ValueError:
        min_years = 0.0
    return {
        "title": (form.get("title") or "").strip(),
        "category": (form.get("category") or "ml").strip(),
        "description": (form.get("description") or "").strip(),
        "min_edu": (form.get("min_edu") or "本科").strip(),
        "min_years": max(0.0, min_years),
        "majors": split_list(form.get("majors")),
        "must_skills": split_list(form.get("must_skills")),
        "required_skills": split_list(form.get("required_skills")),
        "preferred_skills": split_list(form.get("preferred_skills")),
        "weights": weights,
    }


def _sample_files(category):
    folder = SAMPLE_DIR / category
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS)


def _ingest_content(job, filename, content):
    """解析并保存一份简历，随后立即筛选。返回 dict。"""
    ok, message = validate_upload(filename, content)
    if not ok:
        return {"ok": False, "message": "{}：{}".format(filename, message)}
    try:
        text = extract_text(filename, content)
    except ResumeParseError as exc:
        return {"ok": False, "message": "{}：{}".format(filename, exc)}
    except Exception as exc:
        return {"ok": False, "message": "{}：解析失败（{}）".format(filename, exc)}
    if not text.strip():
        return {"ok": False, "message": "{}：未提取到文本内容".format(filename)}

    masked, findings = mask_text(text)
    parsed = parse_resume(masked)
    digest = hashlib.sha256(content).hexdigest()
    candidate_id, created = storage.save_candidate(
        job["id"], filename, parsed, masked, findings, digest)
    candidate = storage.get_candidate(candidate_id)
    try:
        result = screen_candidate(job, candidate)
        storage.save_screen(candidate_id, job["id"], result)
    except Exception as exc:
        return {"ok": True, "created": created,
                "message": "{}：简历已录入，但筛选失败（{}）".format(filename, exc)}
    return {"ok": True, "created": created, "candidate_id": candidate_id, "message": ""}


def _rescreen_job(job_id):
    job = storage.get_job(job_id)
    if not job:
        return 0, ["岗位不存在"]
    done, errors = 0, []
    for candidate in storage.list_candidates(job_id):
        try:
            result = screen_candidate(job, candidate)
            storage.save_screen(candidate["id"], job_id, result)
            done += 1
        except Exception as exc:
            errors.append("{}：{}".format(candidate.get("name") or candidate.get("filename"), exc))
    return done, errors


def ordered_rows(job_id):
    candidates = storage.list_candidates(job_id)
    screens = {s["candidate_id"]: s for s in storage.screens_for_job(job_id)}
    rows = []
    for cand in candidates:
        rows.append({"candidate": cand, "screen": screens.get(cand["id"])})

    def sort_key(item):
        screen = item["screen"]
        passed = 1 if (screen and screen["hard_pass"]) else 0
        score = screen["match_score"] if screen else -1.0
        return (-passed, -score, item["candidate"]["id"])

    rows.sort(key=sort_key)
    for i, item in enumerate(rows, 1):
        item["rank"] = i
    return rows


def _stats(rows):
    total = len(rows)
    screened = sum(1 for r in rows if r["screen"])
    passed = sum(1 for r in rows if r["screen"] and r["screen"]["hard_pass"])
    recommended = sum(1 for r in rows if r["screen"] and r["screen"]["verdict"] == "推荐进入面试")
    review = sum(1 for r in rows if r["screen"] and r["screen"]["verdict"] == "建议进一步查看")
    failed = sum(1 for r in rows if r["screen"] and not r["screen"]["hard_pass"])
    top = max((r["screen"]["match_score"] for r in rows if r["screen"]), default=None)
    return {
        "total": total, "screened": screened, "passed": passed, "recommended": recommended,
        "review": review, "failed": failed, "top": top,
    }


# ---------------------------------------------------------------- 模板过滤器
@app.template_filter("score_class")
def score_class(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "low"
    if v >= RECOMMEND_THRESHOLD:
        return "high"
    if v >= REVIEW_THRESHOLD:
        return "mid"
    return "low"


@app.template_filter("pct")
def pct(value, digits=1):
    if value is None:
        return "—"
    return ("{:." + str(int(digits)) + "f}%").format(float(value) * 100)


@app.template_filter("num")
def num(value, digits=2):
    if value is None:
        return "—"
    return ("{:." + str(int(digits)) + "f}").format(float(value))


@app.template_filter("joinlist")
def joinlist(value, sep="、"):
    return sep.join(str(v) for v in (value or []))


@app.template_filter("verdict_class")
def verdict_class(verdict):
    if not verdict:
        return "low"
    if verdict.startswith("推荐"):
        return "high"
    if "未通过" in verdict:
        return "fail"
    if "进一步" in verdict:
        return "mid"
    return "low"


@app.context_processor
def inject_globals():
    return {
        "CATEGORY_ORDER": CATEGORY_ORDER,
        "CATEGORIES": CATEGORIES,
        "MODEL_LABELS": MODEL_LABELS,
        "RECOMMEND_THRESHOLD": RECOMMEND_THRESHOLD,
        "REVIEW_THRESHOLD": REVIEW_THRESHOLD,
        "category_display": category_display,
    }


# ---------------------------------------------------------------- 页面
@app.route("/")
def index():
    jobs = storage.list_jobs()
    summary = load_summary()
    stats = {
        "jobs": len(jobs),
        "candidates": sum(j.get("candidate_count", 0) for j in jobs),
        "screens": sum(j.get("screen_count", 0) for j in jobs),
    }
    best_models = []
    for cat in CATEGORY_ORDER:
        info = (summary.get("models") or {}).get(cat)
        if not info:
            continue
        selected = info.get("selected")
        metric = (info.get("metrics") or {}).get(selected) or {}
        best_models.append({
            "category": cat,
            "name": category_display(cat),
            "selected": selected,
            "label": info.get("selected_label") or MODEL_LABELS.get(selected, selected),
            "f1": metric.get("f1"),
            "auc": metric.get("auc"),
            "hit20": (info.get("ranking") or {}).get("hit_at_20pct"),
        })
    f1_values = [m["f1"] for m in best_models if m["f1"] is not None]
    avg_f1 = sum(f1_values) / len(f1_values) if f1_values else None
    return render_template("index.html", jobs=jobs, summary=summary, stats=stats,
                           best_models=best_models, avg_f1=avg_f1, active="index")


@app.route("/jobs")
def jobs_list():
    jobs = storage.list_jobs()
    return render_template("jobs.html", jobs=jobs, active="jobs")


@app.route("/jobs/new")
def job_new():
    job = build_job_config("ml")
    return render_template("job_form.html", job=job, editing=False, job_id=None, active="jobs")


@app.route("/jobs/<int:job_id>/edit")
def job_edit(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    return render_template("job_form.html", job=job, editing=True, job_id=job_id, active="jobs")


@app.route("/jobs/save", methods=["POST"])
def job_save():
    raw_job_id = request.form.get("job_id")
    job_id = int(raw_job_id) if raw_job_id and str(raw_job_id).isdigit() else None
    data = job_form_data(request.form)
    if not data["title"]:
        flash("请填写岗位名称", "error")
        return render_template("job_form.html", job=data, editing=bool(job_id),
                               job_id=job_id, active="jobs"), 400
    if data["category"] not in CATEGORIES:
        flash("岗位类别无效", "error")
        return render_template("job_form.html", job=data, editing=bool(job_id),
                               job_id=job_id, active="jobs"), 400
    weight_sum = sum(data["weights"].values())
    if weight_sum <= 0:
        flash("匹配度权重之和必须大于 0", "error")
        return render_template("job_form.html", job=data, editing=bool(job_id),
                               job_id=job_id, active="jobs"), 400

    if job_id:
        storage.update_job(job_id, data)
        if storage.list_candidates(job_id):
            done, errors = _rescreen_job(job_id)
            if errors:
                flash("岗位已更新，但部分简历重新筛选失败：" + "；".join(errors[:3]), "warning")
            else:
                flash("岗位已更新，并已按新要求重新筛选 {} 份简历".format(done), "success")
        else:
            flash("岗位已更新", "success")
    else:
        job_id = storage.create_job(data)
        flash("岗位创建成功，现在可以上传简历或加载示例简历", "success")
    return redirect(url_for("job_results", job_id=job_id))


@app.route("/jobs/<int:job_id>/delete", methods=["POST"])
def job_delete(job_id):
    job = storage.get_job(job_id)
    if job:
        storage.delete_job(job_id)
        flash("已删除岗位“{}”及其候选人记录".format(job["title"]), "success")
    return redirect(url_for("jobs_list"))


@app.route("/jobs/<int:job_id>")
def job_results(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    rows = ordered_rows(job_id)
    stats = _stats(rows)
    summary = load_summary()
    model_info = (summary.get("models") or {}).get(job["category"], {})
    return render_template("results.html", job=job, rows=rows, stats=stats,
                           model_info=model_info, sample_count=len(_sample_files(job["category"])),
                           active="jobs")


@app.route("/upload/<int:job_id>", methods=["POST"])
def upload_resumes(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    files = request.files.getlist("files")
    files = [f for f in files if f and f.filename]
    if not files:
        flash("请选择要上传的简历文件（支持 PDF / DOCX / TXT）", "warning")
        return redirect(url_for("job_results", job_id=job_id) + "#candidates")
    if len(files) > MAX_FILES_PER_UPLOAD:
        flash("单次最多上传 {} 份简历，本次选择了 {} 份".format(MAX_FILES_PER_UPLOAD, len(files)),
              "error")
        return redirect(url_for("job_results", job_id=job_id) + "#candidates")

    created = updated = 0
    errors, warnings = [], []
    for f in files:
        result = _ingest_content(job, f.filename, f.read())
        if not result.get("ok"):
            errors.append(result.get("message", f.filename))
        else:
            if result.get("created"):
                created += 1
            else:
                updated += 1
            if result.get("message"):
                warnings.append(result["message"])
    parts = []
    if created:
        parts.append("新增 {} 份".format(created))
    if updated:
        parts.append("更新重复简历 {} 份".format(updated))
    if parts:
        flash("上传完成：" + "，".join(parts), "success")
    if warnings:
        flash("部分简历筛选失败：" + "；".join(warnings[:3]), "warning")
    if errors:
        flash("以下文件未能导入：" + "；".join(errors[:5])
              + (" 等 {} 项".format(len(errors)) if len(errors) > 5 else ""), "error")
    return redirect(url_for("job_results", job_id=job_id) + "#candidates")


@app.route("/jobs/<int:job_id>/samples", methods=["POST"])
def load_samples(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    samples = _sample_files(job["category"])
    if not samples:
        flash("未找到 {} 类别示例简历，请先运行 python tools/make_samples.py".format(job["category"]),
              "warning")
        return redirect(url_for("job_results", job_id=job_id) + "#candidates")
    created = updated = 0
    errors = []
    for path in samples:
        result = _ingest_content(job, path.name, path.read_bytes())
        if not result.get("ok"):
            errors.append(result.get("message", path.name))
        elif result.get("created"):
            created += 1
        else:
            updated += 1
    msg = "已加载示例简历：新增 {} 份，更新 {} 份".format(created, updated)
    if errors:
        msg += "；失败 {} 份：{}".format(len(errors), "；".join(errors[:3]))
    flash(msg, "success" if not errors else "warning")
    return redirect(url_for("job_results", job_id=job_id) + "#candidates")


@app.route("/jobs/<int:job_id>/rescreen", methods=["POST"])
def rescreen_job(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    done, errors = _rescreen_job(job_id)
    if errors:
        flash("重新筛选完成 {} 份，但有 {} 份失败：{}".format(done, len(errors), "；".join(errors[:3])),
              "warning")
    else:
        flash("已按当前岗位要求与模型重新筛选 {} 份简历".format(done), "success")
    return redirect(url_for("job_results", job_id=job_id) + "#candidates")


@app.route("/jobs/<int:job_id>/clear", methods=["POST"])
def clear_job(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    storage.clear_candidates(job_id)
    flash("已清空该岗位下的全部候选人记录", "success")
    return redirect(url_for("job_results", job_id=job_id))


@app.route("/candidate/<int:candidate_id>")
def candidate_detail(candidate_id):
    candidate = storage.get_candidate(candidate_id)
    if not candidate:
        abort(404)
    job_id = request.args.get("job_id", type=int) or candidate["job_id"]
    job = storage.get_job(job_id) or abort(404)
    screen = storage.get_screen(candidate_id, job_id)
    return render_template("candidate.html", candidate=candidate, job=job, screen=screen,
                           active="jobs")


@app.route("/candidate/<int:candidate_id>/delete", methods=["POST"])
def candidate_delete(candidate_id):
    candidate = storage.get_candidate(candidate_id)
    if not candidate:
        abort(404)
    job_id = candidate["job_id"]
    storage.delete_candidate(candidate_id)
    flash("已删除候选人“{}”".format(candidate.get("name") or candidate.get("filename")), "success")
    return redirect(url_for("job_results", job_id=job_id) + "#candidates")


@app.route("/export/<int:job_id>")
def export_job(job_id):
    job = storage.get_job(job_id)
    if not job:
        abort(404)
    rows = ordered_rows(job_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["排名", "姓名", "学历", "院校", "专业", "工作年限", "硬性条件", "判定结论",
                     "匹配度", "模型概率得分", "文本相似度", "规则评分", "命中必备技能",
                     "缺失必备技能", "缺失加分技能", "文件名"])
    for item in rows:
        cand = item["candidate"]
        screen = item["screen"]
        desc = screen["description"] if screen else {}
        writer.writerow([
            item["rank"], cand.get("name", ""), cand.get("education", ""), cand.get("school", ""),
            cand.get("major", ""), cand.get("years", 0),
            "通过" if (screen and screen["hard_pass"]) else "未通过",
            screen.get("verdict", "待筛选") if screen else "待筛选",
            "{:.2f}".format(screen["match_score"]) if screen else "",
            "{:.4f}".format(screen["model_score"]) if screen else "",
            "{:.4f}".format(screen["similarity"]) if screen else "",
            "{:.4f}".format(screen["rule_score"]) if screen else "",
            "、".join(desc.get("matched_required", [])),
            "、".join(desc.get("missing_required", [])),
            "、".join(desc.get("missing_preferred", [])),
            cand.get("filename", ""),
        ])
    data = buf.getvalue().encode("utf-8-sig")
    return send_file(io.BytesIO(data), mimetype="text/csv; charset=utf-8",
                     as_attachment=True, download_name="screening_job_{}.csv".format(job_id))


@app.route("/model")
def model_page():
    summary = load_summary()
    return render_template("model.html", summary=summary, active="model")


@app.route("/model/retrain", methods=["POST"])
def model_retrain():
    try:
        import train as train_module
        train_module.main()
        clear_model_cache()
        _SUMMARY_CACHE.clear()
        flash("模型已重新训练完成，所有筛选结果将在下次重新筛选时使用新模型", "success")
    except Exception as exc:
        flash("模型训练失败：{}".format(exc), "error")
    return redirect(url_for("model_page"))


@app.route("/guide")
def guide():
    return render_template("guide.html", active="guide")


@app.route("/demo/init", methods=["POST"])
def demo_init():
    created_jobs = 0
    imported = 0
    errors = []
    for cat in CATEGORY_ORDER:
        tpl = build_job_config(cat)
        existing = [j for j in storage.list_jobs()
                    if j["category"] == cat and j["title"] == tpl["title"]]
        if existing:
            job = existing[0]
        else:
            job_id = storage.create_job(tpl)
            job = storage.get_job(job_id)
            created_jobs += 1
        if not storage.list_candidates(job["id"]):
            for path in _sample_files(cat):
                result = _ingest_content(job, path.name, path.read_bytes())
                if result.get("ok"):
                    imported += 1
                else:
                    errors.append(result.get("message", path.name))
    msg = "已创建 {} 个示例岗位，导入 {} 份示例简历".format(created_jobs, imported)
    if errors:
        msg += "；{} 份失败：{}".format(len(errors), "；".join(errors[:3]))
    flash(msg, "success" if not errors else "warning")
    return redirect(url_for("jobs_list"))


# ---------------------------------------------------------------- API
@app.route("/api/parse_jd", methods=["POST"])
def api_parse_jd():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    category = payload.get("category")
    if not text:
        return jsonify({"ok": False, "error": "请粘贴岗位描述（JD）文本"}), 400
    if category in (None, "", "auto"):
        category = None
    try:
        config = parse_job_description(text, category)
        config.pop("category_name", None)
        return jsonify({"ok": True, "config": config})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/template/<category>")
def api_template(category):
    if category not in CATEGORIES:
        return jsonify({"ok": False, "error": "未知的岗位类别"}), 404
    config = build_job_config(category)
    config.pop("category_name", None)
    return jsonify({"ok": True, "config": config})


# ---------------------------------------------------------------- 错误处理
@app.errorhandler(404)
def not_found(_error):
    return render_template("error.html", code=404, message="页面或记录不存在",
                           active=""), 404


@app.errorhandler(413)
def too_large(_error):
    limit_mb = MAX_CONTENT_LENGTH / 1024.0 / 1024.0
    return render_template("error.html", code=413,
                           message="上传内容超过 {} MB 限制，请分批或压缩后重试".format(int(limit_mb)),
                           active=""), 413


# ---------------------------------------------------------------- 启动
def main():
    if ensure_models():
        print("[app] 未检测到模型文件，已自动完成训练")
    host = os.environ.get("FLASK_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.environ.get("PORT", "5000"))
    except ValueError:
        port = 5000
    print("[app] 模型与数据库已就绪：{}".format(MODEL_DIR))
    print("[app] 打开浏览器访问 http://{}:{}".format(
        "127.0.0.1" if host == "0.0.0.0" else host, port))
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
