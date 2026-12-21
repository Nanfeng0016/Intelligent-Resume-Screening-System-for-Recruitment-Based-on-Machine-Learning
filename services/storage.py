# -*- coding: utf-8 -*-
"""SQLite 数据访问层：岗位、候选人、筛选结果。

所有路径来自 pipeline.common（相对项目根目录），不依赖启动目录。
"""
import json
import sqlite3
from datetime import datetime

from pipeline.common import DATA_DIR, DB_PATH, category_display

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT,
    min_edu TEXT,
    min_years REAL,
    majors TEXT,
    must_skills TEXT,
    required_skills TEXT,
    preferred_skills TEXT,
    weights TEXT,
    created_at TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    filename TEXT,
    file_hash TEXT,
    name TEXT,
    education TEXT,
    school TEXT,
    major TEXT,
    grad_year INTEGER,
    years REAL,
    skills TEXT,
    skills_section TEXT,
    projects TEXT,
    project_count INTEGER,
    certs TEXT,
    cert_count INTEGER,
    confidence TEXT,
    warnings TEXT,
    pii_findings TEXT,
    text TEXT,
    created_at TEXT,
    FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS screens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    hard_pass INTEGER,
    hard_fail_reasons TEXT,
    model_score REAL,
    similarity REAL,
    rule_score REAL,
    match_score REAL,
    verdict TEXT,
    description TEXT,
    model_name TEXT,
    model_trained_at TEXT,
    created_at TEXT,
    FOREIGN KEY(candidate_id) REFERENCES candidates(id) ON DELETE CASCADE,
    FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_candidates_job ON candidates(job_id);
CREATE INDEX IF NOT EXISTS idx_screens_job ON screens(job_id);
"""


def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = _connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _loads(text, default):
    try:
        return json.loads(text) if text else default
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------- 岗位
def _job_dict(row):
    job = dict(row)
    for key in ("majors", "must_skills", "required_skills", "preferred_skills"):
        job[key] = _loads(job.get(key), [])
    job["weights"] = _loads(job.get("weights"), {})
    job["category_name"] = category_display(job.get("category", ""))
    return job


JOB_FIELDS = ("title", "category", "description", "min_edu", "min_years", "majors",
              "must_skills", "required_skills", "preferred_skills", "weights")


def _job_values(data):
    return (
        data.get("title", ""),
        data.get("category", "ml"),
        data.get("description", ""),
        data.get("min_edu", "本科"),
        float(data.get("min_years", 0) or 0),
        json.dumps(list(data.get("majors", [])), ensure_ascii=False),
        json.dumps(list(data.get("must_skills", [])), ensure_ascii=False),
        json.dumps(list(data.get("required_skills", [])), ensure_ascii=False),
        json.dumps(list(data.get("preferred_skills", [])), ensure_ascii=False),
        json.dumps(dict(data.get("weights", {})), ensure_ascii=False),
    )


def create_job(data):
    now = _now()
    conn = _connect()
    try:
        cur = conn.execute(
            "INSERT INTO jobs (title, category, description, min_edu, min_years, majors, "
            "must_skills, required_skills, preferred_skills, weights, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            _job_values(data) + (now, now))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def update_job(job_id, data):
    conn = _connect()
    try:
        conn.execute(
            "UPDATE jobs SET title=?, category=?, description=?, min_edu=?, min_years=?, "
            "majors=?, must_skills=?, required_skills=?, preferred_skills=?, weights=?, "
            "updated_at=? WHERE id=?",
            _job_values(data) + (_now(), job_id))
        conn.commit()
    finally:
        conn.close()


def delete_job(job_id):
    conn = _connect()
    try:
        conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        conn.commit()
    finally:
        conn.close()


def get_job(job_id):
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    finally:
        conn.close()
    return _job_dict(row) if row else None


def list_jobs():
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT j.*, "
            "(SELECT COUNT(*) FROM candidates c WHERE c.job_id=j.id) AS candidate_count, "
            "(SELECT COUNT(*) FROM screens s WHERE s.job_id=j.id) AS screen_count "
            "FROM jobs j ORDER BY j.id DESC").fetchall()
    finally:
        conn.close()
    return [_job_dict(r) for r in rows]


# ---------------------------------------------------------------- 候选人
def _candidate_dict(row):
    cand = dict(row)
    for key in ("skills", "skills_section", "projects", "certs", "warnings", "pii_findings"):
        cand[key] = _loads(cand.get(key), [])
    cand["confidence"] = _loads(cand.get("confidence"), {})
    return cand


def save_candidate(job_id, filename, parsed, masked_text, pii_findings, file_hash):
    """保存候选人；同一岗位下文件内容相同的简历视为重复，更新既有记录。

    返回 (candidate_id, created)。
    """
    values = (
        filename,
        file_hash,
        parsed.get("name", ""),
        parsed.get("education", ""),
        parsed.get("school", ""),
        parsed.get("major", ""),
        parsed.get("grad_year"),
        float(parsed.get("years", 0) or 0),
        json.dumps(list(parsed.get("skills_all") or parsed.get("skills") or []), ensure_ascii=False),
        json.dumps(list(parsed.get("skills_section") or []), ensure_ascii=False),
        json.dumps(list(parsed.get("projects") or []), ensure_ascii=False),
        int(parsed.get("project_count", 0) or 0),
        json.dumps(list(parsed.get("certs") or []), ensure_ascii=False),
        int(parsed.get("cert_count", 0) or 0),
        json.dumps(parsed.get("confidence") or {}, ensure_ascii=False),
        json.dumps(parsed.get("warnings") or [], ensure_ascii=False),
        json.dumps(list(pii_findings or []), ensure_ascii=False),
        masked_text,
    )
    now = _now()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id FROM candidates WHERE job_id=? AND file_hash=?",
            (job_id, file_hash)).fetchone()
        if row:
            conn.execute(
                "UPDATE candidates SET filename=?, name=?, education=?, school=?, major=?, "
                "grad_year=?, years=?, skills=?, skills_section=?, projects=?, project_count=?, "
                "certs=?, cert_count=?, confidence=?, warnings=?, pii_findings=?, text=?, "
                "created_at=? WHERE id=?",
                (values[0], values[2], values[3], values[4], values[5], values[6], values[7],
                 values[8], values[9], values[10], values[11], values[12], values[13],
                 values[14], values[15], values[16], values[17], now, row["id"]))
            conn.commit()
            return row["id"], False
        cur = conn.execute(
            "INSERT INTO candidates (job_id, filename, file_hash, name, education, school, major, "
            "grad_year, years, skills, skills_section, projects, project_count, certs, cert_count, "
            "confidence, warnings, pii_findings, text, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job_id,) + values + (now,))
        conn.commit()
        return cur.lastrowid, True
    finally:
        conn.close()


def get_candidate(candidate_id):
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
    finally:
        conn.close()
    return _candidate_dict(row) if row else None


def list_candidates(job_id):
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM candidates WHERE job_id=? ORDER BY id", (job_id,)).fetchall()
    finally:
        conn.close()
    return [_candidate_dict(r) for r in rows]


def delete_candidate(candidate_id):
    conn = _connect()
    try:
        conn.execute("DELETE FROM candidates WHERE id=?", (candidate_id,))
        conn.commit()
    finally:
        conn.close()


def clear_candidates(job_id):
    conn = _connect()
    try:
        conn.execute("DELETE FROM candidates WHERE job_id=?", (job_id,))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- 筛选结果
def _screen_dict(row):
    screen = dict(row)
    screen["hard_pass"] = bool(screen.get("hard_pass"))
    screen["hard_fail_reasons"] = _loads(screen.get("hard_fail_reasons"), [])
    screen["description"] = _loads(screen.get("description"), {})
    return screen


def save_screen(candidate_id, job_id, result):
    """保存筛选结果：同一候选人同一岗位只保留最新一条。"""
    conn = _connect()
    try:
        conn.execute("DELETE FROM screens WHERE candidate_id=? AND job_id=?",
                     (candidate_id, job_id))
        conn.execute(
            "INSERT INTO screens (candidate_id, job_id, hard_pass, hard_fail_reasons, model_score, "
            "similarity, rule_score, match_score, verdict, description, model_name, "
            "model_trained_at, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (candidate_id, job_id, 1 if result.get("hard_pass") else 0,
             json.dumps(result.get("hard_fail_reasons") or [], ensure_ascii=False),
             float(result.get("model_score", 0) or 0),
             float(result.get("similarity", 0) or 0),
             float(result.get("rule_score", 0) or 0),
             float(result.get("match_score", 0) or 0),
             result.get("verdict", ""),
             json.dumps(result.get("description") or {}, ensure_ascii=False),
             result.get("model_name", ""), result.get("model_trained_at", ""), _now()))
        conn.commit()
    finally:
        conn.close()


def get_screen(candidate_id, job_id):
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM screens WHERE candidate_id=? AND job_id=? "
            "ORDER BY id DESC LIMIT 1", (candidate_id, job_id)).fetchone()
    finally:
        conn.close()
    return _screen_dict(row) if row else None


def screens_for_job(job_id):
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM screens WHERE job_id=? ORDER BY id", (job_id,)).fetchall()
    finally:
        conn.close()
    return [_screen_dict(r) for r in rows]


def count_screens():
    conn = _connect()
    try:
        return conn.execute("SELECT COUNT(*) FROM screens").fetchone()[0]
    finally:
        conn.close()
