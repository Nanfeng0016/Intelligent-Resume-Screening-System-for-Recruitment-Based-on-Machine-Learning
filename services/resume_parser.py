# -*- coding: utf-8 -*-
"""简历文件解析与字段抽取。

支持 PDF / DOCX / TXT；抽取姓名、学历、院校、专业、工作年限、
技能、项目经历数量、证书等字段，并对手机号/邮箱/身份证号做脱敏。
所有解析结果都附带 warnings（字段未能可靠识别时的说明）。
"""
import glob
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from pipeline.common import (ALLOWED_EXTENSIONS, EDU_ALIASES, EDU_ORDER,
                             MAJOR_KEYWORDS, extract_skills, normalize_text)

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

SECTION_ALIASES = {
    "education": ["教育背景", "教育经历", "学历背景", "教育信息"],
    "work": ["工作经历", "工作经验", "实习经历", "工作履历", "职业经历"],
    "projects": ["项目经历", "项目经验", "项目实践", "主要项目"],
    "skills": ["专业技能", "技能证书", "技能与证书", "个人技能", "技术栈", "技能"],
    "certs": ["证书与荣誉", "证书荣誉", "荣誉奖项", "获奖情况", "证书", "荣誉"],
    "self": ["自我评价", "个人评价", "个人总结", "自我描述"],
    "basic": ["基本信息"],
}
_HEADING_LOOKUP = {}
for _key, _names in SECTION_ALIASES.items():
    for _n in _names:
        _HEADING_LOOKUP[_n] = _key

CERT_PATTERNS = [
    "英语四级", "英语六级", "计算机二级", "计算机三级", "软考中级", "软考高级",
    "全国大学生数学建模竞赛", "蓝桥杯", "国家励志奖学金", "校级优秀学生干部",
    "奖学金", "三好学生", "优秀毕业生",
]


class ResumeParseError(Exception):
    """解析失败时抛出，message 可直接展示给用户。"""


# ---------------------------------------------------------------- PII 脱敏
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ID_RE = re.compile(r"(?<!\d)\d{6}(?:19|20)\d{2}\d{2}\d{2}\d{3}[\dXx](?!\d)")


def mask_text(text):
    """脱敏手机号、邮箱、身份证号，返回 (脱敏文本, 发现类型列表)。"""
    findings = []

    def replace(kind, token):
        if kind not in findings:
            findings.append(kind)
        return "〔{}已脱敏〕".format(kind)

    masked = ID_RE.sub(lambda m: replace("身份证号", m.group(0)), text or "")
    masked = EMAIL_RE.sub(lambda m: replace("邮箱", m.group(0)), masked)
    masked = PHONE_RE.sub(lambda m: replace("手机号", m.group(0)), masked)
    return masked, findings


# ---------------------------------------------------------------- 文件解析
def validate_upload(filename, content):
    """校验文件类型与文件头，返回 (是否通过, 提示信息)。"""
    ext = Path(str(filename or "")).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, "仅支持 PDF、DOCX、TXT 三种格式"
    if not content:
        return False, "文件内容为空"
    if ext == ".pdf" and not content.startswith(b"%PDF"):
        return False, "文件头不是有效 PDF"
    if ext == ".docx" and not content.startswith(b"PK"):
        return False, "文件头不是有效 DOCX"
    return True, ""


def _decode_bytes(data):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _extract_docx(content):
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
        names = zf.namelist()
        xml_name = "word/document.xml"
        if xml_name not in names:
            raise ResumeParseError("DOCX 中缺少正文内容（word/document.xml）")
        root = ET.fromstring(zf.read(xml_name))
    except ResumeParseError:
        raise
    except Exception:
        raise ResumeParseError("DOCX 文件损坏或格式不受支持")
    body = root.find(W_NS + "body")
    if body is None:
        return ""
    lines = []
    for child in list(body):
        if child.tag == W_NS + "p":
            text = "".join(t.text or "" for t in child.iter(W_NS + "t"))
            lines.append(text)
        elif child.tag == W_NS + "tbl":
            for tr in child.iter(W_NS + "tr"):
                cells = []
                for tc in tr.findall(W_NS + "tc"):
                    cell_text = "".join(t.text or "" for t in tc.iter(W_NS + "t"))
                    cells.append(cell_text.strip())
                lines.append(" | ".join(cells))
    return "\n".join(lines)


_PDFTOTEXT_CACHE = []


def _find_pdftotext():
    if _PDFTOTEXT_CACHE:
        return _PDFTOTEXT_CACHE[0]
    candidates = []
    env_path = os.environ.get("PDTOTEXT_PATH")
    if env_path and os.path.exists(env_path):
        candidates.append(env_path)
    which = shutil.which("pdftotext") or shutil.which("pdftotext.exe")
    if which:
        candidates.append(which)
    local_app = os.environ.get("LOCALAPPDATA") or ""
    if local_app:
        pattern = os.path.join(
            local_app, "Microsoft", "WinGet", "Packages",
            "oschwartz10612.Poppler_*", "poppler-*", "Library", "bin", "pdftotext.exe")
        candidates.extend(glob.glob(pattern))
    for cand in candidates:
        if cand and os.path.exists(cand):
            _PDFTOTEXT_CACHE.append(cand)
            return cand
    _PDFTOTEXT_CACHE.append(None)
    return None


def _candidate_pythons():
    found = []
    env_py = os.environ.get("RESUME_PDF_PYTHON")
    if env_py and os.path.exists(env_py):
        found.append(env_py)
    home = str(Path.home())
    for pat in (os.path.join(home, ".dsh", "dsh-runtimes", "*", "dependencies", "python", "python.exe"),
                os.path.join(home, ".dsh", "dsh-runtimes", "*", "dependencies", "python", "bin", "python3")):
        found.extend(glob.glob(pat))
    seen = set()
    for s in found:
        if s not in seen:
            seen.add(s)
    return found


def _extract_pdf(content):
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)

        exe = _find_pdftotext()
        if exe:
            try:
                proc = subprocess.run([exe, "-enc", "UTF-8", "-layout", tmp_path, "-"],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
                if proc.returncode == 0:
                    text = _decode_bytes(proc.stdout)
                    if text.strip():
                        return text
            except Exception:
                pass

        try:
            from pypdf import PdfReader  # noqa: 仅新版 Python 有
            reader = PdfReader(io.BytesIO(content))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
            if text.strip():
                return text
        except Exception:
            pass

        worker = Path(__file__).resolve().parent.parent / "tools" / "pdf_worker.py"
        if worker.exists():
            for py in _candidate_pythons():
                try:
                    proc = subprocess.run([py, str(worker), tmp_path],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
                    if proc.returncode == 0:
                        text = _decode_bytes(proc.stdout)
                        if text.strip():
                            return text
                except Exception:
                    continue
        raise ResumeParseError("PDF 文本提取失败：文件可能是扫描件、加密文件或已损坏")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def extract_text(filename, content):
    """按扩展名提取纯文本；失败抛出 ResumeParseError。"""
    ext = Path(str(filename or "")).suffix.lower()
    if ext == ".txt":
        return normalize_text(_decode_bytes(content))
    if ext == ".docx":
        return normalize_text(_extract_docx(content))
    if ext == ".pdf":
        return normalize_text(_extract_pdf(content))
    raise ResumeParseError("不支持的文件格式：{}".format(ext or "未知"))


# ---------------------------------------------------------------- 字段抽取
def _strip_heading(line):
    s = line.strip()
    s = re.sub(r"^[【\[（(]\s*", "", s)
    s = re.sub(r"\s*[】\]）)]$", "", s)
    s = re.sub(r"^[一二三四五六七八九十]+\s*[、.．)）]\s*", "", s)
    s = re.sub(r"^\d+\s*[、.．)）]\s*", "", s)
    s = s.strip().rstrip("：:")
    return s.strip()


def split_sections(text):
    """按常见小节标题切分简历文本，返回 {key: 正文}。"""
    lines = text.split("\n")
    sections = {}
    current = None
    buffer = []
    for line in lines:
        key = _HEADING_LOOKUP.get(_strip_heading(line))
        if key:
            if current:
                sections[current] = "\n".join(buffer).strip()
            current = key
            buffer = []
        else:
            buffer.append(line)
    if current:
        sections[current] = "\n".join(buffer).strip()
    return sections


def _extract_name(text, sections):
    m = re.search(r"姓名\s*[:：|｜]\s*([\u4e00-\u9fa5·A-Za-z]{2,12})", text)
    if m:
        return m.group(1)
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^[\u4e00-\u9fa5·]{2,4}$", s) and s not in _HEADING_LOOKUP:
            return s
        break
    return ""


def _extract_degree(text):
    for edu in EDU_ORDER:
        for alias in EDU_ALIASES[edu]:
            if alias.lower() in text.lower():
                return edu
    return ""


def _extract_school(edu_text):
    m = re.search(
        r"(?:毕业院校|毕业学校|就读院校|学校|院校)\s*[:：|｜]\s*([^\s，,。；;|]{2,20})",
        edu_text)
    if m:
        val = m.group(1).strip()
        if len(val) >= 2:
            return val
    candidates = re.findall(r"[\u4e00-\u9fa5]{2,14}?(?:大学|学院|学校)", edu_text)
    for c in candidates:
        if c in ("学校", "大学", "学院") or "毕业" in c or "就读" in c:
            continue
        return c
    return ""


def _extract_major(edu_text, full_text):
    m = re.search(r"专业\s*[:：|｜]\s*([^\s，,。；;|]{2,20})", edu_text)
    if not m:
        m = re.search(r"专业\s*[:：|｜]\s*([^\s，,。；;|]{2,20})", full_text)
    if m:
        val = m.group(1).strip()
        if val:
            return val
    found = [mj for mj in MAJOR_KEYWORDS if mj in edu_text]
    if not found:
        found = [mj for mj in MAJOR_KEYWORDS if mj in full_text]
    # 去掉被更长专业名包含的短名，例如“统计学”与“应用统计学”
    found.sort(key=len, reverse=True)
    kept = []
    for item in found:
        if not any(item in longer for longer in kept):
            kept.append(item)
    return kept[0] if kept else ""


def _extract_grad_year(edu_text, full_text):
    m = re.search(r"(?:毕业时间|毕业年份)\s*[:：|｜]?\s*((?:19|20)\d{2})", full_text)
    if m:
        return int(m.group(1))
    years = re.findall(r"((?:19|20)\d{2})", edu_text)
    if years:
        return max(int(y) for y in years)
    return None


def years_from_text(text):
    """识别工作年限。优先读“工作年限：X年”，否则用工作经历的起止日期推断。"""
    if not text:
        return 0.0, "missing"
    m = re.search(r"工作年限\s*[:：|｜]?\s*(\d+(?:\.\d+)?)\s*年", text)
    if m:
        return float(m.group(1)), "explicit"
    if re.search(r"应届|无正式工作经验|暂无正式工作经验", text):
        return 0.0, "fresh"
    date_pattern = re.compile(
        r"((?:19|20)\d{2})\s*[./年-]\s*(\d{1,2})?\s*月?\s*[-—–~～至到]+\s*"
        r"((?:19|20)\d{2})\s*[./年-]\s*(\d{1,2})?\s*月?")
    intervals = []
    for m in date_pattern.finditer(text):
        y1 = int(m.group(1))
        mo1 = int(m.group(2)) if m.group(2) else 6
        y2 = int(m.group(3))
        mo2 = int(m.group(4)) if m.group(4) else 6
        start = y1 * 12 + mo1
        end = y2 * 12 + mo2
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return 0.0, "missing"
    intervals.sort()
    merged = []
    for s, e in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    months = sum(e - s for s, e in merged)
    years = round(months / 12.0, 1)
    return years, "inferred"


def _extract_projects(proj_text):
    if not proj_text:
        return []
    titles = re.findall(r"项目名称\s*[:：|｜]\s*([^；;，,\n|]+)", proj_text)
    if titles:
        return [t.strip() for t in titles if t.strip()]
    numbered = re.findall(r"(?m)^\s*\d+\s*[.、．)）]\s*(.+)$", proj_text)
    return [t.strip()[:60] for t in numbered if t.strip()]


def _extract_certs(cert_text):
    # 长词优先，避免“国家励志奖学金”被同时识别成“奖学金”
    accepted = []
    for pattern in sorted(CERT_PATTERNS, key=len, reverse=True):
        start = 0
        while True:
            idx = cert_text.find(pattern, start)
            if idx < 0:
                break
            end = idx + len(pattern)
            if not any(a <= idx and end <= b for a, b, _ in accepted):
                accepted.append((idx, end, pattern))
            start = idx + 1
    accepted.sort()
    names = []
    for _, _, name in accepted:
        if name not in names:
            names.append(name)
    return names


def parse_resume(text):
    """对纯文本简历做字段抽取，返回结构化结果。"""
    text = normalize_text(text)
    sections = split_sections(text)
    full_text = text

    edu_text = sections.get("education") or full_text
    skills_text = sections.get("skills") or ""
    proj_text = sections.get("projects") or ""
    work_text = sections.get("work") or full_text
    cert_text = sections.get("certs") or ""
    for line in skills_text.split("\n"):
        if line.strip().startswith("证书") or "证书：" in line or "证书:" in line:
            cert_text = cert_text + "\n" + line

    name = _extract_name(text, sections)
    # 学历优先从教育经历中识别，避免“自我评价”中的泛化措辞干扰
    education = _extract_degree(edu_text)
    if not education:
        education = _extract_degree(full_text)
    school = _extract_school(edu_text if sections.get("education") else full_text)
    major = _extract_major(edu_text, full_text)
    grad_year = _extract_grad_year(edu_text, full_text)
    years, years_source = years_from_text(sections.get("work") or text)
    if years_source == "missing":
        # 没有明确工作经历小节时，再尝试全文日期
        years, years_source = years_from_text(text)

    skills_section = extract_skills(skills_text) if skills_text else []
    skills_all = extract_skills(full_text)
    # 有“专业技能”章节时以章节结果为准（即使为空），避免把项目里的技术词算作技能字段
    skills = skills_section if skills_text else skills_all

    projects = _extract_projects(proj_text)
    certs = _extract_certs(cert_text)

    confidence = {
        "name": bool(name),
        "education": bool(education),
        "school": bool(school),
        "major": bool(major),
        "years": years_source != "missing",
        "skills": bool(skills),
        "projects": bool(proj_text),
        "certs": bool(cert_text),
    }
    warnings = []
    if not name:
        warnings.append("未能识别姓名")
    if not education:
        warnings.append("未能识别学历层次")
    if not school:
        warnings.append("未能识别毕业院校")
    if not major:
        warnings.append("未能识别专业")
    if years_source == "missing":
        warnings.append("未能识别工作年限，按 0 年处理")
    if not skills:
        warnings.append("未能从“专业技能”部分识别技能关键词")
    if not proj_text:
        warnings.append("未发现项目经历章节")

    return {
        "name": name,
        "education": education,
        "school": school,
        "major": major,
        "grad_year": grad_year,
        "years": years,
        "years_source": years_source,
        "skills": skills,
        "skills_all": skills_all,
        "skills_section": skills_section,
        "projects": projects,
        "project_count": len(projects),
        "certs": certs,
        "cert_count": len(certs),
        "sections": sorted(sections.keys()),
        "confidence": confidence,
        "warnings": warnings,
        "text": text,
    }
