# -*- coding: utf-8 -*-
"""生成四类岗位的合成示例简历（TXT / DOCX / PDF）。

用法：python tools/make_samples.py
输出：sample_resumes/<category>/sample_<category>_<序号>.<扩展名>
说明：数据均由 pipeline.data_gen 随机生成，姓名、院校、联系方式均为虚构，
      不包含任何真实个人信息，仅用于功能演示与测试。
"""
import random
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline.common import CATEGORY_ORDER, SAMPLE_DIR  # noqa: E402
from pipeline.data_gen import generate_resume  # noqa: E402

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

LAYOUTS = ["A", "B", "C"]
FORMATS = ["txt", "docx", "pdf", "txt", "docx", "pdf", "txt", "docx"]


def _paragraph_xml(line):
    if not line.strip():
        return "<w:p/>"
    text = escape(line)
    return (
        '<w:p><w:pPr><w:spacing w:after="40" w:line="300" w:lineRule="auto"/></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:eastAsia="Microsoft YaHei" '
        'w:hAnsi="Microsoft YaHei"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        '<w:t xml:space="preserve">' + text + "</w:t></w:r></w:p>"
    )


def write_docx(text, path):
    """不依赖 python-docx，直接拼装最小可用 DOCX。"""
    body = "".join(_paragraph_xml(line) for line in text.splitlines())
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:document xmlns:w="' + W_NS + '"><w:body>' + body +
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1300" w:right="1300" w:bottom="1300" w:left="1300"/></w:sectPr>'
        '</w:body></w:document>'
    )
    with zipfile.ZipFile(str(path), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", RELS_XML)
        zf.writestr("word/document.xml", document)


def _wrap_lines(text, width=50):
    wrapped = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            wrapped.append("")
            continue
        while len(line) > width:
            wrapped.append(line[:width])
            line = line[width:]
        wrapped.append(line)
    return wrapped


def write_pdf(text, path):
    """用 matplotlib 生成可被 pdftotext 抽取文本的文本型 PDF。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]

    lines = _wrap_lines(text)
    lines_per_page = 50
    pages = [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)] or [[""]]
    with PdfPages(str(path)) as pdf:
        for page_no, page_lines in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.patch.set_facecolor("white")
            fig.text(0.055, 0.965, "\n".join(page_lines), va="top", ha="left",
                     fontsize=9.0, linespacing=1.6, color="#111111")
            fig.text(0.945, 0.035, "第 {} / {} 页".format(page_no, len(pages)),
                     va="bottom", ha="right", fontsize=8, color="#666666")
            pdf.savefig(fig)
            plt.close(fig)


def clean_category_dir(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in (".txt", ".docx", ".pdf"):
        for old in folder.glob("*" + ext):
            try:
                old.unlink()
            except OSError:
                pass


def main():
    total = 0
    for cat_index, category in enumerate(CATEGORY_ORDER):
        folder = SAMPLE_DIR / category
        clean_category_dir(folder)
        rng = random.Random(20260 + cat_index)
        rows = [generate_resume(category, rng, layout=LAYOUTS[i % len(LAYOUTS)]) for i in range(12)]
        rows.sort(key=lambda r: r["fit"], reverse=True)
        picks = [rows[0], rows[2], rows[4], rows[6], rows[8], rows[9], rows[10], rows[11]]
        for i, resume in enumerate(picks):
            ext = FORMATS[i]
            filename = "sample_{}_{:02d}.{}".format(category, i + 1, ext)
            target = folder / filename
            if ext == "txt":
                target.write_text(resume["text"], encoding="utf-8")
            elif ext == "docx":
                write_docx(resume["text"], target)
            else:
                try:
                    write_pdf(resume["text"], target)
                except Exception as exc:  # 没有 matplotlib / 字体时退化为 DOCX
                    alt = folder / ("sample_{}_{:02d}.docx".format(category, i + 1))
                    write_docx(resume["text"], alt)
                    print("  [warn] {} 生成失败（{}），已改用 DOCX".format(filename, exc))
                    target = alt
            total += 1
        print("[samples] {}: {} 份 -> {}".format(category, len(picks), folder))
    print("[samples] 完成，共 {} 份示例简历 -> {}".format(total, SAMPLE_DIR))


if __name__ == "__main__":
    main()
