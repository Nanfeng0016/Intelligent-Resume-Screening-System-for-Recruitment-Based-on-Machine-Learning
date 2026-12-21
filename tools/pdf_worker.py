# -*- coding: utf-8 -*-
"""PDF 文本提取兜底脚本。

主进程在没有 pdftotext 且自身 Python 没有 pypdf 时，会用其他已安装 pypdf 的
Python 解释器（见 services/resume_parser.py 的 _candidate_pythons）调用本脚本。
用法：python pdf_worker.py <pdf路径>
成功时把提取出的文本以 UTF-8 写到标准输出并返回 0。
"""
import sys


def _extract_with_pypdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_with_pypdf2(path):
    from PyPDF2 import PdfReader
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_with_pdfminer(path):
    from pdfminer.high_level import extract_text
    return extract_text(path)


def _extract_with_pdfplumber(path):
    import pdfplumber
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return "\n".join(texts)


def main(argv):
    if len(argv) < 2:
        sys.stderr.write("usage: pdf_worker.py <pdf_path>\n")
        return 2
    path = argv[1]
    errors = []
    for extractor in (_extract_with_pypdf, _extract_with_pypdf2,
                      _extract_with_pdfminer, _extract_with_pdfplumber):
        try:
            text = extractor(path)
        except Exception as exc:  # 依次尝试不同后端
            errors.append("{}: {}".format(extractor.__name__, exc))
            continue
        if text and text.strip():
            if hasattr(sys.stdout, "reconfigure"):
                try:
                    sys.stdout.reconfigure(encoding="utf-8")
                except Exception:
                    pass
            sys.stdout.write(text)
            return 0
        errors.append("{}: empty text".format(extractor.__name__))
    sys.stderr.write("PDF text extraction failed:\n" + "\n".join(errors) + "\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
