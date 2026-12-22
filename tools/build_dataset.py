# -*- coding: utf-8 -*-
"""构建基准数据集：python tools/build_dataset.py"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline.dataset import main  # noqa: E402


if __name__ == "__main__":
    main()
