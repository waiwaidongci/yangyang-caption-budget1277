#!/usr/bin/env python3
"""隔离模式入口：python3 -I run_analysis.py analyze <events.jsonl> ...

脚本自身目录在 -I 下仍会加入 sys.path；事件数据只通过路径参数读取，
数据目录中的任何同名模块（如被植入的 json.py）都不会被导入。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ab_lead.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
