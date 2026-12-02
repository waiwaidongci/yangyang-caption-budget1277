"""命令行：事件日志 → 归属状态机 → 语速分箱退修率差报告。

用法
----
python -m ab_lead.cli analyze events.jsonl --out report.json [--bins 8] [--boot 2000]
python -m ab_lead.cli synth demo.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import assignment, events as event_io, fitting
from .scripts.synth_events import build_events


def _print_summary(report: fitting.FitResult) -> None:
    print(f"纳入渲染单 {report.included_orders} 张；剔除 {len(report.excluded_orders)} 张")
    for rule, count in report.cluster_counts.items():
        print(f"  {rule} 组原片数: {count}")
    lo, hi = report.common_support
    print(f"两组共有语速范围: [{lo:.2f}, {hi:.2f}]，范围之外不报差值")
    header = (f"{'语速区间':>16} {'新规则n':>8} {'旧规则n':>8} {'新退修率':>9} "
              f"{'旧退修率':>9} {'率差(新-旧)':>12} {'95%CI':>20}")
    print(header)
    for row in report.rows:
        interval = (f"[{row.ci_low:+.3f},{row.ci_high:+.3f}]"
                    if row.ci_low is not None else "—")
        span = f"[{row.lo:.2f},{row.hi:.2f})"
        print(f"{span:>16} {row.new_orders:>8} {row.old_orders:>8} "
              f"{(row.new_rate if row.new_rate is not None else float('nan')):>9.3f} "
              f"{(row.old_rate if row.old_rate is not None else float('nan')):>9.3f} "
              f"{(row.rate_diff if row.rate_diff is not None else float('nan')):>12.3f} "
              f"{interval:>20}  {row.note}")
    if report.warnings:
        print("警告:")
        for warning in report.warnings:
            print(f"  - {warning}")


def analyze(path: Path, out: Path | None, bins: int, boot: int,
            seed: int, scope: str) -> fitting.FitResult:
    parsed = event_io.load_events(path)
    result = assignment.assign(parsed)
    report = fitting.fit(result, n_bins=bins, n_boot=boot, seed=seed, scope=scope)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"报告已写入 {out}")
    _print_summary(report)
    return report


def synth(path: Path, seed: int) -> None:
    rows = build_events(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} events -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="字幕入点提前 A/B 退修分析")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("analyze", help="分析事件日志")
    run.add_argument("events", type=Path)
    run.add_argument("--out", type=Path)
    run.add_argument("--bins", type=int, default=8)
    run.add_argument("--boot", type=int, default=2000)
    run.add_argument("--seed", type=int, default=20261201)
    run.add_argument("--scope", choices=("actual_rule", "lottery"), default="actual_rule")

    gen = sub.add_parser("synth", help="生成合成事件日志")
    gen.add_argument("path", type=Path)
    gen.add_argument("--seed", type=int, default=7301)

    args = parser.parse_args()
    if args.command == "analyze":
        analyze(args.events, args.out, args.bins, args.boot, args.seed, args.scope)
    else:
        synth(args.path, args.seed)


if __name__ == "__main__":
    main()
