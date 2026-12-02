"""生成确定性合成事件日志，用于在没有真实日志时演示与自检管线。

放在 scripts/ 下，与数据目录严格分开；只写标准库与 numpy。
合成场景覆盖业务约定里的每个分支：
- 多部原片抽签分新旧组，同片片段同组；
- 新规则在实验中途停用：停用前领取的新组单走新规则，停用后未领取的走旧规则；
- 停用与领单同毫秒并发，靠送达顺序定先后；
- 同一 claim_id 重试、租约过期换 claim_id 均不重复派活；
- 退修记录晚于渲染完成送达，且部分回执缺失（这些单被整体剔除）；
- 两组语速范围故意不完全重合，用于验证共同支撑域截断。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_events(seed: int = 7301) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    biases: list[int] = []
    seq = 0

    def emit(**payload) -> None:
        nonlocal seq
        seq += 1
        bias = payload.pop("_delivery_bias", 0)
        rows.append(payload)
        biases.append(bias)

    # 8 部原片：4 新 4 旧；旧组整体语速偏高，制造支撑域错位。
    sources = [(f"src-{i:02d}", "new" if i < 4 else "old") for i in range(8)]
    for source_id, group in sources:
        emit(type="draw", ts=0, source_id=source_id, group=group)

    disable_ts = 6_000
    order_seq = 0
    for source_id, group in sources:
        n_segments = int(rng.integers(14, 20))
        rate_hi = 13.0 if group == "new" else 15.5
        for _ in range(n_segments):
            order_seq += 1
            order_id = f"ord-{order_seq:04d}"
            segment_id = f"seg-{order_seq:04d}"
            speech = float(rng.uniform(2.0, rate_hi))
            created_ts = int(rng.integers(1_000, 5_500))
            emit(type="order_created", ts=created_ts, order_id=order_id,
                 source_id=source_id, segment_id=segment_id, speech_rate=round(speech, 3))

            # 新组单的领取时间横跨停用点；旧组单随时可领。
            if group == "new":
                claim_ts = int(rng.choice([
                    rng.integers(created_ts + 1, disable_ts - 200),
                    disable_ts,                       # 同毫秒并发：看送达序号先后
                    disable_ts,
                    rng.integers(disable_ts + 50, disable_ts + 900),
                ]))
            else:
                claim_ts = int(rng.integers(created_ts + 1, created_ts + 800))

            claim_id = f"claim-{order_seq:04d}"
            # 停用点同毫秒的领单：一半安排在停用生效之前送达，一半之后。
            delivery_bias = -1 if (claim_ts == disable_ts and order_seq % 2 == 0) else 0
            emit(type="order_claimed", ts=claim_ts, order_id=order_id,
                 claim_id=claim_id, attempt=1, _delivery_bias=delivery_bias)
            # 约 1/4 的单发生重试：先发同 claim_id 重发，再发租约过期后的新 attempt。
            if rng.random() < 0.25:
                emit(type="order_claimed", ts=claim_ts + 30, order_id=order_id,
                     claim_id=claim_id, attempt=1)
                emit(type="order_claimed", ts=claim_ts + 180, order_id=order_id,
                     claim_id=f"{claim_id}-r", attempt=2)

            finished_ts = claim_ts + int(rng.integers(400, 1_400))
            emit(type="order_finished", ts=finished_ts, order_id=order_id)

            # 退修概率：新规则在高语速下明显降低退修；停用后切回旧规则则失去该收益。
            # effective_new 必须与状态机同口径：同毫秒且先于停用送达也算新规则。
            effective_new = group == "new" and (
                claim_ts < disable_ts or (claim_ts == disable_ts and delivery_bias < 0))
            base = 0.10 + 0.035 * max(speech - 6.0, 0.0)
            p_recut = max(0.02, base - (0.18 if effective_new else 0.0))
            if rng.random() < p_recut:
                recut_id = f"rec-{order_seq:04d}"
                recut_ts = finished_ts + int(rng.integers(50, 2_000))
                # 退修记录普遍晚到；回执只能在退修记录之后送达。
                emit(type="recut_received", ts=recut_ts,
                     order_id=order_id, recut_id=recut_id)
                # 约 8% 的退修记录没有回执 → 该单应被剔除。
                if rng.random() > 0.08:
                    emit(type="receipt", ts=recut_ts + int(rng.integers(100, 800)),
                         order_id=order_id, recut_id=recut_id)

    # 停用事件在所有片单创建后送达，生效时刻 disable_ts；
    # 与同毫秒领单按 (ts, 送达序号) 排序，送达序号小者先生效。
    disable_event = {"type": "rule_disabled", "ts": disable_ts,
                     "effective_at": disable_ts}
    order_index = sorted(range(len(rows)),
                         key=lambda index: (rows[index]["ts"], biases[index]))
    ordered = [rows[index] for index in order_index]
    # 停用事件落在同毫秒「先送达」(bias=-1) 与「后送达」(bias=0) 两组领单之间：
    # 前者先生效 → 新规则，后者后生效 → 旧规则。
    insert_at = sum(1 for index in order_index
                    if (rows[index]["ts"], biases[index]) < (disable_ts, 0))
    ordered.insert(insert_at, disable_event)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成 A/B 事件日志（JSON Lines）")
    parser.add_argument("path", type=Path, help="输出 .jsonl 路径")
    parser.add_argument("--seed", type=int, default=7301)
    args = parser.parse_args()
    rows = build_events(args.seed)
    args.path.parent.mkdir(parents=True, exist_ok=True)
    with args.path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} events -> {args.path}")


if __name__ == "__main__":
    main()
