"""事件日志的读取与校验。

日志是不可变事件的 JSON Lines，每行一个事件。时间戳统一为毫秒整数（同一时间用
seq 打破并列），由上游保证同一 order_id 内事件顺序与 seq 一致。

事件类型
--------
draw           原片抽签结果（每片至多一次，决定该片所有片段的新/旧规则分组）
order_created  渲染单创建（一个片段对应一张渲染单；创建时携带片段语速）
rule_disabled  新规则停用（全局至多一次；effective_at 为生效时刻）
order_claimed  渲染单被领取（同一 claim_id 重试不重复派活；含 attempts 序号）
order_finished 渲染单渲染完成（终态）
recut_received 退修记录送达（可晚于渲染完成；按渲染单实际生效规则归属）
receipt        退修回执（每张单多条退修记录需各自回执，收齐才计入结果）

校验只拒绝会让归属或统计产生歧义的数据；业务顺序错误直接抛 EventLogError。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

EVENT_TYPES = frozenset(
    {"draw", "order_created", "rule_disabled", "order_claimed", "order_finished",
     "recut_received", "receipt"}
)
# 每种事件必需的字段
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "draw": ("source_id", "group"),
    "order_created": ("order_id", "source_id", "segment_id", "speech_rate"),
    "rule_disabled": ("effective_at",),
    "order_claimed": ("order_id", "claim_id", "attempt", "ts"),
    "order_finished": ("order_id", "ts"),
    "recut_received": ("order_id", "recut_id", "ts"),
    "receipt": ("order_id", "recut_id", "ts"),
}
_COMMON = ("type", "ts")


class EventLogError(ValueError):
    """事件日志不满足分析前置条件。"""


@dataclass(frozen=True)
class Event:
    type: str
    ts: int
    seq: int
    source_id: str | None = None
    group: str | None = None
    order_id: str | None = None
    segment_id: str | None = None
    speech_rate: float | None = None
    claim_id: str | None = None
    attempt: int | None = None
    recut_id: str | None = None
    effective_at: int | None = None
    raw: dict[str, Any] | None = None

    def effective_time(self) -> int:
        """rule_disabled 的生效时刻独立于事件送达时间 ts。"""
        return self.effective_at if self.type == "rule_disabled" else self.ts


def _coerce_int(value: Any, field: str, seq: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EventLogError(f"第 {seq} 行字段 {field} 必须是整数毫秒时间戳")
    return value


def parse_event(payload: dict[str, Any], seq: int) -> Event:
    if not isinstance(payload, dict):
        raise EventLogError(f"第 {seq} 行不是 JSON 对象")
    event_type = payload.get("type")
    if event_type not in EVENT_TYPES:
        raise EventLogError(f"第 {seq} 行未知事件类型: {event_type!r}")
    for field in (*_COMMON, *REQUIRED_FIELDS[event_type]):
        if field not in payload:
            raise EventLogError(f"第 {seq} 行 {event_type} 事件缺少字段 {field}")
    ts = _coerce_int(payload["ts"], "ts", seq)
    common = {"type": event_type, "ts": ts, "seq": seq, "raw": payload}
    if event_type == "draw":
        group = payload["group"]
        if group not in ("new", "old"):
            raise EventLogError(f"第 {seq} 行抽签分组只能是 new/old，收到 {group!r}")
        return Event(source_id=str(payload["source_id"]), group=group, **common)
    if event_type == "order_created":
        rate = payload["speech_rate"]
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise EventLogError(f"第 {seq} 行 speech_rate 必须是数值")
        rate = float(rate)
        if not 0.0 <= rate <= 22.0:
            raise EventLogError(f"第 {seq} 行 speech_rate={rate} 超出合同范围 0–22")
        return Event(order_id=str(payload["order_id"]), source_id=str(payload["source_id"]),
                     segment_id=str(payload["segment_id"]), speech_rate=rate, **common)
    if event_type == "rule_disabled":
        effective_at = _coerce_int(payload["effective_at"], "effective_at", seq)
        return Event(effective_at=effective_at, **common)
    if event_type == "order_claimed":
        attempt = payload["attempt"]
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise EventLogError(f"第 {seq} 行 attempt 必须是 >=1 的整数")
        return Event(order_id=str(payload["order_id"]), claim_id=str(payload["claim_id"]),
                     attempt=attempt, **common)
    if event_type in ("recut_received", "receipt"):
        return Event(order_id=str(payload["order_id"]), recut_id=str(payload["recut_id"]), **common)
    # order_finished
    return Event(order_id=str(payload["order_id"]), **common)


def load_events(path: str | Path) -> list[Event]:
    """读取 JSON Lines。不按时间重排：日志顺序即送达顺序，seq 仅用于并列与报错。"""
    events: list[Event] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for seq, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise EventLogError(f"第 {seq} 行不是合法 JSON: {error}") from error
            events.append(parse_event(payload, seq))
    if not events:
        raise EventLogError("事件日志为空")
    return events


def iter_events(rows: Iterable[dict[str, Any]]) -> list[Event]:
    return [parse_event(row, seq) for seq, row in enumerate(rows, start=1)]
