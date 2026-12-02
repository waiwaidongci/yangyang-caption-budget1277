"""抽签分组与新/旧规则归属的状态机。

规则（来自业务约定）
--------------------
1. 按原片抽签：每部原片抽一次，new/old 两组；同片所有渲染单同组。
2. 新规则停用（rule_disabled.effective_at）后，未领取的渲染单一律走旧规则；
   已领取的渲染单照单做，规则以首次领取时刻为准，不再改变。
3. 停用与领单并发时比较生效先后：首次领单生效点早于停用生效点 → 新规则，
   否则旧规则；同一毫秒按日志送达顺序（seq）打破并列，先到者先生效。
   停用事件即使晚于领单送达，仍以其 effective_at 作为生效时刻（两遍扫描）。
4. 重试领单（同一 claim_id 重发或租约过期后的新 claim_id）不重复派活，
   不改变首次领取时确定的规则。
5. 退修记录按渲染单实际生效的规则归属；每条退修记录都要有回执，
   回执未收齐的渲染单不出结果（既不算退修也不算无退修，整体剔除）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .events import Event, EventLogError

# 渲染单生命周期
UNCLAIMED = "unclaimed"
CLAIMED = "claimed"
FINISHED = "finished"


@dataclass
class OrderRecord:
    order_id: str
    source_id: str
    group: str                 # 抽签组 new/old
    segment_id: str
    speech_rate: float
    status: str = UNCLAIMED
    rule: str | None = None    # 实际生效规则 new/old；未领取为 None
    analysis_rule: str | None = None  # 拟合口径下使用的规则标签（actual_rule 或抽签组）
    first_claim_ts: int | None = None
    first_claim_seq: int | None = None
    finished_ts: int | None = None
    claim_attempts: int = 0
    recut_ids: set[str] = field(default_factory=set)
    receipt_ids: set[str] = field(default_factory=set)

    @property
    def receipts_complete(self) -> bool:
        # 无退修记录天然收齐；有记录则每条都必须有回执（集合相等）。
        return not self.recut_ids or self.recut_ids == self.receipt_ids

    @property
    def ready(self) -> bool:
        """进入统计样本：已渲染完成且全部退修记录都有回执。"""
        return self.status == FINISHED and self.receipts_complete

    @property
    def recut(self) -> int:
        if not self.ready:
            raise ValueError(f"渲染单 {self.order_id} 回执未收齐或未完成，没有退修结果")
        return 1 if self.recut_ids else 0

    @property
    def excluded_reason(self) -> str | None:
        if self.ready:
            return None
        if self.status != FINISHED:
            return f"渲染单未完成（{self.status}）"
        pending = sorted(self.recut_ids - self.receipt_ids)
        return f"退修回执未收齐: {', '.join(pending)}"


@dataclass
class AssignmentResult:
    orders: dict[str, OrderRecord]
    groups: dict[str, str]                 # source_id -> new/old
    disable_effective: tuple[int, int] | None  # (effective_at, seq)
    sources: dict[str, list[str]]          # source_id -> [order_id...]

    def ready_orders(self) -> list[OrderRecord]:
        return [order for order in self.orders.values() if order.ready]

    def excluded_orders(self) -> list[OrderRecord]:
        return [order for order in self.orders.values() if not order.ready]


def _build_draw_index(events: list[Event]) -> dict[str, str]:
    groups: dict[str, str] = {}
    for event in events:
        if event.type != "draw":
            continue
        if event.source_id in groups:
            raise EventLogError(f"原片 {event.source_id} 重复抽签（第 {event.seq} 行）")
        groups[event.source_id] = event.group
    return groups


def assign(events: list[Event]) -> AssignmentResult:
    groups = _build_draw_index(events)
    orders: dict[str, OrderRecord] = {}
    sources: dict[str, list[str]] = {}
    disable_point = _locate_disable(events)

    for event in events:
        if event.type in ("draw", "rule_disabled"):
            continue

        if event.type == "order_created":
            if event.order_id in orders:
                raise EventLogError(f"渲染单 {event.order_id} 重复创建（第 {event.seq} 行）")
            group = groups.get(event.source_id)
            if group is None:
                raise EventLogError(
                    f"渲染单 {event.order_id} 所属原片 {event.source_id} 缺少抽签记录")
            orders[event.order_id] = OrderRecord(
                order_id=event.order_id, source_id=event.source_id, group=group,
                segment_id=event.segment_id, speech_rate=event.speech_rate)
            sources.setdefault(event.source_id, []).append(event.order_id)
            continue

        order = orders.get(event.order_id)
        if order is None:
            raise EventLogError(f"第 {event.seq} 行事件引用了不存在的渲染单 {event.order_id}")

        if event.type == "order_claimed":
            if order.status == FINISHED:
                raise EventLogError(
                    f"渲染单 {event.order_id} 已完成，不能再领取（第 {event.seq} 行）")
            if order.status == CLAIMED:
                # 重试领单（同 claim_id 重发或换发新 claim_id）：不重复派活，规则不变。
                order.claim_attempts = max(order.claim_attempts, event.attempt)
                continue
            # 首次领取：在这里定格规则。
            rule = _rule_at_claim(order.group, (event.ts, event.seq), disable_point)
            order.status = CLAIMED
            order.rule = rule
            order.first_claim_ts = event.ts
            order.first_claim_seq = event.seq
            order.claim_attempts = event.attempt

        elif event.type == "order_finished":
            if order.status == UNCLAIMED:
                raise EventLogError(
                    f"渲染单 {event.order_id} 未经领取即完成（第 {event.seq} 行）")
            if order.status == FINISHED:
                raise EventLogError(f"渲染单 {event.order_id} 重复完成（第 {event.seq} 行）")
            order.status = FINISHED
            order.finished_ts = event.ts

        elif event.type == "recut_received":
            if event.recut_id in order.recut_ids:
                raise EventLogError(
                    f"渲染单 {event.order_id} 退修记录 {event.recut_id} 重复（第 {event.seq} 行）")
            order.recut_ids.add(event.recut_id)

        elif event.type == "receipt":
            if event.recut_id not in order.recut_ids:
                raise EventLogError(
                    f"渲染单 {event.order_id} 的回执 {event.recut_id} 没有对应退修记录"
                    f"（第 {event.seq} 行）")
            if event.recut_id in order.receipt_ids:
                raise EventLogError(
                    f"渲染单 {event.order_id} 退修记录 {event.recut_id} 重复回执"
                    f"（第 {event.seq} 行）")
            order.receipt_ids.add(event.recut_id)

    result = AssignmentResult(orders=orders, groups=groups,
                              disable_effective=disable_point, sources=sources)
    _validate(result)
    return result


def _locate_disable(events: list[Event]) -> tuple[int, int] | None:
    """预扫描停用事件。

    停用可能晚于部分领单送达，但以 effective_at 为生效时刻，因此不能靠
    单遍送达顺序判定，必须先定位生效点；同毫秒并列时按送达序号打破。
    """
    point = None
    for event in events:
        if event.type != "rule_disabled":
            continue
        if point is not None:
            raise EventLogError(
                f"新规则停用事件重复（第 {event.seq} 行，此前生效点 {point[0]}）")
        point = (event.effective_at, event.seq)
    return point


def _rule_at_claim(group: str, claim_point: tuple[int, int],
                   disable_point: tuple[int, int] | None) -> str:
    """抽签为旧组 → 永远旧规则；新组按领单与停用的生效先后判定。"""
    if group == "old":
        return "old"
    if disable_point is None:
        return "new"
    # 元组比较：同毫秒时送达序号小（先送达）者先生效。
    return "new" if claim_point < disable_point else "old"


def _validate(result: AssignmentResult) -> None:
    """跨单一致性校验：同一原片的抽签组必须唯一（draw 阶段已保证），
    且规则归属不得与抽签组矛盾。"""
    for order in result.orders.values():
        if order.rule == "new" and order.group != "new":
            raise EventLogError(f"渲染单 {order.order_id} 归属矛盾：旧抽签组出现新规则")
        if order.rule is not None and order.rule not in ("new", "old"):
            raise EventLogError(f"渲染单 {order.order_id} 规则取值非法: {order.rule}")
