"""归属状态机的业务规则测试。"""
import pytest

from ab_lead.assignment import CLAIMED, FINISHED, UNCLAIMED, assign
from ab_lead.events import EventLogError, iter_events


def _draw(seq, source, group, ts=0):
    return {"type": "draw", "ts": ts, "seq_hint": seq, "source_id": source, "group": group}


def _order(seq, order, source="s1", rate=8.0, ts=100):
    return {"type": "order_created", "ts": ts, "order_id": order,
            "source_id": source, "segment_id": f"seg-{order}", "speech_rate": rate}


def _claim(seq, order, ts, claim_id=None, attempt=1):
    return {"type": "order_claimed", "ts": ts, "order_id": order,
            "claim_id": claim_id or f"c-{order}", "attempt": attempt}


def _finish(seq, order, ts):
    return {"type": "order_finished", "ts": ts, "order_id": order}


def _recut(seq, order, recut, ts):
    return {"type": "recut_received", "ts": ts, "order_id": order, "recut_id": recut}


def _receipt(seq, order, recut, ts):
    return {"type": "receipt", "ts": ts, "order_id": order, "recut_id": recut}


def _disable(seq, effective, ts=None):
    return {"type": "rule_disabled", "ts": effective if ts is None else ts,
            "effective_at": effective}


def _run(rows):
    return assign(iter_events(rows))


def test_lottery_groups_segments_of_same_source_together():
    rows = [
        _draw(1, "s1", "new"), _draw(2, "s2", "old"),
        _order(3, "o1", "s1"), _order(4, "o2", "s1"), _order(5, "o3", "s2"),
        _claim(6, "o1", 200), _claim(7, "o2", 200), _claim(8, "o3", 200),
        _finish(9, "o1", 300), _finish(10, "o2", 300), _finish(11, "o3", 300),
    ]
    result = _run(rows)
    assert result.groups == {"s1": "new", "s2": "old"}
    assert {result.orders[o].group for o in ("o1", "o2")} == {"new"}
    assert result.orders["o3"].group == "old"


def test_old_lottery_group_always_old_rule_even_without_disable():
    rows = [_draw(1, "s2", "old"), _order(2, "o1", "s2"),
            _claim(3, "o1", 200), _finish(4, "o1", 300)]
    result = _run(rows)
    assert result.orders["o1"].rule == "old"


def test_claim_before_disable_keeps_new_rule_after_disable():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 500), _disable(4, 1000),
            _finish(5, "o1", 1500)]
    order = _run(rows).orders["o1"]
    assert order.rule == "new"
    assert order.status == FINISHED


def test_unclaimed_at_disable_falls_back_to_old_rule():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _disable(3, 1000), _claim(4, "o1", 1200), _finish(5, "o1", 1500)]
    assert _run(rows).orders["o1"].rule == "old"


def test_concurrent_claim_and_disable_same_ms_earlier_delivery_wins_new():
    # 领单 seq=3 先送达（停用之前）→ 新规则
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 1000), _disable(4, 1000), _finish(5, "o1", 1500)]
    assert _run(rows).orders["o1"].rule == "new"


def test_concurrent_claim_and_disable_same_ms_later_delivery_is_old():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _disable(3, 1000), _claim(4, "o1", 1000), _finish(5, "o1", 1500)]
    assert _run(rows).orders["o1"].rule == "old"


def test_disable_delivered_late_but_effective_at_earlier_timestamp():
    # 停用事件晚送达，但 effective_at 早于领单 → 旧规则（按生效时刻而非送达时刻）
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 1200), _finish(4, "o1", 1500),
            _disable(5, 1000, ts=2000)]
    assert _run(rows).orders["o1"].rule == "old"


def test_retry_claims_are_idempotent_and_keep_first_rule():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 500, claim_id="c1", attempt=1),
            _claim(4, "o1", 530, claim_id="c1", attempt=1),       # 同 id 重发
            _claim(5, "o1", 700, claim_id="c1-r", attempt=2),     # 租约换发
            _disable(6, 600), _finish(7, "o1", 900)]
    order = _run(rows).orders["o1"]
    assert order.rule == "new"
    assert order.claim_attempts == 2
    assert order.first_claim_ts == 500


def test_retry_after_disable_does_not_reassign_rule():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 500, attempt=1), _disable(4, 1000),
            _claim(5, "o1", 1100, attempt=2), _finish(6, "o1", 1500)]
    order = _run(rows).orders["o1"]
    assert order.rule == "new"  # 首次领取定格，重试不改规则


def test_late_recut_record_uses_actual_render_order_rule():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _disable(3, 1000), _claim(4, "o1", 1200), _finish(5, "o1", 1500),
            _recut(6, "o1", "r1", 5000), _receipt(7, "o1", "r1", 5100)]
    result = _run(rows)
    order = result.orders["o1"]
    assert order.rule == "old"            # 实际走旧规则
    assert order.ready and order.recut == 1


def test_order_without_all_receipts_is_excluded():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 200), _finish(4, "o1", 300),
            _recut(5, "o1", "r1", 800), _recut(6, "o1", "r2", 900),
            _receipt(7, "o1", "r1", 1000)]
    order = _run(rows).orders["o1"]
    assert not order.ready
    assert "r2" in order.excluded_reason
    assert result_ready_ids(_run(rows)) == []


def test_no_recut_record_counts_as_zero_when_finished():
    rows = [_draw(1, "s1", "new"), _order(2, "o1", ts=100),
            _claim(3, "o1", 200), _finish(4, "o1", 300)]
    order = _run(rows).orders["o1"]
    assert order.ready and order.recut == 0


def test_unfinished_and_unclaimed_orders_excluded():
    rows = [_draw(1, "s1", "new"),
            _order(2, "o1", ts=100), _claim(3, "o1", 200),
            _order(4, "o2", ts=100)]
    result = _run(rows)
    assert result.ready_orders() == []
    reasons = {o.order_id: o.excluded_reason for o in result.excluded_orders()}
    assert "未完成" in reasons["o1"]
    assert "未完成" in reasons["o2"]


def result_ready_ids(result):
    return [o.order_id for o in result.ready_orders()]


def test_duplicate_draw_rejected():
    rows = [_draw(1, "s1", "new"), _draw(2, "s1", "old")]
    with pytest.raises(EventLogError, match="重复抽签"):
        _run(rows)


def test_missing_draw_rejected():
    rows = [_order(1, "o1", "unknown")]
    with pytest.raises(EventLogError, match="缺少抽签"):
        _run(rows)


def test_duplicate_disable_rejected():
    rows = [_disable(1, 1000), _disable(2, 2000)]
    with pytest.raises(EventLogError, match="停用事件重复"):
        _run(rows)


def test_claim_after_finish_rejected():
    rows = [_draw(1, "s1", "new"), _order(2, "o1"),
            _claim(3, "o1", 200), _finish(4, "o1", 300), _claim(5, "o1", 400, attempt=2)]
    with pytest.raises(EventLogError, match="不能再领取"):
        _run(rows)


def test_receipt_without_recut_rejected():
    rows = [_draw(1, "s1", "new"), _order(2, "o1"),
            _claim(3, "o1", 200), _finish(4, "o1", 300),
            _receipt(5, "o1", "ghost", 400)]
    with pytest.raises(EventLogError, match="没有对应退修记录"):
        _run(rows)


def test_finish_without_claim_rejected():
    rows = [_draw(1, "s1", "new"), _order(2, "o1"), _finish(3, "o1", 300)]
    with pytest.raises(EventLogError, match="未经领取"):
        _run(rows)


def test_initial_status_is_unclaimed():
    rows = [_draw(1, "s1", "new"), _order(2, "o1")]
    order = _run(rows).orders["o1"]
    assert order.status == UNCLAIMED and order.rule is None
