"""拟合口径测试：共同语速范围截断、原片聚类 bootstrap、合成数据端到端。"""
import math
import warnings

import pytest

from ab_lead import assignment, fitting
from ab_lead.events import iter_events
from ab_lead.scripts.synth_events import build_events

# 完全分离是本测试套件刻意构造的场景，statsmodels 会发数值告警，这里静音。
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*Perfect separation.*")


def _simple_rows():
    """3 新片 + 3 旧片，每组内语速 2–12；新组在高语速退修更少。"""
    rows = []
    for source in (f"n{i}" for i in range(3)):
        rows.append({"type": "draw", "ts": 0, "source_id": source, "group": "new"})
    for source in (f"o{i}" for i in range(3)):
        rows.append({"type": "draw", "ts": 0, "source_id": source, "group": "old"})
    order = 0
    for group, sources in (("new", [f"n{i}" for i in range(3)]),
                           ("old", [f"o{i}" for i in range(3)])):
        for source in sources:
            for rate in (2.0, 5.0, 8.0, 11.0):
                order += 1
                oid = f"o{order}"
                rows += [
                    {"type": "order_created", "ts": 100, "order_id": oid,
                     "source_id": source, "segment_id": f"s{order}", "speech_rate": rate},
                    {"type": "order_claimed", "ts": 200, "order_id": oid,
                     "claim_id": f"c{order}", "attempt": 1},
                    {"type": "order_finished", "ts": 300, "order_id": oid},
                ]
                # 旧组高语速必退修；新组高语速不退修，低语速两组都不退修。
                if group == "old" and rate >= 8.0:
                    rows += [
                        {"type": "recut_received", "ts": 400, "order_id": oid,
                         "recut_id": f"r{order}"},
                        {"type": "receipt", "ts": 500, "order_id": oid,
                         "recut_id": f"r{order}"},
                    ]
    return rows


def test_common_support_bounds_and_diff_sign():
    result = assignment.assign(iter_events(_simple_rows()))
    report = fitting.fit(result, n_bins=4, n_boot=500, seed=11)
    assert report.included_orders == 24
    assert report.common_support == (pytest.approx(2.0), pytest.approx(11.0))
    # 高语速箱：新规则退修率显著低于旧规则，差值为负
    high = [row for row in report.rows if row.center >= 8.0][0]
    assert high.in_common_support
    assert high.rate_diff == pytest.approx(-1.0)
    assert high.ci_high < 0


def test_bins_outside_common_support_report_no_diff():
    # 新组语速只到 9，旧组延伸到 16 → 9 以上的箱只描述旧组
    rows = _simple_rows()
    order = 100
    for source in ("o0", "o1", "o2"):
        order += 1
        oid = f"x{order}"
        rows += [
            {"type": "order_created", "ts": 100, "order_id": oid,
             "source_id": source, "segment_id": oid, "speech_rate": 14.5},
            {"type": "order_claimed", "ts": 200, "order_id": oid,
             "claim_id": f"c{order}", "attempt": 1},
            {"type": "order_finished", "ts": 300, "order_id": oid},
            {"type": "recut_received", "ts": 400, "order_id": oid, "recut_id": f"r{order}"},
            {"type": "receipt", "ts": 500, "order_id": oid, "recut_id": f"r{order}"},
        ]
    result = assignment.assign(iter_events(rows))
    report = fitting.fit(result, n_bins=6, n_boot=500, seed=12)
    # 新组最大语速 11.0，旧组延伸到 14.5 → 共同支撑上界 11.0
    assert report.common_support[1] == pytest.approx(11.0, abs=0.01)
    for row in report.rows:
        if not row.in_common_support:
            assert row.rate_diff is None and row.ci_low is None
            assert "不报差值" in row.note
        else:
            assert row.rate_diff is not None


def test_cluster_counts_follow_sources_not_segments():
    result = assignment.assign(iter_events(_simple_rows()))
    report = fitting.fit(result, n_bins=4, n_boot=200, seed=13)
    assert report.cluster_counts == {"new": 3, "old": 3}


def test_excluded_orders_listed_with_reason():
    rows = _simple_rows()
    # 给一张单加一条没有回执的退修记录
    rows += [
        {"type": "recut_received", "ts": 900, "order_id": "o1", "recut_id": "r-missing"},
    ]
    result = assignment.assign(iter_events(rows))
    report = fitting.fit(result, n_bins=4, n_boot=200, seed=14)
    assert report.included_orders == 23
    assert any(item["order_id"] == "o1" and "回执" in item["reason"]
               for item in report.excluded_orders)


def test_glm_curve_present_and_bounded():
    # 合成数据含噪声、不会完全分离，GLM 平滑曲线应正常产出。
    raw = build_events()
    result = assignment.assign(iter_events(raw))
    report = fitting.fit(result, n_bins=8, n_boot=200, seed=15)
    assert report.glm and "curve" in report.glm
    for point in report.glm["curve"]:
        assert 0.0 <= point["new_rate"] <= 1.0
        assert 0.0 <= point["old_rate"] <= 1.0
        assert point["ci_low"] <= point["rate_diff"] <= point["ci_high"]


def test_glm_degrades_gracefully_under_separation():
    # 完全分离的玩具数据：GLM 返回 error 而非 nan，分箱结果不受影响。
    result = assignment.assign(iter_events(_simple_rows()))
    report = fitting.fit(result, n_bins=4, n_boot=200, seed=18)
    if "error" in (report.glm or {}):
        assert "完全分离" in report.glm["error"]
    high = [row for row in report.rows if row.center >= 8.0][0]
    assert high.rate_diff == pytest.approx(-1.0)


def test_synthetic_pipeline_end_to_end(tmp_path):
    raw = build_events()
    parsed = iter_events(raw)
    result = assignment.assign(parsed)
    assert result.disable_effective[0] == 6000
    # 新组里停用前领取的走 new，停用后领取的走 old
    new_group_orders = [o for o in result.orders.values() if o.group == "new"]
    rules = {o.rule for o in new_group_orders}
    assert rules == {"new", "old"}
    # 旧抽签组永远旧规则
    assert all(o.rule == "old" for o in result.orders.values() if o.group == "old")
    # 存在因回执缺失被剔除的单，也存在纳入的单
    report = fitting.fit(result, n_bins=8, n_boot=300, seed=16)
    assert report.included_orders > 0
    assert report.excluded_orders
    ready = result.ready_orders()
    assert all(o.receipts_complete for o in ready)
    # 所有差值都落在 [-1, 1]，且共同范围外没有差值
    for row in report.rows:
        if row.rate_diff is not None:
            assert -1.0 <= row.rate_diff <= 1.0
        if not row.in_common_support:
            assert row.rate_diff is None


def test_lottery_scope_keeps_group_labels():
    raw = build_events()
    result = assignment.assign(iter_events(raw))
    report = fitting.fit(result, n_bins=6, n_boot=200, seed=17, scope="lottery")
    # ITT 口径下所有新抽签组的单都标 new，不受停用影响
    for order in result.ready_orders():
        assert order.analysis_rule == order.group
    assert set(report.cluster_counts) == {"new", "old"}
