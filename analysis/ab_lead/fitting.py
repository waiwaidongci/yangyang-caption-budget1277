"""按抽签分组拟合不同语速下的退修率差。

估计口径
--------
- 单元：一张已完成、回执收齐的渲染单（退修记录 ≥1 记为退修，否则 0）。
- 主分析按渲染单**实际生效规则**（new/old）对比；抽签分组在结果中保留，
  可另做意向性（ITT）口径核对。
- 语速分箱：在两组并集的语速范围内等宽分箱。
- 每个箱内报告退修率与新−旧差值；置信区间按**原片聚类**给出
  （对原片做 bootstrap 重抽样，同片片段始终同组），而不是把片段当独立样本。
- 超出两组共有的语速范围（共同支撑域）的箱不报差值，只给单组描述。

连续模型
--------
对退修指示拟合 logistic GLM：logit P(退修) = β0 + β1·语速 + β2·新规则 + β3·语速×新规则，
使用按原片聚类的稳健协方差；在各箱中心用 delta 法给出退修率差与置信区间，
作为分箱估计的平滑对照。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .assignment import AssignmentResult, OrderRecord

NEW = "new"
OLD = "old"


@dataclass
class BinRow:
    bin_index: int
    lo: float
    hi: float
    center: float
    in_common_support: bool
    new_orders: int = 0
    old_orders: int = 0
    new_sources: int = 0
    old_sources: int = 0
    new_recuts: int = 0
    old_recuts: int = 0
    new_rate: float | None = None
    old_rate: float | None = None
    rate_diff: float | None = None          # 新 − 旧，负值表示新规则退修更少
    ci_low: float | None = None
    ci_high: float | None = None
    note: str = ""


@dataclass
class FitResult:
    bin_edges: list[float]
    rows: list[BinRow]
    support: dict[str, tuple[float, float]]
    common_support: tuple[float, float]
    included_orders: int
    excluded_orders: list[dict[str, str]]
    cluster_counts: dict[str, int]
    bootstrap_replicates: int
    glm: dict | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "bin_edges": self.bin_edges,
            "common_support": list(self.common_support),
            "support": {key: list(value) for key, value in self.support.items()},
            "included_orders": self.included_orders,
            "excluded_orders": self.excluded_orders,
            "cluster_counts": self.cluster_counts,
            "bootstrap_replicates": self.bootstrap_replicates,
            "glm": self.glm,
            "warnings": self.warnings,
            "rows": [row.__dict__ for row in self.rows],
        }


def _frame(result: AssignmentResult, scope: str) -> list[OrderRecord]:
    orders = result.ready_orders()
    if scope in ("actual_rule", "lottery"):
        for order in orders:
            order.analysis_rule = order.rule if scope == "actual_rule" else order.group
        return orders
    raise ValueError(f"未知分析口径 {scope!r}，可选 actual_rule / lottery")


def _rate(recuts: int, total: int) -> float | None:
    return recuts / total if total else None


def _bin_rates(order_lists: dict[str, list[OrderRecord]], edges: np.ndarray
               ) -> tuple[list[BinRow], dict[str, tuple[float, float]]]:
    support = {}
    for rule in (NEW, OLD):
        rates = [order.speech_rate for order in order_lists[rule]]
        support[rule] = (min(rates), max(rates)) if rates else (math.nan, math.nan)
    common_lo = max(support[NEW][0], support[OLD][0])
    common_hi = min(support[NEW][1], support[OLD][1])

    rows: list[BinRow] = []
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        row = BinRow(bin_index=index, lo=float(lo), hi=float(hi),
                     center=float((lo + hi) / 2),
                     in_common_support=bool(hi > common_lo and lo < common_hi))
        for rule in (NEW, OLD):
            inside = [order for order in order_lists[rule]
                      if (lo <= order.speech_rate < hi)
                      or (index == len(edges) - 2 and order.speech_rate == hi)]
            if rule == NEW:
                row.new_orders, row.new_recuts = len(inside), sum(o.recut for o in inside)
                row.new_sources = len({o.source_id for o in inside})
                row.new_rate = _rate(row.new_recuts, row.new_orders)
            else:
                row.old_orders, row.old_recuts = len(inside), sum(o.recut for o in inside)
                row.old_sources = len({o.source_id for o in inside})
                row.old_rate = _rate(row.old_recuts, row.old_orders)
        # 几何支撑域重叠但某组在该箱无观测时，差值同样不可估计。
        if row.in_common_support and (row.new_orders == 0 or row.old_orders == 0):
            row.in_common_support = False
        rows.append(row)
    return rows, support


def _cluster_bootstrap_diff(orders: list[OrderRecord], edges: np.ndarray,
                            n_boot: int, seed: int, alpha: float
                            ) -> dict[int, tuple[float, float]]:
    """对原片重抽样：每次按组分别抽原片，同片渲染单整体进出，重算各箱率差。"""
    rng = np.random.default_rng(seed)
    by_rule_sources: dict[str, dict[str, list[OrderRecord]]] = {NEW: {}, OLD: {}}
    for order in orders:
        by_rule_sources[order.analysis_rule].setdefault(order.source_id, []).append(order)

    n_bins = len(edges) - 1
    replicates = np.full((n_boot, n_bins), np.nan)
    for draw in range(n_boot):
        sampled: dict[str, list[OrderRecord]] = {}
        for rule, sources in by_rule_sources.items():
            source_ids = list(sources)
            if len(source_ids) < 2:
                continue
            picks = rng.choice(source_ids, size=len(source_ids), replace=True)
            sampled[rule] = [order for sid in picks for order in sources[sid]]
        if NEW not in sampled or OLD not in sampled:
            continue
        for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            rates = []
            for rule in (NEW, OLD):
                inside = [order for order in sampled[rule]
                          if (lo <= order.speech_rate < hi)
                          or (index == n_bins - 1 and order.speech_rate == hi)]
                if not inside:
                    rates = None
                    break
                rates.append(sum(o.recut for o in inside) / len(inside))
            if rates is not None:
                replicates[draw, index] = rates[0] - rates[1]

    intervals: dict[int, tuple[float, float]] = {}
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    for index in range(n_bins):
        column = replicates[:, index]
        column = column[~np.isnan(column)]
        if len(column) >= max(20, n_boot // 2):
            intervals[index] = (float(np.quantile(column, lo_q)),
                                float(np.quantile(column, hi_q)))
    return intervals


def _fit_glm(orders: list[OrderRecord], edges: np.ndarray, alpha: int) -> dict | None:
    """logit(退修) ~ 语速 * 规则，原片聚类稳健协方差；在箱中心算率差。"""
    try:
        import statsmodels.api as sm
    except ImportError:
        return None
    speech = np.array([o.speech_rate for o in orders], dtype=float)
    is_new = np.array([o.analysis_rule == NEW for o in orders], dtype=float)
    y = np.array([o.recut for o in orders], dtype=float)
    # 标准化语速以改善条件数，预测时换算回原尺度。
    mean, scale = speech.mean(), speech.std(ddof=0) or 1.0
    x = (speech - mean) / scale
    design = np.column_stack([np.ones_like(x), x, is_new, x * is_new])
    groups = np.array([o.source_id for o in orders])
    import warnings
    with warnings.catch_warnings():
        # 完全分离时 statsmodels 会发数值告警；下方用有限性检查显式降级。
        warnings.simplefilter("ignore")
        try:
            fit = sm.GLM(y, design, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
        except Exception as error:  # 完全分离等数值问题时退化为仅分箱结果
            return {"error": f"logistic GLM 拟合失败: {error}"}
    beta, cov = fit.params, fit.cov_params()
    if not (np.isfinite(beta).all() and np.isfinite(cov).all()):
        # 完全分离时 MLE 不可识别，平滑曲线不可用；分箱与 bootstrap 结果仍然有效。
        return {"error": "logistic GLM 出现完全分离，参数不可识别，已跳过平滑曲线；"
                         "请参考分箱退修率与聚类 bootstrap 区间",
                "n_orders": int(len(orders)), "n_sources": int(len(set(groups)))}
    z = 1 - alpha / 2
    from scipy.stats import norm
    crit = norm.ppf(z)

    def rate_at(params: np.ndarray, center: float, rule: str) -> float:
        xc = (center - mean) / scale
        flag = 1.0 if rule == NEW else 0.0
        eta = params @ np.array([1.0, xc, flag, xc * flag])
        return 1 / (1 + math.exp(-eta))

    curves = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        center = (lo + hi) / 2
        xc = (center - mean) / scale
        # d = p_new(center) - p_old(center)，对 β 的梯度用于 delta 法。
        p_new, p_old = rate_at(beta, center, NEW), rate_at(beta, center, OLD)
        grad_new = p_new * (1 - p_new) * np.array([1.0, xc, 1.0, xc])
        grad_old = p_old * (1 - p_old) * np.array([1.0, xc, 0.0, 0.0])
        grad = grad_new - grad_old
        se = math.sqrt(max(grad @ cov @ grad, 0.0))
        diff = p_new - p_old
        curves.append({
            "center": float(center),
            "rate_diff": float(diff),
            "ci_low": float(diff - crit * se),
            "ci_high": float(diff + crit * se),
            "new_rate": float(p_new),
            "old_rate": float(p_old),
        })
    return {
        "formula": "logit(P(recut)) ~ speech_rate_z * new_rule",
        "coefs": [{"name": name, "value": float(value)}
                  for name, value in zip(["intercept", "speech_rate_z", "new_rule",
                                          "speech_rate_z:new_rule"], beta)],
        "cluster_robust_se": [float(value) for value in np.sqrt(np.diag(cov))],
        "n_orders": int(len(orders)),
        "n_sources": int(len(set(groups))),
        "curve": curves,
    }


def fit(result: AssignmentResult, *, n_bins: int = 8, n_boot: int = 2000,
        seed: int = 20261201, alpha: float = 0.05, scope: str = "actual_rule") -> FitResult:
    orders = _frame(result, scope)
    if not orders:
        raise ValueError("没有回执收齐且已完成的渲染单，无法拟合")
    by_rule: dict[str, list[OrderRecord]] = {NEW: [], OLD: []}
    for order in orders:
        by_rule[order.analysis_rule].append(order)

    warnings: list[str] = []
    cluster_counts = {rule: len({o.source_id for o in items})
                      for rule, items in by_rule.items()}
    for rule, minimum in ((NEW, 2), (OLD, 2)):
        if cluster_counts[rule] < minimum:
            warnings.append(f"{rule} 组原片数仅 {cluster_counts[rule]}，"
                            "聚类置信区间不可靠，结果仅供参考")

    speech_all = np.array([o.speech_rate for o in orders])
    edges = np.linspace(speech_all.min(), speech_all.max(), n_bins + 1)
    rows, support = _bin_rates(by_rule, edges)
    common_lo = max(support[NEW][0], support[OLD][0])
    common_hi = min(support[NEW][1], support[OLD][1])
    if not common_hi >= common_lo:
        warnings.append("两组语速范围没有重叠，所有箱均不报差值")

    intervals = _cluster_bootstrap_diff(orders, edges, n_boot, seed, alpha)
    for row in rows:
        if row.new_rate is not None and row.old_rate is not None:
            row.rate_diff = row.new_rate - row.old_rate
        if not row.in_common_support:
            if row.new_orders == 0 or row.old_orders == 0:
                row.note = "该箱有一组无观测，差值不可估计，不报差值"
            else:
                row.note = "超出两组共有语速范围，不报差值"
            continue
        interval = intervals.get(row.bin_index)
        if interval is None:
            row.note = "该箱 bootstrap 有效重抽样不足，置信区间缺失"
            continue
        row.ci_low, row.ci_high = interval

    excluded = [{"order_id": order.order_id, "reason": reason}
                for order in result.excluded_orders()
                if (reason := order.excluded_reason)]
    glm = _fit_glm(orders, edges, alpha)
    return FitResult(
        bin_edges=[float(value) for value in edges], rows=rows, support=support,
        common_support=(float(common_lo), float(common_hi)),
        included_orders=len(orders), excluded_orders=excluded,
        cluster_counts=cluster_counts, bootstrap_replicates=n_boot, glm=glm,
        warnings=warnings)
