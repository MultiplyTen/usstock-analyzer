"""评分有效性自检：检验综合评分是否真有预测力。

为什么需要这个模块：
实测发现综合评分（技术+风险）呈 U 型而非单调 —— 「弱势」档的后续收益
反而最高（均值回归效应）。如果工具只给评分不检验评分是否有效，
用户会把它当成「高分=会涨」来用，那是危险的。

本模块做三件事：
1. 计算分档单调性（Spearman 秩相关）。
2. 给出明确的「评分是否可用」结论。
3. 当评分无效时，直接说明，不要粉饰。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUCKET_ORDER = ["强势(>30)", "偏强(10~30)", "中性(-10~10)", "偏弱(-30~-10)", "弱势(<-30)"]


def _rank(values: list[float]) -> list[float]:
    """平均秩，处理并列。"""
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    # 并列取平均
    unique, inverse = np.unique(values, return_inverse=True)
    for i in range(len(unique)):
        mask = inverse == i
        ranks[mask] = ranks[mask].mean()
    return ranks.tolist()


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman 秩相关。样本不足或无变异时返回 None。"""
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = _rank(xs), _rank(ys)
    rx, ry = np.asarray(rx), np.asarray(ry)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def validate_composite(bucket_results: dict, horizon: str = "20") -> dict:
    """检验分档收益是否单调。

    bucket_results: {档位名: {horizon: stats}}
    返回结论、秩相关、以及给用户的明确提示。
    """
    labels, returns, win_rates, samples = [], [], [], []
    for label in BUCKET_ORDER:
        stats = bucket_results.get(label, {}).get(horizon)
        if not stats:
            continue
        labels.append(label)
        returns.append(stats["avg_return"])
        win_rates.append(stats["win_rate"])
        samples.append(stats["samples"])

    if len(labels) < 3:
        return {"valid": None, "reason": "分档样本不足，无法检验",
                "buckets": len(labels)}

    # 档位序号：0=最强 ... n-1=最弱。期望收益随序号递减（负相关）
    indices = list(range(len(labels)))
    rho_return = spearman(indices, returns)
    rho_win = spearman(indices, win_rates)

    best_index = int(np.argmax(returns))
    worst_index = int(np.argmin(returns))
    monotone = rho_return is not None and rho_return < -0.6

    return {
        "valid": bool(monotone),
        "spearman_return": round(rho_return, 3) if rho_return is not None else None,
        "spearman_winrate": round(rho_win, 3) if rho_win is not None else None,
        "labels": labels,
        "avg_returns": [round(r, 5) for r in returns],
        "win_rates": [round(w, 4) for w in win_rates],
        "samples": samples,
        "total_samples": int(sum(samples)),
        "best_bucket": labels[best_index],
        "worst_bucket": labels[worst_index],
        "horizon": horizon,
        "conclusion": _conclude(monotone, rho_return, labels[best_index]),
    }


def _conclude(monotone: bool, rho: float | None, best_bucket: str) -> str:
    if monotone:
        return ("评分分档收益单调递减，评分具有方向性预测力，"
                "可作为择时参考。")

    weak_best = best_bucket in ("弱势(<-30)", "偏弱(-30~-10)")
    # 「不要把低分当卖出信号」这条警告在任何非单调且弱势档领先的情况下都必须给出
    warning = "**不要把低分当作卖出信号**，低分往往对应短期超跌而非趋势转坏。"

    if rho is not None and rho > 0.3:
        return (f"评分与后续收益呈反向关系（秩相关 {rho:+.2f}）：评分越低后续收益越高，"
                f"是明显的均值回归特征，**评分应反向使用**。{warning}")
    if weak_best:
        if rho is not None and abs(rho) < 0.3:
            return (f"评分无方向性预测力：收益最高的是「{best_bucket}」档而非强势档，"
                    f"说明本标的呈均值回归特征。{warning}")
        return (f"评分分档收益非单调，且「{best_bucket}」档收益最高，"
                f"存在均值回归特征，预测力不稳定。{warning}")
    if rho is not None and abs(rho) < 0.3:
        return ("评分分档与后续收益无稳定关系，该评分只能当作状态描述，"
                "不能当作涨跌预测。")
    return "评分分档收益非单调，预测力不稳定，建议仅作状态参考。"


def aggregate_validation(per_symbol: dict, horizon: str = "20") -> dict:
    """跨标的汇总检验。per_symbol: {symbol: {档位: {horizon: stats}}}"""
    pooled = {}
    for _, buckets in per_symbol.items():
        for label, horizons in buckets.items():
            stats = horizons.get(horizon)
            if not stats:
                continue
            entry = pooled.setdefault(label, {"samples": 0, "sum_return": 0.0,
                                              "sum_win": 0.0})
            entry["samples"] += stats["samples"]
            entry["sum_return"] += stats["avg_return"] * stats["samples"]
            entry["sum_win"] += stats["win_rate"] * stats["samples"]

    merged = {}
    for label, entry in pooled.items():
        if entry["samples"] == 0:
            continue
        merged[label] = {horizon: {
            "samples": entry["samples"],
            "avg_return": entry["sum_return"] / entry["samples"],
            "win_rate": entry["sum_win"] / entry["samples"],
        }}
    result = validate_composite(merged, horizon)
    result["symbols"] = len(per_symbol)
    return result
