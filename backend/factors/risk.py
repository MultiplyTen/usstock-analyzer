"""风险因子：回撤 / 波动 / Beta / 下行风险 / 财报事件。

注意：风险维度的分数方向与其它维度一致（正=有利）。
风险低 → 分数高。风险高 → 分数低。
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .base import FactorResult, Metric, stance_of
from . import indicators as ind


def analyze(quote, benchmark_close=None, risk_free: float = 0.04) -> FactorResult:
    result = FactorResult(key="risk", label="风险")
    frame = quote.daily
    if len(frame) < 120:
        result.summary = "数据不足，风险维度不评估。"
        result.warnings.append("数据不足")
        return result

    close = frame["close"]

    # ── 1 年最大回撤（-25% 为中性） ──
    mdd = ind.max_drawdown(close.tail(252))
    mdd_score = ind.ramp(mdd, -0.25, -0.05)
    result.metrics.append(Metric(
        key="max_drawdown", label="1年最大回撤", value=mdd,
        display=f"{mdd * 100:.1f}%", score=mdd_score,
        note="回撤可控" if mdd > -0.15 else ("回撤较深" if mdd < -0.30 else "回撤中等")))

    # ── 年化波动率（30% 为中性） ──
    vol = ind.annualized_volatility(close.tail(252))
    vol_score = ind.ramp(vol, 0.30, 0.15)
    result.metrics.append(Metric(
        key="volatility", label="年化波动率", value=vol,
        display=f"{vol * 100:.1f}%", score=vol_score,
        note="波动温和" if vol < 0.22 else ("波动剧烈" if vol > 0.40 else "波动中等")))

    # ── 下行波动率（22% 为中性） ──
    down_vol = ind.downside_volatility(close.tail(252))
    down_score = ind.ramp(down_vol, 0.22, 0.10)
    result.metrics.append(Metric(
        key="downside_vol", label="下行波动率", value=down_vol,
        display=f"{down_vol * 100:.1f}%", score=down_score,
        note="下跌风险有限" if down_vol < 0.18 else "下跌风险偏高"))

    # ── Beta（1.0 为中性，偏离越大越不利） ──
    fund = quote.fundamentals or {}
    beta_value = fund.get("beta")
    if beta_value is None and benchmark_close is not None:
        beta_value = ind.beta(close, benchmark_close)
    if beta_value is not None:
        beta_score = -ind.ramp(abs(beta_value - 1.0), 0.0, 0.8)
        result.metrics.append(Metric(
            key="beta", label="Beta", value=beta_value,
            display=f"{beta_value:.2f}", score=beta_score,
            note="系统性风险高于市场" if beta_value > 1.3 else
                 ("低于市场波动" if beta_value < 0.8 else "接近市场平均")))

    # ── 夏普比率（0.5 为中性） ──
    sharpe_value = ind.sharpe(close.tail(252), risk_free)
    sharpe_score = ind.ramp(sharpe_value, 0.5, 1.8)
    result.metrics.append(Metric(
        key="sharpe", label="夏普比率", value=sharpe_value,
        display=f"{sharpe_value:.2f}", score=sharpe_score,
        note="风险调整后收益优秀" if sharpe_value > 1 else
             ("风险调整后收益差" if sharpe_value < 0 else "风险调整后收益一般")))

    # ── 当前回撤位置：距历史高点（-15% 为中性） ──
    peak = float(close.tail(252).max())
    current = float(close.iloc[-1])
    from_peak = current / peak - 1
    peak_score = ind.ramp(from_peak, -0.15, -0.02)
    result.metrics.append(Metric(
        key="from_peak", label="距1年高点", value=from_peak,
        display=f"{from_peak * 100:.1f}%", score=peak_score,
        note="接近高点，趋势完好" if from_peak > -0.08 else
             ("深度回调" if from_peak < -0.25 else "中等回调")))

    # ── 财报事件风险 ──
    next_earnings = fund.get("next_earnings")
    if next_earnings:
        try:
            earnings_date = pd.Timestamp(next_earnings)
            days = (earnings_date - pd.Timestamp.now()).days
            if 0 <= days <= 7:
                earnings_score, earnings_note = -55.0, f"{days} 天后财报，事件风险高，建议减仓或规避"
            elif 0 <= days <= 21:
                earnings_score, earnings_note = -25.0, f"{days} 天后财报，波动可能放大"
            elif days < 0:
                earnings_score, earnings_note = 0.0, "财报已公布"
            else:
                earnings_score, earnings_note = 0.0, f"{days} 天后财报，暂不构成压力"
            result.metrics.append(Metric(
                key="earnings", label="财报临近度", value=days,
                display=f"{next_earnings}（{days}天）", score=earnings_score,
                note=earnings_note))
        except (ValueError, TypeError):
            pass

    # ── 尾部风险：最差单日（-8% 为中性） ──
    returns = close.pct_change().tail(252).dropna()
    if len(returns) > 20:
        worst = float(returns.min())
        worst_score = ind.ramp(worst, -0.08, -0.02)
        result.metrics.append(Metric(
            key="worst_day", label="最差单日", value=worst,
            display=f"{worst * 100:.1f}%", score=worst_score,
            note="尾部风险可控" if worst > -0.08 else "存在单日暴跌风险"))

    weights = {"max_drawdown": 0.18, "volatility": 0.16, "downside_vol": 0.14,
               "beta": 0.12, "sharpe": 0.16, "from_peak": 0.10,
               "earnings": 0.08, "worst_day": 0.06}
    total_weight = sum(weights.get(m.key, 0) for m in result.metrics)
    total = (sum(m.score * weights.get(m.key, 0) for m in result.metrics) / total_weight
             if total_weight > 0 else 0.0)
    result.score = round(ind.clamp(total), 1)
    result.stance = stance_of(result.score)

    if result.score >= 25:
        result.summary = "风险可控，波动与回撤均在舒适区间。"
    elif result.score <= -25:
        result.summary = "风险偏高，波动或回撤超出正常范围，需控制仓位。"
    else:
        result.summary = "风险水平中等，处于正常波动区间。"
    return result
