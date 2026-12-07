"""技术面因子：趋势结构 / 动量 / 波动率状态。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorResult, Metric, stance_of
from . import indicators as ind


def analyze(quote) -> FactorResult:
    frame = quote.daily
    result = FactorResult(key="technical", label="技术面")
    if len(frame) < 220:
        result.summary = "历史数据不足 220 根，技术面不评估。"
        result.warnings.append("数据不足")
        return result

    close = frame["close"]

    # ── 趋势结构：均线排列与价格位置 ──
    # sma 要求满 length 根，历史不足时为 NaN；NaN 参与比较会静默算成 False，
    # 因此只在可用的均线之间比较。
    ma20 = ind.sma(close, 20).iloc[-1]
    ma50 = ind.sma(close, 50).iloc[-1]
    ma200 = ind.sma(close, 200).iloc[-1]
    available = [v for v in (ma20, ma50, ma200) if not pd.isna(v)]
    if not available:
        result.summary = "均线样本不足，技术面不评估。"
        result.warnings.append("均线样本不足")
        return result

    price = float(close.iloc[-1])
    checks = [price > ma20, ma20 > ma50, ma50 > ma200]
    valid_checks = [c for c, v in zip(checks, (ma20, ma50, ma200)) if not pd.isna(v)]
    bullish = sum(1 for c in valid_checks if c)
    total_checks = len(valid_checks)

    # 以可用检查数归一化，避免缺失均线把分数拉向中性
    trend_score = (bullish / total_checks - 0.5) * 2 * 100
    if total_checks == 3 and bullish == 3:
        trend_note = "多头排列，价格站上 20/50/200 日均线"
    elif total_checks == 3 and bullish == 0:
        trend_note = "空头排列，价格跌破全部均线"
    elif total_checks < 3:
        trend_note = f"仅 {total_checks}/3 条均线可用（历史不足），{bullish} 条多头"
    else:
        trend_note = f"均线交织（{bullish}/{total_checks} 多头条件成立）"

    result.metrics.append(Metric(
        key="trend", label="趋势结构", value=bullish / total_checks,
        display=f"{bullish}/{total_checks} 多头", score=trend_score, note=trend_note))

    # ── 趋势强度：ADX ──
    adx_value = float(ind.adx(frame, 14).iloc[-1])
    if np.isnan(adx_value):
        adx_value = 20.0
    # ADX 低表示无趋势（震荡），对趋势跟随不利；ADX 高表示趋势明确
    adx_raw = ind.ramp(adx_value, 22.0, 40.0)
    adx_score = adx_raw * 0.45 * (1 if trend_score >= 0 else -1)
    result.metrics.append(Metric(
        key="adx", label="趋势强度 ADX", value=adx_value,
        display=f"{adx_value:.1f}", score=adx_score,
        note="趋势明确" if adx_value > 25 else
             ("震荡无趋势，趋势信号可靠性低" if adx_value < 20 else "趋势初现")))

    # ── 动量：RSI ──
    rsi_value = float(ind.rsi(close, 14).iloc[-1])
    # RSI 50 为中性零点。50~70 健康强势，>75 过热，<30 超卖反弹机会
    if rsi_value > 75:
        rsi_score, rsi_note = -45.0, "严重超买，短线回调风险"
    elif rsi_value < 30:
        rsi_score, rsi_note = 30.0, "超卖，存在技术反弹可能"
    elif rsi_value >= 50:
        rsi_score = ind.ramp(rsi_value, 50, 72) * 0.85
        rsi_note = "动量偏强" if rsi_value >= 55 else "动量中性偏强"
    else:
        # 30 是不利方向，取负
        rsi_score = -ind.ramp(rsi_value, 50, 30) * 0.85
        rsi_note = "动量偏弱" if rsi_value <= 45 else "动量中性偏弱"
    result.metrics.append(Metric(
        key="rsi", label="RSI(14)", value=rsi_value,
        display=f"{rsi_value:.1f}", score=rsi_score, note=rsi_note))

    # ── 中期动量：60 日涨幅 ──
    roc60 = float(close.iloc[-1] / close.iloc[-61] - 1) if len(close) > 61 else 0.0
    roc_score = ind.ramp(roc60, 0.0, 0.25)
    result.metrics.append(Metric(
        key="roc60", label="60日动量", value=roc60,
        display=f"{roc60 * 100:+.1f}%", score=roc_score,
        note="中期价格动量"))

    # ── 波动率状态：当前 ATR% 在历史中的分位 ──
    atr_series = ind.atr(frame, 14)
    atr_pct = (atr_series / close * 100).dropna()
    current_atr = float(atr_pct.iloc[-1])
    atr_rank = ind.percentile_rank(atr_pct.tail(252), current_atr)
    # 波动率处于历史高位是风险信号（分位 0.5 为中性）
    vol_score = ind.ramp(1 - atr_rank, 0.5, 0.9) * 0.5
    result.metrics.append(Metric(
        key="atr_pct", label="日波动率 ATR%", value=current_atr,
        display=f"{current_atr:.2f}%（1年分位 {atr_rank * 100:.0f}%）",
        score=vol_score,
        note="波动率处于历史高位时风险偏高" if atr_rank > 0.7 else "波动率处于正常区间"))

    # ── 布林带位置 ──
    mid = ind.sma(close, 20)
    std = close.rolling(20, min_periods=10).std()
    band_high = float((mid + 2 * std).iloc[-1])
    band_low = float((mid - 2 * std).iloc[-1])
    if band_high > band_low:
        position = (price - band_low) / (band_high - band_low)
    else:
        position = 0.5
    if position > 1:
        band_score, band_note = -30.0, "突破布林上轨，短线过热"
    elif position < 0:
        band_score, band_note = 25.0, "跌破布林下轨，超卖"
    else:
        band_score, band_note = ind.ramp(position, 0.5, 0.85) * 0.35, "位于布林带内"
    result.metrics.append(Metric(
        key="bollinger", label="布林带位置", value=position,
        display=f"{position * 100:.0f}%", score=band_score, note=band_note))

    # ── 加权合成 ──
    weights = {"trend": 0.30, "adx": 0.10, "rsi": 0.15,
               "roc60": 0.25, "atr_pct": 0.10, "bollinger": 0.10}
    total = sum(m.score * weights.get(m.key, 0) for m in result.metrics)
    result.score = round(ind.clamp(total), 1)
    result.stance = stance_of(result.score)

    if result.score >= 25:
        result.summary = f"技术形态偏强，{trend_note.split('，')[0]}，动量健康。"
    elif result.score <= -25:
        result.summary = f"技术形态偏弱，{trend_note.split('，')[0]}，反弹乏力。"
    else:
        result.summary = f"技术面中性，{trend_note.split('，')[0]}，方向待明确。"
    return result
