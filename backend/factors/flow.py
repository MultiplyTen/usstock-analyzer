"""资金流因子：量能异动 / OBV 趋势 / 期权 PCR / 价量配合。"""
from __future__ import annotations

import numpy as np

from .base import FactorResult, Metric, stance_of
from . import indicators as ind


def _money(value: float) -> str:
    """格式化美元金额。"""
    magnitude = abs(value)
    sign = "+" if value >= 0 else "-"
    if magnitude >= 1e9:
        return f"{sign}${magnitude / 1e9:.2f}B"
    if magnitude >= 1e6:
        return f"{sign}${magnitude / 1e6:.0f}M"
    if magnitude >= 1e3:
        return f"{sign}${magnitude / 1e3:.0f}K"
    return f"{sign}${magnitude:.0f}"


def analyze(quote) -> FactorResult:
    result = FactorResult(key="flow", label="资金流")
    frame = quote.daily
    if len(frame) < 60:
        result.summary = "数据不足，资金流不评估。"
        result.warnings.append("数据不足")
        return result

    close = frame["close"]
    volume = frame["volume"]
    recent = float(close.iloc[-1] / close.iloc[-21] - 1)

    # ── 量比：5 日均量 vs 20 日均量 ──
    vol5 = float(volume.tail(5).mean())
    vol20 = float(volume.tail(20).mean())
    ratio = vol5 / vol20 if vol20 > 0 else 1.0
    # 放量上涨是积极信号，放量下跌是警示，缩量为中性
    if ratio > 1.3 and recent > 0.02:
        vr_score, vr_note = 60.0, "放量上涨，资金主动流入"
    elif ratio > 1.3 and recent < -0.02:
        vr_score, vr_note = -60.0, "放量下跌，资金主动流出"
    elif ratio < 0.75 and recent > 0:
        vr_score, vr_note = -15.0, "缩量上涨，上行动能不足"
    elif ratio < 0.75 and recent < 0:
        vr_score, vr_note = 15.0, "缩量下跌，抛压有限"
    else:
        vr_score, vr_note = 0.0, "量能平稳"
    result.metrics.append(Metric(
        key="volume_ratio", label="量比(5/20日)", value=ratio,
        display=f"{ratio:.2f}", score=vr_score, note=vr_note))

    # ── OBV 趋势：资金累计方向 ──
    obv_series = ind.obv(frame)
    obv_ma = ind.sma(obv_series, 20)
    if len(obv_ma.dropna()) > 20:
        obv_current = float(obv_series.iloc[-1])
        obv_avg = float(obv_ma.iloc[-1])
        obv_slope = float(obv_series.iloc[-1] - obv_series.iloc[-21]) if len(obv_series) > 21 else 0.0
        # 归一化：OBV 变化相对其自身波动
        obv_std = float(obv_series.diff().tail(60).std()) or 1.0
        normalized = obv_slope / (obv_std * np.sqrt(20)) if obv_std > 0 else 0.0
        obv_score = ind.clamp(normalized * 30)
        if obv_current > obv_avg and obv_score > 0:
            obv_note = "OBV 站上均线且上行，资金持续流入"
        elif obv_current < obv_avg and obv_score < 0:
            obv_note = "OBV 跌破均线且下行，资金持续流出"
        else:
            obv_note = "OBV 方向不明"
        result.metrics.append(Metric(
            key="obv", label="OBV 能量潮", value=normalized,
            display=f"{normalized:+.2f}σ", score=obv_score, note=obv_note))

    # ── 期权 PCR：情绪代理 ──
    options = quote.options or {}
    pcr = options.get("pcr")
    if pcr:
        # PCR<0.7 过度乐观（反向警示），>1.2 过度悲观（反向机会）
        if pcr < 0.65:
            pcr_score, pcr_note = -35.0, "看涨情绪过热，警惕反转"
        elif pcr > 1.3:
            pcr_score, pcr_note = 30.0, "看跌情绪浓厚，可能存在反向机会"
        else:
            pcr_score, pcr_note = ind.ramp(pcr, 0.9, 1.1) * 0.25, "期权情绪中性"
        result.metrics.append(Metric(
            key="pcr", label="期权 PCR", value=pcr,
            display=f"{pcr:.2f}", score=pcr_score, note=pcr_note))
    else:
        result.warnings.append("无期权数据（ETF 或流动性不足）")

    # ── 价量配合：上涨日 vs 下跌日成交量 ──
    returns = close.pct_change()
    up_volume = float(volume[returns > 0].tail(20).sum())
    down_volume = float(volume[returns < 0].tail(20).sum())
    if up_volume + down_volume > 0:
        up_share = up_volume / (up_volume + down_volume)
        pv_score = ind.ramp(up_share, 0.5, 0.70)
        result.metrics.append(Metric(
            key="price_volume", label="涨跌量能比", value=up_share,
            display=f"上涨日占 {up_share * 100:.0f}%", score=pv_score,
            note="资金偏向上涨日" if up_share > 0.55 else
                 ("资金偏向下跌日" if up_share < 0.45 else "涨跌量能均衡")))

    # ── 20 日资金净流入估算：带方向的成交额（美元） ──
    turnover = (close * volume).tail(20)
    signed = (np.sign(returns.tail(20)) * turnover).sum()
    total_turnover = float(turnover.sum())
    if total_turnover > 0:
        flow_ratio = float(signed) / total_turnover
        flow_score = ind.clamp(flow_ratio * 100)
        result.metrics.append(Metric(
            key="net_flow", label="20日资金流向", value=float(signed),
            display=_money(signed), score=flow_score,
            note="资金净流入" if flow_ratio > 0.05 else
                 ("资金净流出" if flow_ratio < -0.05 else "资金进出基本均衡")))

    weights = {"volume_ratio": 0.25, "obv": 0.25, "pcr": 0.15,
               "price_volume": 0.20, "net_flow": 0.15}
    total_weight = sum(weights.get(m.key, 0) for m in result.metrics)
    total = (sum(m.score * weights.get(m.key, 0) for m in result.metrics) / total_weight
             if total_weight > 0 else 0.0)
    result.score = round(ind.clamp(total), 1)
    result.stance = stance_of(result.score)

    if result.score >= 25:
        result.summary = "资金面偏强，量价配合良好，有增量资金介入。"
    elif result.score <= -25:
        result.summary = "资金面偏弱，量价背离，存在资金流出压力。"
    else:
        result.summary = "资金面中性，未见明显异动。"
    return result
