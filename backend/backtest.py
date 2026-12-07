"""回测验证：给每个信号算出历史胜率，让结论可证伪。

这是与 WaveDesk 的核心区别 —— 它给目标位却不说胜率，
这里对每个维度信号和综合评分做历史回测：
「历史上出现同样信号时，后续 N 日涨跌分布如何？」

严格无未来函数：t 时刻的信号只用 t 时刻已收盘的数据，
收益从 t+1 开始计算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import indicators as ind


def _forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    """未来 horizon 日收益率，起点为 t+1（避免用到 t 日收盘后的信息）。"""
    return close.shift(-horizon) / close - 1


def signal_stats(close: pd.Series, signal: pd.Series, horizon: int) -> dict | None:
    """给定 0/1 信号序列，统计触发后的未来收益分布。

    signal 为 True 表示该日触发买入信号。
    """
    forward = _forward_returns(close, horizon)
    mask = signal.fillna(False) & forward.notna()
    hits = forward[mask]
    if len(hits) < 8:          # 样本太少不做统计
        return None
    wins = hits[hits > 0]
    losses = hits[hits <= 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    return {
        "horizon": horizon,
        "samples": int(len(hits)),
        "win_rate": float((hits > 0).mean()),
        "avg_return": float(hits.mean()),
        "median_return": float(hits.median()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": (avg_win / abs(avg_loss)) if avg_loss < 0 else None,
        "best": float(hits.max()),
        "worst": float(hits.min()),
        # 与无条件持有对比：信号是否真的增加了价值
        "baseline_return": float(forward.dropna().mean()),
        "edge": float(hits.mean() - forward.dropna().mean()),
    }


def technical_signal(frame: pd.DataFrame) -> pd.Series:
    """技术面信号：多头排列 + 动量为正。"""
    close = frame["close"]
    ma20, ma50, ma200 = ind.sma(close, 20), ind.sma(close, 50), ind.sma(close, 200)
    trend = (close > ma20) & (ma20 > ma50) & (ma50 > ma200)
    momentum = ind.rsi(close, 14).between(50, 75)
    return trend & momentum


def trend_follow_signal(frame: pd.DataFrame) -> pd.Series:
    """纯趋势信号：价格站上 200 日均线。"""
    close = frame["close"]
    return close > ind.sma(close, 200)


def mean_reversion_signal(frame: pd.DataFrame) -> pd.Series:
    """超跌反弹信号：RSI 低于 30。"""
    return ind.rsi(frame["close"], 14) < 30


def breakout_signal(frame: pd.DataFrame, length: int = 60) -> pd.Series:
    """突破信号：创 N 日新高。"""
    close = frame["close"]
    return close >= close.rolling(length, min_periods=length // 2).max()


def low_vol_signal(frame: pd.DataFrame) -> pd.Series:
    """低波动信号：20 日波动率低于历史中位数。"""
    returns = frame["close"].pct_change()
    vol = returns.rolling(20, min_periods=10).std()
    median = vol.rolling(252, min_periods=60).median()
    return vol < median


def backtest_symbol(frame: pd.DataFrame, horizons=(5, 20, 60),
                    lookback_years: int = 5) -> dict:
    """对单个标的跑全部信号的历史统计。"""
    if len(frame) < 300:
        return {}
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=lookback_years)
    sample = frame[frame.index >= cutoff]
    if len(sample) < 250:
        sample = frame

    close = sample["close"]
    signals = {
        "technical": ("技术面共振", technical_signal(sample)),
        "trend": ("站上200日线", trend_follow_signal(sample)),
        "reversion": ("RSI超卖", mean_reversion_signal(sample)),
        "breakout": ("60日新高", breakout_signal(sample)),
        "low_vol": ("低波动", low_vol_signal(sample)),
    }

    out = {}
    for key, (label, series) in signals.items():
        by_horizon = {}
        for horizon in horizons:
            stats = signal_stats(close, series, horizon)
            if stats:
                by_horizon[str(horizon)] = stats
        if by_horizon:
            out[key] = {"label": label, "horizons": by_horizon}
    return out


def composite_backtest(frame: pd.DataFrame, weights: dict, horizons=(5, 20, 60),
                       lookback_years: int = 5) -> dict:
    """综合评分分档回测：把历史按技术+风险打分分档，看各档后续收益。

    用可历史计算的子集（技术面与风险）做滚动打分，
    避免用当前基本面快照去回测历史（那会产生前视偏差）。
    """
    if len(frame) < 400:
        return {}
    close = frame["close"]

    # 滚动计算各项技术/风险分（全部只用历史数据）
    ma20, ma50, ma200 = ind.sma(close, 20), ind.sma(close, 50), ind.sma(close, 200)
    trend_score = ((close > ma20).astype(float) + (ma20 > ma50).astype(float)
                   + (ma50 > ma200).astype(float) - 1.5) / 1.5 * 100
    rsi_value = ind.rsi(close, 14)
    momentum_score = pd.Series(0.0, index=close.index)
    momentum_score[rsi_value >= 50] = (rsi_value[rsi_value >= 50] - 50) / 22 * 100
    momentum_score[rsi_value < 50] = -(50 - rsi_value[rsi_value < 50]) / 20 * 100
    momentum_score[rsi_value > 75] = -45.0
    momentum_score[rsi_value < 30] = 30.0
    momentum_score = momentum_score.clip(-100, 100)

    returns = close.pct_change()
    vol = returns.rolling(20, min_periods=10).std() * np.sqrt(252)
    vol_rank = vol.rolling(252, min_periods=60).rank(pct=True)
    risk_score = ((0.5 - vol_rank) * 2 * 100).clip(-100, 100)

    tech_weight = weights.get("technical", 1.0)
    risk_weight = weights.get("risk", 1.0)
    total_weight = tech_weight + risk_weight
    if total_weight <= 0:
        return {}
    composite = (trend_score * 0.45 + momentum_score * 0.55) * 0.7 * tech_weight \
        + risk_score * 0.3 * risk_weight
    composite = composite / total_weight

    cutoff = pd.Timestamp.now() - pd.DateOffset(years=lookback_years)
    mask = close.index >= cutoff
    composite, close = composite[mask], close[mask]

    buckets = {"强势(>30)": composite > 30, "偏强(10~30)": composite.between(10, 30),
               "中性(-10~10)": composite.between(-10, 10),
               "偏弱(-30~-10)": composite.between(-30, -10),
               "弱势(<-30)": composite < -30}
    out = {}
    for label, series in buckets.items():
        by_horizon = {}
        for horizon in horizons:
            stats = signal_stats(close, series, horizon)
            if stats:
                by_horizon[str(horizon)] = stats
        if by_horizon:
            out[label] = by_horizon
    return out
