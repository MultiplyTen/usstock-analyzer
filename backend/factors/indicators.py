"""技术指标工具函数。全部只用已收盘数据，无未来函数。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, length: int) -> pd.Series:
    """简单移动平均。

    min_periods 严格要求满 length 根：否则「250日均线」可能只由 125 根算出，
    会被误当成 250 日均线使用。样本不足时返回 NaN，由调用方判断。
    """
    return series.rolling(length, min_periods=length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    # 不把 avg_loss=0 替换成 NaN：那样纯上涨会退化成 50。
    # 除零在 pandas 中得到 inf（→RSI=100）与 NaN（0/0 横盘 → 回落 50），语义正确。
    strength = avg_gain / avg_loss
    return (100 - 100 / (1 + strength)).fillna(50)


def atr(frame: pd.DataFrame, length: int = 14) -> pd.Series:
    high, low, close = frame["high"], frame["low"], frame["close"]
    previous = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous).abs(),
        (low - previous).abs(),
    ], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()


def adx(frame: pd.DataFrame, length: int = 14) -> pd.Series:
    """平均趋向指数，衡量趋势强度（与方向无关）。"""
    high, low = frame["high"], frame["low"]
    up = high.diff()
    down = -low.diff()
    plus = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=frame.index)
    minus = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=frame.index)
    true_range = atr(frame, 1)
    atr_smooth = true_range.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    plus_di = 100 * plus.ewm(alpha=1 / length, adjust=False).mean() / atr_smooth.replace(0, np.nan)
    minus_di = 100 * minus.ewm(alpha=1 / length, adjust=False).mean() / atr_smooth.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()


def obv(frame: pd.DataFrame) -> pd.Series:
    """能量潮：累计量能方向，用于判断资金进出。"""
    direction = np.sign(frame["close"].diff()).fillna(0)
    return (direction * frame["volume"]).cumsum()


def max_drawdown(close: pd.Series) -> float:
    """区间最大回撤（负值，如 -0.25 表示跌 25%）。"""
    if len(close) < 2:
        return 0.0
    peak = close.cummax()
    return float((close / peak - 1).min())


def annualized_volatility(close: pd.Series, periods: int = 252) -> float:
    returns = close.pct_change().dropna()
    if len(returns) < 20:
        return 0.0
    return float(returns.std() * np.sqrt(periods))


def downside_volatility(close: pd.Series, periods: int = 252) -> float:
    """下行波动率，只统计下跌部分。"""
    returns = close.pct_change().dropna()
    negative = returns[returns < 0]
    if len(negative) < 10:
        return 0.0
    return float(np.sqrt((negative ** 2).mean()) * np.sqrt(periods))


def sharpe(close: pd.Series, risk_free: float = 0.04, periods: int = 252) -> float:
    returns = close.pct_change().dropna()
    if len(returns) < 30:
        return 0.0
    excess = returns.mean() * periods - risk_free
    vol = returns.std() * np.sqrt(periods)
    return float(excess / vol) if vol > 0 else 0.0


def beta(asset: pd.Series, benchmark: pd.Series, periods: int = 252) -> float:
    """相对基准的 Beta。基准通常用 SPY。"""
    asset_ret = asset.pct_change().dropna()
    bench_ret = benchmark.pct_change().dropna()
    joined = pd.concat([asset_ret, bench_ret], axis=1, join="inner").tail(periods)
    if len(joined) < 60:
        return 1.0
    covariance = joined.iloc[:, 0].cov(joined.iloc[:, 1])
    variance = joined.iloc[:, 1].var()
    return float(covariance / variance) if variance > 0 else 1.0


def relative_strength(asset: pd.Series, benchmark: pd.Series, length: int = 60) -> float:
    """相对强弱：标的涨幅减基准涨幅（正数表示跑赢）。"""
    window = min(length, len(asset) - 1, len(benchmark) - 1)
    if window < 5:
        return 0.0
    asset_ret = float(asset.iloc[-1] / asset.iloc[-window - 1] - 1)
    bench_ret = float(benchmark.iloc[-1] / benchmark.iloc[-window - 1] - 1)
    return asset_ret - bench_ret


def percentile_rank(series: pd.Series, value: float) -> float:
    """value 在 series 中的分位（0~1）。"""
    clean = series.dropna()
    if clean.empty:
        return 0.5
    return float((clean <= value).mean())


def scale(value: float, low: float, high: float, clip: float = 100.0) -> float:
    """线性映射到 -clip~clip。low→-clip, high→+clip，中点→0。

    注意：要求 low < high。若需要「中性点为 0」而非「中点为 0」，
    用 ramp()。
    """
    if high == low:
        return 0.0
    ratio = (value - low) / (high - low) * 2 - 1
    return float(np.clip(ratio, -1, 1) * clip)


def ramp(value: float, neutral: float, extreme: float, clip: float = 100.0) -> float:
    """以 neutral 为零点、extreme 为满分的单向映射。

    约定：**extreme 一律代表「满分方向」**，即 extreme 处恒为 +clip，
    与 extreme 在 neutral 的哪一侧无关。neutral 处为 0，镜像侧为 -clip。

    因此调用方必须保证 extreme 指向「有利」的一侧；若 extreme 是不利值
    （如 VIX 30、PE 溢价 1.7 倍），需在结果前加负号，或直接把 extreme
    写在有利一侧（如低波动用 ramp(vol, 0.30, 0.15)）。

    用于 RSI 这类「中性点不在区间中点」的指标。
    """
    if extreme == neutral:
        return 0.0
    ratio = (value - neutral) / (extreme - neutral)
    return float(np.clip(ratio, -1, 1) * clip)


def clamp(value: float, low: float = -100.0, high: float = 100.0) -> float:
    return float(np.clip(value, low, high))
