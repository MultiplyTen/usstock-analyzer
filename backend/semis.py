"""半导体 / 存储专项模块：K 线数据 + 走势分析。

为什么单独做：
半导体与存储是强周期板块，驱动逻辑与大盘不同（DRAM/NAND 价格周期、
资本开支周期、AI 算力需求），需要板块内相对比较而非只看大盘。

分组逻辑：
- 存储（memory）：价格周期驱动，弹性最大
- 逻辑/设计（logic）：AI 算力需求驱动
- 设备/代工（equipment）：资本开支驱动，滞后于设计端
- 指数/ETF（index）：板块基准，用于计算相对强弱
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import indicators as ind

# ───────── 标的池 ─────────
# (代码, 中文名, 分组, 英文名)
UNIVERSE = [
    ("SNDK", "闪迪", "存储", "SanDisk"),
    ("MU", "镁光", "存储", "Micron"),
    ("WDC", "西部数据", "存储", "Western Digital"),
    ("STX", "希捷", "存储", "Seagate"),
    ("NVDA", "英伟达", "逻辑芯片", "NVIDIA"),
    ("AMD", "超威", "逻辑芯片", "AMD"),
    ("INTC", "英特尔", "逻辑芯片", "Intel"),
    ("TSM", "台积电", "设备/代工", "TSMC"),
    ("ASML", "阿斯麦", "设备/代工", "ASML"),
    ("^SOX", "费城半导体指数", "指数/ETF", "PHLX Semiconductor"),
    ("SMH", "VanEck半导体ETF", "指数/ETF", "VanEck Semiconductor"),
    ("SOXX", "iShares半导体ETF", "指数/ETF", "iShares Semiconductor"),
]

GROUP_ORDER = ["存储", "逻辑芯片", "设备/代工", "指数/ETF"]

GROUP_NOTE = {
    "存储": "DRAM/NAND 价格周期驱动，弹性最大，周期见顶时回撤也最深",
    "逻辑芯片": "AI 算力需求驱动，与数据中心资本开支高度相关",
    "设备/代工": "资本开支驱动，通常滞后于设计端景气",
    "指数/ETF": "板块基准，用于衡量个股相对板块的强弱",
}

BENCHMARK = "^SOX"
# K 线默认展示根数
DEFAULT_BARS = 120


def is_index(symbol: str) -> bool:
    """指数（^开头）不可交易，无成交量。"""
    return symbol.startswith("^")


def kline(frame: pd.DataFrame, bars: int = DEFAULT_BARS) -> dict:
    """准备 K 线数据：OHLC + 多周期均线 + 成交量。

    返回的 dates 与各序列长度严格对齐，前端可直接按下标取用。
    """
    if frame.empty:
        return {"bars": [], "ma": {}, "volume": []}

    tail = frame.tail(bars)
    dates = [d.strftime("%Y-%m-%d") for d in tail.index]
    out = {
        "dates": dates,
        "bars": [[round(float(r.open), 2), round(float(r.high), 2),
                  round(float(r.low), 2), round(float(r.close), 2)]
                 for r in tail.itertuples()],
        "volume": [float(r.volume) for r in tail.itertuples()],
        "close": [round(float(c), 2) for c in tail["close"]],
    }

    # 均线用完整历史计算后再截取，避免开头缺口
    ma = {}
    for length in (5, 20, 60, 120, 250):
        series = ind.sma(frame["close"], length)
        window = series.tail(bars)
        # 样本不足时为 None，前端需跳过而非画 0
        ma[f"ma{length}"] = [None if pd.isna(v) else round(float(v), 2)
                             for v in window]
    out["ma"] = ma
    out["has_volume"] = bool(tail["volume"].sum() > 0)
    return out


def _swing_levels(frame: pd.DataFrame, lookback: int = 120) -> dict:
    """近期摆动高低点，作为支撑与阻力参考。"""
    window = frame.tail(lookback)
    if window.empty:
        return {}
    highs, lows = [], []
    high_series, low_series = window["high"], window["low"]
    # 前后各 5 根内的局部极值
    for i in range(5, len(window) - 5):
        if high_series.iloc[i] == high_series.iloc[i - 5:i + 6].max():
            highs.append((window.index[i], float(high_series.iloc[i])))
        if low_series.iloc[i] == low_series.iloc[i - 5:i + 6].min():
            lows.append((window.index[i], float(low_series.iloc[i])))
    price = float(frame["close"].iloc[-1])
    # 阻力：高于现价的最近摆动高点；支撑：低于现价的最近摆动低点
    resistance = [p for _, p in highs if p > price]
    support = [p for _, p in lows if p < price]
    return {
        "resistance": round(min(resistance), 2) if resistance else None,
        "support": round(max(support), 2) if support else None,
        "range_high": round(float(window["high"].max()), 2),
        "range_low": round(float(window["low"].min()), 2),
    }


def _trend_structure(close: pd.Series) -> dict:
    """均线排列与趋势阶段判定。"""
    price = float(close.iloc[-1])
    values = {}
    for length in (5, 20, 60, 120, 250):
        series = ind.sma(close, length)
        values[f"ma{length}"] = None if pd.isna(series.iloc[-1]) else float(series.iloc[-1])

    available = [k for k, v in values.items() if v is not None]
    above = sum(1 for k in available if price > values[k])
    total = len(available)

    # 均线多空排列：短期均线依次高于长期
    ordered = [values[k] for k in ("ma5", "ma20", "ma60", "ma120", "ma250")
               if values[k] is not None]
    bullish_stack = all(ordered[i] > ordered[i + 1] for i in range(len(ordered) - 1)) if len(ordered) > 1 else False
    bearish_stack = all(ordered[i] < ordered[i + 1] for i in range(len(ordered) - 1)) if len(ordered) > 1 else False

    if bullish_stack:
        phase, note = "多头排列", "短中长期均线依次向上，趋势完好"
    elif bearish_stack:
        phase, note = "空头排列", "短中长期均线依次向下，下跌趋势中"
    elif above == total and total > 0:
        phase, note = "均线之上", "价格站上全部均线，但均线尚未理顺"
    elif above == 0 and total > 0:
        phase, note = "均线之下", "价格跌破全部均线，弱势明显"
    else:
        phase, note = "均线交织", f"价格位于 {above}/{total} 条均线之上，方向待明确"

    return {
        "price": round(price, 2),
        "ma": {k: (None if v is None else round(v, 2)) for k, v in values.items()},
        "above_count": above,
        "total_ma": total,
        "phase": phase,
        "note": note,
        "insufficient_history": total < 5,
    }


def _relative_strength(close: pd.Series, benchmark: pd.Series) -> dict:
    """相对费城半导体指数的强弱。"""
    out = {}
    for length, label in ((20, "20日"), (60, "60日"), (120, "120日")):
        value = ind.relative_strength(close, benchmark, length)
        out[label] = None if value is None else round(value * 100, 2)
    return out


def analyze(symbol: str, frame: pd.DataFrame, benchmark: pd.Series | None) -> dict:
    """单个标的的完整走势分析。"""
    name, group, english = next(
        ((n, g, e) for s, n, g, e in UNIVERSE if s == symbol),
        (symbol, "其他", symbol))

    if frame.empty or len(frame) < 30:
        return {
            "symbol": symbol, "name": name, "group": group, "english": english,
            "error": "历史数据不足，无法分析",
            "kline": {"bars": [], "ma": {}, "volume": [], "dates": [], "close": []},
        }

    close = frame["close"]
    price = float(close.iloc[-1])
    change = float(close.iloc[-1] / close.iloc[-2] - 1) if len(close) > 1 else 0.0

    structure = _trend_structure(close)
    levels = _swing_levels(frame)
    momentum = {
        "rsi14": round(float(ind.rsi(close, 14).iloc[-1]), 1),
        "roc20": round(float(close.iloc[-1] / close.iloc[-21] - 1) * 100, 2) if len(close) > 21 else None,
        "roc60": round(float(close.iloc[-1] / close.iloc[-61] - 1) * 100, 2) if len(close) > 61 else None,
    }

    volatility = {
        "annualized": round(ind.annualized_volatility(close.tail(252)) * 100, 1),
        "atr_pct": round(float(ind.atr(frame, 14).iloc[-1]) / price * 100, 2),
        "max_drawdown_1y": round(ind.max_drawdown(close.tail(252)) * 100, 1),
    }

    # 量能：指数无成交量
    volume = {}
    if not is_index(symbol) and frame["volume"].sum() > 0:
        vol5 = float(frame["volume"].tail(5).mean())
        vol20 = float(frame["volume"].tail(20).mean())
        volume = {
            "ratio_5_20": round(vol5 / vol20, 2) if vol20 > 0 else None,
            "note": ("放量" if vol5 / vol20 > 1.3 else
                     ("缩量" if vol5 / vol20 < 0.75 else "量能平稳")) if vol20 > 0 else "",
        }
        if volume["ratio_5_20"]:
            volume["note"] += ("，且上涨（资金流入）" if change > 0 else
                               "，且下跌（资金流出）")

    relative = {}
    if benchmark is not None and symbol != BENCHMARK:
        relative = _relative_strength(close, benchmark)

    # ── 综合走势判断（连续评分，避免落入同一档位失去区分度） ──
    signals = []
    components = []

    # 趋势结构：站上均线比例（连续）+ 均线排列形态
    total_ma = structure["total_ma"]
    if total_ma > 0:
        ratio = structure["above_count"] / total_ma
        structure_score = (ratio - 0.5) * 2 * 25
    else:
        structure_score = 0.0
    if structure["phase"] == "多头排列":
        structure_score += 10
        signals.append("均线多头排列，趋势向上")
    elif structure["phase"] == "空头排列":
        structure_score -= 10
        signals.append("均线空头排列，趋势向下")
    else:
        signals.append(f"{structure['phase']}：{structure['note']}")
    components.append(("趋势结构", float(np.clip(structure_score, -35, 35))))

    # 动量：RSI 相对 50 的偏离（连续），超买超卖单独处理
    rsi = momentum["rsi14"]
    if rsi > 75:
        momentum_score = -15.0
        signals.append(f"RSI {rsi:.0f} 超买，短线回调风险")
    elif rsi < 30:
        momentum_score = 12.0
        signals.append(f"RSI {rsi:.0f} 超卖，存在反弹可能")
    else:
        momentum_score = (rsi - 50) / 20 * 15
    components.append(("动量", float(np.clip(momentum_score, -15, 15))))

    # 相对费半强弱（连续）
    rs60 = relative.get("60日") if relative else None
    if rs60 is not None:
        rs_score = float(np.clip(rs60 / 20 * 20, -20, 20))
        if rs60 > 5:
            signals.append(f"60日跑赢费半 {rs60:+.1f}%")
        elif rs60 < -5:
            signals.append(f"60日跑输费半 {rs60:+.1f}%")
        components.append(("相对费半", rs_score))

    # 量能配合（连续）
    vol_ratio = volume.get("ratio_5_20")
    if vol_ratio is not None and vol_ratio > 0:
        deviation = float(np.clip((vol_ratio - 1.0) / 0.6, -1, 1))
        vol_score = deviation * 10 * (1 if change > 0 else -1)
        components.append(("量能", float(np.clip(vol_score, -10, 10))))

    # 波动率惩罚：年化波动过高扣分（连续）
    annual = volatility["annualized"]
    if annual > 0:
        vol_penalty = float(np.clip(-(annual - 35) / 30 * 10, -10, 0))
        components.append(("波动", vol_penalty))

    score = float(np.clip(sum(v for _, v in components), -100, 100))
    if score >= 25:
        verdict = "走势偏强"
    elif score <= -25:
        verdict = "走势偏弱"
    else:
        verdict = "走势震荡"

    return {
        "symbol": symbol, "name": name, "group": group, "english": english,
        "is_index": is_index(symbol),
        "price": round(price, 2),
        "change_pct": round(change * 100, 2),
        "structure": structure,
        "levels": levels,
        "momentum": momentum,
        "volatility": volatility,
        "volume": volume,
        "relative": relative,
        "signals": signals,
        "components": [{"name": n, "score": round(v, 1)} for n, v in components],
        "trend_score": round(score, 1),
        "verdict": verdict,
        "bars_count": len(frame),
        "history_note": ("历史较短（拆分或新上市），长周期均线不可用"
                         if structure["insufficient_history"] else ""),
        "kline": kline(frame),
        "error": "",
    }


def summarize(results: list[dict]) -> dict:
    """板块整体概览：各组平均涨跌、领涨领跌。"""
    valid = [r for r in results if not r.get("error")]
    if not valid:
        return {}
    by_group = {}
    for r in valid:
        entry = by_group.setdefault(r["group"], {"count": 0, "sum_change": 0.0,
                                                 "sum_score": 0.0, "items": []})
        entry["count"] += 1
        entry["sum_change"] += r["change_pct"]
        entry["sum_score"] += r["trend_score"]
        entry["items"].append(r["symbol"])

    groups = []
    for group in GROUP_ORDER:
        entry = by_group.get(group)
        if not entry:
            continue
        groups.append({
            "group": group,
            "note": GROUP_NOTE.get(group, ""),
            "count": entry["count"],
            "avg_change": round(entry["sum_change"] / entry["count"], 2),
            "avg_score": round(entry["sum_score"] / entry["count"], 1),
            "items": entry["items"],
        })

    tradable = [r for r in valid if not r["is_index"]]
    ranked = sorted(tradable, key=lambda r: -r["trend_score"])
    return {
        "groups": groups,
        "leader": ranked[0] if ranked else None,
        "laggard": ranked[-1] if ranked else None,
        "avg_change": round(sum(r["change_pct"] for r in valid) / len(valid), 2),
        "count": len(valid),
    }
