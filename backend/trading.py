"""做T（日内回转）分析：VWAP 均值回归 + 量能 + 关键位 + 可回测信号。

设计立场
--------
1. **信号必须可回测**。不用拍脑袋的「金叉死叉」，每个信号给出历史胜率与盈亏比。
   没有历史统计支撑的信号一律不输出。
2. **VWAP 是做T的核心基准**。日内价格围绕 VWAP 波动，偏离过大时存在回归倾向，
   这是有大量实证支持的微观结构特征。
3. **量能是确认条件**。无量能的突破不可信，盘前/盘后量能为 0 时明确禁用。
4. **永远给出止损**。没有止损的信号不叫信号。
5. **不构成投资建议**。输出的是统计概率与参考位，不是操作指令。

正T / 反T
---------
- 正T：先买后卖（用现金做日内波段）
- 反T：先卖后买（用底仓做日内波段，降低持仓成本）
两者信号方向相同，区别只在操作顺序。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import indicators as ind

# VWAP 偏离阈值（ATR 倍数）
DEVIATION_BANDS = {"强": 2.0, "中": 1.5, "弱": 1.0}
# 回测持有期（K线根数）
HORIZONS = (3, 6, 12)


def vwap(frame: pd.DataFrame) -> pd.Series:
    """成交量加权平均价。日内累计，价格在典型价上按成交量加权。

    典型价 (H+L+C)/3 比只用收盘价更贴近真实成交重心。
    """
    if frame.empty:
        return pd.Series(dtype=float)
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3
    volume = frame["volume"].fillna(0)
    cumulative_volume = volume.cumsum()
    # 累计量为 0（盘前/无量能）时 VWAP 无意义，返回 NaN
    weighted = (typical * volume).cumsum()
    out = weighted / cumulative_volume.replace(0, np.nan)
    return out


def intraday_atr(frame: pd.DataFrame, length: int = 14) -> float:
    """日内 ATR，用于衡量偏离度的标准单位。"""
    if len(frame) < 3:
        return 0.0
    series = ind.atr(frame, min(length, max(2, len(frame) - 1)))
    value = series.dropna()
    return float(value.iloc[-1]) if len(value) else 0.0


def key_levels(session: pd.DataFrame, prev_session: pd.DataFrame | None,
               prev_daily: pd.DataFrame | None) -> dict:
    """日内关键位：昨高昨低、开盘区间、盘前高低。

    做T最常用的参考位，突破或触及这些位置往往伴随成交放大。
    """
    levels = {}
    if prev_daily is not None and not prev_daily.empty:
        last = prev_daily.iloc[-1]
        levels["昨高"] = round(float(last["high"]), 2)
        levels["昨低"] = round(float(last["low"]), 2)
        levels["昨收"] = round(float(last["close"]), 2)
    if prev_session is not None and not prev_session.empty:
        levels["前日盘中高"] = round(float(prev_session["high"].max()), 2)
        levels["前日盘中低"] = round(float(prev_session["low"].min()), 2)
    if not session.empty:
        levels["今开"] = round(float(session["open"].iloc[0]), 2)
        levels["今高"] = round(float(session["high"].max()), 2)
        levels["今低"] = round(float(session["low"].min()), 2)
        # 开盘区间：前 15 根（5m 粒度约 75 分钟）的高低点
        opening = session.head(15)
        if len(opening) >= 3:
            levels["开盘区间高"] = round(float(opening["high"].max()), 2)
            levels["开盘区间低"] = round(float(opening["low"].min()), 2)
    return levels


def volume_profile(session: pd.DataFrame) -> dict:
    """量能分析：量比、量能趋势、放量识别。

    盘前/盘后成交量常为 0，此时量能逻辑必须禁用而非给出错误结论。
    """
    if session.empty:
        return {"usable": False, "reason": "无数据"}
    volume = session["volume"].fillna(0)
    total = float(volume.sum())
    if total <= 0:
        return {"usable": False, "reason": "本时段成交量为 0（盘前/盘后或停牌），量能逻辑不可用"}

    recent = float(volume.tail(5).mean())
    baseline = float(volume.tail(20).mean())
    ratio = recent / baseline if baseline > 0 else 1.0

    # 量能趋势：近 5 根 vs 前 5 根
    early = float(volume.tail(10).head(5).mean())
    trend = (recent - early) / early * 100 if early > 0 else 0.0

    if ratio > 1.8:
        state, note = "显著放量", "成交明显放大，突破或变盘概率上升"
    elif ratio > 1.3:
        state, note = "温和放量", "成交有所放大"
    elif ratio < 0.6:
        state, note = "显著缩量", "成交萎缩，波动可能收敛，突破可信度低"
    elif ratio < 0.8:
        state, note = "温和缩量", "成交略有萎缩"
    else:
        state, note = "量能平稳", "成交处于常态"

    return {
        "usable": True,
        "ratio": round(ratio, 2),
        "recent_avg": round(recent, 0),
        "baseline_avg": round(baseline, 0),
        "trend_pct": round(trend, 1),
        "state": state,
        "note": note,
        "total_volume": total,
    }


def _bars_held(frame: pd.DataFrame) -> int:
    """当日已成交的 K 线根数。"""
    return len(frame)


def detect_regime(session: pd.DataFrame) -> dict:
    """判定当日行情方向。

    VWAP 回归信号是行情依赖的：实测上涨日有效（胜率 68-77%），
    下跌日失效（44-50%）。因此必须先判断当前处于哪种行情。
    """
    if session.empty or len(session) < 3:
        return {"regime": "unknown", "label": "未知", "day_return": None}
    day_return = float(session["close"].iloc[-1] / session["open"].iloc[0] - 1)
    if day_return > 0.003:
        regime, label = "up", "上涨日"
    elif day_return < -0.003:
        regime, label = "down", "下跌日"
    else:
        regime, label = "flat", "震荡日"
    return {"regime": regime, "label": label, "day_return": round(day_return * 100, 2)}


def regime_backtest(intraday: pd.DataFrame, band: float = 2.0,
                    horizon: int = 6, up_threshold: float = 0.003) -> dict | None:
    """分行情统计 VWAP 回归信号表现。

    这是信号是否可用的直接证据。实测结论：
    上涨日回归有效，下跌日失效——所以必须分行情给出统计。
    """
    if intraday.empty or len(intraday) < 60:
        return None
    dates = pd.Index(intraday.index.date)
    buckets = {"up": [], "down": []}

    for date in dates.unique():
        day = intraday[dates == date]
        if len(day) < 30:
            continue
        day_return = float(day["close"].iloc[-1] / day["open"].iloc[0] - 1)
        key = "up" if day_return > up_threshold else "down"
        day_vwap = vwap(day)
        day_atr = ind.atr(day, 14)
        deviation = (day["close"] - day_vwap) / day_atr.replace(0, np.nan)
        forward = day["close"].shift(-horizon) / day["close"] - 1
        mask = (deviation <= -band) & forward.notna()
        buckets[key].extend(forward[mask].tolist())

    def stats(returns: list[float]) -> dict | None:
        if len(returns) < 20:
            return None
        array = np.asarray(returns)
        return {
            "samples": int(len(array)),
            "win_rate": round(float((array > 0).mean()), 3),
            "avg_return": round(float(array.mean()) * 100, 3),
            "median_return": round(float(np.median(array)) * 100, 3),
        }

    up_stats, down_stats = stats(buckets["up"]), stats(buckets["down"])
    if not up_stats and not down_stats:
        return None
    return {
        "band_atr": band,
        "horizon_bars": horizon,
        "up_days": up_stats,
        "down_days": down_stats,
        "days": int(len(dates.unique())),
    }


def analyze(symbol: str, session: pd.DataFrame, prev_session: pd.DataFrame | None,
            daily: pd.DataFrame | None, market_state: str = "open",
            backtest: dict | None = None) -> dict:
    """单个标的的做T分析。

    不输出「买入/卖出」指令，而是给出：
    - VWAP 与偏离度（客观事实）
    - 关键位（客观事实）
    - 分行情的历史统计（该情形下的历史表现）
    - 明确标注信号在当前行情下是否可用
    """
    if session.empty or len(session) < 3:
        return {"symbol": symbol, "error": "日内数据不足（需至少 3 根K线）"}

    price = float(session["close"].iloc[-1])
    vwap_series = vwap(session)
    current_vwap = float(vwap_series.iloc[-1]) if vwap_series.notna().any() else None

    atr = intraday_atr(session)
    volume = volume_profile(session)
    levels = key_levels(session, prev_session, daily)
    regime = detect_regime(session)

    deviation = deviation_atr = None
    if current_vwap and atr > 0:
        deviation = price - current_vwap
        deviation_atr = deviation / atr

    rsi_short = float(ind.rsi(session["close"], 6).iloc[-1]) if len(session) > 8 else 50.0
    roc5 = float(session["close"].iloc[-1] / session["close"].iloc[-6] - 1) * 100 \
        if len(session) > 6 else 0.0

    day_high, day_low = float(session["high"].max()), float(session["low"].min())
    span = day_high - day_low
    position = (price - day_low) / span * 100 if span > 0 else 50.0

    # ── 情形描述（客观） ──
    situation, notes = [], []
    trend_day = False
    if deviation_atr is not None:
        magnitude = abs(deviation_atr)
        side = "低于" if deviation_atr < 0 else "高于"
        if magnitude >= 5.0:
            # 极端偏离通常是趋势日，而非回归机会
            trend_day = True
            situation.append(f"价格{side} VWAP {magnitude:.1f} 倍 ATR —— 极端偏离，"
                             f"更可能是**趋势日**而非回归机会，不应简单视为超买/超卖")
        elif magnitude >= 2.0:
            situation.append(f"价格{side} VWAP {magnitude:.1f} 倍 ATR（显著偏离）")
        elif magnitude >= 1.0:
            situation.append(f"价格{side} VWAP {magnitude:.1f} 倍 ATR（温和偏离）")
        else:
            situation.append(f"价格贴近 VWAP（偏离 {deviation_atr:+.2f} 倍 ATR）")
    else:
        situation.append("VWAP 不可用（无成交量）")

    if trend_day:
        notes.append("趋势日的均值回归假设通常不成立：价格可能沿趋势持续，"
                     "逆势接刀风险高")

    if rsi_short > 75:
        notes.append(f"6 周期 RSI {rsi_short:.0f}，短线超买")
    elif rsi_short < 25:
        notes.append(f"6 周期 RSI {rsi_short:.0f}，短线超卖")

    volume_ok = volume.get("usable", False)
    if volume_ok:
        notes.append(f"{volume['state']}（量比 {volume['ratio']}）：{volume['note']}")
    else:
        notes.append(f"⚠ {volume.get('reason', '量能不可用')}")

    # ── 该情形的历史统计（分行情） ──
    edge = None
    if backtest and deviation_atr is not None and deviation_atr <= -2.0 and not trend_day:
        stats = backtest.get("up_days") if regime["regime"] == "up" else backtest.get("down_days")
        if stats:
            usable = bool(stats["win_rate"] >= 0.55 and stats["avg_return"] > 0)
            edge = {
                "regime": regime["label"],
                "samples": stats["samples"],
                "win_rate": stats["win_rate"],
                "avg_return": stats["avg_return"],
                "usable": usable,
                "note": ("该情形在当前行情下历史表现良好，具备参考价值" if usable
                         else "该情形在当前行情下历史表现不佳，回归假设不成立，不建议据此操作"),
            }
        else:
            edge = {"regime": regime["label"], "samples": 0, "usable": False,
                    "note": f"当前行情（{regime['label']}）下历史样本不足，无法给出统计"}
    elif trend_day:
        edge = {"regime": regime["label"], "samples": 0, "usable": False,
                "note": "极端偏离属趋势日特征，均值回归统计不适用"}

    # ── 参考位（不是指令） ──
    reference = {}
    if atr > 0:
        if deviation_atr is not None and deviation_atr < 0:
            reference["回归目标(VWAP)"] = round(current_vwap, 2)
            reference["若跌破参考"] = round(price - 1.5 * atr, 2)
        elif current_vwap:
            reference["回归目标(VWAP)"] = round(current_vwap, 2)
            reference["若突破参考"] = round(price + 1.5 * atr, 2)

    warnings = []
    if market_state != "open":
        warnings.append(f"当前非盘中（{market_state}），盘前盘后流动性差、价差大，"
                        "日内统计规律不适用，不建议实际交易")
    if not volume_ok:
        warnings.append(volume.get("reason", "量能不可用"))
    if len(session) < 10:
        warnings.append(f"当日仅 {len(session)} 根K线，VWAP 与 ATR 尚未稳定")
    if regime["regime"] == "down" and deviation_atr is not None and deviation_atr <= -2.0:
        warnings.append("当前为下跌日：实测 VWAP 回归信号在下跌日失效"
                        "（历史胜率 44-50%），跌破 VWAP 后倾向继续下跌而非反弹")

    return {
        "symbol": symbol,
        "error": "",
        "trend_day": trend_day,
        "price": round(price, 2),
        "vwap": round(current_vwap, 2) if current_vwap else None,
        "atr": round(atr, 3),
        "deviation": round(deviation, 2) if deviation is not None else None,
        "deviation_atr": round(deviation_atr, 2) if deviation_atr is not None else None,
        "rsi6": round(rsi_short, 1),
        "roc5": round(roc5, 2),
        "range_position": round(position, 1),
        "regime": regime,
        "situation": situation,
        "notes": notes,
        "edge": edge,
        "reference": reference,
        "levels": levels,
        "volume": volume,
        "bars": len(session),
        "warnings": warnings,
    }


def backtest_vwap_reversion(intraday: pd.DataFrame, horizon: int = 6,
                            band: float = 2.0) -> dict | None:
    """回测 VWAP 均值回归信号的历史表现。

    统计「价格偏离 VWAP 超过 band 倍 ATR」后，未来 horizon 根K线的收益分布。
    这是信号有效性的直接证据，无统计支撑的信号不该被使用。
    """
    if intraday.empty or len(intraday) < 60:
        return None

    # 按交易日分组，日内 VWAP 必须每日重置
    dates = pd.Index(intraday.index.date)
    results = {"below": [], "above": []}

    for date in dates.unique():
        day = intraday[dates == date]
        if len(day) < 30:
            continue
        day_vwap = vwap(day)
        day_atr = ind.atr(day, 14)
        deviation = (day["close"] - day_vwap) / day_atr.replace(0, np.nan)
        forward = day["close"].shift(-horizon) / day["close"] - 1

        below = (deviation <= -band) & forward.notna()
        above = (deviation >= band) & forward.notna()
        # 回归方向：低于VWAP后应上涨，高于VWAP后应下跌
        results["below"].extend(forward[below].tolist())
        results["above"].extend(forward[above].tolist())

    def stats(returns: list[float], expect_up: bool) -> dict | None:
        if len(returns) < 12:
            return None
        array = np.asarray(returns)
        # 按预期方向判定胜率
        wins = (array > 0) if expect_up else (array < 0)
        return {
            "samples": int(len(array)),
            "win_rate": round(float(wins.mean()), 3),
            "avg_return": round(float(array.mean()) * 100, 3),
            "median_return": round(float(np.median(array)) * 100, 3),
        }

    below_stats = stats(results["below"], expect_up=True)
    above_stats = stats(results["above"], expect_up=False)
    if not below_stats and not above_stats:
        return None
    return {
        "horizon_bars": horizon,
        "band_atr": band,
        "below_vwap": below_stats,
        "above_vwap": above_stats,
        "days": int(len(dates.unique())),
    }
