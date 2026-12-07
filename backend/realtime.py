"""实时跟踪：日内行情 + 市场状态 + 盘中位置分析。

与主分析（基于已收盘日线）的区别：
这里看的是**未收盘的当前状态**，因此不存在「未来函数」问题，
但也意味着指标会随盘中价格波动而变化，不可用于历史回测。

重要约束：美股交易时段为美东 09:30-16:00（冬令时对应北京时间 22:30-05:00）。
休市时返回最近一个交易时段的收盘数据，并明确标注状态。
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, time as dtime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from .factors import indicators as ind

NY = ZoneInfo("America/New_York")
BJ = ZoneInfo("Asia/Shanghai")

# 默认跟踪标的：闪迪 + 费城半导体（指数 + 两个可交易 ETF）
DEFAULT_SYMBOLS = [
    ("SNDK", "闪迪", "SanDisk"),
    ("^SOX", "费城半导体指数", "PHLX Semiconductor"),
    ("SMH", "VanEck半导体ETF", "VanEck Semiconductor"),
    ("SOXX", "iShares半导体ETF", "iShares Semiconductor"),
]

BENCHMARK = "^SOX"

# 日内缓存：避免自动刷新打爆上游
_CACHE: dict = {}
_LOCK = threading.Lock()
TTL_SECONDS = 45


def now_et() -> datetime:
    return datetime.now(timezone.utc).astimezone(NY)


def market_status(reference: datetime | None = None) -> dict:
    """判定美股市场状态。

    只做时段判定，节假日由数据侧交叉验证（见 enrich_status）。
    """
    moment = reference or now_et()
    weekday = moment.weekday()
    clock = moment.time()

    if weekday >= 5:
        return {"state": "closed", "label": "周末休市", "is_open": False,
                "note": "周末不开盘，显示最近交易日数据"}
    if dtime(4, 0) <= clock < dtime(9, 30):
        return {"state": "pre", "label": "盘前", "is_open": False,
                "note": "盘前时段，成交量稀薄，价格可能跳空"}
    if dtime(9, 30) <= clock < dtime(16, 0):
        return {"state": "open", "label": "盘中", "is_open": True,
                "note": "正常交易时段"}
    if dtime(16, 0) <= clock < dtime(20, 0):
        return {"state": "after", "label": "盘后", "is_open": False,
                "note": "盘后时段，流动性差"}
    return {"state": "closed", "label": "休市", "is_open": False,
            "note": "非交易时段，显示最近交易日数据"}


def enrich_status(status: dict, last_bar_time) -> dict:
    """用实际数据交叉验证：若判定为盘中但当日无数据，则为节假日。"""
    if status["state"] != "open" or last_bar_time is None:
        return status
    today = now_et().date()
    bar_date = last_bar_time.astimezone(NY).date() if last_bar_time.tzinfo else last_bar_time.date()
    if bar_date < today:
        return {"state": "holiday", "label": "节假日休市", "is_open": False,
                "note": f"今日无成交数据（最近数据为 {bar_date}），应为节假日"}
    return status


def _cache_get(key):
    with _LOCK:
        entry = _CACHE.get(key)
        if not entry:
            return None
        value, stamp = entry
        if time.monotonic() - stamp > TTL_SECONDS:
            _CACHE.pop(key, None)
            return None
        return value


def _cache_set(key, value):
    with _LOCK:
        _CACHE[key] = (value, time.monotonic())


def clear_cache():
    with _LOCK:
        _CACHE.clear()


def _clean_intraday(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.columns = ["open", "high", "low", "close", "volume"]
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[out["close"] > 0]
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    out.index = out.index.tz_convert(NY)
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_intraday(symbol: str, interval: str = "5m", period: str = "5d") -> pd.DataFrame:
    """取日内K线。带短缓存，避免自动刷新触发限流。"""
    key = (symbol, interval, period)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    try:
        frame = _clean_intraday(
            yf.Ticker(symbol).history(period=period, interval=interval,
                                      auto_adjust=True, prepost=True))
    except Exception:
        frame = pd.DataFrame()
    _cache_set(key, frame)
    return frame


def fetch_daily(symbol: str, period: str = "1y") -> pd.DataFrame:
    """取日线用于计算均线与 RSI（趋势位置参照）。"""
    key = (symbol, "1d", period)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    try:
        raw = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
        out = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        out.columns = ["open", "high", "low", "close", "volume"]
        out = out.dropna(subset=["close"])
        if out.index.tz is not None:
            out.index = out.index.tz_convert(NY).tz_localize(None)
        out.index = pd.to_datetime(out.index.date)
        out = out[~out.index.duplicated(keep="last")].sort_index()
    except Exception:
        out = pd.DataFrame()
    _cache_set(key, out)
    return out


def _last_session(frame: pd.DataFrame) -> pd.DataFrame:
    """取最后一个交易时段的全部日内K线。"""
    if frame.empty:
        return frame
    dates = pd.Index(frame.index.date)
    last_date = dates[-1]
    return frame[dates == last_date]


def snapshot(symbol: str, name: str, english: str,
             benchmark_intraday: pd.DataFrame | None = None) -> dict:
    """单个标的的实时快照。"""
    status = market_status()
    intraday = fetch_intraday(symbol, "5m", "5d")
    session = _last_session(intraday)

    if session.empty:
        return {"symbol": symbol, "name": name, "english": english,
                "error": "无日内数据", "status": status}

    last_bar = session.index[-1]
    status = enrich_status(status, last_bar)

    price = float(session["close"].iloc[-1])
    day_open = float(session["open"].iloc[0])
    day_high = float(session["high"].max())
    day_low = float(session["low"].min())
    session_volume = float(session["volume"].sum())

    # 昨收：优先用日线（已收盘），否则用前一交易时段末值
    daily = fetch_daily(symbol)
    prev_close = None
    session_date = last_bar.date()
    if not daily.empty and len(daily) > 1:
        # 注意：Timestamp 与 date 直接比较恒为 False，必须先归一化为 date
        last_daily_date = daily.index[-1].date()
        if last_daily_date == session_date:
            prev_close = float(daily["close"].iloc[-2])
        elif last_daily_date < session_date:
            # 日线还没包含本时段（盘前/盘中），末值即昨收
            prev_close = float(daily["close"].iloc[-1])
    if prev_close is None and len(intraday) > len(session):
        earlier = intraday[pd.Index(intraday.index.date) != session_date]
        if not earlier.empty:
            prev_close = float(earlier["close"].iloc[-1])
    # 极端情况：昨收与现价相同说明取错了（指数盘前无数据时会走到这里）
    if prev_close is not None and abs(prev_close - price) < 1e-9 and len(daily) > 2:
        prev_close = float(daily["close"].iloc[-2])

    change = (price - prev_close) if prev_close else (price - day_open)
    change_pct = (change / prev_close * 100) if prev_close else (change / day_open * 100)

    # 日内区间位置
    span = day_high - day_low
    position = (price - day_low) / span * 100 if span > 0 else 50.0

    # 趋势位置：现价 vs 日线均线
    trend = {}
    if not daily.empty:
        close = daily["close"]
        for length in (5, 20, 60):
            ma = ind.sma(close, length)
            if not pd.isna(ma.iloc[-1]):
                trend[f"ma{length}"] = round(float(ma.iloc[-1]), 2)
                trend[f"vs_ma{length}"] = round((price / float(ma.iloc[-1]) - 1) * 100, 2)
        if len(close) > 20:
            trend["rsi14"] = round(float(ind.rsi(close, 14).iloc[-1]), 1)

    # 相对费半的日内强弱
    relative = None
    if benchmark_intraday is not None and symbol != BENCHMARK:
        bench_session = _last_session(benchmark_intraday)
        if not bench_session.empty:
            own_ret = price / day_open - 1
            bench_ret = float(bench_session["close"].iloc[-1]) / float(bench_session["open"].iloc[0]) - 1
            relative = round((own_ret - bench_ret) * 100, 2)

    # 分时序列（供前端绘图）
    series = {
        "times": [t.strftime("%H:%M") for t in session.index],
        "close": [round(float(v), 2) for v in session["close"]],
        "volume": [float(v) for v in session["volume"]],
        "prev_close": round(prev_close, 2) if prev_close else None,
    }

    minutes_since = (now_et() - last_bar).total_seconds() / 60

    # 数据新鲜度：盘中/盘前若末根过旧，说明该标的本时段无成交（指数盘前不交易）
    stale = False
    stale_note = ""
    if status["is_open"] and minutes_since > 20:
        stale = True
        stale_note = (f"末根数据为 {minutes_since:.0f} 分钟前，本时段该标的无可用成交"
                      "（指数盘前/盘中可能不更新）")
    elif status["state"] == "pre" and minutes_since > 20:
        stale = True
        stale_note = f"盘前时段无成交数据，显示 {last_bar.strftime('%m-%d %H:%M')} 的收盘状态"
    elif minutes_since > 60 * 24:
        stale = True
        stale_note = f"数据来自 {last_bar.strftime('%m-%d %H:%M')}，非当前时段"

    return {
        "symbol": symbol, "name": name, "english": english,
        "is_index": symbol.startswith("^"),
        "error": "",
        "status": status,
        "stale": stale,
        "stale_note": stale_note,
        "price": round(price, 2),
        "prev_close": round(prev_close, 2) if prev_close else None,
        "change": round(change, 2),
        "change_pct": round(change_pct, 2),
        "day_open": round(day_open, 2),
        "day_high": round(day_high, 2),
        "day_low": round(day_low, 2),
        "range_position": round(position, 1),
        "session_volume": session_volume,
        "volume_note": "盘前/盘后成交量可能为 0 或极低" if session_volume == 0 else "",
        "bars": len(session),
        "last_bar_time": last_bar.strftime("%Y-%m-%d %H:%M"),
        "minutes_since_last_bar": round(minutes_since, 0),
        "trend": trend,
        "relative_intraday": relative,
        "series": series,
    }


def track(symbols=None) -> dict:
    """跟踪多个标的。"""
    targets = symbols or DEFAULT_SYMBOLS
    benchmark = fetch_intraday(BENCHMARK, "5m", "5d")
    moment = now_et()
    results = [snapshot(s, n, e, benchmark) for s, n, e in targets]
    return {
        "generated_at": moment.isoformat(timespec="seconds"),
        "generated_at_bj": moment.astimezone(BJ).strftime("%Y-%m-%d %H:%M"),
        "market": market_status(),
        "benchmark": BENCHMARK,
        "ttl_seconds": TTL_SECONDS,
        "results": results,
    }


def trading_snapshot(symbols=None) -> dict:
    """做T分析：VWAP + 关键位 + 量能 + 分行情历史统计。"""
    from . import trading

    targets = symbols or DEFAULT_SYMBOLS
    status = market_status()
    moment = now_et()
    results = []
    for symbol, name, english in targets:
        intraday = fetch_intraday(symbol, "5m", "5d")
        session = _last_session(intraday)
        dates = pd.Index(intraday.index.date) if not intraday.empty else pd.Index([])
        prev_session = None
        if len(dates):
            unique = dates.unique()
            if len(unique) > 1:
                prev_session = intraday[dates == unique[-2]]
        daily = fetch_daily(symbol, "1y")
        prev_daily = daily.iloc[:-1] if len(daily) > 1 else daily

        # 分行情回测（用 60 日 5m 数据，只算一次并缓存）
        key = ("bt", symbol)
        backtest = _cache_get(key)
        if backtest is None:
            wide = fetch_intraday(symbol, "5m", "60d")
            backtest = trading.regime_backtest(wide, band=2.0, horizon=6) or {}
            _cache_set(key, backtest)

        result = trading.analyze(symbol, session, prev_session, prev_daily,
                                 status["state"], backtest)
        result["name"] = name
        result["english"] = english
        result["is_index"] = symbol.startswith("^")
        results.append(result)

    return {
        "generated_at": moment.isoformat(timespec="seconds"),
        "generated_at_bj": moment.astimezone(BJ).strftime("%Y-%m-%d %H:%M"),
        "market": status,
        "results": results,
    }
