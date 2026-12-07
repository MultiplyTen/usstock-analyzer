"""FastAPI 服务：分析接口 + 静态前端。"""
from __future__ import annotations

import json
import socket
import threading
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .backtest import backtest_symbol, composite_backtest
from .data import ROOT, get_macro, get_quote, load_config, parse_watchlist
from . import realtime
from . import semis
from .scorecard import assign_relative_ranks, build, normalize_weights
from .validation import aggregate_validation, validate_composite

app = FastAPI(title="美股多维分析终端")
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
# 全池排名快照：详情页需要知道自己在池中的位置，但不必重算整个池
_RANKS: dict = {}


def _remember_ranks(cards) -> None:
    with _CACHE_LOCK:
        _RANKS.clear()
        for card in cards:
            if not card.error:
                _RANKS[card.symbol] = (card.rank, card.pool_size, card.percentile,
                                       card.relative_note)


def _config() -> dict:
    return load_config()


def _key(*parts) -> tuple:
    return parts


def _cached(key, builder):
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    value = builder()
    with _CACHE_LOCK:
        _CACHE[key] = value
    return value


def _clear_cache():
    with _CACHE_LOCK:
        _CACHE.clear()


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/api/config")
def api_config():
    config = _config()
    return {
        "watchlist": [{"symbol": s, "note": n} for s, n in parse_watchlist(config)],
        "weights": normalize_weights(config.get("weights") or {}),
        "color_scheme": (config.get("color_scheme") or "cn"),
        "horizons": (config.get("backtest") or {}).get("horizons", [5, 20, 60]),
    }


@app.get("/api/overview")
def api_overview(refresh: bool = False):
    """全池打分卡排序。"""
    config = _config()
    if refresh:
        _clear_cache()
    weights = config.get("weights") or {}
    years = (config.get("data") or {}).get("history_years", 6)
    cache_hours = (config.get("data") or {}).get("cache_hours", 12)

    macro_data = _cached(_key("macro", refresh), lambda: get_macro(years, cache_hours, refresh))
    benchmark = macro_data.get("^GSPC", {}).get("series")
    built = []
    for symbol, note in parse_watchlist(config):
        quote = _cached(_key("quote", symbol, refresh),
                        lambda s=symbol: get_quote(s, years, cache_hours, refresh))
        card = build(quote, macro_data, weights, benchmark)
        card.name = note or card.name
        built.append(card)

    assign_relative_ranks(built)
    _remember_ranks(built)
    built.sort(key=lambda c: (c.error, -c.score))
    cards = [c.to_dict() for c in built]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(cards),
        "cards": cards,
        "macro": [{
            "key": k, "label": v["label"], "note": v["note"],
            "latest": round(v["latest"], 3),
            "change_20d": v["change_20d"],
            "percentile_1y": v["percentile_1y"],
        } for k, v in macro_data.items()],
    }


@app.get("/api/detail/{symbol}")
def api_detail(symbol: str, refresh: bool = False):
    """单标的详情：五维明细 + 信号历史胜率 + 评分有效性。"""
    config = _config()
    symbol = symbol.strip().upper()
    weights = config.get("weights") or {}
    years = (config.get("data") or {}).get("history_years", 6)
    cache_hours = (config.get("data") or {}).get("cache_hours", 12)
    backtest_cfg = config.get("backtest") or {}
    horizons = tuple(backtest_cfg.get("horizons", [5, 20, 60]))
    lookback = backtest_cfg.get("lookback_years", 5)

    quote = get_quote(symbol, years, cache_hours, refresh)
    if quote.error:
        raise HTTPException(404, quote.error)
    macro_data = get_macro(years, cache_hours, False)
    benchmark = macro_data.get("^GSPC", {}).get("series")
    card = build(quote, macro_data, weights, benchmark)

    # 详情页也带上池内排名；若尚未算过全池，则按当前池即时计算一次
    with _CACHE_LOCK:
        known = _RANKS.get(symbol)
    if known:
        card.rank, card.pool_size, card.percentile, card.relative_note = known
    else:
        pool = []
        for other, note in parse_watchlist(config):
            other_quote = _cached(_key("quote", other, False),
                                  lambda s=other: get_quote(s, years, cache_hours, False))
            other_card = build(other_quote, macro_data, weights, benchmark)
            other_card.name = note or other_card.name
            pool.append(other_card)
        assign_relative_ranks(pool)
        _remember_ranks(pool)
        card.rank, card.pool_size = _RANKS[symbol][:2] if symbol in _RANKS else (0, 0)
        if symbol in _RANKS:
            card.percentile, card.relative_note = _RANKS[symbol][2], _RANKS[symbol][3]

    frame = quote.daily
    history = [{
        "date": index.strftime("%Y-%m-%d"),
        "close": round(float(row.close), 2),
        "volume": float(row.volume),
    } for index, row in frame.tail(260).iterrows()]

    composite = composite_backtest(frame, weights, horizons, lookback)
    return {
        "card": card.to_dict(),
        "fundamentals": {k: v for k, v in quote.fundamentals.items() if v is not None},
        "options": quote.options,
        "history": history,
        "signals": backtest_symbol(frame, horizons, lookback),
        "composite_backtest": composite,
        "composite_validation": validate_composite(composite, str(horizons[1] if len(horizons) > 1
                                                                 else horizons[0])),
        "sector_benchmark": True,
    }


@app.get("/api/validation")
def api_validation(refresh: bool = False):
    """全池评分有效性自检。"""
    config = _config()
    weights = config.get("weights") or {}
    years = (config.get("data") or {}).get("history_years", 6)
    cache_hours = (config.get("data") or {}).get("cache_hours", 12)
    backtest_cfg = config.get("backtest") or {}
    horizons = tuple(backtest_cfg.get("horizons", [5, 20, 60]))
    lookback = backtest_cfg.get("lookback_years", 5)

    per_symbol = {}
    for symbol, _ in parse_watchlist(config):
        quote = _cached(_key("quote", symbol, refresh),
                        lambda s=symbol: get_quote(s, years, cache_hours, refresh))
        if quote.error or len(quote.daily) < 400:
            continue
        result = composite_backtest(quote.daily, weights, horizons, lookback)
        if result:
            per_symbol[symbol] = result
    target = str(horizons[1] if len(horizons) > 1 else horizons[0])
    return aggregate_validation(per_symbol, target)


@app.post("/api/reload")
def api_reload():
    """重新读取 config.yaml。"""
    _clear_cache()
    realtime.clear_cache()
    return {"reloaded": True}


@app.get("/api/realtime")
def api_realtime(refresh: bool = False):
    """实时跟踪：日内行情 + 市场状态 + 盘中位置。"""
    if refresh:
        realtime.clear_cache()
    return realtime.track()


@app.get("/api/trading")
def api_trading(refresh: bool = False):
    """做T分析：VWAP 偏离 + 关键位 + 量能 + 分行情历史统计。"""
    if refresh:
        realtime.clear_cache()
    return realtime.trading_snapshot()


@app.get("/api/semis")
def api_semis(refresh: bool = False, bars: int = Query(120, ge=30, le=500)):
    """半导体/存储专项：全池走势分析 + K 线数据。"""
    config = _config()
    if refresh:
        _clear_cache()
    years = (config.get("data") or {}).get("history_years", 6)
    cache_hours = (config.get("data") or {}).get("cache_hours", 12)

    frames = {}
    for symbol, _, _, _ in semis.UNIVERSE:
        quote = _cached(_key("semis", symbol, refresh),
                        lambda s=symbol: get_quote(s, years, cache_hours, refresh))
        frames[symbol] = quote.daily if not quote.error else pd.DataFrame()

    benchmark_frame = frames.get(semis.BENCHMARK, pd.DataFrame())
    benchmark = benchmark_frame["close"] if not benchmark_frame.empty else None

    results = [semis.analyze(symbol, frames[symbol], benchmark)
               for symbol, _, _, _ in semis.UNIVERSE]
    for result in results:
        result["kline"]["bars"] = result["kline"]["bars"][-bars:]
        result["kline"]["dates"] = result["kline"]["dates"][-bars:]
        result["kline"]["close"] = result["kline"]["close"][-bars:]
        result["kline"]["volume"] = result["kline"]["volume"][-bars:]
        for key in result["kline"]["ma"]:
            result["kline"]["ma"][key] = result["kline"]["ma"][key][-bars:]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmark": semis.BENCHMARK,
        "group_order": semis.GROUP_ORDER,
        "summary": semis.summarize(results),
        "results": results,
    }


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def main():
    import uvicorn
    config = _config()
    port = _free_port((config.get("data") or {}).get("port", 8770))
    url = f"http://127.0.0.1:{port}"
    print(f"美股多维分析终端启动中：{url}")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
