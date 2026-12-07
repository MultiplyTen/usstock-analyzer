"""数据层：yfinance 取数 + DuckDB 本地缓存。

设计原则：
1. 严格无未来函数 —— 所有序列只保留已收盘的完整交易日。
2. 缓存可失效 —— 行情按交易日落库，估值/期权等快照按抓取时刻落库。
3. 失败可降级 —— 单个标的失败不阻塞整体分析。
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB_PATH = DATA / "market.duckdb"

_LOCK = threading.Lock()

# 宏观指标：代码 -> (中文名, 说明)
MACRO = {
    "^TNX": ("美债10年", "无风险利率锚，压制高估值成长股"),
    "^IRX": ("美债13周", "短端利率，反映美联储政策预期"),
    "^VIX": ("VIX恐慌指数", "市场波动预期，>25 偏恐慌"),
    "DX-Y.NYB": ("美元指数", "美元强弱，影响跨国企业盈利与资金流向"),
    "^GSPC": ("标普500", "大盘基准，用于计算相对强弱"),
}

SECTOR_BENCHMARK = {
    "Technology": {"pe": 32.0, "pb": 8.5},
    "Communication Services": {"pe": 24.0, "pb": 4.5},
    "Consumer Cyclical": {"pe": 24.0, "pb": 4.0},
    "Consumer Defensive": {"pe": 22.0, "pb": 4.5},
    "Financial Services": {"pe": 14.0, "pb": 1.8},
    "Healthcare": {"pe": 24.0, "pb": 4.2},
    "Industrials": {"pe": 22.0, "pb": 3.8},
    "Energy": {"pe": 13.0, "pb": 1.9},
    "Utilities": {"pe": 18.0, "pb": 1.9},
    "Real Estate": {"pe": 32.0, "pb": 2.2},
    "Basic Materials": {"pe": 17.0, "pb": 2.2},
}
DEFAULT_BENCHMARK = {"pe": 22.0, "pb": 4.0}


@dataclass
class Quote:
    """单个标的的完整数据包。"""
    symbol: str
    name: str = ""
    sector: str = ""
    industry: str = ""
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    weekly: pd.DataFrame = field(default_factory=pd.DataFrame)
    fundamentals: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    error: str = ""
    cached: bool = False


def _connect() -> duckdb.DuckDBPyConnection:
    DATA.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute("""
        CREATE TABLE IF NOT EXISTS bars (
            symbol VARCHAR, interval VARCHAR, time DATE,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
            PRIMARY KEY (symbol, interval, time)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS snapshots (
            symbol VARCHAR, kind VARCHAR, fetched_at TIMESTAMP, payload VARCHAR,
            PRIMARY KEY (symbol, kind)
        )
    """)
    return con


def _fresh(con, symbol: str, kind: str, hours: float) -> dict | None:
    row = con.execute(
        "SELECT fetched_at, payload FROM snapshots WHERE symbol=? AND kind=?",
        [symbol, kind]).fetchone()
    if not row:
        return None
    age = (datetime.now(timezone.utc) - row[0].replace(tzinfo=timezone.utc)).total_seconds() / 3600
    if age > hours:
        return None
    try:
        return json.loads(row[1])
    except (ValueError, TypeError):
        return None


def _save(con, symbol: str, kind: str, payload: dict) -> None:
    con.execute(
        "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
        [symbol, kind, datetime.now(timezone.utc).replace(tzinfo=None),
         json.dumps(payload, ensure_ascii=False, default=str)])


def _store_bars(con, symbol: str, interval: str, frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    out = frame.copy()
    out["symbol"], out["interval"] = symbol, interval
    out["time"] = out.index.date
    out = out[["symbol", "interval", "time", "open", "high", "low", "close", "volume"]]
    con.register("incoming", out)
    con.execute("INSERT OR REPLACE INTO bars SELECT * FROM incoming")
    con.unregister("incoming")


def _load_bars(con, symbol: str, interval: str, years: int) -> pd.DataFrame:
    start = (pd.Timestamp.now() - pd.DateOffset(years=years)).date()
    frame = con.execute(
        "SELECT time, open, high, low, close, volume FROM bars "
        "WHERE symbol=? AND interval=? AND time>=? ORDER BY time",
        [symbol, interval, start]).df()
    if frame.empty:
        return frame
    frame["time"] = pd.to_datetime(frame["time"])
    return frame.set_index("time")


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    """只保留已收盘的完整柱，剔除 NaN 与零成交量异常。"""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.columns = ["open", "high", "low", "close", "volume"]
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[out["close"] > 0]
    if out.index.tz is not None:
        out.index = out.index.tz_convert("America/New_York").tz_localize(None)
    out.index = pd.to_datetime(out.index.date)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    # 最后一个柱可能未收盘（盘中），剔除以保证无未来函数
    now = pd.Timestamp.now(tz="America/New_York")
    if len(out) and now.hour < 16 and out.index[-1].date() == now.date():
        out = out.iloc[:-1]
    return out


def _fetch_history(symbol: str, years: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ticker = yf.Ticker(symbol)
    period = f"{years}y"
    daily = _clean(ticker.history(period=period, interval="1d", auto_adjust=True))
    weekly = _clean(ticker.history(period=period, interval="1wk", auto_adjust=True))
    return daily, weekly


FUND_KEYS = (
    "longName", "sector", "industry", "quoteType", "marketCap", "trailingPE", "forwardPE",
    "priceToBook", "dividendYield", "beta", "profitMargins", "returnOnEquity",
    "debtToEquity", "revenueGrowth", "earningsGrowth", "freeCashflow",
    "operatingCashflow", "totalRevenue", "recommendationKey", "numberOfAnalystOpinions",
)


def is_etf(quote) -> bool:
    """判断是否为 ETF / 基金。

    ETF 没有 sector/industry，且 quoteType 为 ETF/MUTUALFUND。
    这类标的不应做个股估值比较 —— 黄金 ETF 的「市净率」与公司 PB 不可比。

    同时检查 quote 属性与 fundamentals 字典，两者都可能携带分类信息。
    """
    fund = quote.fundamentals or {}
    quote_type = str(fund.get("quoteType") or "").upper()
    if quote_type in {"ETF", "MUTUALFUND", "INDEX", "CURRENCY", "CRYPTOCURRENCY", "FUTURE"}:
        return True
    sector = fund.get("sector") or getattr(quote, "sector", None)
    industry = fund.get("industry") or getattr(quote, "industry", None)
    return not sector and not industry


def _fetch_fundamentals(symbol: str) -> dict:
    info = yf.Ticker(symbol).info or {}
    out = {key: info.get(key) for key in FUND_KEYS}
    # 财报日历
    try:
        calendar = yf.Ticker(symbol).calendar or {}
        earnings = calendar.get("Earnings Date")
        out["next_earnings"] = str(earnings[0]) if isinstance(earnings, list) and earnings else None
        out["eps_estimate"] = calendar.get("Earnings Average")
    except Exception:
        out["next_earnings"] = None
        out["eps_estimate"] = None
    return out


def _fetch_options(symbol: str) -> dict:
    """期权 PCR 作为情绪/资金流代理。仅当到期日充足时有效。"""
    try:
        ticker = yf.Ticker(symbol)
        expirations = ticker.options
        if not expirations:
            return {}
        rows = []
        for expiry in expirations[:3]:
            chain = ticker.option_chain(expiry)
            call_vol = float(chain.calls["volume"].fillna(0).sum())
            put_vol = float(chain.puts["volume"].fillna(0).sum())
            if call_vol > 0:
                rows.append({"expiry": expiry, "call_volume": call_vol,
                             "put_volume": put_vol, "pcr": put_vol / call_vol})
        if not rows:
            return {}
        total_call = sum(r["call_volume"] for r in rows)
        total_put = sum(r["put_volume"] for r in rows)
        return {"expiries": rows, "pcr": total_put / total_call if total_call else None,
                "total_volume": total_call + total_put}
    except Exception:
        return {}


def get_quote(symbol: str, years: int = 6, cache_hours: float = 12,
              force: bool = False) -> Quote:
    """取单个标的完整数据包。缓存命中则不联网。"""
    symbol = symbol.strip().upper()
    quote = Quote(symbol=symbol)
    with _LOCK:
        con = _connect()
        try:
            if not force:
                cached_daily = _load_bars(con, symbol, "1d", years)
                if len(cached_daily) > 120:
                    quote.daily = cached_daily
                    quote.weekly = _load_bars(con, symbol, "1wk", years)
                    quote.fundamentals = _fresh(con, symbol, "fundamentals", cache_hours) or {}
                    quote.options = _fresh(con, symbol, "options", cache_hours) or {}
                    quote.name = quote.fundamentals.get("longName") or symbol
                    quote.sector = quote.fundamentals.get("sector") or ""
                    quote.industry = quote.fundamentals.get("industry") or ""
                    quote.cached = True
                    if quote.fundamentals and quote.weekly is not None and len(quote.weekly):
                        return quote

            try:
                daily, weekly = _fetch_history(symbol, years)
            except Exception as exc:
                quote.error = f"行情获取失败：{type(exc).__name__}"
                return quote
            if daily.empty:
                quote.error = "无行情数据，检查代码是否正确"
                return quote
            _store_bars(con, symbol, "1d", daily)
            _store_bars(con, symbol, "1wk", weekly)
            quote.daily, quote.weekly = daily, weekly

            fundamentals = _fresh(con, symbol, "fundamentals", cache_hours)
            if not fundamentals or force:
                try:
                    fundamentals = _fetch_fundamentals(symbol)
                    _save(con, symbol, "fundamentals", fundamentals)
                except Exception:
                    fundamentals = fundamentals or {}
            quote.fundamentals = fundamentals or {}
            quote.name = quote.fundamentals.get("longName") or symbol
            quote.sector = quote.fundamentals.get("sector") or ""
            quote.industry = quote.fundamentals.get("industry") or ""

            options = _fresh(con, symbol, "options", cache_hours)
            if not options or force:
                try:
                    options = _fetch_options(symbol)
                    _save(con, symbol, "options", options)
                except Exception:
                    options = options or {}
            quote.options = options or {}
            return quote
        finally:
            con.close()


def get_macro(years: int = 6, cache_hours: float = 12, force: bool = False) -> dict:
    """取宏观指标序列与最新值。"""
    out = {}
    with _LOCK:
        con = _connect()
        try:
            for symbol, (label, note) in MACRO.items():
                frame = pd.DataFrame()
                if not force:
                    frame = _load_bars(con, symbol, "1d", years)
                if frame.empty or len(frame) < 60:
                    try:
                        raw = _clean(yf.Ticker(symbol).history(period=f"{years}y",
                                                             interval="1d", auto_adjust=True))
                        if raw.empty:
                            continue
                        _store_bars(con, symbol, "1d", raw)
                        frame = raw
                    except Exception:
                        continue
                out[symbol] = {
                    "label": label, "note": note,
                    "latest": float(frame["close"].iloc[-1]),
                    "change_20d": float(frame["close"].iloc[-1] / frame["close"].iloc[-21] - 1)
                    if len(frame) > 21 else None,
                    "percentile_1y": float((frame["close"].tail(252) <= frame["close"].iloc[-1]).mean()),
                    "series": frame["close"],
                }
            return out
        finally:
            con.close()


def load_config() -> dict:
    import yaml
    path = ROOT / "config.yaml"
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def parse_watchlist(config: dict) -> list[tuple[str, str]]:
    """解析自选股池，返回 [(代码, 备注)]。"""
    out = []
    for item in config.get("watchlist") or []:
        if isinstance(item, dict):
            for symbol, note in item.items():
                out.append((str(symbol).strip().upper(), str(note)))
        else:
            text = str(item)
            if ":" in text:
                symbol, note = text.split(":", 1)
                out.append((symbol.strip().upper(), note.strip()))
            else:
                out.append((text.strip().upper(), ""))
    return out
