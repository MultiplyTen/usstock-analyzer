"""实时跟踪模块测试。全部用合成数据，不联网。"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from backend import realtime as rt

NY = ZoneInfo("America/New_York")


# ───────── 市场状态 ─────────

@pytest.mark.parametrize("moment,expected", [
    (datetime(2026, 12, 7, 10, 0, tzinfo=NY), "open"),      # 周一 10:00
    (datetime(2026, 12, 7, 9, 30, tzinfo=NY), "open"),      # 开盘整点
    (datetime(2026, 12, 7, 8, 0, tzinfo=NY), "pre"),        # 盘前
    (datetime(2026, 12, 7, 4, 0, tzinfo=NY), "pre"),        # 盘前起点
    (datetime(2026, 12, 7, 17, 0, tzinfo=NY), "after"),     # 盘后
    (datetime(2026, 12, 7, 19, 59, tzinfo=NY), "after"),
    (datetime(2026, 12, 7, 2, 0, tzinfo=NY), "closed"),     # 凌晨
    (datetime(2026, 12, 5, 10, 0, tzinfo=NY), "closed"),    # 周六
    (datetime(2026, 12, 6, 10, 0, tzinfo=NY), "closed"),    # 周日
])
def test_market_status(moment, expected):
    assert rt.market_status(moment)["state"] == expected


def test_market_status_open_flag():
    assert rt.market_status(datetime(2026, 12, 7, 10, 0, tzinfo=NY))["is_open"] is True
    assert rt.market_status(datetime(2026, 12, 7, 8, 0, tzinfo=NY))["is_open"] is False


def test_enrich_status_detects_holiday():
    """判定为盘中但当日无数据 → 节假日。"""
    status = {"state": "open", "label": "盘中", "is_open": True, "note": ""}
    old = datetime(2026, 12, 4, 15, 59, tzinfo=NY)
    result = rt.enrich_status(status, old)
    assert result["state"] == "holiday"
    assert result["is_open"] is False


def test_enrich_status_keeps_open_when_fresh():
    status = {"state": "open", "label": "盘中", "is_open": True, "note": ""}
    today = rt.now_et().replace(hour=10, minute=0, second=0, microsecond=0)
    assert rt.enrich_status(status, today)["state"] == "open"


def test_enrich_status_ignores_non_open():
    status = {"state": "pre", "label": "盘前", "is_open": False, "note": ""}
    old = datetime(2026, 12, 4, 15, 59, tzinfo=NY)
    assert rt.enrich_status(status, old)["state"] == "pre"


# ───────── 数据清洗 ─────────

def test_clean_intraday_timezone():
    idx = pd.date_range("2026-12-07 14:30", periods=5, freq="5min", tz="UTC")
    frame = pd.DataFrame({
        "Open": [1, 2, 3, 4, 5], "High": [2, 3, 4, 5, 6],
        "Low": [0.5, 1, 2, 3, 4], "Close": [1.5, 2.5, 3.5, 4.5, 5.5],
        "Volume": [10] * 5,
    }, index=idx)
    out = rt._clean_intraday(frame)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert str(out.index.tz) == "America/New_York"


def test_clean_intraday_drops_bad_rows():
    """NaN 行与零价行分别剔除。"""
    idx = pd.date_range("2026-12-07 14:30", periods=4, freq="5min", tz="UTC")
    frame = pd.DataFrame({
        "Open": [1, np.nan, 3, 5], "High": [2, 3, 4, 6],
        "Low": [0.5, 1, 2, 4], "Close": [1.5, 2, 3.5, 0], "Volume": [10] * 4,
    }, index=idx)
    out = rt._clean_intraday(frame)
    assert len(out) == 2                      # 剩第 0 行与第 2 行
    assert out["close"].gt(0).all()
    assert out["open"].notna().all()


def test_clean_intraday_empty():
    assert rt._clean_intraday(pd.DataFrame()).empty
    assert rt._clean_intraday(None).empty


def test_last_session_picks_final_day():
    idx = pd.to_datetime([
        "2026-12-04 15:00", "2026-12-04 15:05",
        "2026-12-07 09:35", "2026-12-07 09:40",
    ]).tz_localize(NY)
    frame = pd.DataFrame({
        "open": [1, 1, 2, 2], "high": [1, 1, 2, 2],
        "low": [1, 1, 2, 2], "close": [1, 1, 2, 2], "volume": [1, 1, 1, 1],
    }, index=idx)
    session = rt._last_session(frame)
    assert len(session) == 2
    assert session.index[-1].date() == datetime(2026, 12, 7).date()


def test_last_session_empty():
    assert rt._last_session(pd.DataFrame()).empty


# ───────── 缓存 ─────────

def test_cache_hit_and_clear():
    rt.clear_cache()
    rt._cache_set(("X", "5m", "5d"), "value")
    assert rt._cache_get(("X", "5m", "5d")) == "value"
    rt.clear_cache()
    assert rt._cache_get(("X", "5m", "5d")) is None


def test_cache_expires():
    rt.clear_cache()
    rt._cache_set(("Y", "5m", "5d"), "value")
    # 手动把时间戳推到过期
    with rt._LOCK:
        value, _ = rt._CACHE[("Y", "5m", "5d")]
        rt._CACHE[("Y", "5m", "5d")] = (value, 0.0)
    assert rt._cache_get(("Y", "5m", "5d")) is None


def test_default_symbols_include_requested():
    """用户明确要求的闪迪与费城半导体必须在默认跟踪列表。"""
    symbols = {s for s, _, _ in rt.DEFAULT_SYMBOLS}
    assert "SNDK" in symbols
    assert "^SOX" in symbols


# ───────── 快照（注入数据，不联网） ─────────

def _intraday(times, closes, volume=1000.0):
    idx = pd.to_datetime(times).tz_localize(NY)
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes * 1.002, "low": closes * 0.998,
        "close": closes, "volume": np.full(len(closes), volume),
    }, index=idx)


def _daily(closes, end="2026-12-04"):
    idx = pd.bdate_range(end=end, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes * 1.01, "low": closes * 0.99,
        "close": closes, "volume": np.full(len(closes), 1e6),
    }, index=idx)


def test_snapshot_basic(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40", "2026-12-07 09:45"],
                            [100.0, 101.0, 102.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    r = rt.snapshot("SNDK", "闪迪", "SanDisk")
    assert r["error"] == ""
    assert r["price"] == 102.0
    assert r["day_high"] >= 102.0
    assert r["bars"] == 3
    assert r["prev_close"] == 99.0          # 日线末值（早于本时段）
    assert r["change_pct"] == pytest.approx((102.0 - 99.0) / 99.0 * 100, abs=0.01)


def test_snapshot_change_consistency(monkeypatch):
    """回归：change_pct 必须等于 (price - prev_close)/prev_close。"""
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40"], [100.0, 97.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 100, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    r = rt.snapshot("SNDK", "闪迪", "SanDisk")
    expected = (r["price"] - r["prev_close"]) / r["prev_close"] * 100
    assert r["change_pct"] == pytest.approx(expected, abs=0.01)


def test_snapshot_prev_close_not_equal_price(monkeypatch):
    """回归：昨收不得等于现价（指数盘前无数据时的取值错误）。"""
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-04 15:55", "2026-12-04 16:00"], [100.0, 100.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 100, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "pre", "label": "盘前",
                                          "is_open": False, "note": ""})
    r = rt.snapshot("^SOX", "费半", "SOX")
    assert r["prev_close"] != r["price"]


def test_snapshot_range_position_bounds(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40", "2026-12-07 09:45"],
                            [100.0, 105.0, 95.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    r = rt.snapshot("SNDK", "闪迪", "SanDisk")
    assert 0 <= r["range_position"] <= 100


def test_snapshot_no_intraday_data(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday", lambda s, i="5m", p="5d": pd.DataFrame())
    r = rt.snapshot("SNDK", "闪迪", "SanDisk")
    assert r["error"]


def test_snapshot_stale_flag_when_market_open(monkeypatch):
    """判定盘中但末根很旧 → 标记陈旧。"""
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-01 09:35", "2026-12-01 09:40"], [100.0, 101.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    r = rt.snapshot("^SOX", "费半", "SOX")
    assert r["stale"] is True
    assert r["stale_note"]


def test_snapshot_index_has_no_relative(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40"], [100.0, 101.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    bench = _intraday(["2026-12-07 09:35", "2026-12-07 09:40"], [100.0, 100.5])
    r = rt.snapshot("^SOX", "费半", "SOX", bench)
    assert r["relative_intraday"] is None
    assert r["is_index"] is True


def test_snapshot_relative_computed(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40"], [100.0, 102.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    bench = _intraday(["2026-12-07 09:35", "2026-12-07 09:40"], [100.0, 100.5])
    r = rt.snapshot("SNDK", "闪迪", "SanDisk", bench)
    # 自身 +2%，基准 +0.5% → 相对 +1.5%
    assert r["relative_intraday"] == pytest.approx(1.5, abs=0.05)


def test_snapshot_series_lengths_aligned(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40", "2026-12-07 09:45"],
                            [100.0, 101.0, 102.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "open", "label": "盘中",
                                          "is_open": True, "note": ""})
    s = rt.snapshot("SNDK", "闪迪", "SanDisk")["series"]
    assert len(s["times"]) == len(s["close"]) == len(s["volume"]) == 3


def test_snapshot_zero_volume_note(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40"],
                            [100.0, 101.0], volume=0))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    monkeypatch.setattr(rt, "market_status",
                        lambda ref=None: {"state": "pre", "label": "盘前",
                                          "is_open": False, "note": ""})
    r = rt.snapshot("SNDK", "闪迪", "SanDisk")
    assert r["volume_note"]


def test_track_structure(monkeypatch):
    monkeypatch.setattr(rt, "fetch_intraday",
                        lambda s, i="5m", p="5d": _intraday(
                            ["2026-12-07 09:35", "2026-12-07 09:40"], [100.0, 101.0]))
    monkeypatch.setattr(rt, "fetch_daily",
                        lambda s, p="1y": _daily(np.linspace(90, 99, 60)))
    data = rt.track()
    assert "generated_at_bj" in data and "market" in data
    assert len(data["results"]) == len(rt.DEFAULT_SYMBOLS)
    assert data["ttl_seconds"] == rt.TTL_SECONDS
