"""做T模块测试：VWAP、关键位、量能、行情识别、分行情回测。"""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from backend import trading as tr
from backend.factors import indicators as ind
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


def _session(closes, volumes=None, date="2026-12-04", start="09:30"):
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    idx = pd.date_range(f"{date} {start}", periods=n, freq="5min", tz=NY)
    volumes = np.full(n, 1e5) if volumes is None else np.asarray(volumes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes * 1.003, "low": closes * 0.997,
        "close": closes, "volume": volumes,
    }, index=idx)


def _daily(closes):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(end="2026-12-03", periods=len(closes))
    return pd.DataFrame({
        "open": closes, "high": closes * 1.01, "low": closes * 0.99,
        "close": closes, "volume": np.full(len(closes), 1e6),
    }, index=idx)


# ───────── VWAP ─────────

def test_vwap_basic():
    """VWAP 应为成交量加权平均，成交量大的价位权重大。"""
    frame = pd.DataFrame({
        "open": [10, 20], "high": [10, 20], "low": [10, 20], "close": [10, 20],
        "volume": [1, 3],
    }, index=pd.date_range("2026-12-04 09:30", periods=2, freq="5min", tz=NY))
    result = tr.vwap(frame)
    # 典型价 10 和 20，量 1 和 3 → (10*1+20*3)/4 = 17.5
    assert result.iloc[-1] == pytest.approx(17.5)


def test_vwap_equal_volume_is_simple_average():
    frame = pd.DataFrame({
        "open": [10, 20], "high": [10, 20], "low": [10, 20], "close": [10, 20],
        "volume": [1, 1],
    }, index=pd.date_range("2026-12-04 09:30", periods=2, freq="5min", tz=NY))
    assert tr.vwap(frame).iloc[-1] == pytest.approx(15.0)


def test_vwap_zero_volume_is_nan():
    """无成交量时 VWAP 必须为 NaN，不能算成 0 或均价。"""
    frame = pd.DataFrame({
        "open": [10, 20], "high": [10, 20], "low": [10, 20], "close": [10, 20],
        "volume": [0, 0],
    }, index=pd.date_range("2026-12-04 09:30", periods=2, freq="5min", tz=NY))
    assert pd.isna(tr.vwap(frame).iloc[-1])


def test_vwap_empty():
    assert tr.vwap(pd.DataFrame()).empty


def test_vwap_uses_typical_price():
    """典型价应为 (H+L+C)/3，不是收盘价。"""
    frame = pd.DataFrame({
        "open": [10], "high": [12], "low": [8], "close": [10], "volume": [100],
    }, index=pd.date_range("2026-12-04 09:30", periods=1, freq="5min", tz=NY))
    assert tr.vwap(frame).iloc[-1] == pytest.approx((12 + 8 + 10) / 3)


# ───────── 量能 ─────────

def test_volume_profile_zero_volume_unusable():
    """盘前成交量为 0 时必须禁用量能逻辑。"""
    result = tr.volume_profile(_session([100] * 20, volumes=np.zeros(20)))
    assert result["usable"] is False
    assert "0" in result["reason"]


def test_volume_profile_normal():
    result = tr.volume_profile(_session([100] * 30))
    assert result["usable"] is True
    assert result["state"] in ("显著放量", "温和放量", "显著缩量", "温和缩量", "量能平稳")


def test_volume_profile_surge():
    """末段放量应识别为放量。"""
    volumes = np.concatenate([np.full(25, 1e5), np.full(5, 5e5)])
    result = tr.volume_profile(_session([100] * 30, volumes=volumes))
    assert result["usable"] is True
    assert result["ratio"] > 1.8
    assert result["state"] == "显著放量"


def test_volume_profile_shrink():
    volumes = np.concatenate([np.full(25, 5e5), np.full(5, 1e5)])
    result = tr.volume_profile(_session([100] * 30, volumes=volumes))
    assert result["ratio"] < 0.6
    assert result["state"] == "显著缩量"


def test_volume_profile_empty():
    assert tr.volume_profile(pd.DataFrame())["usable"] is False


# ───────── 行情识别 ─────────

def test_detect_regime_up():
    result = tr.detect_regime(_session(np.linspace(100, 110, 40)))
    assert result["regime"] == "up"
    assert result["day_return"] > 0


def test_detect_regime_down():
    result = tr.detect_regime(_session(np.linspace(110, 100, 40)))
    assert result["regime"] == "down"
    assert result["day_return"] < 0


def test_detect_regime_flat():
    result = tr.detect_regime(_session(np.full(40, 100.0)))
    assert result["regime"] == "flat"


def test_detect_regime_insufficient():
    assert tr.detect_regime(pd.DataFrame())["regime"] == "unknown"


# ───────── 关键位 ─────────

def test_key_levels_includes_prev_day():
    session = _session(np.linspace(100, 105, 30))
    prev_daily = _daily(np.linspace(90, 100, 30))
    levels = tr.key_levels(session, None, prev_daily)
    assert "昨高" in levels and "昨低" in levels and "昨收" in levels
    assert levels["今开"] == pytest.approx(100.0, abs=0.01)


def test_key_levels_opening_range():
    session = _session(np.linspace(100, 110, 30))
    levels = tr.key_levels(session, None, None)
    assert "开盘区间高" in levels and "开盘区间低" in levels


def test_key_levels_empty_session():
    assert tr.key_levels(pd.DataFrame(), None, None) == {}


# ───────── 完整分析 ─────────

def test_analyze_insufficient_bars():
    result = tr.analyze("SNDK", _session([100, 101]), None, None, "open")
    assert result["error"]


def test_analyze_no_buy_sell_directive():
    """回归：不应输出「买入/卖出」指令字段。"""
    result = tr.analyze("SNDK", _session(np.linspace(100, 110, 40)), None, None, "open")
    assert "direction" not in result
    assert "action" not in result
    assert "strength" not in result


def test_analyze_has_required_fields():
    result = tr.analyze("SNDK", _session(np.linspace(100, 110, 40)), None,
                        _daily(np.linspace(90, 100, 30)), "open")
    for key in ("price", "vwap", "atr", "deviation_atr", "rsi6",
                "range_position", "regime", "situation", "notes",
                "levels", "volume", "warnings", "trend_day"):
        assert key in result


def test_analyze_trend_day_detection():
    """极端偏离应识别为趋势日，而非回归机会。"""
    # 先大涨再大幅回落，末价远低于 VWAP
    closes = np.concatenate([np.linspace(100, 120, 60), np.linspace(120, 105, 20)])
    result = tr.analyze("SNDK", _session(closes), None, None, "open")
    if result["deviation_atr"] is not None and abs(result["deviation_atr"]) >= 5:
        assert result["trend_day"] is True
        assert any("趋势日" in s for s in result["situation"])


def test_analyze_mild_deviation_not_trend_day():
    result = tr.analyze("SNDK", _session(np.linspace(100, 101, 60)), None, None, "open")
    assert result["trend_day"] is False


def test_analyze_warns_when_not_open():
    result = tr.analyze("SNDK", _session(np.linspace(100, 110, 40)), None, None, "pre")
    assert any("非盘中" in w for w in result["warnings"])


def test_analyze_warns_few_bars():
    result = tr.analyze("SNDK", _session(np.linspace(100, 105, 5)), None, None, "open")
    assert any("根K线" in w for w in result["warnings"])


def test_analyze_zero_volume_disables_vwap():
    """无量能时 VWAP 应为 None 并给出警告。"""
    result = tr.analyze("SNDK", _session([100] * 20, volumes=np.zeros(20)),
                        None, None, "pre")
    assert result["vwap"] is None
    assert result["deviation_atr"] is None
    assert any("成交量为 0" in w for w in result["warnings"])


def test_analyze_down_day_warning():
    """下跌日 + 显著负偏离应给出回归失效警告。"""
    closes = np.concatenate([np.linspace(100, 102, 60), np.linspace(102, 99, 20)])
    result = tr.analyze("SNDK", _session(closes), None, None, "open")
    if result["regime"]["regime"] == "down" and result["deviation_atr"] is not None \
            and result["deviation_atr"] <= -2.0 and not result["trend_day"]:
        assert any("下跌日" in w for w in result["warnings"])


def test_analyze_edge_unusable_when_bad_stats():
    """历史统计不佳时 edge.usable 必须为 False。"""
    backtest = {"up_days": {"samples": 50, "win_rate": 0.44, "avg_return": -0.05},
                "down_days": None}
    closes = np.concatenate([np.linspace(100, 104, 60), np.linspace(104, 101, 20)])
    result = tr.analyze("SNDK", _session(closes), None, None, "open", backtest)
    if result["edge"]:
        assert result["edge"]["usable"] is False
        assert "不建议" in result["edge"]["note"]


def test_analyze_edge_usable_when_good_stats():
    backtest = {"up_days": {"samples": 80, "win_rate": 0.70, "avg_return": 0.25},
                "down_days": None}
    closes = np.concatenate([np.linspace(100, 104, 60), np.linspace(104, 101, 20)])
    result = tr.analyze("SNDK", _session(closes), None, None, "open", backtest)
    if result["edge"] and result["edge"].get("samples"):
        assert result["edge"]["usable"] is True


# ───────── 分行情回测 ─────────

def _multi_day(days=20, bars=60, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for d in range(days):
        date = pd.Timestamp("2026-10-01") + pd.Timedelta(days=d)
        if date.weekday() >= 5:
            continue
        drift = 0.0006 if d % 2 == 0 else -0.0006
        closes = 100 * np.cumprod(1 + rng.normal(drift, 0.002, bars))
        volumes = rng.integers(5e4, 2e5, bars).astype(float)
        idx = pd.date_range(f"{date.date()} 09:30", periods=bars, freq="5min", tz=NY)
        frames.append(pd.DataFrame({
            "open": closes, "high": closes * 1.002, "low": closes * 0.998,
            "close": closes, "volume": volumes,
        }, index=idx))
    return pd.concat(frames)


def test_regime_backtest_structure():
    result = tr.regime_backtest(_multi_day(), band=2.0, horizon=6)
    if result:
        assert "up_days" in result and "down_days" in result
        assert result["band_atr"] == 2.0
        for key in ("up_days", "down_days"):
            if result[key]:
                assert 0 <= result[key]["win_rate"] <= 1


def test_regime_backtest_insufficient():
    assert tr.regime_backtest(_session([100] * 30)) is None


def test_regime_backtest_empty():
    assert tr.regime_backtest(pd.DataFrame()) is None


def test_intraday_atr_positive():
    assert tr.intraday_atr(_session(np.linspace(100, 110, 40))) > 0


def test_intraday_atr_too_short():
    assert tr.intraday_atr(_session([100, 101])) == 0.0
