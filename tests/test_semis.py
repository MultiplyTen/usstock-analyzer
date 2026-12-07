"""半导体/存储专项模块测试。"""
import numpy as np
import pandas as pd
import pytest

from backend import semis


def _frame(closes, volume=1e6):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "close": closes,
        "high": closes * 1.01, "low": closes * 0.99,
        "volume": np.full(len(closes), float(volume)),
    }, index=pd.date_range("2023-01-01", periods=len(closes), freq="D"))


# ───────── 标的池 ─────────

def test_universe_has_required_tickers():
    """用户明确要求的标的必须在池内。"""
    symbols = {s for s, _, _, _ in semis.UNIVERSE}
    for required in ("SNDK", "MU", "NVDA", "AMD", "^SOX"):
        assert required in symbols


def test_universe_groups_valid():
    for _, _, group, _ in semis.UNIVERSE:
        assert group in semis.GROUP_ORDER


def test_benchmark_is_sox():
    assert semis.BENCHMARK == "^SOX"


def test_is_index():
    assert semis.is_index("^SOX")
    assert not semis.is_index("NVDA")


# ───────── K 线数据 ─────────

def test_kline_lengths_aligned():
    """所有序列长度必须一致，前端按下标取用。"""
    frame = _frame(np.linspace(100, 150, 400))
    k = semis.kline(frame, bars=120)
    n = len(k["bars"])
    assert n == 120
    assert len(k["dates"]) == n
    assert len(k["close"]) == n
    assert len(k["volume"]) == n
    for key, series in k["ma"].items():
        assert len(series) == n, f"{key} 长度不一致"


def test_kline_ohlc_ordering():
    """high 必须 >= open/close，low 必须 <= open/close。"""
    rng = np.random.default_rng(0)
    closes = 100 * (1 + rng.normal(0, 0.01, 300)).cumprod()
    frame = _frame(closes)
    frame["high"] = frame[["open", "close"]].max(axis=1) * 1.01
    frame["low"] = frame[["open", "close"]].min(axis=1) * 0.99
    k = semis.kline(frame)
    for o, h, l, c in k["bars"]:
        assert h >= max(o, c) - 1e-9
        assert l <= min(o, c) + 1e-9


def test_kline_ma_none_when_insufficient():
    """历史不足时均线应为 None，而非 0 或 NaN。"""
    k = semis.kline(_frame(np.linspace(100, 110, 60)), bars=60)
    assert k["ma"]["ma250"][-1] is None
    assert k["ma"]["ma5"][-1] is not None


def test_kline_short_history_fewer_bars():
    k = semis.kline(_frame(np.linspace(100, 110, 40)), bars=120)
    assert len(k["bars"]) == 40


def test_kline_empty_frame():
    k = semis.kline(pd.DataFrame())
    assert k["bars"] == []


def test_kline_has_volume_flag():
    """指数无成交量时应标记。"""
    no_vol = _frame(np.linspace(100, 110, 100), volume=0)
    assert semis.kline(no_vol)["has_volume"] is False
    assert semis.kline(_frame(np.linspace(100, 110, 100)))["has_volume"] is True


# ───────── 趋势结构 ─────────

def test_trend_structure_uptrend():
    s = semis._trend_structure(_frame(np.linspace(100, 200, 400))["close"])
    assert s["phase"] == "多头排列"
    assert s["above_count"] == s["total_ma"]


def test_trend_structure_downtrend():
    s = semis._trend_structure(_frame(np.linspace(200, 100, 400))["close"])
    assert s["phase"] == "空头排列"
    assert s["above_count"] == 0


def test_trend_structure_insufficient_history_flag():
    s = semis._trend_structure(_frame(np.linspace(100, 110, 60))["close"])
    assert s["insufficient_history"] is True


def test_trend_structure_ma_keys():
    s = semis._trend_structure(_frame(np.linspace(100, 200, 400))["close"])
    assert set(s["ma"]) == {"ma5", "ma20", "ma60", "ma120", "ma250"}


# ───────── 支撑阻力 ─────────

def test_swing_levels_ordering():
    """支撑应低于现价，阻力应高于现价。"""
    rng = np.random.default_rng(1)
    frame = _frame(100 * (1 + rng.normal(0, 0.015, 300)).cumprod())
    frame["high"] = frame[["open", "close"]].max(axis=1) * 1.01
    frame["low"] = frame[["open", "close"]].min(axis=1) * 0.99
    levels = semis._swing_levels(frame)
    price = float(frame["close"].iloc[-1])
    if levels.get("support"):
        assert levels["support"] < price
    if levels.get("resistance"):
        assert levels["resistance"] > price


def test_swing_levels_empty():
    assert semis._swing_levels(pd.DataFrame()) == {}


# ───────── 完整分析 ─────────

def test_analyze_returns_all_fields():
    frame = _frame(np.linspace(100, 160, 400))
    bench = _frame(np.linspace(100, 120, 400))["close"]
    r = semis.analyze("NVDA", frame, bench)
    for key in ("symbol", "name", "group", "price", "change_pct", "structure",
                "levels", "momentum", "volatility", "signals", "trend_score",
                "verdict", "components", "kline"):
        assert key in r


def test_analyze_uses_universe_metadata():
    r = semis.analyze("SNDK", _frame(np.linspace(100, 120, 300)), None)
    assert r["name"] == "闪迪"
    assert r["group"] == "存储"


def test_analyze_unknown_symbol_falls_back():
    r = semis.analyze("ZZZZ", _frame(np.linspace(100, 120, 300)), None)
    assert r["name"] == "ZZZZ"
    assert r["group"] == "其他"


def test_analyze_insufficient_data():
    r = semis.analyze("NVDA", _frame(np.linspace(100, 101, 10)), None)
    assert r["error"]
    assert r["kline"]["bars"] == []


def test_analyze_empty_frame():
    r = semis.analyze("NVDA", pd.DataFrame(), None)
    assert r["error"]


def test_analyze_uptrend_scores_higher_than_downtrend():
    """上涨趋势的评分必须高于下跌趋势。"""
    bench = _frame(np.linspace(100, 130, 400))["close"]
    up = semis.analyze("NVDA", _frame(np.linspace(100, 200, 400)), bench)
    down = semis.analyze("NVDA", _frame(np.linspace(200, 100, 400)), bench)
    assert up["trend_score"] > down["trend_score"] + 20


def test_analyze_score_within_bounds():
    rng = np.random.default_rng(2)
    frame = _frame(100 * (1 + rng.normal(0, 0.02, 500)).cumprod())
    bench = _frame(100 * (1 + rng.normal(0, 0.01, 500)).cumprod())["close"]
    r = semis.analyze("NVDA", frame, bench)
    assert -100 <= r["trend_score"] <= 100


def test_analyze_scores_are_not_all_identical():
    """回归：分档过粗会导致所有标的落入同一分数，失去区分度。"""
    bench = _frame(np.linspace(100, 130, 400))["close"]
    rng = np.random.default_rng(3)
    scores = []
    for seed in range(6):
        frame = _frame(100 * (1 + rng.normal(0.0003, 0.02, 400)).cumprod())
        scores.append(semis.analyze("NVDA", frame, bench)["trend_score"])
    assert len(set(scores)) >= 4, f"评分区分度不足：{scores}"


def test_analyze_benchmark_itself_has_no_relative():
    """基准自身不应有相对强弱。"""
    frame = _frame(np.linspace(100, 150, 400))
    r = semis.analyze("^SOX", frame, frame["close"])
    assert r["relative"] == {}


def test_analyze_index_has_no_volume():
    frame = _frame(np.linspace(100, 150, 400), volume=0)
    r = semis.analyze("^SOX", frame, None)
    assert r["volume"] == {}


def test_analyze_components_present():
    frame = _frame(np.linspace(100, 160, 400))
    r = semis.analyze("NVDA", frame, _frame(np.linspace(100, 120, 400))["close"])
    names = {c["name"] for c in r["components"]}
    assert "趋势结构" in names and "动量" in names


def test_history_note_for_short_history():
    """SNDK 这类拆分后历史短的标的应给出提示。"""
    r = semis.analyze("SNDK", _frame(np.linspace(100, 130, 150)), None)
    assert r["history_note"]


# ───────── 板块概览 ─────────

def test_summarize_structure():
    bench = _frame(np.linspace(100, 130, 400))["close"]
    results = [semis.analyze(s, _frame(np.linspace(100, 150, 400)), bench)
               for s, _, _, _ in semis.UNIVERSE]
    summary = semis.summarize(results)
    assert "groups" in summary and "leader" in summary and "laggard" in summary
    assert summary["count"] == len(semis.UNIVERSE)


def test_summarize_excludes_index_from_leader():
    """领涨领跌只应在可交易标的中选。"""
    bench = _frame(np.linspace(100, 130, 400))["close"]
    results = [semis.analyze(s, _frame(np.linspace(100, 150, 400)), bench)
               for s, _, _, _ in semis.UNIVERSE]
    summary = semis.summarize(results)
    assert not summary["leader"]["is_index"]
    assert not summary["laggard"]["is_index"]


def test_summarize_all_errors():
    assert semis.summarize([{"error": "x"}]) == {}


def test_summarize_group_order_preserved():
    bench = _frame(np.linspace(100, 130, 400))["close"]
    results = [semis.analyze(s, _frame(np.linspace(100, 150, 400)), bench)
               for s, _, _, _ in semis.UNIVERSE]
    groups = [g["group"] for g in semis.summarize(results)["groups"]]
    assert groups == [g for g in semis.GROUP_ORDER if g in groups]
