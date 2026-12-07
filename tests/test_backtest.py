"""回测与评分有效性自检的测试。"""
import numpy as np
import pandas as pd
import pytest

from backend import backtest as bt
from backend import validation as val


def _frame(closes):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "close": closes,
        "high": closes * 1.01, "low": closes * 0.99,
        "volume": np.full(len(closes), 1e6),
    }, index=pd.date_range("2020-01-01", periods=len(closes), freq="D"))


# ───────────── 无未来函数（最关键） ─────────────

def test_forward_returns_exclude_signal_day():
    """未来收益必须从 t+1 起算，不能包含 t 日收盘后的信息。"""
    close = pd.Series([100.0, 110.0, 121.0, 133.1])
    forward = bt._forward_returns(close, 1)
    # t=0 的未来收益 = close[1]/close[0]-1
    assert forward.iloc[0] == pytest.approx(0.10)
    assert forward.iloc[-1] != forward.iloc[-1]  # 末尾为 NaN


def test_forward_returns_horizon():
    close = pd.Series([100.0, 110.0, 121.0, 133.1, 146.41])
    forward = bt._forward_returns(close, 2)
    assert forward.iloc[0] == pytest.approx(0.21)


def test_signal_stats_requires_min_samples():
    """样本少于 8 个时不做统计，避免小样本误导。"""
    close = pd.Series(np.linspace(100, 120, 30))
    signal = pd.Series([True] * 3 + [False] * 27)
    assert bt.signal_stats(close, signal, 5) is None


def test_signal_stats_known_outcome():
    """构造已知结果：信号后必涨。"""
    closes = [100.0]
    for _ in range(100):
        closes.append(closes[-1] * 1.01)
    frame = _frame(closes)
    signal = pd.Series(False, index=frame.index)
    signal.iloc[10:40] = True
    stats = bt.signal_stats(frame["close"], signal, 5)
    assert stats is not None
    assert stats["win_rate"] == pytest.approx(1.0)
    assert stats["avg_return"] > 0
    assert stats["samples"] == 30


def test_signal_stats_edge_vs_baseline():
    """edge 必须是信号收益减无条件收益。"""
    rng = np.random.default_rng(0)
    frame = _frame(100 * (1 + rng.normal(0, 0.01, 400)).cumprod())
    signal = pd.Series(rng.random(400) < 0.3, index=frame.index)
    stats = bt.signal_stats(frame["close"], signal, 5)
    if stats:
        assert stats["edge"] == pytest.approx(
            stats["avg_return"] - stats["baseline_return"], abs=1e-12)


def test_profit_factor_none_when_no_losses():
    """无亏损样本时盈亏比应为 None 而非除零。"""
    closes = [100.0]
    for _ in range(100):
        closes.append(closes[-1] * 1.01)
    frame = _frame(closes)
    signal = pd.Series(True, index=frame.index)
    stats = bt.signal_stats(frame["close"], signal, 5)
    assert stats["profit_factor"] is None


# ───────────── 回测健壮性 ─────────────

def test_backtest_symbol_insufficient_data():
    assert bt.backtest_symbol(_frame(np.linspace(100, 110, 50))) == {}


def test_backtest_symbol_returns_structure():
    rng = np.random.default_rng(1)
    frame = _frame(100 * (1 + rng.normal(0.0005, 0.012, 900)).cumprod())
    result = bt.backtest_symbol(frame, horizons=(5, 20))
    assert isinstance(result, dict)
    for key, value in result.items():
        assert "label" in value and "horizons" in value
        for horizon, stats in value["horizons"].items():
            assert 0 <= stats["win_rate"] <= 1
            assert stats["samples"] >= 8


def test_composite_backtest_insufficient_data():
    assert bt.composite_backtest(_frame(np.linspace(100, 110, 100)), {}) == {}


def test_composite_backtest_buckets_cover_range():
    rng = np.random.default_rng(2)
    frame = _frame(100 * (1 + rng.normal(0.0005, 0.012, 1200)).cumprod())
    result = bt.composite_backtest(frame, {"technical": 1.0, "risk": 1.0})
    if result:
        for horizons in result.values():
            for stats in horizons.values():
                assert 0 <= stats["win_rate"] <= 1


# ───────────── 有效性检验 ─────────────

def test_spearman_perfect_monotonic():
    assert val.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert val.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_degenerate_returns_none():
    assert val.spearman([1, 1, 1], [1, 2, 3]) is None
    assert val.spearman([1, 2], [1, 2]) is None


def test_validate_composite_detects_monotone():
    """单调递减的分档应判定为有效。"""
    buckets = {
        "强势(>30)": {"20": {"samples": 100, "avg_return": 0.030, "win_rate": 0.70}},
        "偏强(10~30)": {"20": {"samples": 100, "avg_return": 0.020, "win_rate": 0.62}},
        "中性(-10~10)": {"20": {"samples": 100, "avg_return": 0.010, "win_rate": 0.55}},
        "偏弱(-30~-10)": {"20": {"samples": 100, "avg_return": 0.000, "win_rate": 0.48}},
        "弱势(<-30)": {"20": {"samples": 100, "avg_return": -0.010, "win_rate": 0.40}},
    }
    result = val.validate_composite(buckets)
    assert result["valid"] is True
    assert result["best_bucket"] == "强势(>30)"


def test_validate_composite_detects_mean_reversion():
    """弱势档收益最高时，必须判定为无效并说明均值回归。"""
    buckets = {
        "强势(>30)": {"20": {"samples": 100, "avg_return": 0.010, "win_rate": 0.55}},
        "偏强(10~30)": {"20": {"samples": 100, "avg_return": 0.012, "win_rate": 0.56}},
        "中性(-10~10)": {"20": {"samples": 100, "avg_return": 0.011, "win_rate": 0.55}},
        "偏弱(-30~-10)": {"20": {"samples": 100, "avg_return": 0.013, "win_rate": 0.56}},
        "弱势(<-30)": {"20": {"samples": 100, "avg_return": 0.030, "win_rate": 0.68}},
    }
    result = val.validate_composite(buckets)
    assert result["valid"] is False
    assert result["best_bucket"] == "弱势(<-30)"
    assert "均值回归" in result["conclusion"]
    assert "不要把低分当作卖出信号" in result["conclusion"]


def test_validate_composite_insufficient_buckets():
    result = val.validate_composite({"强势(>30)": {"20": {"samples": 10, "avg_return": 0.01,
                                                           "win_rate": 0.5}}})
    assert result["valid"] is None


def test_aggregate_validation_pools_samples():
    """跨标的汇总应按样本数加权。"""
    per_symbol = {
        "A": {"强势(>30)": {"20": {"samples": 100, "avg_return": 0.02, "win_rate": 0.6}},
              "中性(-10~10)": {"20": {"samples": 100, "avg_return": 0.01, "win_rate": 0.5}},
              "弱势(<-30)": {"20": {"samples": 100, "avg_return": 0.00, "win_rate": 0.4}}},
        "B": {"强势(>30)": {"20": {"samples": 300, "avg_return": 0.04, "win_rate": 0.7}},
              "中性(-10~10)": {"20": {"samples": 300, "avg_return": 0.02, "win_rate": 0.5}},
              "弱势(<-30)": {"20": {"samples": 300, "avg_return": 0.00, "win_rate": 0.4}}},
    }
    result = val.aggregate_validation(per_symbol)
    assert result["symbols"] == 2
    assert result["total_samples"] == 1200
    # B 样本多，汇总应更接近 B
    strong = result["avg_returns"][result["labels"].index("强势(>30)")]
    assert strong == pytest.approx((0.02 * 100 + 0.04 * 300) / 400, abs=1e-6)
