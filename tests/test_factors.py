"""映射函数与因子标定的回归测试。

重点锁定两件容易出错的事：
1. 中性输入必须得 0 分（不能因为区间中点≠中性点而偏移）。
2. 方向必须正确（风险低=得分高，估值贵=得分低）。
"""
import numpy as np
import pandas as pd
import pytest

from backend.factors import indicators as ind
from backend.factors.base import Metric, FactorResult, stance_of


# ───────────── ramp / scale 语义 ─────────────

def test_ramp_neutral_is_zero():
    """neutral 处必须精确为 0。"""
    for neutral, extreme in [(50, 72), (50, 30), (-0.25, -0.05), (0.30, 0.15),
                             (1.0, 0.55), (0.12, 0.30), (20.0, 30.0), (0.5, 1.0)]:
        assert abs(ind.ramp(neutral, neutral, extreme)) < 1e-9


def test_ramp_extreme_is_full_score():
    """extreme 处必须为 +100，与 extreme 在 neutral 哪一侧无关。"""
    assert ind.ramp(72, 50, 72) == pytest.approx(100)
    assert ind.ramp(30, 50, 30) == pytest.approx(100)     # 约定：extreme 恒为满分
    assert ind.ramp(0.15, 0.30, 0.15) == pytest.approx(100)
    assert ind.ramp(-0.05, -0.25, -0.05) == pytest.approx(100)


def test_ramp_mirror_side_is_negative():
    """镜像侧必须为 -100。"""
    assert ind.ramp(28, 50, 72) == pytest.approx(-100)
    assert ind.ramp(72, 50, 30) == pytest.approx(-100)
    assert ind.ramp(0.45, 0.30, 0.15) == pytest.approx(-100)


def test_ramp_clamps_beyond_extreme():
    """超出 extreme 后截断，不外推。"""
    assert ind.ramp(90, 50, 72) == pytest.approx(100)
    assert ind.ramp(10, 50, 72) == pytest.approx(-100)


def test_ramp_degenerate_range():
    """neutral == extreme 时返回 0 而非除零。"""
    assert ind.ramp(5, 5, 5) == 0.0


def test_scale_midpoint_is_zero():
    """scale 的中点为 0（区别于 ramp 的 neutral）。"""
    assert ind.scale(0, -10, 10) == pytest.approx(0)
    assert ind.scale(10, -10, 10) == pytest.approx(100)
    assert ind.scale(-10, -10, 10) == pytest.approx(-100)


# ───────────── 指标正确性 ─────────────

def _frame(closes, spread=0.01):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "close": closes,
        "high": closes * (1 + spread), "low": closes * (1 - spread),
        "volume": np.full(len(closes), 1e6),
    }, index=pd.date_range("2024-01-01", periods=len(closes), freq="D"))


def test_rsi_bounds_and_direction():
    """RSI 必须在 0-100，且单调上涨时偏高、下跌时偏低。"""
    up = _frame(np.linspace(100, 200, 80))
    down = _frame(np.linspace(200, 100, 80))
    assert ind.rsi(up["close"]).iloc[-1] > 70
    assert ind.rsi(down["close"]).iloc[-1] < 30
    series = ind.rsi(_frame(np.linspace(100, 200, 80))["close"]).dropna()
    assert series.between(0, 100).all()


def test_rsi_flat_is_neutral():
    """横盘时 RSI 应接近 50。"""
    flat = _frame(np.full(60, 100.0))
    assert 40 < ind.rsi(flat["close"]).iloc[-1] < 60


def test_max_drawdown_is_negative_or_zero():
    """最大回撤必须是负值或 0。"""
    frame = _frame([100, 120, 90, 110, 80, 100])
    mdd = ind.max_drawdown(frame["close"])
    assert mdd <= 0
    assert mdd == pytest.approx(-1 / 3, abs=1e-6)   # 120 -> 80


def test_max_drawdown_uptrend_is_zero():
    """单调上涨时回撤为 0。"""
    assert ind.max_drawdown(_frame([100, 110, 120, 130])["close"]) == pytest.approx(0)


def test_annualized_volatility_positive():
    frame = _frame(np.random.default_rng(0).normal(100, 3, 300))
    assert ind.annualized_volatility(frame["close"]) > 0


def test_downside_volatility_ignores_gains():
    """下行波动率只看下跌，纯上涨时应为 0。"""
    up = _frame(np.linspace(100, 200, 120))
    assert ind.downside_volatility(up["close"]) == pytest.approx(0, abs=1e-9)


def test_beta_of_self_is_one():
    series = _frame(np.random.default_rng(1).normal(100, 2, 300))["close"]
    assert ind.beta(series, series) == pytest.approx(1.0, abs=1e-6)


def test_beta_of_double_leverage_is_two():
    """两倍杠杆的序列相对自身基准 beta 应为 2。"""
    rng = np.random.default_rng(2)
    base = pd.Series(rng.normal(0, 0.01, 400))
    bench = 100 * (1 + base).cumprod()
    asset = 100 * (1 + 2 * base).cumprod()
    assert ind.beta(asset, bench) == pytest.approx(2.0, abs=0.05)


def test_relative_strength_outperform():
    """跑赢基准时为正，跑输为负。"""
    base = pd.Series(np.linspace(100, 200, 60))
    stronger = pd.Series(np.linspace(100, 300, 60))
    weaker = pd.Series(np.linspace(100, 150, 60))
    assert ind.relative_strength(stronger, base, 60) > 0
    assert ind.relative_strength(weaker, base, 60) < 0


def test_relative_strength_too_short_returns_zero():
    """窗口不足 5 日时返回 0，不做不可靠的比较。"""
    assert ind.relative_strength(pd.Series([100, 110, 130]),
                                 pd.Series([100, 105, 110]), 2) == 0.0


def test_obv_follows_direction():
    """OBV 上涨日累加、下跌日扣减。"""
    frame = _frame([100, 101, 102], spread=0.001)
    frame["volume"] = [1000, 2000, 3000]
    assert ind.obv(frame).iloc[-1] == pytest.approx(5000)


def test_atr_positive():
    frame = _frame(np.random.default_rng(3).normal(100, 2, 100))
    assert ind.atr(frame).dropna().gt(0).all()


# ───────────── 因子方向（关键回归） ─────────────

class FakeQuote:
    """构造可控的假数据包。"""

    def __init__(self, closes, fundamentals=None, symbol="TEST", sector="Technology"):
        self.symbol = symbol
        self.name = symbol
        self.sector = sector
        self.industry = "Test"
        self.daily = _frame(closes)
        self.weekly = self.daily.resample("W").last()
        self.fundamentals = fundamentals or {}
        self.options = {}
        self.error = ""


def test_risk_score_higher_for_calm_asset():
    """低波动标的的风险得分必须高于高波动标的。"""
    from backend.factors import risk
    rng = np.random.default_rng(4)
    calm = FakeQuote(100 * (1 + rng.normal(0.0005, 0.004, 400)).cumprod())
    wild = FakeQuote(100 * (1 + rng.normal(0.0005, 0.030, 400)).cumprod())
    assert risk.analyze(calm).score > risk.analyze(wild).score + 20


def test_technical_score_higher_for_uptrend():
    """上涨趋势的技术得分必须高于下跌趋势。"""
    from backend.factors import technical
    up = FakeQuote(np.linspace(100, 180, 400))
    down = FakeQuote(np.linspace(180, 100, 400))
    assert technical.analyze(up).score > technical.analyze(down).score + 20


def test_valuation_score_higher_for_cheap():
    """低估值标的的估值得分必须高于高估值标的。"""
    from backend.factors import valuation
    cheap = FakeQuote(np.linspace(100, 120, 300),
                      {"trailingPE": 10.0, "priceToBook": 1.5, "returnOnEquity": 0.12,
                       "profitMargins": 0.10, "revenueGrowth": 0.06, "earningsGrowth": 0.06,
                       "debtToEquity": 100.0})
    pricey = FakeQuote(np.linspace(100, 120, 300),
                       {"trailingPE": 55.0, "priceToBook": 15.0, "returnOnEquity": 0.12,
                        "profitMargins": 0.10, "revenueGrowth": 0.06, "earningsGrowth": 0.06,
                        "debtToEquity": 100.0})
    assert valuation.analyze(cheap).score > valuation.analyze(pricey).score + 20


def test_valuation_neutral_inputs_score_near_zero():
    """全部指标取中性值时，估值得分应接近 0。"""
    from backend.factors import valuation
    neutral = FakeQuote(np.linspace(100, 120, 300),
                        {"trailingPE": 32.0, "priceToBook": 8.5, "returnOnEquity": 0.12,
                         "profitMargins": 0.10, "revenueGrowth": 0.06, "earningsGrowth": 0.16,
                         "debtToEquity": 100.0})
    assert abs(valuation.analyze(neutral).score) < 15


def test_factor_missing_data_returns_zero_not_crash():
    """数据缺失时应返回 0 分并带警告，而不是抛异常。"""
    from backend.factors import technical, valuation, flow, risk
    empty = FakeQuote(np.linspace(100, 101, 10))
    for module in (technical, valuation, flow, risk):
        result = module.analyze(empty)
        assert result.score == 0.0
        assert result.warnings


def test_factor_scores_within_bounds():
    """所有维度得分必须在 -100~100。"""
    from backend.factors import technical, valuation, flow, risk
    rng = np.random.default_rng(5)
    quote = FakeQuote(100 * (1 + rng.normal(0.001, 0.02, 500)).cumprod(),
                      {"trailingPE": 25.0, "priceToBook": 4.0, "returnOnEquity": 0.20,
                       "profitMargins": 0.15, "revenueGrowth": 0.10, "earningsGrowth": 0.12,
                       "debtToEquity": 60.0, "beta": 1.1})
    for module in (technical, valuation, flow, risk):
        result = module.analyze(quote)
        assert -100 <= result.score <= 100
        for metric in result.metrics:
            assert -100 <= metric.score <= 100


def test_stance_thresholds():
    assert stance_of(30) == "有利"
    assert stance_of(-30) == "不利"
    assert stance_of(0) == "中性"
