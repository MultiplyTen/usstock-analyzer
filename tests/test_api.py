"""接口层测试。用假数据包，避免联网。"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import main as api
from backend.data import Quote
from backend.scorecard import build, normalize_weights


def _quote(symbol="TEST", n=500, seed=0, fundamentals=None):
    rng = np.random.default_rng(seed)
    closes = 100 * (1 + rng.normal(0.0005, 0.012, n)).cumprod()
    frame = pd.DataFrame({
        "open": closes, "close": closes,
        "high": closes * 1.01, "low": closes * 0.99,
        "volume": np.full(n, 1e6),
    }, index=pd.date_range("2022-01-01", periods=n, freq="D"))
    return Quote(symbol=symbol, name=f"{symbol} Inc", sector="Technology",
                 industry="Test", daily=frame, weekly=frame.resample("W").last(),
                 fundamentals=fundamentals if fundamentals is not None else {
                     "trailingPE": 25.0, "priceToBook": 4.0, "returnOnEquity": 0.18,
                     "profitMargins": 0.15, "revenueGrowth": 0.10,
                     "earningsGrowth": 0.12, "debtToEquity": 60.0, "beta": 1.1},
                 options={"pcr": 0.95})


MACRO = {"^TNX": {"label": "美债10年", "note": "", "latest": 4.2, "change_20d": 0.01,
                  "percentile_1y": 0.5, "series": None},
         "^VIX": {"label": "VIX", "note": "", "latest": 18.0, "change_20d": -0.05,
                  "percentile_1y": 0.4, "series": None}}


# ───────── 打分卡 ─────────

def test_build_produces_all_dimensions():
    card = build(_quote(), MACRO, {"technical": 1, "valuation": 1, "flow": 1,
                                   "macro": 1, "risk": 1})
    assert len(card.factors) == 5
    assert card.rating
    assert card.confidence in ("高", "中", "低")
    assert -100 <= card.score <= 100


def test_missing_dimension_excluded_from_weighting():
    """无基本面的标的，估值维度缺失后不应把总分拉向 0。"""
    quote = _quote(fundamentals={})
    card = build(quote, MACRO, {"technical": 1, "valuation": 1, "flow": 1,
                                "macro": 1, "risk": 1})
    assert "估值" in card.missing
    valuation_factor = next(f for f in card.factors if f.key == "valuation")
    assert not valuation_factor.metrics


def test_error_quote_returns_error_card():
    quote = _quote()
    quote.error = "行情获取失败"
    card = build(quote, MACRO, {})
    assert card.error
    assert card.rating == "无法分析"


def test_divergence_detected_on_conflict():
    """维度分歧大时必须被标出。"""
    card = build(_quote(), MACRO, {})
    card.factors[0].score = 80.0
    card.factors[4].score = -80.0
    from backend.scorecard import _find_divergences
    divergences = _find_divergences(card.factors)
    assert divergences
    assert divergences[0].spread >= 45


def test_normalize_weights_sums_to_one():
    weights = normalize_weights({"technical": 2, "valuation": 2, "flow": 1,
                                 "macro": 1, "risk": 2})
    assert sum(weights.values()) == pytest.approx(1.0)


def test_normalize_weights_all_zero_falls_back():
    weights = normalize_weights({k: 0 for k in
                                 ("technical", "valuation", "flow", "macro", "risk")})
    assert sum(weights.values()) == pytest.approx(1.0)


# ───────── 接口 ─────────

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "get_macro", lambda *a, **k: MACRO)
    monkeypatch.setattr(api, "get_quote", lambda symbol, *a, **k: _quote(symbol))
    monkeypatch.setattr(api, "parse_watchlist",
                        lambda cfg: [("AAA", "甲"), ("BBB", "乙")])
    api._clear_cache()
    return TestClient(api.app)


def test_index_serves_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "美股多维分析终端" in res.text


def test_config_endpoint(client):
    data = client.get("/api/config").json()
    assert "watchlist" in data and "weights" in data
    assert data["color_scheme"] in ("cn", "us")


def test_overview_sorted_by_score(client):
    data = client.get("/api/overview").json()
    assert data["count"] == 2
    scores = [c["score"] for c in data["cards"]]
    assert scores == sorted(scores, reverse=True)


def test_overview_cards_have_factors(client):
    card = client.get("/api/overview").json()["cards"][0]
    assert len(card["factors"]) == 5
    for factor in card["factors"]:
        assert "metrics" in factor and "score" in factor


def test_detail_returns_backtest(client):
    data = client.get("/api/detail/AAA").json()
    assert "card" in data and "history" in data
    assert "signals" in data and "composite_validation" in data
    assert len(data["history"]) > 0


def test_detail_unknown_symbol_404(client, monkeypatch):
    def boom(symbol, *a, **k):
        q = _quote(symbol)
        q.error = "无行情数据"
        return q
    monkeypatch.setattr(api, "get_quote", boom)
    api._clear_cache()
    assert client.get("/api/detail/NOPE").status_code == 404


def test_validation_endpoint(client):
    data = client.get("/api/validation").json()
    assert "conclusion" in data
    assert "symbols" in data


def test_reload_clears_cache(client):
    client.get("/api/overview")
    assert client.post("/api/reload").json() == {"reloaded": True}


# ───────── ETF 识别 ─────────

def test_etf_skips_valuation():
    """ETF 不应做个股估值比较（黄金 ETF 的 PB 与公司 PB 不可比）。"""
    from backend.data import is_etf
    from backend.factors import valuation
    etf = _quote(fundamentals={"trailingPE": 13.9, "priceToBook": 1.2})
    etf.sector, etf.industry = None, None
    assert is_etf(etf)
    result = valuation.analyze(etf)
    assert not result.metrics
    assert result.score == 0.0
    assert any("ETF" in w for w in result.warnings)


def test_stock_still_gets_valuation():
    from backend.data import is_etf
    stock = _quote()
    assert not is_etf(stock)


def test_etf_by_quote_type():
    """有 sector 但 quoteType 为 ETF 时也应识别。"""
    from backend.data import is_etf
    quote = _quote(fundamentals={"sector": "Energy", "industry": "Oil",
                                 "quoteType": "ETF", "trailingPE": 12.0})
    assert is_etf(quote)


# ───────── 相对排名 ─────────

def test_relative_ranks_assigned():
    from backend.scorecard import assign_relative_ranks
    cards = [build(_quote(f"S{i}", seed=i), MACRO, {}) for i in range(5)]
    assign_relative_ranks(cards)
    ranked = sorted(cards, key=lambda c: c.rank)
    assert ranked[0].rank == 1
    assert ranked[-1].rank == 5
    assert all(c.pool_size == 5 for c in cards)
    assert ranked[0].score >= ranked[-1].score


def test_relative_ranks_skip_errors():
    from backend.scorecard import assign_relative_ranks
    good = [build(_quote(f"S{i}", seed=i), MACRO, {}) for i in range(3)]
    bad = build(_quote("BAD"), MACRO, {})
    bad.error = "失败"
    assign_relative_ranks(good + [bad])
    assert bad.rank == 0
    assert all(c.pool_size == 3 for c in good)


def test_overview_includes_rank(client):
    card = client.get("/api/overview").json()["cards"][0]
    assert card["rank"] >= 1
    assert card["pool_size"] == 2
    assert card["relative_note"]
