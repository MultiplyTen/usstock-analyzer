"""综合打分卡：加权合成 + 评级 + 分歧点识别。

设计要点：
1. 权重可配，自动归一化。
2. 分歧点是核心价值 —— 维度打架时明确标出，而不是糊成一句结论。
3. 缺失维度按剩余权重重新归一化，不静默当作 0 分拉低总分。
4. 每个结论都带置信度（维度一致性 + 数据完整度）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .factors import flow, macro as macro_factor, risk, technical, valuation
from .factors.base import FactorResult, stance_of

DIMENSION_ORDER = ("technical", "valuation", "flow", "macro", "risk")

RATING_BANDS = (
    (45, "强烈看多", "多维度共振向好"),
    (20, "偏多", "多数维度有利"),
    (-20, "中性", "多空力量均衡"),
    (-45, "偏空", "多数维度不利"),
)


@dataclass
class Divergence:
    """维度分歧点。"""
    bullish: str      # 看多维度
    bearish: str      # 看空维度
    spread: float     # 分差
    description: str


@dataclass
class Scorecard:
    symbol: str
    name: str
    sector: str
    score: float = 0.0
    rating: str = ""
    rating_note: str = ""
    confidence: str = ""
    factors: list[FactorResult] = field(default_factory=list)
    divergences: list[Divergence] = field(default_factory=list)
    highlights: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    price: float = 0.0
    change_pct: float = 0.0
    error: str = ""
    # 池内相对位置：绝对分受共同宏观环境拖累时，相对排名更有区分度
    rank: int = 0
    pool_size: int = 0
    percentile: float = 0.0
    relative_note: str = ""

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "name": self.name, "sector": self.sector,
            "score": round(self.score, 1), "rating": self.rating,
            "rating_note": self.rating_note, "confidence": self.confidence,
            "price": self.price, "change_pct": self.change_pct,
            "factors": [f.to_dict() for f in self.factors],
            "divergences": [vars(d) for d in self.divergences],
            "highlights": self.highlights, "concerns": self.concerns,
            "missing": self.missing, "error": self.error,
            "rank": self.rank, "pool_size": self.pool_size,
            "percentile": round(self.percentile, 1),
            "relative_note": self.relative_note,
        }


def _rate(score: float) -> tuple[str, str]:
    for threshold, label, note in RATING_BANDS:
        if score >= threshold:
            return label, note
    return "看空", "多数维度显著不利"


def _find_divergences(factors: list[FactorResult], threshold: float = 45) -> list[Divergence]:
    """找出显著打架的维度对。"""
    active = [f for f in factors if f.metrics]
    out = []
    for i, first in enumerate(active):
        for second in active[i + 1:]:
            spread = abs(first.score - second.score)
            if spread < threshold:
                continue
            if first.score > second.score:
                bull, bear = first, second
            else:
                bull, bear = second, first
            out.append(Divergence(
                bullish=bull.label, bearish=bear.label, spread=round(spread, 1),
                description=f"{bull.label}看多（{bull.score:+.0f}）但{bear.label}看空"
                            f"（{bear.score:+.0f}），相差 {spread:.0f} 分"))
    return sorted(out, key=lambda d: -d.spread)


def build(quote, macro_data: dict, weights: dict, benchmark_close=None) -> Scorecard:
    card = Scorecard(symbol=quote.symbol, name=quote.name or quote.symbol,
                     sector=quote.sector or "")

    if quote.error:
        card.error = quote.error
        card.rating, card.rating_note = "无法分析", quote.error
        return card

    frame = quote.daily
    if len(frame) >= 2:
        card.price = float(frame["close"].iloc[-1])
        card.change_pct = float(frame["close"].iloc[-1] / frame["close"].iloc[-2] - 1)

    # ── 逐维度计算 ──
    builders = {
        "technical": lambda: technical.analyze(quote),
        "valuation": lambda: valuation.analyze(quote),
        "flow": lambda: flow.analyze(quote),
        "macro": lambda: macro_factor.analyze(quote, macro_data, benchmark_close),
        "risk": lambda: risk.analyze(quote, benchmark_close),
    }
    for key in DIMENSION_ORDER:
        try:
            result = builders[key]()
        except Exception as exc:                      # 单维度失败不影响整体
            result = FactorResult(key=key, label=key, score=0.0,
                                  summary=f"计算失败：{type(exc).__name__}")
            result.warnings.append(str(exc))
        result.weight = float(weights.get(key, 1.0) or 0.0)
        card.factors.append(result)
        if not result.metrics:
            card.missing.append(result.label)

    # ── 加权合成（缺失维度剔除后重新归一化） ──
    active = [f for f in card.factors if f.metrics and f.weight > 0]
    total_weight = sum(f.weight for f in active)
    if total_weight > 0:
        card.score = sum(f.score * f.weight for f in active) / total_weight
    else:
        card.score = 0.0

    card.rating, card.rating_note = _rate(card.score)
    card.divergences = _find_divergences(card.factors)

    # ── 置信度：维度一致性 + 数据完整度 ──
    scores = [f.score for f in active]
    if len(scores) >= 2:
        spread = max(scores) - min(scores)
        consistency = max(0.0, 1 - spread / 160)
    else:
        consistency = 0.3
    completeness = len(active) / len(DIMENSION_ORDER)
    confidence_value = consistency * 0.55 + completeness * 0.45
    if confidence_value >= 0.7:
        card.confidence = "高"
    elif confidence_value >= 0.45:
        card.confidence = "中"
    else:
        card.confidence = "低"

    # ── 亮点与隐忧 ──
    for factor in sorted(active, key=lambda f: -f.score):
        if factor.score >= 25 and factor.summary:
            card.highlights.append(f"{factor.label}：{factor.summary}")
    for factor in sorted(active, key=lambda f: f.score):
        if factor.score <= -25 and factor.summary:
            card.concerns.append(f"{factor.label}：{factor.summary}")
    if card.divergences:
        card.concerns.insert(0, f"存在 {len(card.divergences)} 处维度分歧，"
                                f"最大分歧：{card.divergences[0].description}")
    return card


def normalize_weights(weights: dict) -> dict:
    """权重归一化到合计 1（用于展示）。"""
    clean = {key: float(weights.get(key, 1.0) or 0.0) for key in DIMENSION_ORDER}
    total = sum(clean.values())
    if total <= 0:
        return {key: 1 / len(DIMENSION_ORDER) for key in DIMENSION_ORDER}
    return {key: value / total for key, value in clean.items()}


def assign_relative_ranks(cards: list[Scorecard]) -> None:
    """计算池内相对排名与分位。

    为什么需要：宏观维度对所有标的方向一致（利率高位时全体承压），
    会把绝对分整体压向同一区间，导致评级失去区分度。
    相对排名回答的是「在这批标的中谁相对更好」，与绝对评级互补。
    """
    valid = [c for c in cards if not c.error]
    if not valid:
        return
    ordered = sorted(valid, key=lambda c: -c.score)
    total = len(ordered)
    for index, card in enumerate(ordered, 1):
        card.rank = index
        card.pool_size = total
        card.percentile = (1 - (index - 1) / total) * 100 if total > 1 else 100.0
        if index == 1:
            card.relative_note = f"池内最强（{index}/{total}）"
        elif index == total:
            card.relative_note = f"池内最弱（{index}/{total}）"
        elif index <= total / 3:
            card.relative_note = f"池内偏强（{index}/{total}）"
        elif index > total * 2 / 3:
            card.relative_note = f"池内偏弱（{index}/{total}）"
        else:
            card.relative_note = f"池内居中（{index}/{total}）"
