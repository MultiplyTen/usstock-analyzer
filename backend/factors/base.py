"""因子输出统一结构。"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Metric:
    """单个可解释指标。"""
    key: str
    label: str          # 中文名
    value: float | None # 原始值
    display: str        # 展示文本
    score: float        # 该指标得分 -100~100
    note: str = ""      # 解读


@dataclass
class FactorResult:
    """单个维度的分析结果。"""
    key: str            # technical / valuation / flow / macro / risk
    label: str          # 中文维度名
    score: float = 0.0  # 维度总分 -100~100（正=有利）
    weight: float = 1.0
    stance: str = ""    # 有利 / 中性 / 不利
    summary: str = ""   # 一句话结论
    metrics: list[Metric] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def stance_of(score: float) -> str:
    if score >= 25:
        return "有利"
    if score <= -25:
        return "不利"
    return "中性"
