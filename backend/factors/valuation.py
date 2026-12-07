"""估值因子：PE/PB 相对行业基准 + 盈利质量 + 增长匹配度。"""
from __future__ import annotations

from .base import FactorResult, Metric, stance_of
from . import indicators as ind
from ..data import SECTOR_BENCHMARK, DEFAULT_BENCHMARK, is_etf


def analyze(quote) -> FactorResult:
    result = FactorResult(key="valuation", label="估值")
    fund = quote.fundamentals or {}

    # ETF / 基金 / 商品不做个股估值比较：它们是一篮子资产，
    # 与单只股票的 PE、PB 基准不可比（黄金 ETF 的「市净率」没有意义）。
    if is_etf(quote):
        result.summary = "ETF/基金不适用个股估值比较，本维度不计入总分。"
        result.warnings.append("ETF 无可比估值基准")
        return result

    if not fund:
        result.summary = "无基本面数据，估值维度不评估。"
        result.warnings.append("无基本面数据")
        return result

    benchmark = SECTOR_BENCHMARK.get(quote.sector, DEFAULT_BENCHMARK)

    # ── PE 相对行业基准（ratio=1 即行业均值时得分应为 0） ──
    pe = fund.get("trailingPE")
    if pe and pe > 0:
        ratio = pe / benchmark["pe"]
        pe_score = (ind.ramp(ratio, 1.0, 0.55) if ratio < 1.0
                    else -ind.ramp(ratio, 1.0, 1.7))
        if ratio < 0.85:
            note = f"较{quote.sector or '行业'}均值折价 {(1 - ratio) * 100:.0f}%"
        elif ratio > 1.15:
            note = f"较{quote.sector or '行业'}均值溢价 {(ratio - 1) * 100:.0f}%"
        else:
            note = "接近行业均值"
        result.metrics.append(Metric(
            key="pe", label="市盈率 PE(TTM)", value=pe,
            display=f"{pe:.1f}（行业基准 {benchmark['pe']:.0f}）",
            score=pe_score, note=note))
    else:
        result.warnings.append("PE 缺失或为负（亏损企业）")

    # ── ROE（先算，PB 需要它做校正） ──
    roe = fund.get("returnOnEquity")

    # ── PB 相对行业基准 ──
    pb = fund.get("priceToBook")
    if pb and pb > 0:
        ratio = pb / benchmark["pb"]
        pb_score = (ind.ramp(ratio, 1.0, 0.5) if ratio < 1.0
                    else -ind.ramp(ratio, 1.0, 1.8))
        pb_note = ("低于行业基准" if ratio < 0.8 else
                   ("高于行业基准" if ratio > 1.25 else "接近行业基准"))
        # 高 ROE 公司的 PB 天然偏高（大量回购压低净资产），PB 失去可比性
        if roe is not None and roe > 0.40 and pb_score < 0:
            pb_score *= 0.35
            pb_note += f"；但 ROE 高达 {roe * 100:.0f}%，高 PB 主要源于回购压低净资产，参考性下降"
        result.metrics.append(Metric(
            key="pb", label="市净率 PB", value=pb,
            display=f"{pb:.2f}（行业基准 {benchmark['pb']:.1f}）",
            score=pb_score, note=pb_note))

    # ── 盈利质量：ROE（12% 为中性） ──
    if roe is not None:
        roe_score = ind.ramp(roe, 0.12, 0.30)
        result.metrics.append(Metric(
            key="roe", label="净资产收益率 ROE", value=roe,
            display=f"{roe * 100:.1f}%", score=roe_score,
            note="ROE>15% 为优质" if roe > 0.15 else ("ROE 偏低" if roe < 0.08 else "ROE 中等")))

    # ── 净利率（10% 为中性） ──
    margin = fund.get("profitMargins")
    if margin is not None:
        margin_score = ind.ramp(margin, 0.10, 0.25)
        result.metrics.append(Metric(
            key="margin", label="净利率", value=margin,
            display=f"{margin * 100:.1f}%", score=margin_score,
            note="利润率厚实" if margin > 0.15 else ("利润率薄" if margin < 0.05 else "利润率中等")))

    # ── 增长：营收（6% 为中性） ──
    revenue_growth = fund.get("revenueGrowth")
    if revenue_growth is not None:
        growth_score = ind.ramp(revenue_growth, 0.06, 0.25)
        result.metrics.append(Metric(
            key="revenue_growth", label="营收增速", value=revenue_growth,
            display=f"{revenue_growth * 100:+.1f}%", score=growth_score,
            note="营收加速" if revenue_growth > 0.15 else
                 ("营收收缩" if revenue_growth < 0 else "营收温和增长")))

    # ── PEG：增长是否匹配估值（1.5 为中性；用盈利增速，缺失时退回营收增速） ──
    growth_for_peg = fund.get("earningsGrowth")
    growth_label = "盈利增速"
    if growth_for_peg is None or growth_for_peg <= 0.01:
        growth_for_peg = fund.get("revenueGrowth")
        growth_label = "营收增速"
    if pe and pe > 0 and growth_for_peg and growth_for_peg > 0.01:
        peg = pe / (growth_for_peg * 100)
        peg_score = (ind.ramp(peg, 1.5, 0.7) if peg < 1.5
                     else -ind.ramp(peg, 1.5, 3.0))
        result.metrics.append(Metric(
            key="peg", label=f"PEG（PE/{growth_label}）", value=peg,
            display=f"{peg:.2f}", score=peg_score,
            note="PEG<1 增长未被充分定价" if peg < 1 else
                 ("PEG>2 估值透支增长" if peg > 2 else "PEG 合理")))
    else:
        result.warnings.append("PEG 无法计算（增速为负或缺失）")

    # ── 负债水平（100% 为中性） ──
    debt = fund.get("debtToEquity")
    if debt is not None:
        debt_score = ind.ramp(debt, 100.0, 20.0)
        result.metrics.append(Metric(
            key="debt", label="负债权益比", value=debt,
            display=f"{debt:.0f}%", score=debt_score,
            note="杠杆偏高" if debt > 150 else ("财务稳健" if debt < 50 else "杠杆适中")))

    if not result.metrics:
        result.summary = "估值指标全部缺失。"
        result.warnings.append("无有效估值指标")
        return result

    weights = {"pe": 0.28, "pb": 0.12, "roe": 0.20, "margin": 0.12,
               "revenue_growth": 0.16, "peg": 0.07, "debt": 0.05}
    total_weight = sum(weights.get(m.key, 0) for m in result.metrics)
    if total_weight > 0:
        total = sum(m.score * weights.get(m.key, 0) for m in result.metrics) / total_weight
    else:
        total = 0.0
    result.score = round(ind.clamp(total), 1)
    result.stance = stance_of(result.score)

    if result.score >= 25:
        result.summary = "估值有吸引力，盈利质量支撑当前价格。"
    elif result.score <= -25:
        result.summary = "估值偏贵，盈利质量不足以支撑当前溢价。"
    else:
        result.summary = "估值处于合理区间，未见明显高低估。"
    return result
