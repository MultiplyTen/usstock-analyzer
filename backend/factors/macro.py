"""宏观因子：利率环境 / VIX / 美元 / 相对大盘强弱。

注意：宏观维度对不同类型标的的影响方向不同。
高估值成长股对利率上行敏感；价值股、金融股相对受益。
这里按标的的 Beta 与估值水平动态调整利率敏感度。
"""
from __future__ import annotations

from .base import FactorResult, Metric, stance_of
from . import indicators as ind


def analyze(quote, macro: dict, benchmark_close=None) -> FactorResult:
    result = FactorResult(key="macro", label="宏观环境")
    if not macro:
        result.summary = "宏观数据缺失。"
        result.warnings.append("宏观数据缺失")
        return result

    fund = quote.fundamentals or {}
    beta_value = fund.get("beta") or 1.0
    pe = fund.get("trailingPE") or 22.0
    # 估值越高、beta 越大，对利率上行的敏感度越高
    rate_sensitivity = min(1.5, max(0.3, (pe / 25.0) * max(0.5, beta_value)))

    # ── 利率环境：美债10年 ──
    tnx = macro.get("^TNX")
    if tnx:
        level = tnx["latest"]
        change = tnx["change_20d"] or 0.0
        rank = tnx["percentile_1y"]
        # rank=0.5 为中性。利率高分位 + 上行 = 压制估值
        pressure = (ind.ramp(rank, 0.5, 1.0) * 0.6
                    + ind.ramp(change, 0.0, 0.10) * 0.4)
        rate_score = ind.clamp(-pressure * rate_sensitivity * 0.75)
        result.metrics.append(Metric(
            key="rate", label="美债10年利率", value=level,
            display=f"{level:.2f}%（20日 {change * 100:+.1f}%，1年分位 {rank * 100:.0f}%）",
            score=rate_score,
            note=f"利率处于历史高位，按本标的敏感度 {rate_sensitivity:.2f} 折算"
                 if rank > 0.7 else "利率环境相对温和"))

    # ── 短端利率：政策预期 ──
    irx = macro.get("^IRX")
    if irx:
        change = irx["change_20d"] or 0.0
        irx_score = ind.clamp(-ind.ramp(change, 0.0, 0.12) * rate_sensitivity * 0.6)
        result.metrics.append(Metric(
            key="short_rate", label="美债13周利率", value=irx["latest"],
            display=f"{irx['latest']:.2f}%（20日 {change * 100:+.1f}%）",
            score=irx_score,
            note="短端快速上行通常伴随紧缩预期" if change > 0.03 else "短端利率平稳"))

    # ── VIX：市场风险偏好 ──
    vix = macro.get("^VIX")
    if vix:
        level = vix["latest"]
        if level > 30:
            vix_score, vix_note = -70.0, "市场极度恐慌，风险资产承压"
        elif level > 25:
            vix_score, vix_note = -35.0, "市场偏恐慌，波动加剧"
        elif level < 14:
            vix_score, vix_note = 25.0, "市场极度平静，风险偏好高（也需警惕自满）"
        else:
            # 20 为中性，30 是不利方向，取负
            vix_score, vix_note = -ind.ramp(level, 20.0, 30.0) * 0.6, "波动率处于正常区间"
        result.metrics.append(Metric(
            key="vix", label="VIX 恐慌指数", value=level,
            display=f"{level:.1f}", score=vix_score, note=vix_note))

    # ── 美元指数 ──
    dollar = macro.get("DX-Y.NYB")
    if dollar:
        change = dollar["change_20d"] or 0.0
        rank = dollar["percentile_1y"]
        # 美元走强对跨国企业海外收入不利，整体偏压制（rank 0.5 为中性）
        dollar_score = ind.clamp(-(ind.ramp(rank, 0.5, 1.0) * 35
                                    + ind.ramp(change, 0.0, 0.08) * 40))
        result.metrics.append(Metric(
            key="dollar", label="美元指数", value=dollar["latest"],
            display=f"{dollar['latest']:.1f}（20日 {change * 100:+.1f}%）",
            score=dollar_score,
            note="美元强势压制海外收入与风险资产" if rank > 0.7 else "美元中性"))

    # ── 相对大盘强弱：标的 vs 标普500 ──
    if benchmark_close is not None and len(benchmark_close) > 60 and len(quote.daily) > 60:
        rs60 = ind.relative_strength(quote.daily["close"], benchmark_close, 60)
        rs20 = ind.relative_strength(quote.daily["close"], benchmark_close, 20)
        rs_score = ind.clamp(ind.ramp(rs60, 0.0, 0.20) * 0.7 + ind.ramp(rs20, 0.0, 0.10) * 0.3)
        result.metrics.append(Metric(
            key="relative_strength", label="相对标普强弱", value=rs60,
            display=f"60日 {rs60 * 100:+.1f}% / 20日 {rs20 * 100:+.1f}%",
            score=rs_score,
            note="跑赢大盘" if rs60 > 0.02 else ("跑输大盘" if rs60 < -0.02 else "与大盘同步")))

    if not result.metrics:
        result.summary = "宏观指标全部缺失。"
        return result

    weights = {"rate": 0.28, "short_rate": 0.14, "vix": 0.24,
               "dollar": 0.12, "relative_strength": 0.22}
    total_weight = sum(weights.get(m.key, 0) for m in result.metrics)
    total = (sum(m.score * weights.get(m.key, 0) for m in result.metrics) / total_weight
             if total_weight > 0 else 0.0)
    result.score = round(ind.clamp(total), 1)
    result.stance = stance_of(result.score)

    if result.score >= 25:
        result.summary = "宏观环境有利，风险偏好与利率条件支持估值。"
    elif result.score <= -25:
        result.summary = "宏观环境偏紧，利率或风险偏好构成压制。"
    else:
        result.summary = "宏观环境中性，未构成明显顺逆风。"
    return result
