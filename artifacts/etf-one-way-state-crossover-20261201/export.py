"""Export the 2×2 inherited-state and trading-rule crossover comparisons."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path


CAPITALS = (25000, 50000, 100000, 200000)
PERIODS = {
    "2017–2018": ("2017-01-01", "2018-12-31"),
    "2020–2021": ("2020-01-01", "2021-12-31"),
    "2022": ("2022-01-01", "2022-12-31"),
}
CUTOVER = {"early": "2017-01-01", "late": "2020-01-01"}
FEES = {"normal": "正常", "double_friction": "双倍", "no_minimum": "取消最低佣金"}
ROUTES = ("AA", "AH", "HA", "HH")
CONTRASTS = (
    "规则差 AH−AA",
    "规则差 HH−HA",
    "状态差 HA−AA",
    "状态差 HH−AH",
    "总差 HH−AA",
    "交互项",
    "平均状态项",
    "平均规则项",
)
METRICS = (
    ("return", "净收益", "%"),
    ("drawdown", "最大回撤", "%"),
    ("turnover", "换手", "倍"),
    ("buy_510300", "510300买入成交", "笔"),
    ("fills", "全部成交", "笔"),
    ("commission_cents", "佣金", "元"),
    ("slippage_cents", "滑点", "元"),
    ("minimum_fee_fills", "触及最低佣金成交", "笔"),
)


def columns():
    yield from (
        "评估期", "评估首个交易日", "评估最后交易日", "规则切换复核日（收盘）",
        "初始本金（元）", "调仓起点偏移（交易日）", "费用",
    )
    for group in (*ROUTES, *CONTRASTS):
        for _, label, unit in METRICS:
            if group in CONTRASTS and unit == "%":
                unit = "百分点"
            yield f"{group} {label}（{unit}）"


def contrasts(aa, ah, ha, hh):
    rule_with_a = ah - aa
    rule_with_h = hh - ha
    state_with_a = ha - aa
    state_with_h = hh - ah
    total = hh - aa
    interaction = rule_with_h - rule_with_a
    state = (state_with_a + state_with_h) / 2
    rule = (rule_with_a + rule_with_h) / 2
    if state + rule != total or state_with_h - state_with_a != interaction:
        raise ValueError("Crossover contrasts do not sum to the total difference")
    return (rule_with_a, rule_with_h, state_with_a, state_with_h, total, interaction, state, rule)


def format_metric(unit, value, average):
    if unit == "%":
        return f"{100 * value:.12f}"
    if unit == "倍":
        return f"{value:.12f}"
    if unit == "元":
        return f"{value / 100:.3f}" if average else f"{value / 100:.2f}"
    return f"{value:.1f}" if average else f"{value:.0f}"


def values(case):
    for key, _, unit in METRICS:
        routes = tuple(Decimal(case[route][key]) for route in ROUTES)
        if unit in ("元", "笔") and any(value != value.to_integral_value() for value in routes):
            raise ValueError(f"Expected integral cents or fill counts for {key}")
        difference = contrasts(*routes)
        yield [
            *(format_metric(unit, value, average=False) for value in (*routes, *difference[:-2])),
            *(format_metric(unit, value, average=True) for value in difference[-2:]),
        ]


def detail_rows(result):
    for window_name, window in result["windows"].items():
        calendar = window["dates"]
        capitals = window["capitals"]
        if set(capitals) != {str(capital) for capital in CAPITALS}:
            raise ValueError("Unexpected initial capital levels")
        cutovers = [next(calendar[i] for i in range(offset, len(calendar) - 1, 20)
                         if calendar[i] >= CUTOVER[window_name]) for offset in range(20)]
        for capital in CAPITALS:
            for period, phases in capitals[str(capital)]["periods"].items():
                start, end = PERIODS[period]
                days = [day for day in calendar if start <= day <= end]
                if not days or len(phases) != 20:
                    raise ValueError(f"Expected each evaluation period to have dates and 20 offsets: {period}")
                for offset, rates in enumerate(phases):
                    for fee, label in FEES.items():
                        metrics_by_group = zip(*values(rates[fee]), strict=True)
                        yield [
                            period, days[0], days[-1], cutovers[offset], capital, offset, label,
                            *(value for group in metrics_by_group for value in group),
                        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes(), parse_float=Decimal)
    rows = list(detail_rows(result))
    headings = list(columns())
    if len(rows) != 720 or any(len(row) != len(headings) for row in rows):
        raise ValueError("Expected 720 complete period/capital/offset/fee rows")
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headings)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
