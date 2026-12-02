"""Export both cap-decline overlay starts and their original controls."""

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
FEES = {"normal": "正常", "double_friction": "双倍"}
GROUPS = (
    ("original", "A组 原规则"),
    ("warm", "K组 上限下降提前减仓（预热后接管）"),
    ("cold", "K组 上限下降提前减仓（从现金启用）"),
    ("delta_warm", "接管K减A"),
    ("delta_cold", "现金K减A"),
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
    yield from ("评估期", "评估首个交易日", "评估最后交易日", "初始本金（元）", "调仓起点偏移（交易日）", "费用")
    for group, heading in GROUPS:
        for _, label, unit in METRICS:
            if group.startswith("delta_") and unit == "%":
                unit = "百分点"
            yield f"{heading} {label}（{unit}）"


def format_metric(unit, value):
    if unit == "%":
        return f"{100 * value:.12f}"
    if unit == "倍":
        return f"{value:.12f}"
    if type(value) is not int:
        raise ValueError(f"Expected integer cents or fill count: {value}")
    return f"{Decimal(value) / 100:.2f}" if unit == "元" else value


def metric_cells(case):
    baseline = case["original"]
    for group, _ in GROUPS:
        variant = case[group.removeprefix("delta_")]
        for key, _, unit in METRICS:
            value = variant[key]
            if group.startswith("delta_"):
                value -= baseline[key]
            yield format_metric(unit, value)


def detail_rows(result):
    for window in result["windows"].values():
        calendar = window["dates"]
        capitals = window["capitals"]
        if set(capitals) != {str(capital) for capital in CAPITALS}:
            raise ValueError("Unexpected initial capital levels")
        for capital in CAPITALS:
            for period, phases in capitals[str(capital)]["periods"].items():
                start, end = PERIODS[period]
                days = [day for day in calendar if start <= day <= end]
                if not days or len(phases) != 20:
                    raise ValueError(f"Expected each evaluation period to have dates and 20 offsets: {period}")
                for offset, rates in enumerate(phases):
                    for fee, label in FEES.items():
                        yield [
                            period, days[0], days[-1], capital, offset, label,
                            *metric_cells(rates[fee]),
                        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes(), parse_float=Decimal)
    rows = list(detail_rows(result))
    if len(rows) != 480:
        raise ValueError(f"Expected 480 complete period/capital/offset/fee rows, found {len(rows)}")
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
