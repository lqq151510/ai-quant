"""Export half-shrinkage with both warm and cash starts."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path


CAPITALS = (25000, 50000, 100000, 200000)
PERIODS = {
    "2016H2": ("2016-07-01", "2016-12-31"),
    "2017–2018": ("2017-01-01", "2018-12-31"),
    "2019": ("2019-01-01", "2019-12-31"),
    "2020–2021": ("2020-01-01", "2021-12-31"),
    "2022": ("2022-01-01", "2022-12-31"),
}
MODES = {"warm": "先预热后接管", "cold": "从现金启用"}
FEES = {"normal": "正常", "double_friction": "双倍", "no_minimum": "取消最低佣金"}
ARMS = {
    "original": "A组 原倾斜",
    "after_gate_equal": "D组 发单判断后均分",
    "second_deadband": "E组 均分后二次门槛",
    "directional_filter": "F组 小额调仓方向筛选",
    "half_equal": "G组 半幅均分",
    "delta_original": "G减A",
    "delta_after_gate_equal": "G减D",
    "delta_second_deadband": "G减E",
    "delta_directional_filter": "G减F",
}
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
    yield from ("启动方式", "评估期", "评估首个交易日", "评估最后交易日", "初始本金（元）", "调仓起点偏移（交易日）", "费用")
    for arm, label in ARMS.items():
        for _, metric, unit in METRICS:
            if arm.startswith("delta_") and unit == "%":
                unit = "百分点"
            yield f"{label} {metric}（{unit}）"


def format_metric(unit, value):
    if unit == "%":
        return f"{100 * value:.12f}"
    if unit == "倍":
        return f"{value:.12f}"
    if type(value) is not int:
        raise ValueError(f"Expected integer cents or fill count: {value}")
    return f"{Decimal(value) / 100:.2f}" if unit == "元" else value


def window_rows(window, mode_label):
    calendar = window["dates"]
    capitals = window["capitals"]
    if set(capitals) != {str(capital) for capital in CAPITALS}:
        raise ValueError("Unexpected initial capital levels")
    for capital in CAPITALS:
        for period, phases in capitals[str(capital)]["periods"].items():
            start, end = PERIODS[period]
            trading_days = [day for day in calendar if start <= day <= end]
            if not trading_days or len(phases) != 20:
                raise ValueError(f"Expected each evaluation period to have dates and 20 offsets: {period}")
            for offset, rates in enumerate(phases):
                for fee, label in FEES.items():
                    case = rates[fee]
                    yield [
                        mode_label, period, trading_days[0], trading_days[-1], capital, offset, label,
                        *(format_metric(unit, case[arm][key]) for arm in ARMS for key, _, unit in METRICS),
                    ]


def detail_rows(result):
    for mode, mode_label in MODES.items():
        for window in result["modes"][mode]["windows"].values():
            yield from window_rows(window, mode_label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes())
    rows = list(detail_rows(result))
    if len(rows) != 1920:
        raise ValueError(f"Expected 1920 paired mode/period/capital/offset/fee rows, found {len(rows)}")
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
