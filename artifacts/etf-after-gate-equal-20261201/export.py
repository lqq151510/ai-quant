"""Export the four ETF weighting comparisons to CSV."""

import argparse
import csv
import json
from pathlib import Path
import re


FEES = {"normal": "正常", "double_friction": "双倍"}
ARMS = {
    "original": "A组 原倾斜",
    "sent_equal": "B组 同名单同总仓位发单均分",
    "proposal_equal": "C组 提案均分",
    "after_gate_equal": "D组 发单判断后均分",
    "delta_original": "D减A",
    "delta_sent_equal": "D减B",
    "delta_proposal_equal": "D减C",
}
METRICS = (
    ("return", "净收益"),
    ("drawdown", "最大回撤"),
    ("turnover", "换手"),
    ("buy_510300", "510300买入成交"),
    ("fills", "全部成交"),
)


def columns():
    yield from ("评估期", "评估首个交易日", "评估最后交易日", "调仓起点偏移（交易日）", "费用")
    for arm, label in ARMS.items():
        ratio_unit = "百分点" if arm.startswith("delta_") else "%"
        units = (ratio_unit, ratio_unit, "倍", "笔", "笔")
        yield from (f"{label} {metric}（{unit}）" for (_, metric), unit in zip(METRICS, units, strict=True))


def format_metric(key, value):
    if key in ("return", "drawdown"):
        return f"{100 * value:.12f}"
    if key == "turnover":
        return f"{value:.12f}"
    if type(value) is not int:
        raise ValueError(f"Expected an integer fill count for {key}: {value}")
    return value


def detail_rows(result):
    for window in result["windows"].values():
        calendar = window["dates"]
        for period, phases in window["periods"].items():
            years = re.findall(r"\d{4}", period)
            trading_days = [day for day in calendar if years[0] <= day[:4] <= years[-1]]
            if not trading_days or len(phases) != 20:
                raise ValueError(f"Expected each evaluation period to have dates and 20 offsets: {period}")
            for offset, rates in enumerate(phases):
                for fee, label in FEES.items():
                    case = rates[fee]
                    yield [
                        period, trading_days[0], trading_days[-1], offset, label,
                        *(format_metric(key, case[arm][key]) for arm in ARMS for key, _ in METRICS),
                    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes())
    rows = list(detail_rows(result))
    if len(rows) != 120:
        raise ValueError(f"Expected 120 paired period/offset/fee rows, found {len(rows)}")
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
