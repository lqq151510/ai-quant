"""Export audited ETF attribution results as a filterable spreadsheet CSV."""

import argparse
import csv
import json
from pathlib import Path


HEADERS = [
    "评估期", "账户结构", "起点偏移（交易日）", "分批组合", "费用",
    "区间类型", "开始日", "结束日", "ETF代码",
    "原AI平均收盘权重（%）", "均分平均收盘权重（%）",
    "原AI持仓收益贡献（百分点）", "原AI交易成本贡献（百分点）", "原AI净贡献（百分点）",
    "均分持仓收益贡献（百分点）", "均分交易成本贡献（百分点）", "均分净贡献（百分点）",
    "AI减均分价格贡献（百分点）", "AI减均分分红贡献（百分点）",
    "AI减均分滑点贡献（百分点）", "AI减均分费用贡献（百分点）",
    "AI减均分持仓收益贡献（百分点）", "AI减均分交易成本贡献（百分点）",
    "AI减均分净贡献（百分点）",
]
STRUCTURES = {"single": "单账户", "staggered": "四份错开"}
FEES = {"normal": "正常", "double_friction": "双倍"}


def totals(parts):
    price, dividends, slippage, fees = parts
    holding = price + dividends
    costs = slippage + fees
    return [holding, costs, holding + costs]


def detail_rows(result):
    if result["components"] != ["price", "dividends", "slippage", "fees"]:
        raise ValueError("Unexpected contribution order")
    for window in result["windows"].values():
        for period, structures in window["periods"].items():
            for structure, anchors in structures.items():
                for phase, by_fee in enumerate(anchors):
                    combination = phase % 5 if structure == "staggered" else ""
                    for fee, case in by_fee.items():
                        prefix = [period, STRUCTURES[structure], phase, combination, FEES[fee]]
                        groups = (
                            ("全期", [case["period"]]),
                            ("持有区间", case["intervals"]),
                            ("自然季度", case["quarters"]),
                        )
                        for level, segments in groups:
                            for segment in segments:
                                weights = segment["average_close_weights"]
                                entries = zip(window["symbols"], weights["ai"], weights["equal"], segment["ai_pp"],
                                              segment["equal_pp"], segment["delta_pp"], strict=True)
                                for symbol, ai_weight, equal_weight, ai, equal, delta in entries:
                                    values = [100 * ai_weight, 100 * equal_weight, *totals(ai), *totals(equal),
                                              *delta, *totals(delta)]
                                    yield [
                                        *prefix, level, segment["start"], segment["end"], symbol,
                                        *(f"{value:.10f}" for value in values),
                                    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes())
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADERS)
        writer.writerows(detail_rows(result))


if __name__ == "__main__":
    main()
