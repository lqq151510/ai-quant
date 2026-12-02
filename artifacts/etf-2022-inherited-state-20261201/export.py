"""Export the nine 2022 inherited-state and rule combinations to a filterable CSV."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path


FEES = {"normal": "正常", "double_friction": "双倍"}
RULES = {"A": "A 原缓冲", "B": "B 即时放行", "C": "C 五日确认"}
SYMBOLS = ("510050", "510300", "510500", "510880")
METRICS = (
    ("return", "净收益", "%", "百分点"),
    ("drawdown", "最大回撤", "%", "百分点"),
    ("turnover", "换手", "倍", "倍"),
    ("buy_510300", "510300买入成交", "笔", "笔"),
    ("fills", "全部成交", "笔", "笔"),
)
COMPARISONS = ("该路径", "比A→A", "比同年初账户→A")


def columns():
    yield from (
        "年末接续日", "评估首个交易日", "评估最后交易日", "调仓起点偏移（交易日）", "费用",
        "年末持仓来源规则", "2022年使用规则", "路径",
        "年末净值（元）", "年末现金（元）", "年末应收（元）",
    )
    for symbol in SYMBOLS:
        yield f"年末{symbol}份额（份）"
        yield f"年末{symbol}市值（元）"
    yield "年末待执行目标"
    for group in COMPARISONS:
        yield from (f"{group} {name}（{unit if group == '该路径' else delta_unit}）"
                    for _, name, unit, delta_unit in METRICS)


def yuan(cents):
    if type(cents) is not int:
        raise ValueError(f"Expected an integer amount in cents: {cents}")
    return f"{Decimal(cents) / 100:.2f}"


def state_values(state):
    yield from (yuan(state[key]) for key in ("nav", "cash", "receivable"))
    for shares, value in zip(state["shares"], state["values"], strict=True):
        yield shares
        yield yuan(value)
    pending = state["pending"]
    yield "" if pending is None else json.dumps(pending, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def format_metric(key, value):
    if key in ("return", "drawdown"):
        return f"{100 * value:.12f}"
    if key == "turnover":
        return f"{value:.12f}"
    if type(value) is not int:
        raise ValueError(f"Expected an integer fill count for {key}: {value}")
    return value


def detail_rows(result):
    if tuple(result.get("symbols", SYMBOLS)) != SYMBOLS:
        raise ValueError("Unexpected ETF symbol order")
    dates = result["dates"]
    if dates[0] != "2021-12-31" or len(dates) < 2 or dates[-1] != "2022-12-30":
        raise ValueError("Expected the 2021 year-end close and the 2022 evaluation calendar")
    for offset, fees in enumerate(result["phases"]):
        for fee, label in FEES.items():
            case = fees[fee]
            routes = case["routes"]
            original = routes["A"]["A"]["metrics"]
            for donor, donor_label in RULES.items():
                initial = list(state_values(case["starts"][donor]))
                same_start = routes[donor]["A"]["metrics"]
                for recipient, recipient_label in RULES.items():
                    current = routes[donor][recipient]["metrics"]
                    groups = [
                        [current[key] for key, *_ in METRICS],
                        [current[key] - original[key] for key, *_ in METRICS],
                        [current[key] - same_start[key] for key, *_ in METRICS],
                    ]
                    yield [
                        dates[0], dates[1], dates[-1], offset, label,
                        donor_label, recipient_label, f"{donor}→{recipient}", *initial,
                        *(format_metric(key, value)
                          for group in groups
                          for (key, *_), value in zip(METRICS, group, strict=True)),
                    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes())
    rows = list(detail_rows(result))
    headings = list(columns())
    if len(rows) != 360 or any(len(row) != len(headings) for row in rows):
        raise ValueError("Expected 360 complete period/offset/fee/route rows")
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headings)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
