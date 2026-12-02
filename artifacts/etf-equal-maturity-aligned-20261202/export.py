"""Export immediate and maturity-aligned cash-start comparisons."""

import argparse
import csv
from decimal import Decimal
import importlib.util
import json
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "etf-tilt-agreement-20261202" / "export.py"
spec = importlib.util.spec_from_file_location("metrics_format", SOURCE)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
base = helper.base
LABELS = {
    "original": "A 原规则",
    "equal_cold": "D 首笔均分",
    "maturity_equal": "Dm 成熟后均分",
    "inverse_cold": "O 普通逆波动",
    "downside_cold": "P 逆下行分仓",
    "agreement_cold": "Q 同向限幅",
    "delta_aligned_a": "Dm减A",
    "delta_aligned_d": "Dm减D",
    "delta_o_aligned": "O减Dm",
    "delta_p_aligned": "P减Dm",
    "delta_q_aligned": "Q减Dm",
}
COMPARISONS = {
    "delta_aligned_a": ("maturity_equal", "original"),
    "delta_aligned_d": ("maturity_equal", "equal_cold"),
    "delta_o_aligned": ("inverse_cold", "maturity_equal"),
    "delta_p_aligned": ("downside_cold", "maturity_equal"),
    "delta_q_aligned": ("agreement_cold", "maturity_equal"),
}


def values(case):
    for group in LABELS:
        left, right = COMPARISONS.get(group, (group, None))
        for metric, _, unit in base.METRICS:
            score = case[left][metric]
            if right is not None:
                score -= case[right][metric]
            yield base.format_metric(unit, score)


def detail(result):
    for window in result["windows"].values():
        for size in base.CAPITALS:
            cell = window["capitals"][str(size)]
            for period, rows in cell["periods"].items():
                lo, hi = helper.DATES[period]
                days = [day for day in window["dates"] if lo <= day <= hi]
                assert days and days[-1] <= "2022-12-30" and len(rows) == 20
                for phase, fee_pair in enumerate(rows):
                    assert set(fee_pair) == set(base.FEES)
                    for fee, label in base.FEES.items():
                        yield [period, days[0], days[-1], size, phase, label, *values(fee_pair[fee])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    rows = list(detail(json.loads(options.result.read_bytes(), parse_float=Decimal)))
    assert len(rows) == len({(r[0], r[3], r[4], r[5]) for r in rows}) == 800
    base.GROUPS = tuple(LABELS.items())
    with options.out.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(base.columns())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
