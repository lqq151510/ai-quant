"""Export paired ETF metrics from the three main and two preparation periods."""

import argparse
import csv
from decimal import Decimal
import importlib.util
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent.parent / "etf-selected-pair-downside-20261202" / "export.py"
spec = importlib.util.spec_from_file_location("paired_format", BASE)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base = previous.base
LABELS = {key: label.replace("逆下行波动分配", "同向限幅逆波动").replace("P", "Q")
          for key, label in previous.LABELS.items()}
DATES = dict(base.PERIODS, **{"2016H2": ("2016-07-01", "2016-12-31"), "2019": ("2019-01-01", "2019-12-31")})


def values(case):
    for group in LABELS:
        left, right = previous.DELTAS.get(group, (group, None))
        for name, _, unit in base.METRICS:
            if left not in case or (right is not None and right not in case):
                yield ""
            else:
                delta = case[right][name] if right is not None else 0
                yield base.format_metric(unit, case[left][name] - delta)


def detail(result):
    for window in result["windows"].values():
        for size in base.CAPITALS:
            cell = window["capitals"][str(size)]
            for period, rows in (cell["preparation"] | cell["periods"]).items():
                lo, hi = DATES[period]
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
    assert len(rows) == 800 and len({(r[0], r[3], r[4], r[5]) for r in rows}) == len(rows)
    base.GROUPS = tuple(LABELS.items())
    with options.out.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(base.columns())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
