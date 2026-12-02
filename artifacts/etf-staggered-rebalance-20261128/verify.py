"""Recompute the published comparison from archived cent-denominated daily ledgers."""

import argparse
from datetime import date
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
WINDOWS = {"2017–2018": (2017, 2018), "2020–2021": (2020, 2021), "2022": (2022, 2022)}
REFERENCES = ("single", "same_day", "equal")


def from_daily(sources, first, last):
    totals = [sum(values) for values in zip(*(s["nav"] for s in sources), strict=True)]
    peak = totals[first - 1]
    drawdown = Fraction(0)
    for value in totals[first:last + 1]:
        peak = max(peak, value)
        drawdown = max(drawdown, Fraction(peak - value, peak))
    return Fraction(totals[last] - totals[first - 1], totals[first - 1]), drawdown


def verify(path):
    result = json.loads(path.read_bytes())
    for name, key in (("replay.py", "source_sha256"), ("protocol.md", "protocol_sha256")):
        assert sha256((HERE / name).read_bytes()).hexdigest() == result[key]

    checked_books = checked_days = checked_metrics = 0
    all_pass = True
    for window in result["windows"].values():
        dates = list(map(date.fromisoformat, window["dates"]))
        assert dates == sorted(set(dates)) and dates[-1] <= date(2022, 12, 30)
        for arms in window["books"].values():
            for arm in arms.values():
                assert len(arm) == 20
                for book in arm:
                    balances = zip(book["nav"], book["cash"], book["market_value"], book["receivable"], strict=True)
                    for nav, cash, value, receivable in balances:
                        assert nav == cash + value + receivable
                        assert min(cash, value, receivable) >= 0 and nav > 0
                    assert len(book["nav"]) == len(dates)
                    checked_books += 1
                    checked_days += len(dates)

        for period, report in window["periods"].items():
            start, end = WINDOWS[period]
            indices = [i for i, day in enumerate(dates) if start <= day.year <= end]
            passed = {name: [] for name in REFERENCES}
            for anchor in range(20):
                combined = dict.fromkeys(REFERENCES, True)
                for fee, arms in window["books"].items():
                    configurations = {
                        "single": [arms["single"][anchor]],
                        "same_day": [arms["sleeve"][anchor]] * 4,
                        "equal": [arms["equal"][anchor]],
                        "staggered": arms["sleeve"][anchor % 5::5],
                    }
                    assert len(configurations["staggered"]) == 4
                    values = {}
                    for name, sources in configurations.items():
                        computed = from_daily(sources, indices[0], indices[-1])
                        saved = report["anchors"][str(anchor)][fee][name]
                        for key, value in zip(("net_return", "max_drawdown"), computed, strict=True):
                            assert isclose(float(value), saved[key], abs_tol=2e-15, rel_tol=0)
                        for key in ("filled_orders", "commission_and_tax", "slippage"):
                            value = sum(source["period_execution"][period][key] for source in sources)
                            assert isclose(value, saved[key], abs_tol=1e-9, rel_tol=0)
                        checked_metrics += 1
                        values[name] = computed
                    ret, dd = values["staggered"]
                    for name in REFERENCES:
                        base_ret, base_dd = values[name]
                        combined[name] &= ret > base_ret and dd <= base_dd
                for name, success in combined.items():
                    if success:
                        passed[name].append(anchor)
            for name in REFERENCES:
                assert passed[name] == report["comparisons"][name]["passing_anchors"]
            eligible = sorted(set(passed["single"]) & set(passed["same_day"]))
            assert eligible == report["passing_both"]
            pass_gate = 0 in eligible and len(eligible) >= 11
            assert pass_gate == report["passes_gate"]
            all_pass &= pass_gate
    assert all_pass == result["passes_all_periods"]
    return dict(books=checked_books, daily_ledger_rows=checked_days, period_cells=checked_metrics,
                gate_rebuilt=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result)))
