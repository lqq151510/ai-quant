"""Independently check target parity, next-open fills and metrics from archived books."""

import argparse
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "etf-staggered-rebalance-20261128/results.json"
WINDOWS = {"2017–2018": (2017, 2018), "2020–2021": (2020, 2021), "2022": (2022, 2022)}


def measure(books, days, first, last):
    nav = [sum(daily) for daily in zip(*(b["nav"][first - 1:last + 1] for b in books), strict=True)]
    peak, dd = nav[0], Fraction(0)
    for value in nav[1:]:
        peak = max(peak, value)
        dd = max(dd, Fraction(peak - value, peak))
    fills = [f for b in books for f in b["fills"] if days[first] <= f[0] <= days[last]]
    return {"return": Fraction(nav[-1] - nav[0], nav[0]), "drawdown": dd,
            "turnover": Fraction(sum(f[-1] for f in fills) * (len(nav) - 1), sum(nav[1:])),
            "fills": len(fills)}


def verify(path):
    result = json.loads(path.read_bytes())
    for src, key in ((ARCHIVE, "archive_sha256"), (HERE / "replay.py", "script_sha256"),
                     (HERE / "protocol.md", "protocol_sha256")):
        assert sha256(src.read_bytes()).hexdigest() == result[key]
    archive = json.loads(ARCHIVE.read_bytes())
    pair_count = target_count = fill_count = metrics_count = 0
    for name, window in result["windows"].items():
        days = window["dates"]
        previous = archive["windows"][name]
        assert days == previous["dates"] == sorted(set(days)) and days[-1] <= "2022-12-30"
        assert window["symbols"] == ["510050", "510300", "510500", "510880"]
        next_day = dict(zip(days[:-1], days[1:], strict=True))
        for fee, by_size in window["books"].items():
            for size, pairs in by_size.items():
                assert len(pairs) == 20
                for phase, pair in enumerate(pairs):
                    ai, equal = pair["ai"], pair["equal"]
                    assert ai["targets"].keys() == equal["targets"].keys()
                    assert ai["nav"] == previous["books"][fee]["single" if size == "full" else size][phase]["nav"]
                    for day, target in equal["targets"].items():
                        donor = ai["targets"][day]
                        assert isclose(sum(target.values()), sum(donor.values()), abs_tol=1e-12, rel_tol=0)
                        if sum(donor.values()) > 0:
                            assert set(target) == set(window["symbols"]) and len(set(target.values())) == 1
                        else:
                            assert not target
                        target_count += 1
                    for book in pair.values():
                        assert len(book["nav"]) == len(days) and min(book["nav"]) > 0
                        valid_fills = {next_day[d] for d in book["targets"]}
                        for day, symbol, side, qty, price, cents in book["fills"]:
                            assert day in valid_fills and symbol in window["symbols"]
                            assert side in {"buy", "sell"} and qty > 0 and price > 0
                            gross = (Decimal(str(price * qty)) * 100).to_integral_value(rounding=ROUND_HALF_UP)
                            assert gross == cents, (day, symbol, qty, price, cents)
                            fill_count += 1
                    pair_count += 1
        for period, structures in window["periods"].items():
            start, end = WINDOWS[period]
            positions = [i for i, d in enumerate(days) if start <= date.fromisoformat(d).year <= end]
            first, last = positions[0], positions[-1]
            assert first > 0
            for structure, stats in structures.items():
                passing = []
                for phase, fees in enumerate(stats["anchors"]):
                    offsets = [phase] if structure == "single" else [(phase + 5 * k) % 20 for k in range(4)]
                    checks = []
                    for fee, report in fees.items():
                        source = window["books"][fee]["full" if structure == "single" else "sleeve"]
                        original = previous["periods"][period]["anchors"][str(phase)][fee][structure]
                        assert isclose(original["net_return"], report["ai"]["return"], abs_tol=1e-12)
                        assert isclose(original["max_drawdown"], report["ai"]["drawdown"], abs_tol=1e-12)
                        observed = {}
                        for arm in ("ai", "equal"):
                            observed[arm] = measure([source[i][arm] for i in offsets], days, first, last)
                            for field, value in observed[arm].items():
                                assert isclose(float(value), report[arm][field], abs_tol=1e-12, rel_tol=0)
                            metrics_count += 1
                        delta = {field: observed["equal"][field] - observed["ai"][field] for field in report["delta"]}
                        for field, value in delta.items():
                            assert isclose(float(value), report["delta"][field], abs_tol=1e-12, rel_tol=0)
                        checks.append(delta["return"] > 0 and delta["drawdown"] <= 0)
                    if all(checks):
                        passing.append(phase)
                assert stats["passing_anchors"] == passing
                assert stats["passes_gate"] == (0 in passing and len(passing) >= 11)
    return dict(paired_books=pair_count, matched_targets=target_count, checked_fills=fill_count,
                metric_cells=metrics_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result)))
