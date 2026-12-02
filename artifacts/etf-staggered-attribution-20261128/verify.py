"""Rebuild attribution from daily cent balances with the Python standard library."""

import argparse
from datetime import date
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "etf-staggered-rebalance-20261128/results.json"
YEARS = {"2017–2018": (2017, 2018), "2020–2021": (2020, 2021), "2022": (2022, 2022)}


def verify(path):
    result = json.loads(path.read_bytes())
    for source, key in ((ARCHIVE, "baseline_sha256"), (HERE / "attribute.py", "source_sha256"),
                        (HERE / "protocol.md", "protocol_sha256")):
        assert sha256(source.read_bytes()).hexdigest() == result[key]
    baseline = json.loads(ARCHIVE.read_bytes())
    checked_returns = checked_comparisons = prior_matches = nav_days = 0
    for name, window in result["windows"].items():
        days = list(map(date.fromisoformat, window["dates"]))
        assert days == sorted(set(days)) and days[-1] <= date(2022, 12, 30)
        reference_window = baseline["windows"][name]
        assert window["dates"] == reference_window["dates"]
        for mode, arms in window["nav_cents"].items():
            for kind, paths in arms.items():
                assert len(paths) == 20
                for phase, values in enumerate(paths):
                    assert len(values) == len(days) and min(values) > 0
                    nav_days += len(values)
                    if mode.endswith("_both"):
                        fee = mode.removesuffix("_both")
                        arm = "sleeve" if kind == "small" else kind
                        assert values == reference_window["books"][fee][arm][phase]["nav"]
                        prior_matches += 1

        for period, offsets in window["periods"].items():
            low, high = YEARS[period]
            period_indices = [i for i, day in enumerate(days) if low <= day.year <= high]
            start, end = period_indices[0] - 1, period_indices[-1]
            assert start >= 0

            def period_return(sleeves):
                initial = sum(sleeve[start] for sleeve in sleeves)
                final = sum(sleeve[end] for sleeve in sleeves)
                return Fraction(final - initial, initial)

            for phase, row in enumerate(offsets):
                assert row["anchor"] == phase
                selected = [(phase + 5 * n) % 20 for n in range(4)]
                returns = {}
                for mode, arms in window["nav_cents"].items():
                    routes = {
                        "single": [arms["single"][phase]],
                        "equal": [arms["equal"][phase]],
                        "same_day": [arms["small"][phase]] * 4,
                        "staggered": [arms["small"][index] for index in selected],
                    }
                    for route in ("matched", "small_equal", "emission_equal"):
                        if route in arms:
                            routes[f"{route}_same_day"] = [arms[route][phase]] * 4
                            routes[f"{route}_staggered"] = [arms[route][index] for index in selected]
                    returns[mode] = {route: period_return(sleeves) for route, sleeves in routes.items()}
                    for route, expected in returns[mode].items():
                        assert isclose(float(expected), row["returns"][mode][route], abs_tol=1e-14, rel_tol=0)
                        checked_returns += 1

                for fee, comparisons in row["comparisons"].items():
                    for ref, comparison in comparisons.items():
                        def gap(mode):
                            return returns[mode]["staggered"] - returns[mode][ref]

                        zero, comm, slip, paid = (gap(mode) for mode in (
                            "zero", f"{fee}_commission", f"{fee}_slippage", f"{fee}_both"
                        ))
                        gross = returns["zero"]
                        same_ai = gross["same_day"] if ref != "equal" else gross["small_equal_same_day"]
                        same_matched = gross["matched_same_day"] if ref != "equal" else same_ai
                        same_emission = gross["emission_equal_same_day"] if ref != "equal" else same_ai
                        stages = (gross[ref], same_ai,
                                  same_ai + gross["small_equal_staggered"] - gross["small_equal_same_day"],
                                  same_ai + gross["emission_equal_staggered"] - same_emission,
                                  same_ai + gross["matched_staggered"] - same_matched,
                                  gross["staggered"])
                        # Decompose by component contrasts, keeping the timing stage at fixed equal exposure.
                        expected = dict(
                            account_size=stages[1] - stages[0],
                            calendar=stages[2] - stages[1],
                            emission=stages[3] - stages[2],
                            exposure=stages[4] - stages[3],
                            selection=stages[5] - stages[4],
                            commission=(comm - zero + paid - slip) / 2,
                            slippage=(slip - zero + paid - comm) / 2,
                        )
                        assert sum(expected.values()) == paid
                        for key, value in expected.items():
                            assert isclose(float(100 * value), comparison["parts_pp"][key],
                                           abs_tol=1e-11, rel_tol=0)
                        for key, value in (("gap_pp", paid), ("zero_gap_pp", zero), ("fee_pp", paid - zero)):
                            assert isclose(float(100 * value), comparison[key], abs_tol=1e-11, rel_tol=0)
                        old = reference_window["periods"][period]["anchors"][str(phase)][fee]
                        assert isclose(old["staggered"]["net_return"] - old[ref]["net_return"],
                                       float(paid), abs_tol=1e-14, rel_tol=0)
                        checked_comparisons += 1
    return dict(nav_days=nav_days, period_returns=checked_returns, attribution_cells=checked_comparisons,
                prior_daily_paths=prior_matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result)))
