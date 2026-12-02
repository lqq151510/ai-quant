"""Independently check immediate launch, including the former warmup evaluation periods."""

import argparse
from collections import Counter
from fractions import Fraction
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
F = HERE.parent / "etf-after-gate-directional-filter-20261201"
spec = importlib.util.spec_from_file_location("independent_directional_audit", F / "verify.py")
directional = importlib.util.module_from_spec(spec)
spec.loader.exec_module(directional)
ab, trace, capital, deadband = (directional.ab, directional.trace, directional.capital, directional.deadband)
ARMS = ("original", "after_gate_equal", "second_deadband", "directional_filter")


def bounds_for(window, dates):
    _, references = ab.PROTOCOL[window]
    prep = {"early": ("2016H2", "2016-12-31"), "late": ("2019", "2019-12-31")}
    name, last_day = prep[window]
    return {name: (dates[0], last_day), **references}


def metrics(book, costs, dates, bounds, initial_cash):
    lo, hi = bounds
    indices = [i for i, day in enumerate(dates) if lo <= day <= hi]
    first, final = indices[0], indices[-1]
    closes = book["nav"][first:final + 1]
    start = book["nav"][first - 1] if first else initial_cash * 100
    peak, worst = start, Fraction(0)
    for nav in closes:
        peak = max(peak, nav)
        worst = max(worst, Fraction(peak - nav, peak))
    fills = [r for r in book["fills"] if lo <= r[0] <= hi]
    active_costs = [r for r in costs if lo <= r[0] <= hi]
    assert len(active_costs) == len(fills)
    return {"return": Fraction(closes[-1] - start, start), "drawdown": worst,
            "turnover": Fraction(sum(row[-1] for row in fills) * len(closes), sum(closes)),
            "buy_510300": sum(row[1:3] == ["510300", "buy"] for row in fills), "fills": len(fills),
            "commission_cents": sum(row[1] for row in active_costs),
            "slippage_cents": sum(row[2] for row in active_costs),
            "minimum_fee_fills": sum(row[3] for row in active_costs)}


def check_book(book, arm, original, dates, phase, amount, fee, forecast, marks, actions):
    start = dates[0]
    first_review = dates[phase]
    assert book["nav"][:phase + 1] == [amount * 100] * (phase + 1)
    assert all(fill[0] > first_review for fill in book["fills"])
    if arm == "second_deadband" or arm == "directional_filter":
        checker = deadband.check_path if arm == "second_deadband" else directional.check_path
        costs, reasons, decisions = checker(book, original, dates, phase, start, amount, fee, forecast, marks, actions)
    else:
        states, fills, costs = capital.balances(book["nav"], book["fills"], dates, marks, actions, amount, fee)
        decisions, _ = capital.check_decisions(book, arm, dates, phase, start, amount, forecast, states, fills)
        reasons = Counter()
    return costs, reasons, decisions


def check_summary(scope):
    assert set(scope["summary"]) == set(scope["periods"])
    for arm in ARMS[1:]:
        adapted, saved = {}, {}
        for period, cases in scope["periods"].items():
            saved[period] = scope["summary"][period][arm]
            adapted[period] = [{fee: {"original": metrics["original"], "after_gate_equal": metrics[arm],
                                      "delta": metrics[f"delta_{arm}"]}
                               for fee, metrics in case.items()} for case in cases]
        capital.check_summary(saved, adapted)


def verify(path):
    source = deadband.BASE / "results.json"
    result, archived, traced, market = (ab.read(p) for p in (path, source, ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    assert result["baseline_sha256"] == ab.digest(source)
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert archived["script_sha256"] == ab.digest(deadband.BASE / "replay.py")
    assert all(item["frozen_manifest"] == result["frozen_manifest"] for item in (archived, traced, market))
    assert tuple(result["capitals"]) == tuple(archived["capitals"]) == capital.CAPITALS
    assert set(result["windows"]) == set(archived["windows"]) == set(ab.PROTOCOL)
    counts = Counter(books=0, daily_balances=0, decisions=0, fills=0, metric_cells=0,
                     archived_original=0, from_cash_cells=0)
    for window_name, window in result["windows"].items():
        old, reference, marks = (obj["windows"][window_name] for obj in (archived, traced, market))
        dates = window["dates"]
        assert dates == old["dates"] == reference["dates"] == marks["dates"] == sorted(set(dates))
        assert dates[-1] <= trace.CUTOFF and tuple(window["symbols"]) == tuple(old["symbols"]) == ab.SYMBOLS
        assert window["forecast_sha256"] == old["forecast_sha256"] == ab.digest(trace.FORECASTS[window_name])
        assert set(window["capitals"]) == set(old["capitals"]) == {str(value) for value in capital.CAPITALS}
        forecast = trace.forecast(window_name, dates, reference["daily"])
        actions = capital.weighting.actions_in_window(dates)
        bounds = bounds_for(window_name, dates)
        for initial, scope in window["capitals"].items():
            amount = int(initial)
            reference_capital = old["capitals"][initial]
            assert set(scope["paths"]) == set(reference_capital["paths"]) == set(capital.COSTS)
            assert set(scope["periods"]) == set(bounds)
            for fee, cases in scope["paths"].items():
                assert len(cases) == 20
                for phase, books in enumerate(cases):
                    assert set(books) == set(ARMS)
                    original = books["original"]
                    assert original == reference_capital["paths"][fee][phase]["original"]
                    counts["archived_original"] += 1
                    costs = {}
                    for arm, book in books.items():
                        costs[arm], reasons, decisions = check_book(book, arm, original, dates, phase, amount, fee,
                                                                  forecast, marks, actions)
                        counts.update(reasons)
                        counts.update(books=1, daily_balances=len(dates), decisions=decisions, fills=len(book["fills"]))
                    for period, span in bounds.items():
                        saved = scope["periods"][period][phase][fee]
                        if period in reference_capital["periods"]:
                            assert saved["original"] == reference_capital["periods"][period][phase][fee]["original"]
                        actual = {arm: metrics(book, costs[arm], dates, span, amount) for arm, book in books.items()}
                        for arm in ARMS[1:]:
                            actual[f"delta_{arm}"] = {field: value - actual["original"][field] for field, value in actual[arm].items()}
                        assert set(saved) == set(actual)
                        for arm, values in actual.items():
                            for field, value in values.items():
                                trace.same(saved[arm][field], float(value))
                        counts["metric_cells"] += 1
                        counts["from_cash_cells"] += span[0] == dates[0]
            check_summary(scope)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
