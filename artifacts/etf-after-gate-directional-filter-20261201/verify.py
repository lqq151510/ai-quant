"""Independently audit one-way exemptions to the second ETF deadband."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
from types import FunctionType


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-after-gate-second-deadband-20261201"
spec = importlib.util.spec_from_file_location("independent_second_deadband_audit", PREVIOUS / "verify.py")
deadband = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deadband)
ab, trace, capital = deadband.ab, deadband.trace, deadband.capital_audit
NAME = "directional_filter"
OPPONENTS = ("original", "after_gate_equal", "second_deadband")
ZERO = 1e-12


def classify(held, target, cap):
    reason, distance = deadband.expected_filter(held, target, cap)
    if reason == "skip_small":
        directions = set()
        for symbol, weight in zip(ab.SYMBOLS, held, strict=True):
            change = target.get(symbol, 0.0) - weight
            if abs(change) > ZERO:
                directions.add(change > 0)
        if len(directions) == 1:
            reason = "one_way"
    return reason, distance


def with_globals(helper, **bindings):
    return FunctionType(helper.__code__, dict(helper.__globals__, **bindings), helper.__name__)


# Reuse the tested independent ledger audit, changing only the specified final classifier
# and the published result labels. Nothing from the experiment producer is imported.
check_path = with_globals(deadband.check_path, expected_filter=classify)
check_metrics = with_globals(deadband.check_metrics, ARM=NAME, OPPONENTS=OPPONENTS)
check_summary = with_globals(deadband.check_summary, ARM=NAME, OPPONENTS=OPPONENTS)


def verify(path):
    baseline_path, stress_path = PREVIOUS / "results.json", deadband.BASE / "results.json"
    result, baseline, stress = (ab.read(file) for file in (path, baseline_path, stress_path))
    traced, marks = ab.read(ab.HELD_TRACE / "results.json"), ab.read(ab.HOLDINGS)
    assert result["baseline_sha256"] == ab.digest(baseline_path)
    assert result["stress_sha256"] == baseline["baseline_sha256"] == ab.digest(stress_path)
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert baseline["script_sha256"] == ab.digest(PREVIOUS / "replay.py")
    assert stress["script_sha256"] == ab.digest(deadband.BASE / "replay.py")
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (baseline, stress, traced, marks))
    assert tuple(result["capitals"]) == tuple(baseline["capitals"]) == tuple(stress["capitals"]) == capital.CAPITALS
    assert set(result["windows"]) == set(baseline["windows"]) == set(stress["windows"]) == set(ab.PROTOCOL)
    totals = Counter(books=0, daily_balances=0, decisions=0, fills=0, metric_cells=0)
    for name, window in result["windows"].items():
        previous, sensitivity, reference, prices = (doc["windows"][name] for doc in (baseline, stress, traced, marks))
        dates = window["dates"]
        assert dates == previous["dates"] == sensitivity["dates"] == reference["dates"] == prices["dates"] == sorted(set(dates))
        assert dates[-1] <= trace.CUTOFF and tuple(window["symbols"]) == tuple(previous["symbols"]) == ab.SYMBOLS
        assert window["forecast_sha256"] == previous["forecast_sha256"] == sensitivity["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == set(previous["capitals"]) == set(sensitivity["capitals"]) == {str(value) for value in capital.CAPITALS}
        forecast = trace.forecast(name, dates, reference["daily"])
        actions = capital.weighting.actions_in_window(dates)
        start, bounds = ab.PROTOCOL[name]
        for amount, scope in window["capitals"].items():
            capital_amount = int(amount)
            old, reference_stress = (doc["capitals"][amount] for doc in (previous, sensitivity))
            assert set(scope["paths"]) == set(old["paths"]) == set(reference_stress["paths"]) == set(capital.COSTS)
            assert set(scope["periods"]) == set(old["periods"]) == set(reference_stress["periods"]) == set(bounds)
            for fee, paths in scope["paths"].items():
                assert len(paths) == 20
                for phase, book in enumerate(paths):
                    original = reference_stress["paths"][fee][phase]["original"]
                    costs, reasons, decisions = check_path(book, original, dates, phase, start, capital_amount,
                                                           fee, forecast, prices, actions)
                    totals.update(reasons)
                    totals.update(books=1, daily_balances=len(dates), decisions=decisions, fills=len(book["fills"]))
                    for period, span in bounds.items():
                        now, previously, stress_cells = (doc["periods"][period][phase][fee]
                                                         for doc in (scope, old, reference_stress))
                        assert all(previously[arm] == stress_cells[arm] for arm in OPPONENTS[:-1])
                        check_metrics(now, previously, book, costs, dates, span)
                        totals["metric_cells"] += 1
            check_summary(scope)
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
