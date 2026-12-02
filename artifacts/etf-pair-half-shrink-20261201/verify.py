"""Independently verify half shrink on the live account and frozen controls."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WARM = HERE.parent / "etf-after-gate-capital-robustness-20261201"
COLD = HERE.parent / "etf-after-gate-launch-sensitivity-20261201"
E = HERE.parent / "etf-after-gate-second-deadband-20261201"
F = HERE.parent / "etf-after-gate-directional-filter-20261201"
spec = importlib.util.spec_from_file_location("independent_cash_launch_audit", COLD / "verify.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
ab, trace, capital = launch.ab, launch.trace, launch.capital
CONTROLS = launch.ARMS
G = "half_equal"
ARCHIVES = {"stress": WARM, "E": E, "F": F, "launch": COLD}


def half_shrink(target):
    if not target:
        return target.copy()
    assert len(target) <= 2 and all(value > 0 for value in target.values())
    equal_weight = sum(target.values()) / len(target)
    return {symbol: (weight + equal_weight) / 2 for symbol, weight in target.items()}


def verify_g(book, original, dates, phase, start, amount, fee, forecast, prices, actions):
    indices = range(phase, len(dates) - 1, 20)
    first = next(dates[i] for i in indices if dates[i] >= start)
    capital.weighting.verify_prewarm(original, book, dates, first)
    values, orders, costs = capital.balances(book["nav"], book["fills"], dates, prices, actions, amount, fee)
    peak = np.maximum.accumulate([amount * 100, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    sent = set()
    transformed = 0
    for i in indices:
        date, next_open = dates[i:i + 2]
        nav = book["nav"][i]
        held = np.asarray(values[i], dtype=float) / nav
        drawdown = 1 - nav / peak[i]
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], drawdown, held, cap[i])
        gated, trade, _, _ = trace.apply_band(proposal, held, cap[i])
        if not trade:
            assert date not in book["targets"] and date not in book["trigger_targets"] and not orders.get(next_open)
            continue
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gated, strict=True) if weight > 1e-4}
        capital.compare_weights(raw, book["trigger_targets"].get(date))
        expected = half_shrink(raw) if date >= start else raw
        actual = book["targets"].get(date)
        capital.compare_weights(expected, actual)
        trace.same(sum(actual.values()), sum(raw.values()))
        if date >= start and len(raw) == 2:
            one, other = raw
            trace.same(actual[one] - actual[other], (raw[one] - raw[other]) / 2)
            transformed += abs(raw[one] - raw[other]) > 2e-12
        assert all(fill[2] != "buy" or fill[1] in actual for fill in orders.get(next_open, ()))
        sent.add(date)
    assert sent == set(book["targets"]) == set(book["trigger_targets"])
    assert set(orders) <= {dates[i + 1] for i in indices if dates[i] in sent}
    return costs, len(indices), transformed


def check_summary(scope):
    assert set(scope["summary"]) == set(scope["periods"])
    for arm in CONTROLS:
        adapted, saved = {}, {}
        for period, cases in scope["periods"].items():
            assert set(scope["summary"][period]) == set(CONTROLS)
            saved[period] = scope["summary"][period][arm]
            adapted[period] = [{fee: {"original": cell[arm], "after_gate_equal": cell[G],
                                      "delta": cell[f"delta_{arm}"]} for fee, cell in case.items()} for case in cases]
        capital.check_summary(saved, adapted)


def check_metrics(cell, book, costs, dates, span, amount, controls):
    assert set(cell) == {G, *CONTROLS, *(f"delta_{arm}" for arm in CONTROLS)}
    expected = launch.metrics(book, costs, dates, span, amount)
    for arm, reference in controls.items():
        assert cell[arm] == reference
    for field, value in expected.items():
        trace.same(cell[G][field], float(value))
        for arm, reference in controls.items():
            trace.same(cell[f"delta_{arm}"][field], float(value) - reference[field])


def verify(path):
    result = ab.read(path)
    source = {label: directory / "results.json" for label, directory in ARCHIVES.items()}
    archives = {label: ab.read(file) for label, file in source.items()}
    marks, trace_history = ab.read(ab.HOLDINGS), ab.read(ab.HELD_TRACE / "results.json")
    assert result["archives_sha256"] == {label: ab.digest(file) for label, file in source.items()}
    assert archives["E"]["baseline_sha256"] == archives["F"]["stress_sha256"] == archives["launch"]["baseline_sha256"] == result["archives_sha256"]["stress"]
    assert archives["F"]["baseline_sha256"] == result["archives_sha256"]["E"]
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (*archives.values(), marks, trace_history))
    assert all(tuple(doc["capitals"]) == tuple(result["capitals"]) == capital.CAPITALS for doc in archives.values())
    assert set(result["modes"]) == {"warm", "cold"}
    count = Counter(books=0, daily_balances=0, decisions=0, changed_weights=0, fills=0, metric_cells=0, control_cells=0)
    for mode, study in result["modes"].items():
        assert set(study["windows"]) == set(ab.PROTOCOL)
        for name, window in study["windows"].items():
            reference, prices = (data["windows"][name] for data in (trace_history, marks))
            old = {label: data["windows"][name] for label, data in archives.items()}
            dates = window["dates"]
            assert dates == reference["dates"] == prices["dates"] == sorted(set(dates)) and dates[-1] <= trace.CUTOFF
            assert tuple(window["symbols"]) == ab.SYMBOLS and window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
            assert all(doc["dates"] == dates and doc["forecast_sha256"] == window["forecast_sha256"] for doc in old.values())
            assert set(window["capitals"]) == {str(value) for value in capital.CAPITALS}
            forecast = trace.forecast(name, dates, reference["daily"])
            actions = capital.weighting.actions_in_window(dates)
            start, bounds = ab.PROTOCOL[name]
            if mode == "cold":
                start, bounds = dates[0], launch.bounds_for(name, dates)
            for money, scope in window["capitals"].items():
                amount = int(money)
                controls = {label: doc["capitals"][money] for label, doc in old.items()}
                assert set(scope["paths"]) == set(capital.COSTS) and set(scope["periods"]) == set(bounds)
                for fee, phases in scope["paths"].items():
                    assert len(phases) == 20
                    for phase, book in enumerate(phases):
                        original = controls["stress"]["paths"][fee][phase]["original"]
                        assert original == controls["launch"]["paths"][fee][phase]["original"]
                        costs, decisions, transformed = verify_g(book, original, dates, phase, start, amount, fee,
                                                                 forecast, prices, actions)
                        count.update(books=1, daily_balances=len(dates), decisions=decisions,
                                     changed_weights=transformed, fills=len(book["fills"]))
                        for period, span in bounds.items():
                            used = {"original": "stress", "after_gate_equal": "stress", "second_deadband": "E", "directional_filter": "F"}
                            if mode == "cold":
                                used = dict.fromkeys(CONTROLS, "launch")
                            expected = {arm: controls[label]["periods"][period][phase][fee][arm]
                                        for arm, label in used.items()}
                            saved = scope["periods"][period][phase][fee]
                            check_metrics(saved, book, costs, dates, span, amount, expected)
                            count.update(metric_cells=1, control_cells=len(expected))
                check_summary(scope)
    return dict(count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
