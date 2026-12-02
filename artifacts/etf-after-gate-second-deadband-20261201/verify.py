"""Independently audit the second deadband against frozen prices and live ledger states."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("independent_capital_audit", BASE / "verify.py")
capital_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capital_audit)
ab, trace = capital_audit.ab, capital_audit.trace
ARM = "second_deadband"
OPPONENTS = ("original", "after_gate_equal")
DEADBAND = 0.16
CAP_TOL = 1e-12


def expected_filter(held, target, cap):
    current = {symbol for symbol, weight in zip(ab.SYMBOLS, held, strict=True) if weight > 0}
    final = {symbol for symbol, weight in target.items() if weight > 0}
    distance = sum(abs(target.get(symbol, 0) - weight) for symbol, weight in zip(ab.SYMBOLS, held, strict=True))
    if not final:
        reason = "clear"
    elif final != current:
        reason = "membership"
    elif sum(held) > cap + CAP_TOL:
        reason = "risk"
    elif distance < DEADBAND:
        reason = "skip_small"
    else:
        reason = "large"
    return reason, distance


def check_path(book, original, dates, phase, start, capital, fee, forecast, prices, actions):
    indices = range(phase, len(dates) - 1, 20)
    first = next(dates[i] for i in indices if dates[i] >= start)
    capital_audit.weighting.verify_prewarm(original, book, dates, first)
    values, fills, costs = capital_audit.balances(book["nav"], book["fills"], dates, prices, actions, capital, fee)
    peaks = np.maximum.accumulate([capital * 100, *book["nav"]])[1:]
    smooth, vol, caps = forecast
    checked_triggers, checked_emissions, checked_filter = set(), set(), set()
    reasons = Counter()

    for i in indices:
        day, next_open = dates[i:i + 2]
        nav = book["nav"][i]
        held = np.asarray(values[i], dtype=float) / nav
        drawdown = 1 - nav / peaks[i]
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], drawdown, held, caps[i])
        target, trade, _, _ = trace.apply_band(proposal, held, caps[i])
        if not trade:
            assert day not in book["targets"] and day not in book["filter"] and not fills.get(next_open)
            continue

        checked_triggers.add(day)
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, target, strict=True) if weight > 1e-4}
        capital_audit.compare_weights(raw, book["trigger_targets"].get(day))
        candidate = raw
        if day >= start:
            if raw:
                assert len(raw) <= 2
                candidate = dict.fromkeys(raw, sum(raw.values()) / len(raw))
            assert sum(candidate.values()) <= caps[i] + CAP_TOL
            expected, distance = expected_filter(held, candidate, caps[i])
            reported = book["filter"][day]
            assert set(reported) == {"reason", "l1", "cap"}
            assert reported["reason"] == expected, (day, reported, expected, held, candidate)
            trace.same(reported["l1"], distance)
            trace.same(reported["cap"], caps[i])
            checked_filter.add(day)
            reasons[expected] += 1
            if expected == "skip_small":
                assert day not in book["targets"] and not fills.get(next_open)
                continue

        checked_emissions.add(day)
        capital_audit.compare_weights(candidate, book["targets"].get(day))
        assert all(fill[2] != "buy" or fill[1] in candidate for fill in fills.get(next_open, ()))
    assert checked_triggers == set(book["trigger_targets"])
    assert checked_emissions == set(book["targets"])
    assert checked_filter == set(book["filter"])
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in checked_emissions}
    return costs, reasons, len(indices)


def check_metrics(current, previous, book, costs, dates, span):
    assert all(current[arm] == previous[arm] for arm in OPPONENTS)
    actual = capital_audit.metrics(book, costs, dates, span)
    for field, value in actual.items():
        trace.same(current[ARM][field], float(value))
        for arm in OPPONENTS:
            trace.same(current[f"delta_{arm}"][field], float(value) - previous[arm][field])


def check_summary(comparison):
    periods, summary = comparison["periods"], comparison["summary"]
    assert set(summary) == set(periods)
    for opponent in OPPONENTS:
        adapted, saved = {}, {}
        for period, cases in periods.items():
            saved[period] = summary[period][opponent]
            adapted[period] = [{fee: {"original": row[opponent], "after_gate_equal": row[ARM],
                                      "delta": row[f"delta_{opponent}"]} for fee, row in case.items()}
                               for case in cases]
        capital_audit.check_summary(saved, adapted)


def verify(path):
    archive_path = BASE / "results.json"
    result, archive = ab.read(path), ab.read(archive_path)
    traced, marks = ab.read(ab.HELD_TRACE / "results.json"), ab.read(ab.HOLDINGS)
    assert result["baseline_sha256"] == ab.digest(archive_path)
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert result["frozen_manifest"] == archive["frozen_manifest"] == traced["frozen_manifest"] == marks["frozen_manifest"]
    assert tuple(result["capitals"]) == tuple(archive["capitals"]) == capital_audit.CAPITALS
    assert set(result["windows"]) == set(archive["windows"]) == set(ab.PROTOCOL)
    counts = Counter(books=0, daily_balances=0, decisions=0, fills=0, metric_cells=0)
    for name, window in result["windows"].items():
        archived, reference, prices = (doc["windows"][name] for doc in (archive, traced, marks))
        dates = window["dates"]
        assert dates == archived["dates"] == reference["dates"] == prices["dates"] == sorted(set(dates))
        assert dates[-1] <= trace.CUTOFF and tuple(window["symbols"]) == tuple(archived["symbols"]) == ab.SYMBOLS
        assert window["forecast_sha256"] == archived["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == set(archived["capitals"]) == {str(value) for value in capital_audit.CAPITALS}
        forecast = trace.forecast(name, dates, reference["daily"])
        actions = capital_audit.weighting.actions_in_window(dates)
        start, bounds = ab.PROTOCOL[name]
        for amount, comparison in window["capitals"].items():
            capital = int(amount)
            old = archived["capitals"][amount]
            assert set(comparison["paths"]) == set(old["paths"]) == set(capital_audit.COSTS)
            assert set(comparison["periods"]) == set(old["periods"]) == set(bounds)
            for fee, phases in comparison["paths"].items():
                assert len(phases) == 20
                for phase, book in enumerate(phases):
                    original = old["paths"][fee][phase]["original"]
                    costs, reasons, decisions = check_path(book, original, dates, phase, start, capital, fee,
                                                           forecast, prices, actions)
                    counts.update(reasons)
                    counts.update(books=1, daily_balances=len(dates), decisions=decisions, fills=len(book["fills"]))
                    for period, span in bounds.items():
                        now, prior = (doc["periods"][period][phase][fee] for doc in (comparison, old))
                        check_metrics(now, prior, book, costs, dates, span)
                        counts["metric_cells"] += 1
            check_summary(comparison)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
