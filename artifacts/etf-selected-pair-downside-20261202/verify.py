"""Independently verify completed downside risk estimates and ETF share books."""

import argparse
from collections import Counter
import importlib.util
import json
from math import fsum, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INVERSE_VOL = HERE.parent / "etf-selected-pair-inverse-vol-20261201"
spec = importlib.util.spec_from_file_location("independent_pair_audit", INVERSE_VOL / "verify.py")
inverse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inverse)
ledger, opening, audit, ab, trace = inverse.ledger, inverse.opening, inverse.audit, inverse.ab, inverse.trace
MODES = ("warm", "cold")
HISTORY, FIRST_MATURE = 20, 21


def completed_downside(dates, quotes, actions):
    """Index independent one-session holding returns by their completed opening."""
    losses = np.full((len(dates), len(ab.SYMBOLS)), np.nan)
    for exit_index in range(2, len(dates)):
        entry, exit_day = dates[exit_index - 1:exit_index + 1]
        adjustments = {j: (dividend, ratio) for j, record, _, dividend, ratio in actions.get(exit_day, ())
                       if record >= entry}
        for j, symbol in enumerate(ab.SYMBOLS):
            before, after = quotes[entry, symbol], quotes[exit_day, symbol]
            if not (before[2] and after[2] and opening.positive(before[0]) and opening.positive(after[0])):
                continue
            dividend, ratio = adjustments.get(j, (0., 1.))
            if ratio != 1.:
                assert (symbol, exit_day, ratio) == ("510500", "2022-08-29", 1.1454)
                ratio = 1.14539
            payoff = (ratio * after[0] + dividend) / before[0] - 1.
            losses[exit_index, j] = min(payoff, 0.) ** 2
    estimates = np.full_like(losses, np.nan)
    for i in range(FIRST_MATURE, len(dates)):
        sample = losses[i - HISTORY + 1:i + 1]
        for j, finished in enumerate(sample.T):
            if np.isfinite(finished).all():
                estimates[i, j] = sqrt(fsum(finished) / HISTORY)
    return estimates


def check_downside(window, quotes, actions):
    dates = window["dates"]
    independent = completed_downside(dates, quotes, actions)
    saved = np.asarray(window["downside"], dtype=float)
    assert saved.shape == independent.shape and not np.isinf(saved).any()
    np.testing.assert_array_equal(np.isfinite(saved), np.isfinite(independent))
    np.testing.assert_allclose(saved, independent, rtol=0, atol=2e-15, equal_nan=True)
    for stop in (FIRST_MATURE, FIRST_MATURE + 1, len(dates) // 2, len(dates) - 1):
        np.testing.assert_array_equal(completed_downside(dates[:stop], quotes, actions), independent[:stop])
    return independent


def verify(path):
    sources = {"O": INVERSE_VOL / "results.json", "stress": opening.ARCHIVE / "results.json",
               "launch": inverse.LAUNCH / "results.json"}
    result, normal_risk, stress, launch, history, prices = (ab.read(file) for file in (
        path, *sources.values(), ab.HELD_TRACE / "results.json", ab.HOLDINGS
    ))
    digests = {name: ab.digest(file) for name, file in sources.items()}
    assert result["archives_sha256"] == digests and launch["baseline_sha256"] == digests["stress"]
    assert normal_risk["archives_sha256"] == {key: digests[key] for key in ("stress", "launch")}
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert normal_risk["input_sha256"] == {name: ab.digest(INVERSE_VOL / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (normal_risk, stress, launch, history, prices))
    assert all(tuple(doc["capitals"]) == audit.CAPITALS for doc in (result, normal_risk, stress, launch))
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, risk_counts = Counter(), {}
    for name, window in result["windows"].items():
        standard, delayed, immediate, scores, marks = [
            doc["windows"][name] for doc in (normal_risk, stress, launch, history, prices)
        ]
        dates = window["dates"]
        assert dates == standard["dates"] == delayed["dates"] == immediate["dates"] == scores["dates"] == marks["dates"]
        assert dates == sorted(set(dates)) and dates[-1] <= trace.CUTOFF and tuple(window["symbols"]) == ab.SYMBOLS
        assert window["forecast_sha256"] == delayed["forecast_sha256"] == immediate["forecast_sha256"] == standard["forecast_sha256"]
        assert window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        warm_start, spans = ab.PROTOCOL[name]
        activation = {"warm": warm_start, "cold": dates[0]}
        forecast = trace.forecast(name, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        downside = check_downside(window, quotes, actions)
        volatility = inverse.verify_volatility(standard, quotes, actions)
        risk_counts[name] = {"downside_cells": int(np.isfinite(downside).sum()),
                             "zero_downside_cells": int((downside == 0).sum())}
        for money, scope in window["capitals"].items():
            amount = int(money)
            d, d_cold, o = (arc["capitals"][money] for arc in (delayed, immediate, standard))
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(items) == 20 for items in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, candidates in enumerate(phases):
                    assert set(candidates) == set(MODES)
                    controls = {"original": d["paths"][fee][phase]["original"],
                                "equal_warm": d["paths"][fee][phase]["after_gate_equal"],
                                "equal_cold": d_cold["paths"][fee][phase]["after_gate_equal"]}
                    original = controls["original"]
                    assert original == d_cold["paths"][fee][phase]["original"]
                    peer = {f"inverse_{mode}": o["paths"][fee][phase][mode] for mode in MODES}
                    books = {**controls, **peer, **candidates}
                    costs = {}
                    for arm, book in books.items():
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        if arm in controls:
                            kind = "original" if arm == "original" else "after_gate_equal"
                            start = activation[arm.removeprefix("equal_")] if kind != "original" else warm_start
                            decisions, _ = audit.check_decisions(book, kind, dates, phase, start, amount, forecast, values, fills)
                        else:
                            assert set(book) == {"nav", "targets", "trigger_targets", "fills"}
                            candidate = arm in MODES
                            mode = arm.removeprefix("inverse_")
                            risk = downside if candidate else volatility
                            decisions, changed = inverse.check_targets(book, original, dates, phase, activation[mode],
                                                                       amount, forecast, values, fills, risk)
                            if candidate:
                                opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                                totals.update(candidate_openings=opened["openings"], transformed_targets=changed)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions, fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(books)
                        earlier = o["periods"][period][phase][fee]
                        assert all(saved[key] == earlier[key] for key in controls)
                        assert saved["original"] == d["periods"][period][phase][fee]["original"]
                        assert saved["equal_warm"] == d["periods"][period][phase][fee]["after_gate_equal"]
                        assert saved["equal_cold"] == d_cold["periods"][period][phase][fee]["after_gate_equal"]
                        assert all(saved[f"inverse_{mode}"] == earlier[mode] for mode in MODES)
                        for arm, book in books.items():
                            actual = audit.metrics(book, costs[arm], dates, span)
                            assert set(saved[arm]) == set(actual)
                            for key, value in actual.items():
                                trace.same(saved[arm][key], float(value))
                        totals["metric_cells"] += 1
    return dict(totals, risk_cells=risk_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
