"""Independently rebuild completed volatility windows and inverse-volatility ETF books."""

import argparse
from collections import Counter
import importlib.util
from itertools import combinations_with_replacement
import json
from math import fsum
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / "etf-after-gate-launch-sensitivity-20261201"
spec = importlib.util.spec_from_file_location(
    "independent_openings_audit", HERE.parent / "etf-cap-decline-overlay-20261201" / "verify.py"
)
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)
opening, audit, ab, trace = ledger.opening, ledger.audit, ledger.ab, ledger.trace
MODES = ("warm", "cold")
LOOKBACK = 20


def completed_risk(dates, quotes, actions):
    """Index one-session returns by exit date, including ex-date split/dividend adjustments."""
    returns = np.full((len(dates), len(ab.SYMBOLS)), np.nan)
    for i, (entry, exit_day) in enumerate(zip(dates, dates[1:]), 1):
        event = {j: (dividend, multiplier) for j, record, _, dividend, multiplier in actions.get(exit_day, ())
                 if record >= entry}
        for j, symbol in enumerate(ab.SYMBOLS):
            buy, sell = quotes[entry, symbol], quotes[exit_day, symbol]
            if not (buy[2] and sell[2] and opening.positive(buy[0]) and opening.positive(sell[0])):
                continue
            cash, multiplier = event.get(j, (0., 1.))
            if multiplier != 1.:
                assert (symbol, exit_day, multiplier) == ("510500", "2022-08-29", 1.1454)
                multiplier = 1.14539
            returns[i, j] = (multiplier * sell[0] + cash) / buy[0] - 1.
    covariance = np.full((*returns.shape, len(ab.SYMBOLS)), np.nan)
    # Match label ownership: the first signal-based one-session label enters at dates[1], never dates[0].
    for i in range(LOOKBACK + 1, len(dates)):
        observations = returns[i - LOOKBACK + 1:i + 1]
        centered = {j: series - fsum(series) / LOOKBACK for j, series in enumerate(observations.T)
                    if np.isfinite(series).all()}
        for a, b in combinations_with_replacement(centered, 2):
            estimate = fsum(centered[a] * centered[b]) / LOOKBACK
            covariance[i, a, b] = covariance[i, b, a] = estimate
    volatility = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    return volatility, covariance


def verify_volatility(window, quotes, actions):
    dates = window["dates"]
    expected_risk = completed_risk(dates, quotes, actions)
    for field, expected in zip(("volatility", "covariance"), expected_risk, strict=True):
        actual = np.asarray(window[field], dtype=float)
        assert actual.shape == expected.shape and not np.isinf(actual).any()
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15, equal_nan=True)
    for boundary in (LOOKBACK + 1, LOOKBACK + 2, len(dates) // 2, len(dates) - 1):
        bounded = completed_risk(dates[:boundary], quotes, actions)
        for actual, expected in zip(bounded, expected_risk, strict=True):
            np.testing.assert_array_equal(actual, expected[:boundary])
    return expected_risk[0]


def inverse_pair(raw, risk):
    names = [symbol for symbol, weight in raw.items() if weight > 0]
    if len(names) != 2:
        return raw
    a, b = names
    sigma_a, sigma_b = (risk[ab.SYMBOLS.index(symbol)] for symbol in names)
    if not (opening.positive(sigma_a) and opening.positive(sigma_b)):
        return raw
    gross = fsum(raw.values())
    return {a: gross * sigma_b / (sigma_a + sigma_b), b: gross * sigma_a / (sigma_a + sigma_b)}


def check_targets(book, original, dates, phase, start, amount, forecast, values, fills, volatility):
    indices = range(phase, len(dates) - 1, 20)
    peak = np.maximum.accumulate([amount * 100, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    submitted, changed = set(), 0
    first = None
    for i in indices:
        day, next_open = dates[i:i + 2]
        nav = book["nav"][i]
        held = np.asarray(values[i], dtype=float) / nav
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], 1 - nav / peak[i], held, cap[i])
        gated, trade, _, _ = trace.apply_band(proposal, held, cap[i])
        if not trade:
            assert day not in book["targets"] and day not in book["trigger_targets"] and not fills.get(next_open)
            continue
        submitted.add(day)
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gated, strict=True) if weight > 1e-4}
        emitted, trigger = book["targets"].get(day), book["trigger_targets"].get(day)
        audit.compare_weights(raw, trigger)
        desired = inverse_pair(raw, volatility[i]) if day >= start else raw
        audit.compare_weights(desired, emitted)
        trace.same(sum(emitted.values()), sum(trigger.values()))
        assert sum(emitted.values()) <= cap[i] + 1e-12
        if desired is raw:
            assert emitted == trigger
        else:
            changed += any(abs(desired[symbol] - raw[symbol]) > 2e-12 for symbol in raw)
            if first is None:
                first = day
        assert all(fill[2] != "buy" or fill[1] in emitted for fill in fills.get(next_open, ()))
    assert submitted == set(book["targets"]) == set(book["trigger_targets"])
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in submitted}
    audit.weighting.verify_prewarm(original, book, dates, first or dates[-1])
    assert {day: target for day, target in original["trigger_targets"].items() if day < (first or dates[-1])} == {
        day: target for day, target in book["trigger_targets"].items() if day < (first or dates[-1])
    }
    return len(indices), changed


def verify(path):
    sources = {"stress": opening.ARCHIVE / "results.json", "launch": LAUNCH / "results.json"}
    result, stress, launch, history, prices = (ab.read(file) for file in (
        path, sources["stress"], sources["launch"], ab.HELD_TRACE / "results.json", ab.HOLDINGS
    ))
    archives = {name: ab.digest(file) for name, file in sources.items()}
    assert result["archives_sha256"] == archives and launch["baseline_sha256"] == archives["stress"]
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (stress, launch, history, prices))
    assert tuple(result["capitals"]) == tuple(stress["capitals"]) == tuple(launch["capitals"]) == audit.CAPITALS
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, vol_counts = Counter(), {}
    for name, window in result["windows"].items():
        delayed, immediate, scores, marks = [doc["windows"][name] for doc in (stress, launch, history, prices)]
        dates = window["dates"]
        assert dates == delayed["dates"] == immediate["dates"] == scores["dates"] == marks["dates"] == sorted(set(dates))
        assert tuple(window["symbols"]) == ab.SYMBOLS and dates[-1] <= trace.CUTOFF
        assert window["forecast_sha256"] == delayed["forecast_sha256"] == immediate["forecast_sha256"]
        assert window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        warm_start, spans = ab.PROTOCOL[name]
        activation = {"warm": warm_start, "cold": dates[0]}
        forecast = trace.forecast(name, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        volatility = verify_volatility(window, quotes, actions)
        vol_counts[name] = int(np.isfinite(volatility).sum())
        for money, scope in window["capitals"].items():
            amount = int(money)
            related = {mode: source["capitals"][money] for mode, source in zip(MODES, (delayed, immediate), strict=True)}
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(items) == 20 for items in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, candidates in enumerate(phases):
                    assert set(candidates) == set(MODES)
                    controls = {mode: benchmark["paths"][fee][phase] for mode, benchmark in related.items()}
                    original = controls["warm"]["original"]
                    assert original == controls["cold"]["original"]
                    peers = {f"equal_{mode}": control["after_gate_equal"] for mode, control in controls.items()}
                    books = {"original": original, **peers, **candidates}
                    costs = {}
                    for arm, book in books.items():
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        if arm in MODES:
                            assert set(book) == {"nav", "targets", "trigger_targets", "fills"}
                            decisions, changed = check_targets(book, original, dates, phase, activation[arm], amount,
                                                               forecast, values, fills, volatility)
                            opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                            totals.update(candidate_openings=opened["openings"], transformed_targets=changed)
                        else:
                            kind = "original" if arm == "original" else "after_gate_equal"
                            start = activation[arm.removeprefix("equal_")] if kind != "original" else warm_start
                            decisions, _ = audit.check_decisions(book, kind, dates, phase, start, amount, forecast, values, fills)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions, fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(books)
                        for mode, archive in related.items():
                            earlier = archive["periods"][period][phase][fee]
                            assert saved["original"] == earlier["original"]
                            assert saved[f"equal_{mode}"] == earlier["after_gate_equal"]
                        for arm, book in books.items():
                            actual = audit.metrics(book, costs[arm], dates, span)
                            assert set(saved[arm]) == set(actual)
                            for key, value in actual.items():
                                trace.same(saved[arm][key], float(value))
                        totals["metric_cells"] += 1
    return dict(totals, volatility_cells=vol_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
