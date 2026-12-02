"""Independently verify causal score remapping, ETF decisions and historical execution."""

import argparse
from collections import Counter
import importlib.util
import json
from math import fsum
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "independent_daily_audit", HERE.parent / "etf-cap-decline-overlay-20261201" / "verify.py"
)
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)
opening, audit, ab, trace = ledger.opening, ledger.audit, ledger.ab, ledger.trace
ARMS = ("warm", "cold")
MIN_SESSIONS, MAX_SESSIONS = 20, 230


def rebuilt_scores(raw, symbols, activation):
    remapped = raw.copy()
    for i in range(max(MIN_SESSIONS, activation), len(raw)):
        # Sum each frozen raw column independently. The transformed sequence never enters its own history.
        history = raw[max(0, i - MAX_SESSIONS):i]
        current = raw[i]
        novelty = [float(score) - fsum(history[:, j]) / len(history) for j, score in enumerate(current)]
        ranks = sorted(range(len(symbols)), key=lambda j: (-novelty[j], -float(current[j]), symbols[j]))
        remapped[i, ranks] = sorted(current, reverse=True)
    return remapped


def smooth_scores(raw, uncertainty):
    relative = uncertainty / (np.median(uncertainty, axis=1)[:, None] + 1e-6)
    discounted = raw / (1.0 + 0.20 * relative)
    ema = np.empty_like(discounted, dtype=np.float64)
    step = discounted[0]
    for i, row in enumerate(discounted):
        if i:
            step = 0.955 * step + 0.045 * row
        ema[i] = step
    return ema


def score_forecasts(name, window, start):
    dates, symbols = window["dates"], window["symbols"]
    with np.load(trace.FORECASTS[name], allow_pickle=False) as source:
        assert source["dates"].astype(str).tolist() == dates and source["symbols"].astype(str).tolist() == symbols
        raw, uncertainty, volatility, caps = [source[key] for key in ("adaptive", "uncertainty", "vol_feats", "hmm_cap")]
    assert raw.shape == uncertainty.shape == (len(dates), len(symbols))
    assert raw.dtype == np.float32 and np.isfinite(raw).all()
    assert set(window["scores"]) == set(ARMS)
    forecasts, changes = {}, {}
    activations = {"warm": next(i for i, day in enumerate(dates) if day >= start), "cold": 0}
    splits = sorted({MIN_SESSIONS, MIN_SESSIONS + 1, MAX_SESSIONS, MAX_SESSIONS + 1,
                     *activations.values(), *(i + 1 for i in activations.values()), len(dates) - 1} - {0})
    for arm, activation in activations.items():
        actual = np.asarray(window["scores"][arm], dtype=np.float64)
        expected = rebuilt_scores(raw, symbols, activation)
        np.testing.assert_array_equal(actual, expected)
        # The saved JSON values are exact float32 numbers and preserve every input score bit pattern per day.
        np.testing.assert_array_equal(np.sort(actual.astype(np.float32).view(np.uint32), axis=1),
                                      np.sort(raw.view(np.uint32), axis=1))
        for stop in splits:
            if not 0 < stop < len(raw):
                continue
            truncated = rebuilt_scores(raw[:stop], symbols, activation)
            np.testing.assert_array_equal(actual[:stop], truncated)
            scrambled = raw.copy()
            scrambled[stop:] = 2 - raw[stop:, ::-1] / 2
            np.testing.assert_array_equal(actual[:stop], rebuilt_scores(scrambled, symbols, activation)[:stop])
        changes[arm] = np.flatnonzero(np.any(expected != raw, axis=1))
        assert all(i >= max(MIN_SESSIONS, activation) for i in changes[arm])
        forecasts[arm] = smooth_scores(expected, uncertainty), volatility, caps
    return forecasts, changes


def verify(path):
    baseline = opening.ARCHIVE / "results.json"
    result, archived, histories, prices = (ab.read(file) for file in (path, baseline, ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    assert result["archive_sha256"] == ab.digest(baseline)
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (archived, histories, prices))
    assert tuple(result["capitals"]) == tuple(archived["capitals"]) == audit.CAPITALS
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, score_days = Counter(), {}
    for name, window in result["windows"].items():
        reference, history, marks = [doc["windows"][name] for doc in (archived, histories, prices)]
        dates = window["dates"]
        assert dates == reference["dates"] == history["dates"] == marks["dates"] == sorted(set(dates))
        assert tuple(window["symbols"]) == ab.SYMBOLS and dates[-1] <= trace.CUTOFF
        assert window["forecast_sha256"] == reference["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        start, spans = ab.PROTOCOL[name]
        forecasts, changed = score_forecasts(name, window, start)
        forecasts["original"] = trace.forecast(name, dates, history["daily"])
        score_days[name] = {arm: {"changed": len(indices), "first": dates[int(indices[0])] if len(indices) else None}
                            for arm, indices in changed.items()}
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        for money, scope in window["capitals"].items():
            amount = int(money)
            control = reference["capitals"][money]
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(rows) == 20 for rows in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, variants in enumerate(phases):
                    assert set(variants) == set(ARMS)
                    original = control["paths"][fee][phase]["original"]
                    books = {"original": original, **variants}
                    costs = {}
                    for arm, book in books.items():
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        if arm in ARMS:
                            assert set(book) == {"nav", "targets", "fills"}
                            earliest_change = int(changed[arm][0]) if len(changed[arm]) else len(dates)
                            stop = next((i for i in range(phase, len(dates) - 1, 20) if i >= earliest_change), len(dates) - 1)
                            audit.weighting.verify_prewarm(original, book, dates, dates[stop])
                            opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                            totals["candidate_openings"] += opened["openings"]
                        decision_view = book | {"trigger_targets": book["targets"]}
                        decisions, _ = audit.check_decisions(decision_view, "original", dates, phase, start,
                                                             amount, forecasts[arm], values, fills)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions,
                                      fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(books)
                        assert saved["original"] == control["periods"][period][phase][fee]["original"]
                        for arm, book in books.items():
                            actual = audit.metrics(book, costs[arm], dates, span)
                            assert set(saved[arm]) == set(actual)
                            for metric, value in actual.items():
                                trace.same(saved[arm][metric], float(value))
                        totals["metric_cells"] += 1
    return dict(totals, score_days=score_days)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
