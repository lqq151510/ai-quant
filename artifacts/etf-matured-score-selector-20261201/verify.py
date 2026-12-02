"""Independently rebuild matured rank evidence and the continuous selector books."""

import argparse
from collections import Counter
import importlib.util
import json
from math import fsum
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CENTERING = HERE.parent / "etf-causal-score-centering-20261201"
spec = importlib.util.spec_from_file_location("independent_centered_audit", CENTERING / "verify.py")
centering = importlib.util.module_from_spec(spec)
spec.loader.exec_module(centering)
ledger, opening, audit, ab, trace = centering.ledger, centering.opening, centering.audit, centering.ab, centering.trace
MODES = ("warm", "cold")
STEP, EXIT, LOOKBACK = 20, 21, 230


def build_labels(dates, quotes, actions):
    """Value a hypothetical one-unit holding including distributions and exact split ratio."""
    labels = np.full((len(dates), len(ab.SYMBOLS)), np.nan)
    for i in range(len(dates) - EXIT):
        entry, exit_day = dates[i + 1], dates[i + EXIT]
        multipliers = [1.] * len(ab.SYMBOLS)
        cash = [0.] * len(ab.SYMBOLS)
        for day in dates[i + 2:i + EXIT + 1]:
            for j, record, _, dividend, multiplier in actions.get(day, ()):
                if record < entry:
                    continue
                if multiplier != 1:
                    assert (ab.SYMBOLS[j], day, multiplier) == ("510500", "2022-08-29", 1.1454)
                    multiplier = 1.14539
                cash[j] += multipliers[j] * dividend
                multipliers[j] *= multiplier
        for j, symbol in enumerate(ab.SYMBOLS):
            buy, sell = quotes[entry, symbol], quotes[exit_day, symbol]
            if buy[2] and sell[2] and opening.positive(buy[0]) and opening.positive(sell[0]):
                labels[i, j] = (multipliers[j] * sell[0] + cash[j]) / buy[0] - 1
    return labels


def check_labels(name, dates, labels, quotes, actions, quality):
    with np.load(trace.FORECASTS[name], allow_pickle=False) as source:
        if "realized" in source:
            values = source["realized"]
            np.testing.assert_array_equal(labels.astype(values.dtype), values)
    by_day = dict(zip(dates, labels, strict=True))
    for period in quality.values():
        for row in period["rows"]:
            np.testing.assert_array_equal(by_day[row["signal"]], row["returns"])
    for boundary in (EXIT + 1, LOOKBACK, len(dates) // 2, len(dates) - 1):
        expected = labels[:boundary].copy()
        expected[-EXIT:] = np.nan
        np.testing.assert_array_equal(build_labels(dates[:boundary], quotes, actions), expected)


def ranked_spread(scores, labels):
    # The fixed universe is sorted by symbol before the stable descending rank.
    by_rank = np.take_along_axis(labels, np.argsort(-scores, axis=1, kind="stable"), axis=1)
    return by_rank[:, :2].mean(axis=1) - by_rank[:, 2:].mean(axis=1)


def verify_selections(window, forecasts, labels, warm_start):
    symbols, dates = window["symbols"], window["dates"]
    assert symbols == sorted(symbols) and set(window["selection"]) == set(MODES)
    original, volatility, cap = forecasts["original"]
    reference = ranked_spread(original, labels)
    finite = np.isfinite(labels).all(axis=1)
    results, totals = {}, {}
    for mode in MODES:
        shadow = forecasts[mode][0]
        paired = ranked_spread(shadow, labels) - reference
        selected = window["selection"][mode]
        assert len(selected) == STEP
        by_phase, counts = [], Counter()
        for phase, schedule in enumerate(selected):
            indices = list(range(phase, len(dates) - 1, STEP))
            assert set(schedule) == {dates[i] for i in indices}
            use = original.copy()
            first = None
            for i in indices:
                ready = [j for j in indices if i - LOOKBACK <= j and j + EXIT <= i and finite[j]]
                assert len(ready) <= 10
                assert all(j + EXIT <= following + 1 for j, following in zip(ready, ready[1:]))
                event = schedule[dates[i]]
                assert set(event) == {"source", "mean_delta", "evidence"}
                for j, (signal, end, difference) in zip(ready, event["evidence"], strict=True):
                    assert signal == dates[j] and end == dates[j + EXIT] <= dates[i]
                    trace.same(difference, paired[j])
                center = False
                if ready:
                    expected_mean = fsum(paired[ready]) / len(ready)
                    trace.same(event["mean_delta"], expected_mean)
                    center = expected_mean > 0 and (mode == "cold" or dates[i] >= warm_start)
                else:
                    assert event["mean_delta"] is None
                assert event["source"] == ("centered" if center else "original")
                if center:
                    use[i] = shadow[i]
                    if first is None:
                        first = dates[i]
                counts.update(selections=1, centered=int(center), evidence_rows=len(ready), no_evidence=int(not ready))
                counts["max_evidence"] = max(counts["max_evidence"], len(ready))
            by_phase.append(((use, volatility, cap), first))
        results[mode], totals[mode] = by_phase, dict(counts)
    return results, totals


def verify(path):
    baselines = {"M": CENTERING / "results.json", "stress": opening.ARCHIVE / "results.json"}
    result, centered, original, history, prices, quality = (ab.read(file) for file in (
        path, baselines["M"], baselines["stress"], ab.HELD_TRACE / "results.json", ab.HOLDINGS,
        CENTERING / "quality.json"
    ))
    archives = {key: ab.digest(file) for key, file in baselines.items()}
    assert result["archives_sha256"] == archives and centered["archive_sha256"] == archives["stress"]
    assert quality["source_sha256"] == archives["M"]
    assert result["input_sha256"] == {key: ab.digest(HERE / key) for key in ("replay.py", "protocol.md")}
    assert centered["input_sha256"] == {key: ab.digest(CENTERING / key) for key in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (original, centered, history, prices))
    assert tuple(result["capitals"]) == tuple(centered["capitals"]) == tuple(original["capitals"]) == audit.CAPITALS
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, selection_counts = Counter(), {}
    for name, window in result["windows"].items():
        base, fixed, scores, marks = [doc["windows"][name] for doc in (original, centered, history, prices)]
        dates = window["dates"]
        assert dates == base["dates"] == fixed["dates"] == scores["dates"] == marks["dates"] == sorted(set(dates))
        assert tuple(window["symbols"]) == ab.SYMBOLS and dates[-1] <= trace.CUTOFF
        assert window["forecast_sha256"] == base["forecast_sha256"] == fixed["forecast_sha256"]
        assert window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        warm_start, spans = ab.PROTOCOL[name]
        forecasts, _ = centering.score_forecasts(name, fixed, warm_start)
        forecasts["original"] = trace.forecast(name, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        labels = build_labels(dates, quotes, actions)
        check_labels(name, dates, labels, quotes, actions, quality["windows"][name])
        selections, selection_counts[name] = verify_selections(window, forecasts, labels, warm_start)
        totals["finite_label_cells"] += int(np.isfinite(labels).sum())
        for money, scope in window["capitals"].items():
            amount = int(money)
            control, m = (reference["capitals"][money] for reference in (base, fixed))
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(rows) == STEP for rows in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == STEP
                for phase, variants in enumerate(phases):
                    assert set(variants) == set(MODES)
                    a = control["paths"][fee][phase]["original"]
                    selection = {mode: selections[mode][phase] for mode in MODES}
                    peers = {f"centered_{mode}": m["paths"][fee][phase][mode] for mode in MODES}
                    books = {"original": a, **peers, **variants}
                    costs = {}
                    for arm, book in books.items():
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        if arm in MODES:
                            assert set(book) == {"nav", "targets", "fills"}
                            forecast, first = selection[arm]
                            audit.weighting.verify_prewarm(a, book, dates, first or dates[-1])
                            opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                            totals["candidate_openings"] += opened["openings"]
                        else:
                            forecast = forecasts[arm.removeprefix("centered_")]
                        decision_view = book | {"trigger_targets": book["targets"]}
                        count, _ = audit.check_decisions(decision_view, "original", dates, phase, warm_start,
                                                         amount, forecast, values, fills)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=count,
                                      fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(books)
                        archived = m["periods"][period][phase][fee]
                        assert saved["original"] == control["periods"][period][phase][fee]["original"] == archived["original"]
                        assert all(saved[f"centered_{mode}"] == archived[mode] for mode in MODES)
                        for arm, book in books.items():
                            metrics = audit.metrics(book, costs[arm], dates, span)
                            assert set(saved[arm]) == set(metrics)
                            for field, value in metrics.items():
                                trace.same(saved[arm][field], float(value))
                        totals["metric_cells"] += 1
    return dict(totals, selection_counts=selection_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
