"""Independently verify the bounded cap-recovery signals and next-open fills."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CUT = HERE.parent / "etf-cap-decline-overlay-20261201"
spec = importlib.util.spec_from_file_location("independent_cut_audit", CUT / "verify.py")
cut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cut)
opening, audit, ab, trace = cut.opening, cut.audit, cut.ab, cut.trace
ARMS = ("warm", "cold")
TOLERANCE = 1e-12


def verify_event(event, held, prior, cap, gross, **extra):
    quantities = {"prior_cap": prior, "cap": cap, "gross": gross, **extra}
    assert set(event) == set(quantities) | {"held_weights"}
    trace.same([event[key] for key in quantities], list(quantities.values()))
    audit.compare_weights(held, event["held_weights"])


def check_targets(book, arm, dates, phase, start, capital, forecast, values):
    smooth, volatility, caps = forecast
    peaks = np.maximum.accumulate([capital * 100, *book["nav"]])[1:]
    scheduled, cuts, recoveries = set(), set(), set()
    counts = Counter()
    first_cut_gross = None
    for i, day in enumerate(dates[:-1]):
        nav = book["nav"][i]
        weights = np.asarray(values[i], dtype=float) / nav
        if i % 20 == phase:
            counts["scheduled_decisions"] += 1
            *_, proposal = trace.rebuild_proposal(smooth[i], volatility[i], 1 - nav / peaks[i], weights, caps[i])
            target, trade, _, _ = trace.apply_band(proposal, weights, caps[i])
            if first_cut_gross is not None:
                counts["ceiling_resets"] += 1
                counts["ceiling_resets_without_order"] += not trade
            first_cut_gross = None
            if trade:
                scheduled.add(day)
                expected = {symbol: float(w) for symbol, w in zip(cut.SYMBOLS, target, strict=True) if w > 1e-4}
                audit.compare_weights(expected, book["targets"].get(day))
            continue
        if i == 0 or (arm == "warm" and day < start):
            continue
        held = {symbol: float(w) for symbol, w in zip(cut.SYMBOLS, weights, strict=True) if w > 0}
        gross = sum(held.values())
        prior, cap = caps[i - 1:i + 1]
        cap_move = cap - prior
        if cap_move < -TOLERANCE and gross - cap > TOLERANCE:
            if first_cut_gross is None:
                first_cut_gross = gross
            desired = cap
            cuts.add(day)
            verify_event(book["emergency"][day], held, prior, cap, gross)
        elif cap_move > TOLERANCE and held and first_cut_gross is not None:
            desired = min(cap, first_cut_gross)
            if desired - gross <= TOLERANCE:
                continue
            recoveries.add(day)
            verify_event(book["recovery"][day], held, prior, cap, gross, ceiling=first_cut_gross)
        else:
            continue
        expected = {symbol: desired * weight / gross for symbol, weight in held.items()} if desired else {}
        audit.compare_weights(expected, book["targets"].get(day))
        trace.same(sum(book["targets"][day].values()), desired)
    assert set(book["targets"]) == scheduled | cuts | recoveries
    assert set(book["emergency"]) == cuts and set(book["recovery"]) == recoveries
    counts.update(cuts=len(cuts), recoveries=len(recoveries))
    return counts, recoveries


def verify_prefix(original, cut_book, candidate, dates, first, recoveries):
    audit.weighting.verify_prewarm(original, candidate, dates, first)
    if not recoveries:
        assert all(cut_book[key] == candidate[key] for key in ("nav", "fills", "targets", "emergency"))
        return
    first_recovery = min(recoveries)
    audit.weighting.verify_prewarm(cut_book, candidate, dates, first_recovery)
    assert {day: event for day, event in cut_book["emergency"].items() if day <= first_recovery} == {
        day: event for day, event in candidate["emergency"].items() if day <= first_recovery
    }


def verify(path):
    baselines = {"K": CUT / "results.json", "stress": opening.ARCHIVE / "results.json"}
    result, prior_cut, original, history, prices = (ab.read(file) for file in (
        path, baselines["K"], baselines["stress"], ab.HELD_TRACE / "results.json", ab.HOLDINGS
    ))
    archives = {key: ab.digest(file) for key, file in baselines.items()}
    assert result["archives_sha256"] == archives and prior_cut["archive_sha256"] == archives["stress"]
    assert result["input_sha256"] == {key: ab.digest(HERE / key) for key in ("replay.py", "protocol.md")}
    assert prior_cut["input_sha256"] == {key: ab.digest(CUT / key) for key in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (prior_cut, original, history, prices))
    assert tuple(result["capitals"]) == tuple(prior_cut["capitals"]) == tuple(original["capitals"]) == audit.CAPITALS
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals = Counter()
    for name, window in result["windows"].items():
        reference, cut_scope, scores, marks = [doc["windows"][name] for doc in (original, prior_cut, history, prices)]
        dates = window["dates"]
        assert dates == reference["dates"] == cut_scope["dates"] == scores["dates"] == marks["dates"] == sorted(set(dates))
        assert tuple(window["symbols"]) == cut.SYMBOLS and dates[-1] <= trace.CUTOFF
        assert window["forecast_sha256"] == reference["forecast_sha256"] == cut_scope["forecast_sha256"]
        assert window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        forecast = trace.forecast(name, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in cut.SYMBOLS] == prices_at_open
        start, spans = ab.PROTOCOL[name]
        first_warm = next(day for day in dates if day >= start)
        for money, scope in window["capitals"].items():
            amount = int(money)
            base, archived = (source["capitals"][money] for source in (reference, cut_scope))
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(rows) == 20 for rows in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, variants in enumerate(phases):
                    assert set(variants) == set(ARMS)
                    control = base["paths"][fee][phase]["original"]
                    cut_arms = archived["paths"][fee][phase]
                    books = {"original": control, **{f"cut_{key}": cut_arms[key] for key in ARMS}, **variants}
                    costs = {}
                    for arm, book in books.items():
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        totals.update(books=1, daily_balances=len(dates), fills=len(book["fills"]))
                        if arm in ARMS:
                            assert set(book) == {"nav", "targets", "fills", "emergency", "recovery"}
                            counts, recoveries = check_targets(book, arm, dates, phase, start, amount, forecast, values)
                            totals.update(counts)
                            verify_prefix(control, cut_arms[arm], book, dates, first_warm if arm == "warm" else dates[0], recoveries)
                            opened = cut.check_openings(book, dates, fee, values, fills, actions, quotes, marks, recoveries)
                            totals.update(candidate_openings=opened["openings"], recovery_fills=opened["emergency_fills"],
                                          recovery_no_fill=opened["emergency_no_fill"],
                                          recovery_sell_fills=opened["emergency_fills"] - opened["emergency_buy_fills"])
                        else:
                            replay_arm = arm.removeprefix("cut_")
                            decisions, _ = cut.check_targets(book, replay_arm, dates, phase, start, amount, forecast, values)
                            totals.update(scheduled_decisions=decisions)
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(books)
                        earlier = archived["periods"][period][phase][fee]
                        assert saved["original"] == earlier["original"] == base["periods"][period][phase][fee]["original"]
                        assert all(saved[f"cut_{arm}"] == earlier[arm] for arm in ARMS)
                        for arm, book in books.items():
                            actual = audit.metrics(book, costs[arm], dates, span)
                            assert set(saved[arm]) == set(actual)
                            for metric, value in actual.items():
                                trace.same(saved[arm][metric], float(value))
                        totals["metric_cells"] += 1
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
