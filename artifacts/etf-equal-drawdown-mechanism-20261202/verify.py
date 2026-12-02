"""Independently verify reduction-aware allocation, actual fills and paired metrics."""

import argparse
from collections import Counter
import importlib.util
import json
from math import fsum
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ALIGNED = HERE.parent / "etf-equal-maturity-aligned-20261202"
spec = importlib.util.spec_from_file_location("independent_maturity_audit", ALIGNED / "verify.py")
aligned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aligned)
ledger, opening, audit, ab, trace = aligned.ledger, aligned.opening, aligned.audit, aligned.ab, aligned.trace
MODES = ("warm", "cold")


def check_targets(book, original, dates, phase, start, capital, forecast, values, fills, volatility):
    peak = np.maximum.accumulate([capital * 100, *book["nav"]])[1:]
    indices = range(phase, len(dates) - 1, 20)
    smooth, vol, cap = forecast
    submitted, retained, changed = set(), [], 0
    first_change = None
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
        target = aligned.mature_target(trigger, volatility[i], i) if day >= start else trigger
        if target is not trigger:
            # Match the ledger's currency-unit weights for the strict exposure comparison.
            marked_gross = fsum((value / 100) / (nav / 100) for value in values[i])
            if marked_gross > fsum(trigger.values()):
                retained.append(day)
                target = trigger
        audit.compare_weights(target, emitted)
        trace.same(sum(emitted.values()), sum(trigger.values()))
        assert sum(emitted.values()) <= cap[i] + 1e-12
        if target is trigger:
            assert emitted == trigger
        else:
            assert emitted == dict.fromkeys(trigger, sum(trigger.values()) / 2)
        if emitted != trigger:
            changed += 1
            if first_change is None:
                first_change = day
        assert all(fill[2] != "buy" or fill[1] in emitted for fill in fills.get(next_open, ()))
    assert submitted == set(book["targets"]) == set(book["trigger_targets"])
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in submitted}
    assert book["kept_on_reduction"] == retained
    prefix = first_change or dates[-1]
    audit.weighting.verify_prewarm(original, book, dates, prefix)
    assert {day: weights for day, weights in original["trigger_targets"].items() if day < prefix} == {
        day: weights for day, weights in book["trigger_targets"].items() if day < prefix
    }
    return len(indices), retained, changed


def verify(path):
    source_paths = {"aligned": ALIGNED / "results.json", "stress": opening.ARCHIVE / "results.json"}
    result, mature, stress, history, prices = (ab.read(file) for file in (
        path, source_paths["aligned"], source_paths["stress"], ab.HELD_TRACE / "results.json", ab.HOLDINGS
    ))
    digests = {name: ab.digest(file) for name, file in source_paths.items()}
    assert result["archives_sha256"] == digests and mature["archives_sha256"]["stress"] == digests["stress"]
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (mature, stress, history, prices))
    assert all(tuple(doc["capitals"]) == audit.CAPITALS for doc in (result, mature, stress))
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, by_period = Counter(), {}
    for region, window in result["windows"].items():
        cold, delayed, scores, marks = [doc["windows"][region] for doc in (mature, stress, history, prices)]
        dates = window["dates"]
        assert dates == cold["dates"] == delayed["dates"] == scores["dates"] == marks["dates"]
        assert dates == sorted(set(dates)) and dates[-1] <= trace.CUTOFF and tuple(window["symbols"]) == ab.SYMBOLS
        assert window["forecast_sha256"] == delayed["forecast_sha256"] == cold["forecast_sha256"]
        assert window["forecast_sha256"] == ab.digest(trace.FORECASTS[region])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        warm_start, spans = ab.PROTOCOL[region]
        all_spans = aligned.launch_audit.bounds_for(region, dates)
        prep = {key: span for key, span in all_spans.items() if key not in spans}
        activation = {"warm": warm_start, "cold": dates[0]}
        forecast = trace.forecast(region, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        volatility, _ = aligned.inverse.completed_risk(dates, quotes, actions)
        np.testing.assert_array_equal(window["volatility"], cold["volatility"])
        np.testing.assert_allclose(np.asarray(window["volatility"], dtype=float), volatility, rtol=0, atol=2e-15, equal_nan=True)
        totals["volatility_cells"] += int(np.isfinite(volatility).sum())
        for money, scope in window["capitals"].items():
            amount = int(money)
            d, dm = (archive["capitals"][money] for archive in (delayed, cold))
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert set(scope["preparation"]) == set(prep)
            assert all(len(items) == 20 for section in ("periods", "preparation") for items in scope[section].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, candidates in enumerate(phases):
                    assert set(candidates) == set(MODES)
                    originals = d["paths"][fee][phase]
                    original = originals["original"]
                    books = {"original": original, "equal_warm": originals["after_gate_equal"],
                             "equal_cold": dm["paths"][fee][phase], **candidates}
                    audit.weighting.verify_prewarm(books["equal_cold"], books["cold"], dates, dates[aligned.FIRST_MATURE])
                    costs = {}
                    for arm, book in books.items():
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        if arm in {"original", "equal_warm"}:
                            kind = "original" if arm == "original" else "after_gate_equal"
                            decisions, _ = audit.check_decisions(book, kind, dates, phase, warm_start, amount, forecast, values, fills)
                        elif arm == "equal_cold":
                            decisions, _, _ = aligned.check_dm(book, original, dates, phase, amount, forecast, values, fills, volatility)
                        else:
                            assert set(book) == {"nav", "targets", "trigger_targets", "fills", "kept_on_reduction"}
                            decisions, retained, changed = check_targets(book, original, dates, phase, activation[arm],
                                                                         amount, forecast, values, fills, volatility)
                            opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                            totals.update(candidate_openings=opened["openings"], retained_reductions=len(retained),
                                          equalizations=changed)
                            for period, (start, end) in all_spans.items():
                                summary = by_period.setdefault(period, {}).setdefault(money, {}).setdefault(fee, Counter())
                                summary[arm] += sum(start <= day <= end for day in retained)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions, fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        earlier = d["periods"][period][phase][fee]
                        assert saved["original"] == earlier["original"] and saved["equal_warm"] == earlier["after_gate_equal"]
                        assert saved["equal_cold"] == dm["periods"][period][phase][fee]["maturity_equal"]
                        aligned.agreement.verify_cells(saved, {arm: audit.metrics(book, costs[arm], dates, span)
                                                               for arm, book in books.items()})
                        totals["metric_cells"] += 1
                    for period, span in prep.items():
                        saved = scope["preparation"][period][phase][fee]
                        earlier = dm["periods"][period][phase][fee]
                        assert saved["original"] == earlier["original"] and saved["equal_cold"] == earlier["maturity_equal"]
                        aligned.agreement.verify_cells(saved, {
                            arm: aligned.launch_audit.metrics(books[arm], costs[arm], dates, span, amount)
                            for arm in ("original", "equal_cold", "cold")
                        })
                        totals["preparation_cells"] += 1
    return dict(totals, reduced_by_period=by_period)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
