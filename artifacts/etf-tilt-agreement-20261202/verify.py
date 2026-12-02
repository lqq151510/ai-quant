"""Rebuild emitted pair projections, share ledgers and the paired development results."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


INVERSE = HERE.parent / "etf-selected-pair-inverse-vol-20261201"
inverse = load(INVERSE / "verify.py", "independent_pair_audit")
launch_audit = load(inverse.LAUNCH / "verify.py", "independent_start_period_audit")
ledger, opening, audit, ab, trace = inverse.ledger, inverse.opening, inverse.audit, inverse.ab, inverse.trace
MODES = ("warm", "cold")


def project(raw, sigma):
    """Return the independently constrained inverse target and the active boundary."""
    risk = inverse.inverse_pair(raw, sigma)
    if risk is raw:
        return raw, "fallback"
    first = min(raw)
    equi = sum(raw.values()) / 2
    a, v = raw[first] - equi, risk[first] - equi
    if a * v <= 0:
        return dict.fromkeys(raw, equi), "equal"
    if abs(v) >= abs(a):
        return raw, "raw"
    return risk, "inside"


def check_targets(book, original, dates, phase, start, amount, forecast, values, fills, volatility):
    peak = np.maximum.accumulate([amount * 100, *book["nav"]])[1:]
    indices = range(phase, len(dates) - 1, 20)
    smooth, vol, cap = forecast
    submitted, categories = set(), {}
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
        saved, emitted = book["trigger_targets"].get(day), book["targets"].get(day)
        audit.compare_weights(raw, saved)
        expected, category = project(raw, volatility[i]) if day >= start else (raw, "inactive")
        audit.compare_weights(expected, emitted)
        trace.same(sum(emitted.values()), sum(saved.values()))
        assert sum(emitted.values()) <= cap[i] + 1e-12
        if category in {"raw", "inactive", "fallback"}:
            assert saved == emitted
        else:
            equi = sum(saved.values()) / 2
            assert all(min(equi, saved[symbol]) - 1e-12 <= weight <= max(equi, saved[symbol]) + 1e-12
                       for symbol, weight in emitted.items())
        categories[day] = category
        if first is None and saved != emitted:
            first = day
        assert all(fill[2] != "buy" or fill[1] in emitted for fill in fills.get(next_open, ()))
    assert submitted == set(book["targets"]) == set(book["trigger_targets"])
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in submitted}
    prefix = first or dates[-1]
    audit.weighting.verify_prewarm(original, book, dates, prefix)
    assert {day: w for day, w in original["trigger_targets"].items() if day < prefix} == {
        day: w for day, w in book["trigger_targets"].items() if day < prefix
    }
    return len(indices), categories


def verify_cells(saved, expected):
    assert set(saved) == set(expected)
    for arm, actual in expected.items():
        assert set(saved[arm]) == set(actual)
        for key, value in actual.items():
            trace.same(saved[arm][key], float(value))


def verify(path):
    sources = {"O": INVERSE / "results.json", "stress": opening.ARCHIVE / "results.json",
               "launch": inverse.LAUNCH / "results.json"}
    result, normal_risk, stress, launch, history, prices = (ab.read(file) for file in (
        path, *sources.values(), ab.HELD_TRACE / "results.json", ab.HOLDINGS
    ))
    digests = {name: ab.digest(file) for name, file in sources.items()}
    assert result["archives_sha256"] == digests and launch["baseline_sha256"] == digests["stress"]
    assert normal_risk["archives_sha256"] == {key: digests[key] for key in ("stress", "launch")}
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert normal_risk["input_sha256"] == {name: ab.digest(INVERSE / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (normal_risk, stress, launch, history, prices))
    assert all(tuple(doc["capitals"]) == audit.CAPITALS for doc in (result, normal_risk, stress, launch))
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, mechanism = Counter(), {}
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
        all_spans = launch_audit.bounds_for(name, dates)
        prep = {key: span for key, span in all_spans.items() if key not in spans}
        activation = {"warm": warm_start, "cold": dates[0]}
        forecast = trace.forecast(name, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        volatility = inverse.verify_volatility(standard, quotes, actions)
        np.testing.assert_allclose(np.asarray(window["volatility"], dtype=float), volatility, rtol=0, atol=2e-15, equal_nan=True)
        totals["volatility_cells"] += int(np.isfinite(volatility).sum())
        for money, scope in window["capitals"].items():
            amount = int(money)
            d, d_cold, o = (arc["capitals"][money] for arc in (delayed, immediate, standard))
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert set(scope["preparation"]) == set(prep)
            assert all(len(items) == 20 for section in ("periods", "preparation") for items in scope[section].values())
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
                            if arm in MODES:
                                decisions, categories = check_targets(book, original, dates, phase, activation[arm],
                                                                      amount, forecast, values, fills, volatility)
                                opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                                totals.update(candidate_openings=opened["openings"])
                                for period, (first, last) in all_spans.items():
                                    group = mechanism.setdefault(period, {}).setdefault(money, {}).setdefault(fee, {})
                                    group.setdefault(arm, Counter()).update(cat for day, cat in categories.items() if first <= day <= last)
                            else:
                                mode = arm.removeprefix("inverse_")
                                decisions, _ = inverse.check_targets(book, original, dates, phase, activation[mode],
                                                                     amount, forecast, values, fills, volatility)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions, fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        earlier = o["periods"][period][phase][fee]
                        assert all(saved[key] == earlier[key] for key in controls)
                        assert saved["original"] == d["periods"][period][phase][fee]["original"]
                        assert saved["equal_warm"] == d["periods"][period][phase][fee]["after_gate_equal"]
                        assert saved["equal_cold"] == d_cold["periods"][period][phase][fee]["after_gate_equal"]
                        assert all(saved[f"inverse_{mode}"] == earlier[mode] for mode in MODES)
                        verify_cells(saved, {arm: audit.metrics(book, costs[arm], dates, span) for arm, book in books.items()})
                        totals["metric_cells"] += 1
                    for period, span in prep.items():
                        saved = scope["preparation"][period][phase][fee]
                        earlier = d_cold["periods"][period][phase][fee]
                        assert saved["original"] == earlier["original"] and saved["equal_cold"] == earlier["after_gate_equal"]
                        verify_cells(saved, {arm: launch_audit.metrics(books[arm], costs[arm], dates, span, amount)
                                             for arm in ("original", "equal_cold", "cold")})
                        totals["preparation_cells"] += 1
    return dict(totals, allocation_categories=mechanism)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
