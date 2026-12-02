"""Audit the one-way target clamp from same-state orders and marked balances."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
from types import FunctionType

import numpy as np


HERE = Path(__file__).resolve().parent
HALF = HERE.parent / "etf-pair-half-shrink-20261201"
spec = importlib.util.spec_from_file_location("independent_half_weight_audit", HALF / "verify.py")
half = importlib.util.module_from_spec(spec)
spec.loader.exec_module(half)
ab, trace, capital, launch = half.ab, half.trace, half.capital, half.launch
CONTROLS = ("original", "after_gate_equal")
NAME = "one_way_target"
ZERO = 1e-12


def remove_crossing(raw, held):
    """Cancel equal buy/sell amounts instead of using the producer's interval clip."""
    current = {symbol for symbol, amount in held.items() if amount > 0}
    selected = {symbol for symbol, amount in raw.items() if amount > 0}
    if len(selected) != 2 or selected != current:
        return raw, 0.0
    buy = [(symbol, raw[symbol] - held[symbol]) for symbol in raw if raw[symbol] - held[symbol] > ZERO]
    sell = [(symbol, held[symbol] - raw[symbol]) for symbol in raw if held[symbol] - raw[symbol] > ZERO]
    if not buy or not sell:
        return raw, 0.0
    [(buyer, increase)], [(seller, decrease)] = buy, sell
    common = min(increase, decrease)
    return raw | {buyer: raw[buyer] - common, seller: raw[seller] + common}, common


def check_book(book, original, dates, phase, start, amount, fee, forecast, prices, actions):
    indices = range(phase, len(dates) - 1, 20)
    first = next(dates[i] for i in indices if dates[i] >= start)
    capital.weighting.verify_prewarm(original, book, dates, first)
    values, orders, costs = capital.balances(book["nav"], book["fills"], dates, prices, actions, amount, fee)
    peak = np.maximum.accumulate([amount * 100, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    sent, clipped = set(), 0
    for i in indices:
        day, next_open = dates[i:i + 2]
        nav = book["nav"][i]
        held = np.asarray(values[i], dtype=float) / nav
        current = dict(zip(ab.SYMBOLS, held, strict=True))
        drawdown = 1 - nav / peak[i]
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], drawdown, held, cap[i])
        gated, trade, _, _ = trace.apply_band(proposal, held, cap[i])
        if not trade:
            assert day not in book["targets"] and day not in book["trigger_targets"] and not orders.get(next_open)
            continue
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gated, strict=True) if weight > 1e-4}
        recorded_raw = book["trigger_targets"].get(day)
        capital.compare_weights(raw, recorded_raw)
        expected, canceled = remove_crossing(raw, current) if day >= start else (raw, 0.0)
        target = book["targets"].get(day)
        capital.compare_weights(expected, target)
        trace.same(sum(target.values()), sum(recorded_raw.values()))
        assert sum(target.values()) <= cap[i] + ZERO
        if canceled:
            before = [raw[symbol] - current[symbol] for symbol in raw]
            after = [target[symbol] - current[symbol] for symbol in target]
            assert min(abs(value) for value in after) <= ZERO
            assert not (any(value > ZERO for value in after) and any(value < -ZERO for value in after))
            trace.same(sum(abs(value) for value in before) - sum(abs(value) for value in after), 2 * canceled)
            clipped += 1
        else:
            assert target == recorded_raw
        assert all(fill[2] != "buy" or fill[1] in target for fill in orders.get(next_open, ()))
        sent.add(day)
    assert sent == set(book["targets"]) == set(book["trigger_targets"])
    assert set(orders) <= {dates[i + 1] for i in indices if dates[i] in sent}
    return costs, len(indices), clipped


# Reuse the independently rebuilt metric formulas, with the current comparison labels.
check_summary = FunctionType(half.check_summary.__code__, dict(half.check_summary.__globals__, CONTROLS=CONTROLS, G=NAME))
check_metrics = FunctionType(half.check_metrics.__code__, dict(half.check_metrics.__globals__, CONTROLS=CONTROLS, G=NAME))


def verify(path):
    result = ab.read(path)
    sources = {"stress": half.WARM / "results.json", "launch": half.COLD / "results.json"}
    archives = {label: ab.read(file) for label, file in sources.items()}
    marks, trace_history = ab.read(ab.HOLDINGS), ab.read(ab.HELD_TRACE / "results.json")
    assert result["archives_sha256"] == {label: ab.digest(file) for label, file in sources.items()}
    assert archives["launch"]["baseline_sha256"] == result["archives_sha256"]["stress"]
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (*archives.values(), marks, trace_history))
    assert all(tuple(doc["capitals"]) == tuple(result["capitals"]) == capital.CAPITALS for doc in archives.values())
    assert set(result["modes"]) == {"warm", "cold"}
    totals = Counter(books=0, daily_balances=0, decisions=0, clipped_targets=0, fills=0, metric_cells=0, control_cells=0)
    for mode, study in result["modes"].items():
        assert set(study["windows"]) == set(ab.PROTOCOL)
        for name, window in study["windows"].items():
            reference, prices = (doc["windows"][name] for doc in (trace_history, marks))
            old = {label: doc["windows"][name] for label, doc in archives.items()}
            dates = window["dates"]
            assert dates == reference["dates"] == prices["dates"] == sorted(set(dates)) and dates[-1] <= trace.CUTOFF
            assert tuple(window["symbols"]) == ab.SYMBOLS and window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
            assert all(doc["dates"] == dates and doc["forecast_sha256"] == window["forecast_sha256"] for doc in old.values())
            assert set(window["capitals"]) == {str(value) for value in capital.CAPITALS}
            forecasts = trace.forecast(name, dates, reference["daily"])
            actions = capital.weighting.actions_in_window(dates)
            start, spans = ab.PROTOCOL[name]
            if mode == "cold":
                start, spans = dates[0], launch.bounds_for(name, dates)
            for money, scope in window["capitals"].items():
                amount = int(money)
                donors = {label: doc["capitals"][money] for label, doc in old.items()}
                benchmark = donors["stress" if mode == "warm" else "launch"]
                assert set(scope["paths"]) == set(capital.COSTS) and set(scope["periods"]) == set(spans)
                for fee, paths in scope["paths"].items():
                    assert len(paths) == 20
                    for phase, book in enumerate(paths):
                        original = donors["stress"]["paths"][fee][phase]["original"]
                        assert original == donors["launch"]["paths"][fee][phase]["original"]
                        costs, decisions, clipped = check_book(book, original, dates, phase, start, amount, fee,
                                                               forecasts, prices, actions)
                        totals.update(books=1, daily_balances=len(dates), decisions=decisions,
                                      clipped_targets=clipped, fills=len(book["fills"]))
                        for period, span in spans.items():
                            previous, current = (doc["periods"][period][phase][fee] for doc in (benchmark, scope))
                            controls = {arm: previous[arm] for arm in CONTROLS}
                            check_metrics(current, book, costs, dates, span, amount, controls)
                            totals.update(metric_cells=1, control_cells=len(controls))
                check_summary(scope)
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
