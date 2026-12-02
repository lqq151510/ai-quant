"""Reconstruct the H-to-A switch without resetting any account state."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H = HERE.parent / "etf-one-way-target-20261201"
spec = importlib.util.spec_from_file_location("independent_one_way_audit", H / "verify.py")
one_way = importlib.util.module_from_spec(spec)
spec.loader.exec_module(one_way)
ab, trace, capital = one_way.ab, one_way.trace, one_way.capital
ARMS = ("AA", "AH", "HA", "HH")


def before_close(values, limit):
    return {date: target for date, target in values.items() if date < limit}


def check_prefix(donor, continuation, dates, first):
    capital.weighting.verify_prewarm(donor, continuation, dates, first)
    assert before_close(donor["trigger_targets"], first) == before_close(continuation["trigger_targets"], first)


def check_switch(book, aa, ah, hh, dates, phase, switch, amount, fee, forecast, prices, actions):
    schedule = range(phase, len(dates) - 1, 20)
    first_a = next(dates[i] for i in schedule if dates[i] >= switch)
    boundary = max(day for day in dates if day < switch)
    first_open = dates[dates.index(boundary) + 1]
    assert first_open >= switch and first_open <= first_a
    check_prefix(hh, book, dates, first_a)
    check_prefix(aa, ah, dates, first_a)
    pending = hh["targets"].get(boundary)
    assert book["targets"].get(boundary) == pending
    assert [fill for fill in book["fills"] if fill[0] == first_open] == [
        fill for fill in hh["fills"] if fill[0] == first_open
    ]

    values, fills, costs = capital.balances(book["nav"], book["fills"], dates, prices, actions, amount, fee)
    peaks = np.maximum.accumulate([amount * 100, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    transformed, passed_first_a = 0, 0
    observed = set()
    for i in schedule:
        day, next_open = dates[i:i + 2]
        nav = book["nav"][i]
        held = np.asarray(values[i], dtype=float) / nav
        # Policy drawdown retains the historical peak across the switch.
        drawdown = 1 - nav / peaks[i]
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], drawdown, held, cap[i])
        gated, trade, _, _ = trace.apply_band(proposal, held, cap[i])
        if not trade:
            assert day not in book["targets"] and day not in book["trigger_targets"] and not fills.get(next_open)
            continue
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gated, strict=True) if weight > 1e-4}
        raw_record = book["trigger_targets"].get(day)
        capital.compare_weights(raw, raw_record)
        emitted = book["targets"].get(day)
        if day < switch:
            expected, common = one_way.remove_crossing(raw, dict(zip(ab.SYMBOLS, held, strict=True)))
            capital.compare_weights(expected, emitted)
            trace.same(sum(emitted.values()), sum(raw.values()))
            transformed += bool(common)
        else:
            assert emitted == raw_record
            passed_first_a += day == first_a
        assert all(fill[2] != "buy" or fill[1] in emitted for fill in fills.get(next_open, ()))
        observed.add(day)
    assert observed == set(book["targets"]) == set(book["trigger_targets"])
    assert set(fills) <= {dates[i + 1] for i in schedule if dates[i] in observed}
    counts = dict(books=1, daily_balances=len(dates), decisions=len(schedule),
                  inherited_clips=transformed, routed_first_a_targets=passed_first_a,
                  carried_targets=int(pending is not None), first_review_prefixes=2,
                  fills=len(book["fills"]))
    return costs, counts


def verify(path):
    source = {"H": H / "results.json", "stress": one_way.half.WARM / "results.json"}
    result, archives = ab.read(path), {label: ab.read(file) for label, file in source.items()}
    traced, prices = ab.read(ab.HELD_TRACE / "results.json"), ab.read(ab.HOLDINGS)
    assert result["archives_sha256"] == {label: ab.digest(file) for label, file in source.items()}
    assert archives["H"]["archives_sha256"]["stress"] == result["archives_sha256"]["stress"]
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (*archives.values(), traced, prices))
    assert all(tuple(doc["capitals"]) == tuple(result["capitals"]) == capital.CAPITALS for doc in archives.values())
    assert set(result["windows"]) == set(ab.PROTOCOL)
    counts = Counter()
    for name, window in result["windows"].items():
        stress = archives["stress"]["windows"][name]
        h_warm, h_cold = (archives["H"]["modes"][mode]["windows"][name] for mode in ("warm", "cold"))
        price, history = prices["windows"][name], traced["windows"][name]
        dates = window["dates"]
        assert dates == price["dates"] == history["dates"] == sorted(set(dates)) and dates[-1] <= trace.CUTOFF
        assert tuple(window["symbols"]) == ab.SYMBOLS and window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        for old in (stress, h_warm, h_cold):
            assert all(window[key] == old[key] for key in ("dates", "symbols", "forecast_sha256"))
        assert set(window["capitals"]) == {str(value) for value in capital.CAPITALS}
        forecasts = trace.forecast(name, dates, history["daily"])
        actions = capital.weighting.actions_in_window(dates)
        switch, spans = ab.PROTOCOL[name]
        for money, scope in window["capitals"].items():
            amount = int(money)
            old_a, old_ah, old_h = (doc["capitals"][money] for doc in (stress, h_warm, h_cold))
            assert set(scope["paths"]) == set(capital.COSTS) and set(scope["periods"]) == set(spans)
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, ha in enumerate(phases):
                    aa = old_a["paths"][fee][phase]["original"]
                    ah, hh = (ctrl["paths"][fee][phase] for ctrl in (old_ah, old_h))
                    costs, checks = check_switch(ha, aa, ah, hh, dates, phase, switch, amount, fee, forecasts, price, actions)
                    counts.update(checks)
                    for period, span in spans.items():
                        saved, reference_a, reference_ah, reference_h = (doc["periods"][period][phase][fee]
                                                                         for doc in (scope, old_a, old_ah, old_h))
                        assert set(saved) == set(ARMS)
                        assert saved["AA"] == reference_a["original"] == reference_ah["original"] == reference_h["original"]
                        assert saved["AH"] == reference_ah["one_way_target"]
                        assert saved["HH"] == reference_h["one_way_target"]
                        expected = capital.metrics(ha, costs, dates, span)
                        assert set(saved["HA"]) == set(expected)
                        for metric, value in expected.items():
                            trace.same(saved["HA"][metric], float(value))
                        counts.update(metric_cells=1, archive_controls=3)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
