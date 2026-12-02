"""Verify the equal-weight comparator with the same mature-risk activation."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
Q = HERE.parent / "etf-tilt-agreement-20261202"
P = HERE.parent / "etf-selected-pair-downside-20261202"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


agreement = load(Q / "verify.py", "independent_tilt_audit")
downside_audit = load(P / "verify.py", "independent_downside_audit")
inverse, launch_audit = agreement.inverse, agreement.launch_audit
ledger, opening, audit, ab, trace = agreement.ledger, agreement.opening, agreement.audit, agreement.ab, agreement.trace
FIRST_MATURE = 21


def mature_target(raw, volatility, index):
    """Apply exact equal allocation only to a mature original two-name target."""
    if index < FIRST_MATURE or len(raw) != 2 or not all(weight > 0 for weight in raw.values()):
        return raw
    if not all(opening.positive(volatility[ab.SYMBOLS.index(symbol)]) for symbol in raw):
        return raw
    return dict.fromkeys(raw, sum(raw.values()) / 2)


def check_dm(book, original, dates, phase, capital, forecast, values, fills, volatility):
    peak = np.maximum.accumulate([capital * 100, *book["nav"]])[1:]
    indices = range(phase, len(dates) - 1, 20)
    smooth, vol, cap = forecast
    submitted, eligible, changed = set(), 0, 0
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
        target = mature_target(raw, volatility[i], i)
        audit.compare_weights(target, emitted)
        assert sum(emitted.values()) <= cap[i] + 1e-12
        trace.same(sum(emitted.values()), sum(saved.values()))
        if target is raw:
            assert saved == emitted
        else:
            eligible += 1
            assert emitted == dict.fromkeys(saved, sum(saved.values()) / 2)
            if emitted != saved:
                changed += 1
                if first is None:
                    first = day
        assert all(fill[2] != "buy" or fill[1] in emitted for fill in fills.get(next_open, ()))
    assert submitted == set(book["targets"]) == set(book["trigger_targets"])
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in submitted}
    prefix = first or dates[-1]
    assert prefix >= dates[FIRST_MATURE]
    audit.weighting.verify_prewarm(original, book, dates, prefix)
    assert {day: w for day, w in original["trigger_targets"].items() if day < prefix} == {
        day: w for day, w in book["trigger_targets"].items() if day < prefix
    }
    return len(indices), eligible, changed


def verify(path):
    sources = {"stress": opening.ARCHIVE / "results.json", "launch": inverse.LAUNCH / "results.json",
               "O": agreement.INVERSE / "results.json", "P": P / "results.json", "Q": Q / "results.json"}
    result, history, prices = (ab.read(file) for file in (path, ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    archived = {name: ab.read(file) for name, file in sources.items()}
    digests = {name: ab.digest(file) for name, file in sources.items()}
    assert result["archives_sha256"] == digests and archived["launch"]["baseline_sha256"] == digests["stress"]
    for name, upstream in (("O", ("stress", "launch")), ("P", ("O", "stress", "launch")), ("Q", ("O", "stress", "launch"))):
        assert archived[name]["archives_sha256"] == {source: digests[source] for source in upstream}
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (*archived.values(), history, prices))
    assert all(tuple(doc["capitals"]) == audit.CAPITALS for doc in (result, *archived.values()))
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals, maturity = Counter(), {}
    for name, window in result["windows"].items():
        refs = {key: doc["windows"][name] for key, doc in archived.items()}
        scores, marks = history["windows"][name], prices["windows"][name]
        dates = window["dates"]
        assert dates == scores["dates"] == marks["dates"] == sorted(set(dates)) and dates[-1] <= trace.CUTOFF
        assert tuple(window["symbols"]) == ab.SYMBOLS
        for reference in refs.values():
            assert reference["dates"] == dates and reference["symbols"] == window["symbols"]
            assert reference["forecast_sha256"] == window["forecast_sha256"]
        assert window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        main = ab.PROTOCOL[name][1]
        spans = launch_audit.bounds_for(name, dates)
        forecast = trace.forecast(name, dates, scores["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in ab.SYMBOLS] == prices_at_open
        volatility = inverse.verify_volatility(refs["O"], quotes, actions)
        np.testing.assert_allclose(np.asarray(window["volatility"], dtype=float), volatility, rtol=0, atol=2e-15, equal_nan=True)
        downside = downside_audit.check_downside(refs["P"], quotes, actions)
        np.testing.assert_array_equal(volatility[:FIRST_MATURE], np.full((FIRST_MATURE, len(ab.SYMBOLS)), np.nan))
        assert (volatility[FIRST_MATURE] > 0).all()
        maturity[name] = dates[FIRST_MATURE]
        totals["volatility_cells"] += int(np.isfinite(volatility).sum())
        for money, scope in window["capitals"].items():
            amount = int(money)
            controls = {key: w["capitals"][money] for key, w in refs.items()}
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(items) == 20 for items in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, dm in enumerate(phases):
                    a = controls["stress"]["paths"][fee][phase]["original"]
                    launched = controls["launch"]["paths"][fee][phase]
                    assert a == launched["original"]
                    books = {"original": a, "equal_cold": launched["after_gate_equal"],
                             "inverse_cold": controls["O"]["paths"][fee][phase]["cold"],
                             "downside_cold": controls["P"]["paths"][fee][phase]["cold"],
                             "agreement_cold": controls["Q"]["paths"][fee][phase]["cold"], "maturity_equal": dm}
                    for peer_name in ("original", "inverse_cold", "downside_cold", "agreement_cold"):
                        peer = books[peer_name]
                        audit.weighting.verify_prewarm(peer, dm, dates, dates[FIRST_MATURE])
                        assert {day: target for day, target in peer["trigger_targets"].items() if day < dates[FIRST_MATURE]} == {
                            day: target for day, target in dm["trigger_targets"].items() if day < dates[FIRST_MATURE]
                        }
                        totals["matched_maturity_prefixes"] += 1
                    costs = {}
                    for arm, book in books.items():
                        assert set(book) == {"nav", "targets", "trigger_targets", "fills"}
                        values, fills, costs[arm] = audit.balances(book["nav"], book["fills"], dates, marks, actions, amount, fee)
                        if arm in {"original", "equal_cold"}:
                            kind = "original" if arm == "original" else "after_gate_equal"
                            decisions, _ = audit.check_decisions(book, kind, dates, phase, dates[0], amount, forecast, values, fills)
                        elif arm == "agreement_cold":
                            decisions, _ = agreement.check_targets(book, a, dates, phase, dates[0], amount, forecast, values, fills, volatility)
                        elif arm == "maturity_equal":
                            decisions, eligible, changed = check_dm(book, a, dates, phase, amount, forecast, values, fills, volatility)
                            opened = ledger.check_openings(book, dates, fee, values, fills, actions, quotes, marks, set())
                            totals.update(candidate_openings=opened["openings"], eligible_targets=eligible, changed_targets=changed)
                        else:
                            risk = volatility if arm == "inverse_cold" else downside
                            decisions, _ = inverse.check_targets(book, a, dates, phase, dates[0], amount, forecast, values, fills, risk)
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions, fills=len(book["fills"]))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        earlier = controls["launch"]["periods"][period][phase][fee]
                        assert saved["original"] == earlier["original"] and saved["equal_cold"] == earlier["after_gate_equal"]
                        if period in main:
                            for arm, source in (("inverse_cold", "O"), ("downside_cold", "P"), ("agreement_cold", "Q")):
                                assert saved[arm] == controls[source]["periods"][period][phase][fee]["cold"]
                        else:
                            assert saved["agreement_cold"] == controls["Q"]["preparation"][period][phase][fee]["cold"]
                        agreement.verify_cells(saved, {arm: launch_audit.metrics(book, costs[arm], dates, span, amount)
                                                      for arm, book in books.items()})
                        totals["metric_cells"] += 1
    return dict(totals, first_maturity=maturity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
