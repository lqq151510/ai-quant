"""Rebuild the daily hard-cap overlay and reconcile the bounded ETF books."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "independent_opening_audit", HERE.parent / "etf-one-lot-refinement-20261201" / "verify.py"
)
opening = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opening)
audit, ab, trace = opening.audit, opening.ab, opening.trace
SYMBOLS = ab.SYMBOLS
ARMS = ("warm", "cold")
EPSILON = 1e-12


def check_targets(book, arm, dates, phase, start, capital, forecast, values):
    smooth, volatility, caps = forecast
    peak = capital * 100
    added, scheduled = set(), set()
    decisions = 0
    for i, day in enumerate(dates[:-1]):
        nav = book["nav"][i]
        peak = max(peak, nav)
        held = np.asarray(values[i], dtype=float) / nav
        if i % 20 == phase:
            decisions += 1
            *_, proposal = trace.rebuild_proposal(smooth[i], volatility[i], 1 - nav / peak, held, caps[i])
            target, trade, _, _ = trace.apply_band(proposal, held, caps[i])
            if trade:
                scheduled.add(day)
                expected = {symbol: float(w) for symbol, w in zip(SYMBOLS, target, strict=True) if w > 1e-4}
                audit.compare_weights(expected, book["targets"].get(day))
            continue
        if arm == "original" or (arm == "warm" and day < start) or i == 0:
            continue
        prior, cap = caps[i - 1], caps[i]
        gross = sum(held)
        if not (prior - cap > EPSILON and gross - cap > EPSILON):
            continue
        positions = {symbol: float(w) for symbol, w in zip(SYMBOLS, held, strict=True) if w > 0}
        expected = {symbol: cap * w / gross for symbol, w in positions.items()} if cap > 0 else {}
        audit.compare_weights(expected, book["targets"].get(day))
        trace.same(sum(book["targets"][day].values()), cap)
        event = book["emergency"][day]
        assert set(event) == {"prior_cap", "cap", "gross", "held_weights"}
        trace.same([event["prior_cap"], event["cap"], event["gross"]], [prior, cap, gross])
        audit.compare_weights(positions, event["held_weights"])
        added.add(day)
    assert set(book.get("emergency", {})) == added
    assert set(book["targets"]) == scheduled | added
    return decisions, added


def check_openings(book, dates, fee, values, fills, actions, quotes, marks, added):
    indices = {day: i for i, day in enumerate(dates)}
    shares, _ = ab.shares_and_fills(book, dates, marks["opening"], fee)
    execution = {dates[indices[day] + 1]: day for day in book["targets"]}
    assert set(fills) <= set(execution)
    floor_fee, rate, _ = audit.COSTS[fee]
    counts = Counter()
    for day, signal in execution.items():
        i = indices[day]
        prepared, cash_change = shares[i].copy(), 0
        fills_on_day = fills.get(day, ())
        for _, symbol, side, quantity, price, _ in fills_on_day:
            direction = 1 if side == "buy" else -1
            prepared[SYMBOLS.index(symbol)] -= direction * quantity
            cash_change += opening.bill(quantity, price, direction, floor_fee, rate)[2]
        assert all(qty >= 0 for qty in prepared)
        before = {symbol: qty for symbol, qty in zip(SYMBOLS, prepared, strict=True) if qty}
        receivable = sum(trace.money_cents(shares[indices[record]][j] * cash_per_share)
                         for ex, entries in actions.items() for j, record, pay, cash_per_share, _ in entries
                         if pay and ex <= day < pay and record in indices)
        cash_after = book["nav"][i] - sum(values[i]) - receivable
        cash_before = cash_after - cash_change
        assert cash_before >= 0
        raw = {symbol: quotes[day, symbol] for symbol in SYMBOLS}
        assert all(opening.positive(quote[0]) for quote in raw.values())
        nav = (cash_before + receivable) / 100 + sum(qty * raw[symbol][0] for symbol, qty in before.items())
        orders, quantities, cash = opening.simulate_original(day, book["targets"][signal], before, nav, cash_before, raw, fee)
        expected = {symbol: qty for symbol, qty in zip(SYMBOLS, shares[i], strict=True) if qty}
        assert quantities == expected and cash == cash_after, (day, signal, orders, fills_on_day)
        opening.same_orders(fills_on_day, opening.expected_fills(orders, None))
        counts["openings"] += 1
        if signal in added:
            counts["emergency_fills"] += len(fills_on_day)
            counts["emergency_no_fill"] += not fills_on_day
            counts["emergency_buy_fills"] += sum(fill[2] == "buy" for fill in fills_on_day)
    return counts


def verify(path):
    baseline = opening.ARCHIVE / "results.json"
    result, archived, histories, prices = (ab.read(file) for file in (path, baseline, ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    assert result["archive_sha256"] == ab.digest(baseline)
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (archived, histories, prices))
    assert tuple(result["capitals"]) == tuple(archived["capitals"]) == audit.CAPITALS
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals = Counter()
    for name, window in result["windows"].items():
        reference, history, marks = [doc["windows"][name] for doc in (archived, histories, prices)]
        dates = window["dates"]
        assert dates == reference["dates"] == history["dates"] == marks["dates"] == sorted(set(dates))
        assert tuple(window["symbols"]) == SYMBOLS and dates[-1] <= trace.CUTOFF
        assert window["forecast_sha256"] == reference["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        forecast = trace.forecast(name, dates, history["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening.opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in SYMBOLS] == prices_at_open
        start, spans = ab.PROTOCOL[name]
        first_warm = next(day for day in dates if day >= start)
        for money, scope in window["capitals"].items():
            amount = int(money)
            reference_cap = reference["capitals"][money]
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            assert all(len(rows) == 20 for rows in scope["periods"].values())
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, variants in enumerate(phases):
                    assert set(variants) == set(ARMS)
                    original = reference_cap["paths"][fee][phase]["original"]
                    books = {"original": original, **variants}
                    costs = {}
                    for arm, book in books.items():
                        if arm in ARMS:
                            assert set(book) == {"nav", "targets", "fills", "emergency"}
                        values, fills, costs[arm] = audit.balances(
                            book["nav"], book["fills"], dates, marks, actions, amount, fee
                        )
                        decisions, added = check_targets(book, arm, dates, phase, start, amount, forecast, values)
                        if arm in ARMS:
                            earliest = first_warm if arm == "warm" else dates[0]
                            prefix = min(added, default=dates[-1])
                            assert prefix >= earliest
                            audit.weighting.verify_prewarm(original, book, dates, prefix)
                            totals.update(check_openings(book, dates, fee, values, fills, actions, quotes, marks, added))
                        totals.update(books=1, daily_balances=len(dates), scheduled_decisions=decisions,
                                      fills=len(book["fills"]), emergency=len(added))
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(books)
                        assert saved["original"] == reference_cap["periods"][period][phase][fee]["original"]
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
