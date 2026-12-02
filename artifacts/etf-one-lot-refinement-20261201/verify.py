"""Independently reconstruct baseline opening fills and test one-lot alternatives."""

import argparse
from collections import Counter
import importlib.util
import json
from math import floor, isfinite
from pathlib import Path

import duckdb


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("independent_capital_audit", ARCHIVE / "verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
ab, trace = audit.ab, audit.trace
SYMBOLS = ab.SYMBOLS
MARKET = audit.weighting.ledger.ACTIONS.with_name("bars.parquet")
ARMS = ("original", "warm", "cold")
LOT = 100
EPSILON = 1e-9


def opening_quotes(dates):
    with duckdb.connect() as database:
        records = database.execute("""
            SELECT CAST(date AS DATE), symbol, open, volume, tradable, lower_limit, upper_limit
            FROM read_parquet(?) WHERE kind = 'etf'
                AND CAST(date AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
            ORDER BY date, symbol
        """, [str(MARKET), dates[0], dates[-1]]).fetchall()
    return {(day.isoformat(), symbol): (price, volume, tradable, lower, upper)
            for day, symbol, price, volume, tradable, lower, upper in records}


def positive(value):
    return value is not None and isfinite(value) and value > 0


def order_price(quote, side, slippage):
    if quote is None:
        return None, "missing_bar"
    raw, volume, tradable, lower, upper = quote
    if not tradable or volume == 0:
        return None, "suspended"
    if not (positive(raw) and positive(volume)):
        return None, "invalid_open_or_volume"
    if not (positive(lower) and positive(upper)):
        return None, "missing_price_limits"
    if not lower <= raw <= upper or lower == upper:
        return None, "invalid_price_limits"
    if side == "buy" and raw >= upper - EPSILON:
        return None, "limit_up"
    if side == "sell" and raw <= lower + EPSILON:
        return None, "limit_down"
    price = raw * (1 + (slippage if side == "buy" else -slippage))
    if not lower - EPSILON <= price <= upper + EPSILON:
        return None, "slippage_outside_limit"
    return price, ""


def bill(qty, price, direction, floor, rate):
    notional = trace.money_cents(qty * price)
    commission = trace.money_cents(max(floor, notional / 100 * rate))
    return notional, commission, -direction * notional - commission


def simulate_original(day, target, qty_before, opening_nav, original_cash, quote, fee):
    floor_fee, rate, slip = audit.COSTS[fee]
    cash, qty = original_cash, qty_before.copy()
    orders, queue = [], []
    for symbol in sorted(set(target) | set(qty_before)):
        price = quote[symbol][0]
        weight = target.get(symbol, 0)
        shares = qty.get(symbol, 0)
        whole = floor(opening_nav * weight / price + EPSILON) if weight else 0
        desired = whole // LOT * LOT
        if weight and desired == 0 and shares == 0:
            orders.append([day, symbol, "buy", whole, 0, None, 0., 0., 0., "rejected", "board_lot", 0., 0.])
        elif desired != shares:
            queue.append((desired > shares, -weight, symbol, abs(desired - shares)))

    for buying, _, symbol, asked in sorted(queue):
        side = "buy" if buying else "sell"
        direction = 1 if buying else -1
        execution, reason = order_price(quote[symbol], side, slip)
        executed = notional = commission = cash_delta = 0
        if execution is not None:
            if buying:
                reason = "board_lot" if asked < LOT else "insufficient_cash"
                lo, hi = 0, asked // LOT
                while lo < hi:
                    lots = (lo + hi + 1) // 2
                    if cash + bill(lots * LOT, execution, direction, floor_fee, rate)[2] >= 0:
                        lo = lots
                    else:
                        hi = lots - 1
                executed = lo * LOT
            else:
                # These bounded actions make every previously held lot available by today's open.
                executed = asked if asked == qty.get(symbol, 0) else asked // LOT * LOT
                reason = "board_lot"
            if executed:
                notional, commission, cash_delta = bill(executed, execution, direction, floor_fee, rate)
                if cash + cash_delta < 0:
                    executed = notional = commission = cash_delta = 0
                    reason = "insufficient_cash_for_fees"
                else:
                    cash += cash_delta
                    qty[symbol] = qty.get(symbol, 0) + direction * executed
        status = "filled" if executed == asked else "partial" if executed else "rejected"
        orders.append([day, symbol, side, asked, executed, execution if executed else None,
                       commission / 100, 0., 0., status, "" if status == "filled" else reason,
                       notional / 100, cash_delta / 100])
    return orders, {symbol: amount for symbol, amount in qty.items() if amount}, cash


def same_orders(actual, expected):
    for row, wanted in zip(actual, expected, strict=True):
        for value, target in zip(row, wanted, strict=True):
            if isinstance(target, float):
                trace.same(value, target)
            else:
                assert value == target, (row, wanted)


def best_lot(active, orders, target, before, after, cash, nav, marks, fee):
    if not active or len([value for value in target.values() if value > 0]) != 2:
        return None
    if any(shares % LOT for shares in (*before.values(), *after.values())):
        return None
    floor_fee, rate, _ = audit.COSTS[fee]
    gross = sum(shares * marks[symbol] for symbol, shares in after.items())
    ceiling = nav * sum(target.values())
    trials = []
    for index, old in enumerate(orders):
        _, symbol, side, asked, filled, price, commission, _, _, status, _, notional, cash_delta = old
        if side != "buy" or status != "filled" or not filled or filled != asked or filled % LOT:
            continue
        assert target.get(symbol, 0) > 0
        mark = marks[symbol]
        latest = after[symbol] * mark
        desired = nav * target[symbol]
        shifted = latest + LOT * mark
        gain = abs(latest - desired) - abs(shifted - desired)
        if gain <= EPSILON or gross + LOT * mark > ceiling + EPSILON:
            continue
        new_qty = filled + LOT
        new_notional, new_fee, new_cash = bill(new_qty, price, 1, floor_fee, rate)
        incremental_cash = new_cash - trace.money_cents(cash_delta)
        if cash + incremental_cash < 0:
            continue
        raw_increment = trace.money_cents(new_qty * mark) - trace.money_cents(filled * mark)
        direct = new_notional - trace.money_cents(notional) - raw_increment + new_fee - trace.money_cents(commission)
        trials.append((-gain, symbol, dict(symbol=symbol, order_index=index, qty=new_qty,
                                          cash_delta=incremental_cash / 100, direct_cost_delta=direct / 100,
                                          error_reduction=gain, gross_after=gross + LOT * mark,
                                          cash_after=(cash + incremental_cash) / 100)))
    return min(trials)[2] if trials else None


def compare_amendment(observed, expected):
    if expected is None:
        assert observed is None
        return
    assert set(observed) == set(expected)
    for key, value in expected.items():
        if isinstance(value, float):
            trace.same(observed[key], value, tolerance=1e-8)
        else:
            assert observed[key] == value


def expected_fills(orders, chosen):
    output = []
    for i, order in enumerate(orders):
        date, symbol, side, _, qty, price, *_, notional, _ = order
        if not qty:
            continue
        if chosen is not None and i == chosen["order_index"]:
            qty = chosen["qty"]
            notional_cents = trace.money_cents(qty * price)
        else:
            notional_cents = trace.money_cents(notional)
        output.append([date, symbol, side, qty, price, notional_cents])
    return output


def check_book(book, arm, dates, phase, start, amount, fee, forecast, prices, quotes, actions):
    states, fills, costs = audit.balances(book["nav"], book["fills"], dates, prices, actions, amount, fee)
    shares, _ = ab.shares_and_fills(book, dates, prices["opening"], fee)
    decision_view = book | {"trigger_targets": book["targets"]}
    decisions, _ = audit.check_decisions(decision_view, "original", dates, phase, start, amount, forecast, states, fills)
    indices = {day: i for i, day in enumerate(dates)}
    openings = {dates[indices[day] + 1]: day for day in book["targets"]}
    assert set(openings) == set(book["openings"])
    floor_fee, rate, _ = audit.COSTS[fee]
    counts = Counter(books=1, daily_balances=len(dates), decisions=decisions, fills=len(book["fills"]))
    for day, signal in openings.items():
        i = indices[day]
        event = book["openings"][day]
        active = arm != "warm" or signal >= start
        assert event["active"] is active and event["weights"] == book["targets"][signal]
        qty_before, cash_change = shares[i].copy(), 0
        for _, symbol, side, qty, price, notional in fills[day]:
            direction = 1 if side == "buy" else -1
            qty_before[SYMBOLS.index(symbol)] -= direction * qty
            cash_change += bill(qty, price, direction, floor_fee, rate)[2]
            assert notional == trace.money_cents(qty * price)
        assert all(qty >= 0 for qty in qty_before)
        before = {symbol: qty for symbol, qty in zip(SYMBOLS, qty_before, strict=True) if qty}
        assert event["qty_before"] == before
        receivable = sum(trace.money_cents(shares[indices[record]][j] * amount_per_share)
                         for ex, entries in actions.items() for j, record, pay, amount_per_share, _ in entries
                         if pay and ex <= day < pay and record in indices)
        cash_after = book["nav"][i] - sum(states[i]) - receivable
        cash_before = cash_after - cash_change
        assert trace.money_cents(event["receivable"]) == receivable
        assert trace.money_cents(event["cash_before"]) == cash_before
        assert trace.money_cents(event["cash_after"]) == cash_after
        opening = {symbol: quotes[day, symbol] for symbol in SYMBOLS}
        marks = {symbol: quote[0] for symbol, quote in opening.items()}
        assert all(positive(price) for price in marks.values())
        assert (set(before) | set(event["weights"])) <= set(event["marks"])
        assert event["marks"] == {symbol: marks[symbol] for symbol in event["marks"]}
        nav = (cash_before + receivable) / 100 + sum(qty * marks[symbol] for symbol, qty in before.items())
        trace.same(event["opening_nav"], nav, tolerance=1e-8)
        # The producer's verified value can differ at sub-cent precision because holdings are summed in a different order.
        nav = event["opening_nav"]
        baseline, holdings, cash_base = simulate_original(day, event["weights"], before, nav, cash_before, opening, fee)
        same_orders(event["orders_base"], baseline)
        assert event["qty_base"] == holdings and trace.money_cents(event["cash_base"]) == cash_base
        chosen = best_lot(active, baseline, event["weights"], before, holdings, cash_base, nav, marks, fee)
        compare_amendment(event["selected"], chosen)
        applied = None if arm == "original" else chosen
        expected_after = cash_base if applied is None else trace.money_cents(applied["cash_after"])
        assert cash_after == expected_after
        same_orders(fills[day], expected_fills(baseline, applied))
        counts.update(openings=1, potential_amendments=int(chosen is not None), applied=int(applied is not None))
    return costs, counts


def verify(path):
    baseline = ARCHIVE / "results.json"
    result, archived, histories, prices = (ab.read(file) for file in (path, baseline, ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    assert result["archive_sha256"] == ab.digest(baseline)
    assert result["input_sha256"] == {name: ab.digest(HERE / name) for name in ("replay.py", "opening.py", "protocol.md")}
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (archived, histories, prices))
    assert tuple(result["capitals"]) == tuple(archived["capitals"]) == audit.CAPITALS
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals = Counter()
    for name, window in result["windows"].items():
        reference, history, marks = [item["windows"][name] for item in (archived, histories, prices)]
        dates = window["dates"]
        assert dates == reference["dates"] == history["dates"] == marks["dates"] == sorted(set(dates))
        assert tuple(window["symbols"]) == SYMBOLS and dates[-1] <= trace.CUTOFF
        assert window["forecast_sha256"] == reference["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in audit.CAPITALS}
        forecasts = trace.forecast(name, dates, history["daily"])
        actions = audit.weighting.actions_in_window(dates)
        quotes = opening_quotes(dates)
        for day, prices_at_open in zip(dates, marks["opening"], strict=True):
            assert [quotes[day, symbol][0] for symbol in SYMBOLS] == prices_at_open
        start, spans = ab.PROTOCOL[name]
        for money, scope in window["capitals"].items():
            amount = int(money)
            reference_cap = reference["capitals"][money]
            assert set(scope["paths"]) == trace.FEES and set(scope["periods"]) == set(spans)
            for fee, phases in scope["paths"].items():
                assert len(phases) == 20
                for phase, arms in enumerate(phases):
                    assert set(arms) == set(ARMS)
                    first = next(dates[i] for i in range(phase, len(dates) - 1, 20) if dates[i] >= start)
                    before = reference_cap["paths"][fee][phase]["original"]
                    assert all(arms["original"][key] == before[key] for key in ("nav", "targets", "fills"))
                    audit.weighting.verify_prewarm(arms["original"], arms["warm"], dates, first)
                    audit.weighting.verify_prewarm(arms["original"], arms["cold"], dates, dates[phase])
                    costs = {}
                    for arm, book in arms.items():
                        costs[arm], counts = check_book(book, arm, dates, phase, start, amount, fee, forecasts, marks, quotes, actions)
                        totals.update(counts)
                    for period, span in spans.items():
                        saved = scope["periods"][period][phase][fee]
                        assert set(saved) == set(ARMS)
                        assert saved["original"] == reference_cap["periods"][period][phase][fee]["original"]
                        for arm, book in arms.items():
                            for metric, value in audit.metrics(book, costs[arm], dates, span).items():
                                trace.same(saved[arm][metric], float(value))
                        totals["metric_cells"] += 1
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
