"""Amend at most one existing fully filled ETF buy in the frozen opening model."""


def _quantities(positions):
    return {symbol: position.quantity for symbol, position in positions.items() if position.quantity}


def _best_amendment(ledger, day, rows, event, original_orders, cost):
    positive_targets = {symbol for symbol, weight in event["weights"].items() if weight > 0}
    prior_quantities = event["qty_before"]
    quantities = event["qty_base"]
    lot = ledger.LOT_SIZE
    epsilon = ledger._EPSILON
    if len(positive_targets) != 2 or any(qty % lot for qty in (*prior_quantities.values(), *quantities.values())):
        return None

    relevant = positive_targets | prior_quantities.keys() | quantities.keys()
    if any(symbol not in rows or rows[symbol].kind != "etf" or not ledger._positive(rows[symbol].open)
           for symbol in relevant):
        return None

    opening_nav = event["opening_nav"]
    gross_limit = opening_nav * sum(event["weights"].values())
    gross_base = sum(qty * rows[symbol].open for symbol, qty in quantities.items())
    cash = event["cash_base"]
    best = None
    for index, order in sorted(enumerate(original_orders), key=lambda item: item[1][1]):
        _, symbol, side, request, filled, price, *_charges, status, _reason, _notional, base_delta = order
        if side != "buy" or status != "filled" or filled != request or filled < lot or symbol not in positive_targets:
            continue

        mark = rows[symbol].open
        gross_after = gross_base + lot * mark
        target_value = opening_nav * event["weights"][symbol]
        base_value = quantities[symbol] * mark
        error_reduction = abs(base_value - target_value) - abs(base_value + lot * mark - target_value)
        if gross_after > gross_limit + epsilon or error_reduction <= epsilon:
            continue

        amended_qty = filled + lot
        notional, charges, delta = ledger._fill_value(day, rows[symbol].kind, side, amended_qty, price, cost)
        delta_cash = ledger._money(delta - base_delta)
        if cash + delta_cash < -epsilon:
            continue
        if best is not None and error_reduction <= best[0]["error_reduction"]:
            continue

        raw_delta = ledger._money(amended_qty * mark) - ledger._money(filled * mark)
        selected = {
            "symbol": symbol,
            "order_index": index,
            "qty": amended_qty,
            "cash_delta": delta_cash,
            "direct_cost_delta": ledger._money(-delta_cash - raw_delta),
            "error_reduction": error_reduction,
            "gross_after": gross_after,
            "cash_after": ledger._money(cash + delta_cash),
        }
        revised_order = (day, symbol, side, amended_qty, amended_qty, price, *charges,
                         "filled", "", notional, delta)
        best = selected, revised_order
    return best


def make_rebalance(ledger, active, events, apply):
    """Wrap the original matcher, recording identical-state floor and one-lot outcomes."""
    original = ledger._rebalance

    def rebalance(day, weights, rows, positions, prior_close, cash, receivable, cost, orders):
        qty_before = _quantities(positions)
        marks = {}
        for symbol in sorted(positions.keys() | weights.keys()):
            row = rows.get(symbol)
            opening = row.open if row is not None else None
            marks[symbol] = opening if opening is not None and ledger._positive(opening) else prior_close.get(symbol)
        opening_nav = cash + receivable + sum(qty * marks[symbol] for symbol, qty in qty_before.items())
        start = len(orders)
        cash_base = original(day, weights, rows, positions, prior_close, cash, receivable, cost, orders)
        original_orders = orders[start:]
        event = {
            "active": bool(active(day)),
            "opening_nav": opening_nav,
            "cash_before": cash,
            "cash_base": cash_base,
            "cash_after": cash_base,
            "receivable": receivable,
            "weights": dict(weights),
            "marks": marks,
            "qty_before": qty_before,
            "qty_base": _quantities(positions),
            "orders_base": [[order[0].isoformat(), *order[1:]] for order in original_orders],
            "selected": None,
        }
        amendment = _best_amendment(ledger, day, rows, event, original_orders, cost) if event["active"] else None
        if amendment is not None:
            selected, revised_order = amendment
            event["selected"] = selected
            if apply:
                index = selected["order_index"]
                last_lot = positions[selected["symbol"]].lots[-1]
                assert last_lot.quantity == original_orders[index][4]
                last_lot.quantity += ledger.LOT_SIZE
                orders[start + index] = revised_order
                event["cash_after"] = selected["cash_after"]
        events[day.isoformat()] = event
        return event["cash_after"]

    return rebalance
