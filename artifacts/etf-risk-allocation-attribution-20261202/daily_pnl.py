"""Reconcile daily ETF price P&L, dividend income, slippage and commission in cents."""

from collections import defaultdict
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from math import isclose, isfinite

import numpy as np


SYMBOLS = ("510050", "510300", "510500", "510880")
COMPONENTS = ("price", "dividend", "slippage", "commission")
FEE_SCHEDULES = {"normal": (5., .0003, .0005), "double_friction": (10., .0006, .001)}


def cents(value):
    return int((Decimal(str(value)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def decompose(book, dates, marks, actions, fee, capital):
    """Return an integer array indexed by close, ETF, then component.

    Mark trades at the raw open for price P&L and put the execution price difference
    in slippage. Accrue dividends on the ex-date and do not count payment again.
    """
    assert dates and dates == sorted(set(dates)) and dates[-1] <= "2022-12-30"
    assert len(book["nav"]) == len(dates) and set(actions) <= set(dates)
    assert "dates" not in marks or marks["dates"] == dates
    assert "symbols" not in marks or tuple(marks["symbols"]) == SYMBOLS
    symbols = {symbol: j for j, symbol in enumerate(SYMBOLS)}
    floor, rate, slippage = FEE_SCHEDULES[fee]
    next_open = dict(zip(dates[:-1], dates[1:], strict=True))
    executions = {next_open[day] for day in book["targets"]}
    daily_fills = defaultdict(list)
    for fill in book["fills"]:
        assert fill[0] in executions
        daily_fills[fill[0]].append(fill)

    result = np.zeros((len(dates), len(SYMBOLS), len(COMPONENTS)), dtype=np.int64)
    quantity = [0] * len(SYMBOLS)
    holdings_at_close, pending = {}, []
    cash = last_nav = cents(capital)
    last_values = [0] * len(SYMBOLS)
    for i, (day, opening, closing, nav) in enumerate(zip(dates, marks["opening"], marks["closing"], book["nav"], strict=True)):
        assert len(opening) == len(closing) == len(SYMBOLS)
        parts = result[i]
        for j, record, pay, dividend, multiplier in actions.get(day, ()):
            assert record < day and dividend >= 0 and (pay is None or pay >= day)
            entitled = holdings_at_close[record][j] if record in holdings_at_close else 0
            if entitled and dividend:
                assert pay is not None
                credit = cents(entitled * dividend)
                pending.append((pay, credit))
                parts[j, 1] += credit
            if multiplier != 1:
                assert (SYMBOLS[j], day, multiplier) == ("510500", "2022-08-29", 1.1454)
                assert quantity[j] == entitled
                quantity[j] = int((Decimal(entitled) * Decimal("1.14539")).to_integral_value(rounding=ROUND_CEILING))
        cash += sum(amount for due, amount in pending if due <= day)
        pending = [(due, amount) for due, amount in pending if due > day]

        for _, symbol, side, units, price, notional in daily_fills.get(day, ()):
            j = symbols[symbol]
            assert side in {"buy", "sell"} and type(units) is int and units > 0
            direction = 1 if side == "buy" else -1
            raw_price = opening[j]
            assert isfinite(raw_price) and raw_price > 0
            assert isclose(price, raw_price * (1 + direction * slippage), rel_tol=0, abs_tol=2e-12)
            assert notional == cents(units * price)
            raw = cents(units * raw_price)
            commission = cents(max(floor, notional / 100 * rate))
            signed_slippage = direction * (raw - notional)
            assert signed_slippage <= 0
            quantity[j] += direction * units
            cash -= direction * notional + commission
            assert quantity[j] >= 0 and cash >= 0
            parts[j, 0] -= direction * raw
            parts[j, 2] += signed_slippage
            parts[j, 3] -= commission

        assert all(not units or (isfinite(price) and price > 0) for units, price in zip(quantity, closing, strict=True))
        holdings_at_close[day] = tuple(quantity)
        if "quantity" in book:
            assert holdings_at_close[day] == tuple(book["quantity"][i])
        values = [cents(units * price) if units else 0 for units, price in zip(quantity, closing, strict=True)]
        for j, (before, after) in enumerate(zip(last_values, values, strict=True)):
            parts[j, 0] += after - before
        assert nav == cash + sum(values) + sum(amount for _, amount in pending), (day, nav)
        assert int(parts.sum()) == nav - last_nav, (day, nav, last_nav)
        last_values, last_nav = values, nav
    return result
