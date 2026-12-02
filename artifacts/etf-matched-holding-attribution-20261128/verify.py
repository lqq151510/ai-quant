"""Independently reconcile ETF attribution to the previous matched accounts."""

import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "etf-matched-equal-allocation-20261128/results.json"
PERIODS = {
    "early": {"2017–2018": ("2017-01-01", "2018-12-31")},
    "late": {"2020–2021": ("2020-01-01", "2021-12-31"), "2022": ("2022-01-01", "2022-12-31")},
}
SYMBOLS = ("510050", "510300", "510500", "510880")
ARMS = ("ai", "equal")
FEES = ("normal", "double_friction")
WIDTH = len(SYMBOLS)
ZERO = (0,) * (WIDTH * 4)


def money_cents(value):
    return int((Decimal(str(value)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def checked_book(book, archived, days, opening, closing, size, fee):
    symbol_index = {symbol: i for i, symbol in enumerate(SYMBOLS)}
    fills_by_day, events_by_day = defaultdict(list), defaultdict(list)
    commission_floor, rate, slip = (5.0, 0.0003, 0.0005) if fee == "normal" else (10.0, 0.0006, 0.001)
    for fill, commission in zip(archived["fills"], book["fees_cents"], strict=True):
        fills_by_day[fill[0]].append((fill, commission))
    for event in book["events"]:
        events_by_day[event[0]].append(event)
    next_session = dict(zip(days[:-1], days[1:], strict=True))
    assert fills_by_day.keys() <= {next_session[day] for day in archived["targets"]}
    assert events_by_day.keys() <= set(days)

    quantity = [0] * WIDTH
    cash = 10_000_000 if size == "full" else 2_500_000
    receivable, last_nav = 0, cash
    last_values = [0] * WIDTH
    prefix, values_by_day = [ZERO], []
    for day, opened, closed, closing_units, nav in zip(
        days, opening, closing, book["quantity"], archived["nav"], strict=True
    ):
        raw_cash = [0] * WIDTH
        income = [0] * WIDTH
        slippage = [0] * WIDTH
        fees = [0] * WIDTH
        for _, symbol, kind, cash_delta, receivable_delta, unit_delta in events_by_day.get(day, ()):
            j = symbol_index[symbol]
            assert all(type(value) is int for value in (cash_delta, receivable_delta, unit_delta))
            evidence = {
                "dividend_receivable": cash_delta == 0 and receivable_delta > 0 and unit_delta == 0,
                "dividend_paid": cash_delta > 0 and receivable_delta == -cash_delta and unit_delta == 0,
                "share_change": cash_delta == receivable_delta == 0,
            }
            assert evidence[kind]
            quantity[j] += unit_delta
            cash += cash_delta
            receivable += receivable_delta
            income[j] += cash_delta + receivable_delta
        for (_, symbol, side, units, price, executed), commission in fills_by_day.get(day, ()):
            j = symbol_index[symbol]
            assert side in {"buy", "sell"} and type(units) is int and units > 0
            assert type(commission) is int and commission == money_cents(max(commission_floor, executed / 100 * rate))
            direction = 1 if side == "buy" else -1
            assert isclose(price, opened[j] * (1 + direction * slip), abs_tol=1e-12, rel_tol=0)
            assert executed == money_cents(price * units)
            opening_amount = money_cents(opened[j] * units)
            quantity[j] += direction * units
            cash -= direction * executed + commission
            raw_cash[j] -= direction * opening_amount
            slippage[j] += direction * (opening_amount - executed)
            fees[j] -= commission
        assert len(closing_units) == WIDTH and all(type(q) is int and q >= 0 for q in closing_units)
        assert quantity == closing_units, (day, quantity, closing_units)
        values = tuple(money_cents(q * p) for q, p in zip(quantity, closed, strict=True))
        price_pnl = [new - old + opening_cash for new, old, opening_cash in zip(
            values, last_values, raw_cash, strict=True
        )]
        daily = tuple(part for components in zip(price_pnl, income, slippage, fees, strict=True)
                      for part in components)
        assert cash >= 0 and receivable >= 0 and nav == sum(values) + cash + receivable, (day, nav)
        assert sum(daily) == nav - last_nav, (day, daily, nav - last_nav)
        prefix.append(tuple(p + v for p, v in zip(prefix[-1], daily, strict=True)))
        values_by_day.append(values)
        last_values, last_nav = values, nav
    return dict(prefix=prefix, values=values_by_day, nav=archived["nav"], targets=archived["targets"])


def same_matrix(saved, expected):
    flat = [value for row in saved for value in row]
    assert len(saved) == WIDTH and all(len(row) == 4 for row in saved)
    assert all(isclose(found, float(calc), abs_tol=2e-12, rel_tol=0)
               for found, calc in zip(flat, expected, strict=True)), (flat, expected)


def rollup(row, arms, dates, first, last, prior_nav):
    assert (row["start"], row["end"]) == (dates[first], dates[last])
    all_parts = {}
    for name, books in arms.items():
        effect = [0] * len(ZERO)
        for book in books:
            effect = [value + end - start for value, end, start in zip(
                effect, book["prefix"][last + 1], book["prefix"][first], strict=True
            )]
        all_parts[name] = [Fraction(value * 100, prior_nav[name]) for value in effect]
        same_matrix(row[f"{name}_pp"], all_parts[name])
        changes = [
            [sum(b["values"][i][j] for b in books) / sum(b["nav"][i] for b in books) for j in range(WIDTH)]
            for i in range(first, last + 1)
        ]
        averages = [fsum(column) / len(changes) for column in zip(*changes, strict=True)]
        assert all(isclose(actual, expected, abs_tol=2e-12, rel_tol=0) for actual, expected in zip(
            row["average_close_weights"][name], averages, strict=True
        ))
    same_matrix(row["delta_pp"], [a - b for a, b in zip(all_parts["ai"], all_parts["equal"], strict=True)])
    return all_parts


def verify(path):
    result = json.loads(path.read_bytes())
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == result["archive_sha256"]
    assert sha256((HERE / "protocol.md").read_bytes()).hexdigest() == result["protocol_sha256"]
    assert any(sha256(file.read_bytes()).hexdigest() == result["script_sha256"]
               for file in HERE.glob("*.py") if file.name != Path(__file__).name)
    archive = json.loads(ARCHIVE.read_bytes())
    assert result["frozen_manifest"] == archive["frozen_manifest"]
    assert result["windows"].keys() == archive["windows"].keys() == PERIODS.keys()
    counts = dict(books=0, daily_balances=0, archived_fills=0, cash_events=0,
                  period_cells=0, interval_cells=0, quarter_cells=0)
    for name, window in result["windows"].items():
        old = archive["windows"][name]
        days, opening, closing = (window[k] for k in ("dates", "opening", "closing"))
        assert days == old["dates"] == sorted(set(days)) and days[-1] <= "2022-12-30"
        assert tuple(window["symbols"]) == SYMBOLS
        assert len(days) == len(opening) == len(closing)
        assert all(len(row) == WIDTH and all(p > 0 for p in row) for row in (*opening, *closing))
        assert set(window["books"]) == set(old["books"]) == set(FEES)
        next_index = {day: i + 1 for i, day in enumerate(days[:-1])}
        verified = {}
        for fee in FEES:
            verified[fee] = {}
            assert window["books"][fee].keys() == old["books"][fee].keys() == {"full", "sleeve"}
            for size, books in window["books"][fee].items():
                checked = []
                assert len(books) == 20
                for new_pair, old_pair in zip(books, old["books"][fee][size], strict=True):
                    assert new_pair.keys() == old_pair.keys() == set(ARMS)
                    assert old_pair["ai"]["targets"].keys() == old_pair["equal"]["targets"].keys()
                    for day, targets in old_pair["ai"]["targets"].items():
                        assert isclose(sum(targets.values()), sum(old_pair["equal"]["targets"][day].values()),
                                       abs_tol=1e-12, rel_tol=0)
                    checked.append({arm: checked_book(new_pair[arm], old_pair[arm], days, opening, closing, size, fee)
                                    for arm in ARMS})
                    counts["books"] += 2
                    counts["daily_balances"] += 2 * len(days)
                    counts["archived_fills"] += sum(len(b["fills"]) for b in old_pair.values())
                    counts["cash_events"] += sum(len(b["events"]) for b in new_pair.values())
                verified[fee][size] = checked

        assert window["periods"].keys() == PERIODS[name].keys()
        for period, structures in window["periods"].items():
            lower, upper = PERIODS[name][period]
            indices = [i for i, day in enumerate(days) if lower <= day <= upper]
            first, last = indices[0], indices[-1]
            assert first > 0
            quarter_indices = [first]
            for i in range(first + 1, last + 1):
                before, after = days[i - 1], days[i]
                if (before[:4], (int(before[5:7]) - 1) // 3) != (after[:4], (int(after[5:7]) - 1) // 3):
                    quarter_indices.append(i)
            assert structures.keys() == {"single", "staggered"}
            for structure, phases in structures.items():
                assert len(phases) == 20
                for offset, fees in enumerate(phases):
                    assert set(fees) == set(FEES)
                    size = "full" if structure == "single" else "sleeve"
                    selected = [offset] if size == "full" else [(offset + 5 * k) % 20 for k in range(4)]
                    for fee, cell in fees.items():
                        arms = {arm: [verified[fee][size][i][arm] for i in selected] for arm in ARMS}
                        prior_nav = {arm: sum(b["nav"][first - 1] for b in books) for arm, books in arms.items()}
                        assert cell["prior_nav_cents"] == prior_nav
                        parts = rollup(cell["period"], arms, days, first, last, prior_nav)
                        previous = old["periods"][period][structure]["anchors"][offset][fee]
                        for arm in ARMS:
                            expected = Fraction(100 * (sum(b["nav"][last] for b in arms[arm]) - prior_nav[arm]),
                                                prior_nav[arm])
                            assert sum(parts[arm]) == expected
                            assert isclose(float(expected) / 100, previous[arm]["return"], abs_tol=1e-12, rel_tol=0)
                        execution_indices = {next_index[day] for book in arms["ai"] for day in book["targets"]}
                        interval_indices = [first, *sorted(i for i in execution_indices if first < i <= last)]
                        for label, starts in (("intervals", interval_indices), ("quarters", quarter_indices)):
                            stops = [*starts[1:], last + 1]
                            for row, start, stop in zip(cell[label], starts, stops, strict=True):
                                rollup(row, arms, days, start, stop - 1, prior_nav)
                            counts[f"{label[:-1]}_cells"] += len(starts)
                        counts["period_cells"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result), sort_keys=True))
