"""Replay archived C and H targets from one fixed-reserve opening account."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import ROUND_CEILING
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
from math import fsum, isclose
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = HERE.parent
CUTOFF = "2022-12-30"
FROZEN = "612c5af6b5c924f04aed9e04d1cc2a620ffe95a353a323a3fb8c8b7cc260a826"
CAPITALS = (12500, 25000, 50000, 100000)
STATE_NAMES = {"0": "bull", "1": "oscillation", "2": "crisis"}
PINS = {
    "artifacts/etf-fixed-reserve-constant-gross-20261202/candidate.json": "2c5bd1a05e2357de0dcd5c3fe74add16ca7612ea3e0a790ede9e22506af48569",
    "artifacts/etf-fixed-reserve-hmm-cap-20261202/candidate.json": "8f96f9cc917e8e11a3e761d4b68feae784ce0238593aeaf31497b6bf72c144dc",
    "artifacts/etf-fixed-reserve-constant-gross-20261202/calibration.json": "8db3213bddc02840716ebd47eac1306b2b8417be25adfa33e3578946ab58158d",
    "artifacts/etf-skipped-switch-hmm-state-20261202/states.json": "3c8d0de74df1f0d34a68d53f9f19e9931045020102646877b500e15286a7b322",
    "artifacts/etf-matched-holding-attribution-20261128/results.json": "e65ebbb9f3c9d4ac557cfa97c00d5f67d12862b215aea3a0b35bba54527cfad0",
    "artifacts/etf-causal-inputs-20261127/frozen/inputs.json": FROZEN,
    "artifacts/etf-fixed-reserve-four-equal-20261202/verify.py": "dd7146d6b38384451aba42c6846b67f0b0c6d34d315867b6755522d848dab6ab",
    "artifacts/etf-robustness-frontier-20261202/directions.py": "73b9aa23c5b37c0bd8ea70d26953076858ffea7a9ef38be2c652f0269712fac2",
    "artifacts/etf-skipped-switch-two-leg-20261202/matched_open.py": "fc8114b33fea0dfb04c26c206cbbda0bb0c08f01877ad9b8e77b8d19c5e5a157",
    "artifacts/etf-refit-calendar-20261126/transfer.npz": "2c6aac7969b8bd19b38d8a13a4a6582861a2026067b71cce6eee5b735bc5cc61",
    "artifacts/etf-close-carry-2022-20261127/official_signals.npz": "0f094053abf923089a25b51177cf90c30f240cd197c458582252270e9497d458",
    "research_v1/artifacts/market-etf-verified-20261108/bars.parquet": "a15bd51832db89a248e2665367c81f2527b53ff9797feef0495a8a117efd24ac",
    "research_v1/artifacts/market-etf-verified-20261108/actions.parquet": "6576ad8c03e6dbc502a9682be9ce6984675254747661e64fa2c88be807e31069",
    "research_v1/quant_research/ledger.py": "102e2662b609d65f8d36f89dcafb44219ad7a50598d121397c8afcd802cd71c2",
}
FORECASTS = {
    "early": "artifacts/etf-refit-calendar-20261126/transfer.npz",
    "late": "artifacts/etf-close-carry-2022-20261127/official_signals.npz",
}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


equal = load_module(ARTIFACTS / "etf-fixed-reserve-four-equal-20261202" / "verify.py", "archived_equal")
directions = load_module(ARTIFACTS / "etf-robustness-frontier-20261202" / "directions.py", "archived_directions")
matched = directions.matched
ab, audit, opening = equal.ab, equal.audit, equal.opening
SYMBOLS, COMPONENTS, FEES = directions.SYMBOLS, directions.COMPONENTS, equal.FEES
ARMS = ("C", "H")
cents = matched.cents
assert SYMBOLS == equal.SYMBOLS


@dataclass
class Market:
    dates: list
    index: dict
    opening_marks: list
    closing_marks: list
    quotes: dict
    actions: dict


@dataclass
class Account:
    shares: dict
    cash: int
    pending: tuple = ()

    @property
    def receivable(self):
        return sum(amount for _, amount in self.pending)

    def marks(self, prices):
        return {symbol: cents(self.shares.get(symbol, 0) * mark)
                for symbol, mark in zip(SYMBOLS, prices, strict=True)}

    def nav(self, prices):
        return self.cash + self.receivable + sum(self.marks(prices).values())

    def open_day(self, day, corporate_actions):
        if not corporate_actions and not self.pending:
            return self, {}
        shares, pending, dividends = self.shares.copy(), list(self.pending), {}
        for asset, _, pay, distribution, multiplier in corporate_actions:
            symbol = SYMBOLS[asset]
            quantity = shares.get(symbol, 0)
            if quantity and pay:
                amount = cents(quantity * distribution)
                pending.append((pay, amount))
                dividends[symbol] = amount
            if quantity and multiplier != 1:
                assert (day, symbol, multiplier) == (ab.SPLIT_DAY, "510500", 1.1454)
                shares[symbol] = int((quantity * ab.SPLIT_RATIO).to_integral_value(rounding=ROUND_CEILING))
        received = sum(amount for pay, amount in pending if pay <= day)
        return Account(shares, self.cash + received, tuple((pay, amount) for pay, amount in pending if pay > day)), dividends


def read(path):
    return json.loads(path.read_bytes())


def load_market(dates, archived):
    assert dates == sorted(set(dates)) and dates[-1] <= CUTOFF
    indices = {day: i for i, day in enumerate(archived["dates"])}
    opens, closes = ([archived[key][indices[day]] for day in dates] for key in ("opening", "closing"))
    quotes = opening.opening_quotes(dates)
    actions = audit.weighting.actions_in_window(dates)
    index = {day: i for i, day in enumerate(dates)}
    # The four registered ETFs have a prior-session record date for each of these actions.
    for day, events in actions.items():
        for _, record, pay, _, _ in events:
            assert index.get(record, -1) == index[day] - 1 and (pay is None or pay <= CUTOFF)
    for day, marks in zip(dates, opens, strict=True):
        assert tuple(marks) == tuple(quotes[day, symbol][0] for symbol in SYMBOLS)
        assert all(opening.positive(mark) for mark in marks)
    return Market(dates, index, opens, closes, quotes, actions)


def keyed(rows):
    by_date = defaultdict(list)
    for row in rows:
        by_date[row[0]].append(row)
    return by_date


def apply_archived_fills(account, fills, quotes, fee):
    if not fills:
        return account
    floor_fee, rate, slip = audit.COSTS[fee]
    cash, shares = account.cash, account.shares.copy()
    for day, symbol, side, units, price, notional_cents in fills:
        assert units > 0 and side in {"buy", "sell"}
        direction = 1 if side == "buy" else -1
        assert price == quotes[day, symbol][0] * (1 + direction * slip)
        notional, _, movement = opening.bill(units, price, direction, floor_fee, rate)
        assert notional == notional_cents
        cash += movement
        shares[symbol] = shares.get(symbol, 0) + direction * units
        assert cash >= 0 and shares[symbol] >= 0
    return Account({symbol: units for symbol, units in shares.items() if units}, cash, account.pending)


def archive_path(market, book, capital, fee, fills):
    account = Account({}, capital * 100)
    snapshots, after_open = [], []
    for i, day in enumerate(market.dates):
        before, _ = account.open_day(day, market.actions.get(day, ()))
        snapshots.append(before)
        account = apply_archived_fills(before, fills.get(day, ()), market.quotes, fee)
        after_open.append(account)
        assert account.nav(market.closing_marks[i]) == book["nav"][i], (day, fee, capital)
    return snapshots, after_open


def phases(scope, capital, fee):
    return scope["capitals"][str(capital)]["paths"][fee]


def read_states(states, fixed, bounded):
    assert states["state_names"] == STATE_NAMES and tuple(states["symbols"]) == SYMBOLS
    rows, folds = {}, {(fold["region"], fold["first"]): fold for fold in states["folds"]}
    for row in states["rows"]:
        region, day = row["region"], row["date"]
        fold = folds[region, row["fold_first"]]
        assert row["fit_through"] == fold["fit_through"] < fold["first"] <= day <= fold["last"] <= CUTOFF
        probabilities = row["state_probs"]
        assert len(probabilities) == len(STATE_NAMES) and isclose(fsum(probabilities), 1, rel_tol=0, abs_tol=2e-11)
        assert all(0 <= value <= 1 for value in probabilities)
        assert row["state_id"] == max(range(len(probabilities)), key=probabilities.__getitem__)
        assert 0 <= row["hmm_cap"] <= 1 and (region, day) not in rows
        rows[region, day] = row
    for region, path in FORECASTS.items():
        a, b = fixed["windows"][region], bounded["windows"][region]
        assert a["dates"] == b["dates"] == [day for reg, day in rows if reg == region]
        assert a["forecast_sha256"] == b["forecast_sha256"] == states["input_sha256"][path] == PINS[path]
        with np.load(ROOT / path, allow_pickle=False) as forecast:
            assert forecast["dates"].astype(str).tolist() == a["dates"]
            assert forecast["symbols"].tolist() == list(SYMBOLS)
            assert forecast["hmm_cap"].tolist() == [rows[region, day]["hmm_cap"] for day in a["dates"]]
    assert len(rows) == 1583
    return rows


def execute(ledger, market, entry, target, account, fee):
    date = market.dates[entry]
    quotes = {symbol: market.quotes[date, symbol] for symbol in SYMBOLS}
    previous_close = dict(zip(SYMBOLS, market.closing_marks[entry - 1], strict=True))
    orders, shares, cash = matched.j.native_order(
        ledger, date, target, account.shares, quotes, account.cash, account.receivable, fee, previous_close,
    )
    fills = opening.expected_fills(orders, None)
    turnover = sum(fill[-1] for fill in fills)
    buys = sum(fill[1:3] == ["510300", "buy"] for fill in fills)
    trade_marks = dict.fromkeys(SYMBOLS, 0)
    for _, symbol, side, units, _, _ in fills:
        direction = 1 if side == "buy" else -1
        trade_marks[symbol] += direction * cents(units * quotes[symbol][0])
    costs = matched.trading_costs(orders, quotes)
    assert account.cash - cash == sum(trade_marks.values()) + sum(map(sum, costs.values()))
    return Account(shares, cash, account.pending), dict(
        orders=orders, fills=fills, cash_cents=cash, shares=shares, turnover_cents=turnover, buy_510300=buys,
        costs_cents={symbol: {"slippage": costs[symbol][0], "commission": costs[symbol][1]} for symbol in SYMBOLS},
        signed_fair_notional_cents=trade_marks,
    )


def fraction_pair(value):
    return [value.numerator, value.denominator]


def worst_drawdown(values):
    peak, worst = values[0], Fraction(0)
    peak_trough = [peak, peak]
    for value in values[1:]:
        peak = max(peak, value)
        current = Fraction(peak - value, peak)
        if current > worst:
            worst, peak_trough = current, [peak, value]
    return worst, peak_trough


def metrics(account, terminal_marks, dividends, before_marks, initial_nav, observations, reserve, execution):
    marks = account.marks(terminal_marks)
    pnl = {
        symbol: {
            "price": marks[symbol] - before_marks[symbol] - execution["signed_fair_notional_cents"][symbol],
            "dividend": dividends[symbol],
            "commission": -execution["costs_cents"][symbol]["commission"],
            "slippage": -execution["costs_cents"][symbol]["slippage"],
        }
        for symbol in SYMBOLS
    }
    end_nav = reserve + account.cash + account.receivable + sum(marks.values())
    net = end_nav - initial_nav
    assert net == sum(sum(parts.values()) for parts in pnl.values())
    maximum, peak_trough = worst_drawdown([*observations, end_nav])
    net_return = Fraction(net, initial_nav)
    return dict(nav_cents=end_nav, net_return=float(net_return), net_return_fraction=fraction_pair(net_return),
                max_drawdown=float(maximum), max_drawdown_fraction=fraction_pair(maximum),
                drawdown_peak_trough_cents=peak_trough, pnl_cents=pnl,
                turnover_cents=execution["turnover_cents"], buy_510300=execution["buy_510300"],
                end_cash_cents=account.cash, end_receivable_cents=account.receivable, end_shares=account.shares)


def holding_path(market, entry, stops, pretrade, after, executions, reserve, original, checks):
    dates = market.dates
    initial_marks = pretrade.marks(market.opening_marks[entry])
    initial_nav = reserve + pretrade.cash + pretrade.receivable + sum(initial_marks.values())
    result = dict.fromkeys(stops)
    endpoints = {i for i in stops.values() if i is not None}
    if not endpoints:
        return result
    end = max(endpoints)
    assert entry < end
    for name, stop in stops.items():
        if stop is not None:
            result[name] = dict(end_date=dates[stop], sessions=stop - entry, arms={})
    for arm in ARMS:
        account = after[arm]
        dividends = dict.fromkeys(SYMBOLS, 0)
        observations = [initial_nav, reserve + account.nav(market.opening_marks[entry])]
        for i in range(entry, end + 1):
            day = dates[i]
            if i > entry:
                account, newly_earned = account.open_day(day, market.actions.get(day, ()))
                for symbol, amount in newly_earned.items():
                    dividends[symbol] += amount
            if i in endpoints:
                if arm == "C":
                    assert account == original[i]
                    checks["native_C_terminal_open"] += 1
                price = market.opening_marks[i]
                values = metrics(account, price, dividends, initial_marks,
                                 initial_nav, observations, reserve, executions[arm])
                # Independently value the same endpoint with the archived two-leg settlement helper.
                marks = list(market.closing_marks)
                marks[i] = price
                reference = matched.settle(dates[entry], day, dates, market.index, marks, market.actions,
                                           after[arm].shares, after[arm].cash, pretrade.pending)
                assert reference["nav_cents"] + reserve == values["nav_cents"]
                assert reference["shares"] == account.shares and reference["cash_cents"] == account.cash
                assert reference["receivable_cents"] == account.receivable and reference["dividends_cents"] == dividends
                checks["independent_hold_terminal"] += 1
                for name, stop in stops.items():
                    if i == stop:
                        result[name]["arms"][arm] = values
            if i < end:
                observations.append(reserve + account.nav(market.closing_marks[i]))
    return result


def events_for_book(market, ledger, book, bounded, states, gross, activation, labels, checks):
    fee, reserve = labels["fee"], labels["capital"] * 100
    assert set(book) == set(bounded) == {"nav", "targets", "orders", "fills"}
    approved = list(book["targets"])
    assert approved == list(bounded["targets"]) == sorted(approved)
    next_approved = dict(zip(approved, [*approved[1:], None], strict=True))
    examples = []
    for signal in approved:
        a, b = book["targets"][signal], bounded["targets"][signal]
        cap = states[labels["region"], signal]["hmm_cap"]
        checks["approved_targets"] += 1
        if signal < activation or not a:
            assert a == b
            continue
        assert a == dict.fromkeys(SYMBOLS, gross / len(SYMBOLS))
        bound = min(gross, cap)
        assert b == (dict.fromkeys(SYMBOLS, bound / len(SYMBOLS)) if bound else {})
        if bound < gross:
            examples.append((signal, a, b))
        checks["activated_targets"] += 1

    fills, orders = keyed(book["fills"]), keyed(book["orders"])
    dates = market.dates
    assert set(orders) | set(fills) <= {dates[market.index[signal] + 1] for signal in approved}
    before, after_native = archive_path(market, book, labels["capital"], fee, fills)
    checks["native_C_daily_close"] += len(dates)
    checks["native_path_pairs"] += 1
    for signal, a, b in examples:
        entry = market.index[signal] + 1
        day = dates[entry]
        account = before[entry]
        initial_nav = reserve + account.nav(market.opening_marks[entry])
        values = states[labels["region"], signal]
        targets = {"C": a, "H": b}
        after, executions = {}, {}
        for arm in ARMS:
            after[arm], executions[arm] = execute(ledger, market, entry, targets[arm], account, fee)
        expected_orders = [[row[0], row[1], row[2], row[9], row[10], row[3], row[4]]
                           for row in executions["C"]["orders"]]
        assert expected_orders == orders.get(day, [])
        assert executions["C"]["fills"] == fills.get(day, [])
        assert after["C"] == after_native[entry]
        checks["native_C_exact_event_execution"] += 1
        checks["native_C_exact_orders"] += len(expected_orders)
        checks["native_C_exact_fills"] += len(executions["C"]["fills"])

        later = next_approved[signal]
        next_open = market.index[later] + 1 if later else None
        fixed_open = entry + 20 if entry + 20 < len(dates) else None
        assert next_open is None or next_open >= entry + 20
        horizons = holding_path(market, entry, {"fixed20": fixed_open, "next_approval": next_open},
                                account, after, executions, reserve, before, checks)
        for name, horizon in horizons.items():
            checks[f"{name}_{'censored' if horizon is None else 'complete'}"] += 1
        analysis_period = "2017–2018" if labels["region"] == "early" else "2020–2021" if signal < "2022" else "2022"
        yield dict(**labels, analysis_period=analysis_period, signal=signal, open=day, state_id=values["state_id"],
                   cap=values["hmm_cap"], targets=targets,
                   opening=dict(nav_cents=initial_nav, cash_cents=account.cash, receivable_cents=account.receivable,
                                shares=account.shares, reserve_cents=reserve, pending_receipts=account.pending),
                   execution=executions, horizons=horizons)


def evaluate():
    for relative, digest in PINS.items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
    fixed_dir = ARTIFACTS / "etf-fixed-reserve-constant-gross-20261202"
    fixed, bounded, calibration, states, marks = (
        read(path) for path in (fixed_dir / "candidate.json",
                                ARTIFACTS / "etf-fixed-reserve-hmm-cap-20261202" / "candidate.json",
                                fixed_dir / "calibration.json",
                                ARTIFACTS / "etf-skipped-switch-hmm-state-20261202" / "states.json",
                                ab.HOLDINGS)
    )
    for source in (fixed, bounded, calibration, states, marks):
        assert source["frozen_manifest"] == FROZEN
    for source in (fixed, bounded, calibration, states):
        assert source["cutoff"] == CUTOFF
    assert fixed["native_path_count"] == bounded["native_path_count"] == 800
    assert fixed["calibration"] == bounded["calibration"]
    assert bounded["input_sha256"]["constant"] == PINS[str((fixed_dir / "candidate.json").relative_to(ROOT))]
    assert bounded["input_sha256"]["states"] == PINS["artifacts/etf-skipped-switch-hmm-state-20261202/states.json"]
    assert bounded["input_sha256"]["calibration"] == fixed["input_sha256"]["calibration"] == PINS[
        str((fixed_dir / "calibration.json").relative_to(ROOT))]
    state_rows = read_states(states, fixed, bounded)
    ledger = load_module(matched.j.NATIVE, "event_native_ledger")
    checks, rows = Counter(), []
    for mode in ("windows", "periods"):
        assert fixed[mode].keys() == bounded[mode].keys()
        for period, scope in fixed[mode].items():
            donor = bounded[mode][period]
            region = period if mode == "windows" else scope["window"]
            assert scope["dates"] == donor["dates"] and scope["symbols"] == donor["symbols"] == list(SYMBOLS)
            assert scope["forecast_sha256"] == donor["forecast_sha256"] == PINS[FORECASTS[region]]
            market = load_market(scope["dates"], marks["windows"][region])
            if mode == "windows":
                assert scope["score_start_year"] == donor["score_start_year"]
                activation = f"{scope['score_start_year']}-01-01"
            else:
                assert region == donor["window"]
                activation = market.dates[0]
            gross = calibration["regions"][region]["constant_gross"]
            assert gross == fixed["calibration"][region]["constant_gross"]
            for capital in CAPITALS:
                for fee in FEES:
                    pair = zip(phases(scope, capital, fee), phases(donor, capital, fee), strict=True)
                    for phase, (book, other) in enumerate(pair):
                        labels = dict(region=region, mode=mode, period=period, capital=capital,
                                      total_capital=capital * 2, fee=fee, phase=phase)
                        rows.extend(events_for_book(market, ledger, book, other, state_rows,
                                                   gross, activation, labels, checks))
    assert (checks["native_path_pairs"], checks["approved_targets"], checks["activated_targets"]) == (800, 6678, 5457)
    assert len(rows) == checks["native_C_exact_event_execution"] == 2044
    assert (checks["fixed20_complete"], checks["fixed20_censored"]) == (1996, 48)
    assert (checks["next_approval_complete"], checks["next_approval_censored"]) == (1935, 109)
    assert Counter(row["state_id"] for row in rows) == {1: 1308, 2: 736}
    assert len({directions.key(row) for row in rows}) == len(rows)
    return dict(cutoff=CUTOFF, frozen_manifest=FROZEN, symbols=SYMBOLS, components=COMPONENTS,
                state_names=STATE_NAMES, input_sha256=PINS, checks=dict(checks), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "events.json")
    options = parser.parse_args()
    result = evaluate()
    with options.output.open("w", encoding="utf-8") as report:
        json.dump(result, report, ensure_ascii=False, separators=(",", ":"))
        report.write("\n")
    print(json.dumps(result["checks"], sort_keys=True))
