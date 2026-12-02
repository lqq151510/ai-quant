"""Independently reconcile capital and fee sensitivity to bounded market records."""

import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTING = ROOT / "etf-two-selected-weighting-20261201"
AFTER_GATE = ROOT / "etf-after-gate-equal-20261201"
spec = importlib.util.spec_from_file_location("independent_weighting_audit", WEIGHTING / "verify.py")
weighting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weighting)
ab = weighting.ab
trace = ab.prior
ARM = "after_gate_equal"
CAPITALS = (25000, 50000, 100000, 200000)
# Floor in currency units, quoted fee rate, opening-price adjustment.
COSTS = {"normal": (5, 0.0003, 0.0005), "double_friction": (10, 0.0006, 0.001),
         "no_minimum": (0, 0.0003, 0.0005)}


def balances(nav, fills, dates, prices, actions, capital, fee):
    by_trade_date = defaultdict(list)
    for fill in fills:
        by_trade_date[fill[0]].append(fill)
    assert set(by_trade_date) <= set(dates)
    floor, rate, slip = COSTS[fee]
    quantity, cash, pending = [0] * len(ab.SYMBOLS), capital * 100, []
    shares, states, execution_costs = {}, [], []
    for i, (day, marked_nav) in enumerate(zip(dates, nav, strict=True)):
        for j, record, pay, distribution, multiplier in actions.get(day, ()):
            entitlement = shares.get(record, (0,) * len(quantity))[j]
            if entitlement and pay:
                pending.append((pay, trace.money_cents(entitlement * distribution)))
            if multiplier != 1:
                assert entitlement == quantity[j] and day == ab.SPLIT_DAY
                quantity[j] = int((Decimal(entitlement) * ab.SPLIT_RATIO).to_integral_value(rounding=ROUND_CEILING))
        cash += sum(amount for pay, amount in pending if pay <= day)
        pending = [(pay, amount) for pay, amount in pending if pay > day]
        for _, symbol, side, qty, price, notional in by_trade_date.get(day, ()):
            assert side in {"buy", "sell"} and type(qty) is int and qty > 0
            j = ab.SYMBOLS.index(symbol)
            direction, opening = (1 if side == "buy" else -1), prices["opening"][i][j]
            trace.same(price, opening * (1 + direction * slip))
            assert notional == trace.money_cents(price * qty)
            unfloored = (notional / 100) * rate
            commission = trace.money_cents(max(floor, unfloored))
            slippage = direction * (notional - trace.money_cents(opening * qty))
            assert slippage >= 0
            execution_costs.append((day, commission, slippage, int(unfloored < floor)))
            quantity[j] += direction * qty
            cash -= direction * notional + commission
            assert cash >= 0 and quantity[j] >= 0
        shares[day] = tuple(quantity)
        values = [trace.money_cents(qty * mark) for qty, mark in zip(quantity, prices["closing"][i], strict=True)]
        assert marked_nav == cash + sum(amount for _, amount in pending) + sum(values), (fee, capital, day, marked_nav)
        states.append(values)
    return states, by_trade_date, execution_costs


def compare_weights(expected, observed):
    assert observed is not None and set(observed) == set(expected)
    trace.same(list(observed.values()), [expected[symbol] for symbol in observed])


def check_decisions(book, arm, dates, phase, start, capital, forecast, states, fills):
    indices = range(phase, len(dates) - 1, 20)
    peak = np.maximum.accumulate([capital * 100, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    submitted, transformed = set(), 0
    for i in indices:
        date, next_open = dates[i:i + 2]
        mark = book["nav"][i]
        held = np.asarray(states[i], dtype=float) / mark
        drawdown = 1 - mark / peak[i]
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], drawdown, held, cap[i])
        gated, trade, _, _ = trace.apply_band(proposal, held, cap[i])
        if not trade:
            assert date not in book["targets"] and date not in book["trigger_targets"] and next_open not in fills
            continue
        submitted.add(date)
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gated, strict=True) if weight > 1e-4}
        compare_weights(raw, book["trigger_targets"].get(date))
        candidate = raw
        if arm == ARM and date >= start and raw:
            assert len(raw) <= 2
            candidate = dict.fromkeys(raw, sum(raw.values()) / len(raw))
            transformed += max(raw.values()) - min(raw.values()) > 2e-12
        compare_weights(candidate, book["targets"].get(date))
        assert all(row[2] != "buy" or row[1] in candidate for row in fills.get(next_open, ()))
    assert submitted == set(book["targets"]) == set(book["trigger_targets"])
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in submitted}
    return len(indices), transformed


def metrics(book, costs, dates, bounds):
    result = ab.metrics(book, dates, bounds)
    relevant = [row for row in costs if bounds[0] <= row[0] <= bounds[1]]
    for i, field in enumerate(("commission_cents", "slippage_cents", "minimum_fee_fills"), 1):
        result[field] = sum(row[i] for row in relevant)
    return result


def check_summary(saved, periods):
    assert set(saved) == set(periods)
    for period, cases in periods.items():
        summary = saved[period]
        assert set(summary["by_fee"]) == set(COSTS)
        for fee, stats in summary["by_fee"].items():
            rows = [case[fee] for case in cases]
            for field in stats["median"]:
                values = [row["delta"][field] for row in rows]
                trace.same(stats["median"][field], median(values))
            assert stats["higher_return"] == sum(row["delta"]["return"] > 0 for row in rows)
            assert stats["no_deeper_drawdown"] == sum(row["delta"]["drawdown"] <= 0 for row in rows)
            assert stats["lower_turnover"] == sum(row["delta"]["turnover"] < 0 for row in rows)
            expected_costs = {arm: {key: sum(row[arm][key] for row in rows)
                                    for key in ("commission_cents", "slippage_cents", "minimum_fee_fills", "fills")}
                              for arm in ("original", ARM)}
            assert stats["costs"] == expected_costs
        assert summary["joint"] == [phase for phase, fees in enumerate(cases) if all(
            fees[fee]["delta"]["return"] > 0 and fees[fee]["delta"]["drawdown"] <= 0 for fee in trace.FEES
        )]
        assert summary["passes"] is (0 in summary["joint"] and len(summary["joint"]) >= 11)


def check_archives(book, old, fee, phase, arm):
    if arm == "original":
        expected = old["weighting"]["paths"][fee][phase][arm]
    else:
        expected = old["after_gate"]["paths"][fee][phase]
        assert book["trigger_targets"] == expected["trigger_targets"]
    assert all(book[field] == expected[field] for field in ("nav", "targets", "fills"))


def verify(path):
    source_files = {"weighting": WEIGHTING / "results.json", "after_gate": AFTER_GATE / "results.json"}
    result, archives = ab.read(path), {label: ab.read(file) for label, file in source_files.items()}
    old_trace, markets = ab.read(ab.HELD_TRACE / "results.json"), ab.read(ab.HOLDINGS)
    assert result["archive_sha256"] == {label: ab.digest(file) for label, file in source_files.items()}
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert tuple(result["capitals"]) == CAPITALS
    assert all(doc["frozen_manifest"] == result["frozen_manifest"] for doc in (*archives.values(), old_trace, markets))
    assert set(result["windows"]) == set(ab.PROTOCOL)
    count = dict(books=0, daily_balances=0, decisions=0, archive_books=0, fills=0, metric_cells=0,
                 transformed_targets=0, minimum_fee_fills=0)
    for name, window in result["windows"].items():
        old = {label: doc["windows"][name] for label, doc in archives.items()}
        traced, prices = old_trace["windows"][name], markets["windows"][name]
        dates = window["dates"]
        assert dates == traced["dates"] == prices["dates"] == sorted(set(dates)) and dates[-1] <= trace.CUTOFF
        assert all(doc["dates"] == dates and doc["forecast_sha256"] == window["forecast_sha256"] for doc in old.values())
        assert tuple(window["symbols"]) == ab.SYMBOLS and window["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        assert set(window["capitals"]) == {str(value) for value in CAPITALS}
        forecast = trace.forecast(name, dates, traced["daily"])
        actions = weighting.actions_in_window(dates)
        start, bounds = ab.PROTOCOL[name]
        for money, comparison in window["capitals"].items():
            capital = int(money)
            assert set(comparison["paths"]) == set(COSTS) and set(comparison["periods"]) == set(bounds)
            for fee, cases in comparison["paths"].items():
                assert len(cases) == 20
                for phase, books in enumerate(cases):
                    assert set(books) == {"original", ARM}
                    first = next(dates[i] for i in range(phase, len(dates) - 1, 20) if dates[i] >= start)
                    weighting.verify_prewarm(books["original"], books[ARM], dates, first)
                    costs = {}
                    for arm, book in books.items():
                        if capital == 100000 and fee in trace.FEES:
                            check_archives(book, old, fee, phase, arm)
                            count["archive_books"] += 1
                        states, by_day, costs[arm] = balances(book["nav"], book["fills"], dates, prices, actions, capital, fee)
                        decisions, changed = check_decisions(book, arm, dates, phase, start, capital, forecast, states, by_day)
                        count["books"] += 1
                        count["daily_balances"] += len(states)
                        count["fills"] += len(book["fills"])
                        count["decisions"] += decisions
                        count["transformed_targets"] += changed
                        count["minimum_fee_fills"] += sum(row[3] for row in costs[arm])
                    for period, span in bounds.items():
                        row = comparison["periods"][period][phase][fee]
                        actual = {arm: metrics(book, costs[arm], dates, span) for arm, book in books.items()}
                        actual["delta"] = {field: value - actual["original"][field] for field, value in actual[ARM].items()}
                        for arm, metrics_by_name in actual.items():
                            for field, value in metrics_by_name.items():
                                trace.same(row[arm][field], float(value))
                        count["metric_cells"] += 1
            check_summary(comparison["summary"], comparison["periods"])
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
