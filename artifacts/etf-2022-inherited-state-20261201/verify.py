"""Verify 2022 cross-routes from archived donors and bounded market evidence."""

import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from statistics import median

import duckdb
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = HERE.parent
AB = ARTIFACTS / "etf-third-buffer-ab-20261201" / "results.json"
CONFIRMATION = ARTIFACTS / "etf-five-day-confirmation-20261201"
spec = importlib.util.spec_from_file_location("independent_confirmation_audit", CONFIRMATION / "verify.py")
confirmation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(confirmation)
ab = confirmation.ab
RULES = ("A", "B", "C")
SYMBOLS = ab.SYMBOLS
BOUNDARY = "2021-12-31"
LAST_DAY = "2022-12-30"
ACTIONS = ROOT / "research_v1" / "artifacts" / "market-etf-verified-20261108" / "actions.parquet"


def load_actions(first):
    with duckdb.connect() as database:
        actions = database.execute(
            """
            SELECT symbol, CAST(record_date AS DATE), CAST(ex_date AS DATE), CAST(pay_date AS DATE),
                   cash_per_share, share_multiplier
            FROM read_parquet(?)
            WHERE CAST(ex_date AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
            ORDER BY ex_date, symbol
            """,
            [str(ACTIONS), first, LAST_DAY],
        ).fetchall()
    by_date = defaultdict(list)
    split_count = 0
    for symbol, record, ex, pay, distribution, multiplier in actions:
        assert symbol in SYMBOLS and record < ex and (pay is None or pay >= ex)
        if multiplier != 1:
            assert (symbol, ex.isoformat(), multiplier) == ("510500", ab.SPLIT_DAY, 1.1454)
            split_count += 1
        by_date[ex.isoformat()].append((SYMBOLS.index(symbol), record.isoformat(),
                                       pay.isoformat() if pay else None, distribution, multiplier))
    assert split_count == 1
    return by_date


def account_balances(nav, fills, dates, opening, closing, actions, fee):
    """Reconcile independently from original trades, corporate actions, and marked prices."""
    by_trade_date = defaultdict(list)
    for fill in fills:
        by_trade_date[fill[0]].append(fill)
    assert by_trade_date.keys() <= set(dates)

    commission_floor, commission_rate, slip = (5, 0.0003, 0.0005) if fee == "normal" else (10, 0.0006, 0.001)
    quantity = [0] * len(SYMBOLS)
    cash = ab.CAPITAL_CENTS
    outstanding = []
    shares_by_day, snapshots = {}, []
    for day, marked_nav, open_prices, close_prices in zip(dates, nav, opening, closing, strict=True):
        for j, record, pay, distribution, multiplier in actions.get(day, ()):
            entitlement = shares_by_day.get(record, (0,) * len(SYMBOLS))[j]
            if entitlement and pay:
                outstanding.append((pay, ab.prior.money_cents(entitlement * distribution)))
            if multiplier != 1:
                assert quantity[j] == entitlement
                quantity[j] = int((Decimal(entitlement) * ab.SPLIT_RATIO).to_integral_value(rounding=ROUND_CEILING))
        cash += sum(owed for payday, owed in outstanding if payday <= day)
        outstanding = [(payday, owed) for payday, owed in outstanding if payday > day]
        receivable = sum(owed for _, owed in outstanding)

        for _, symbol, side, shares, price, notional in by_trade_date.get(day, ()):
            assert side in {"buy", "sell"} and type(shares) is int and shares > 0
            j = SYMBOLS.index(symbol)
            direction = 1 if side == "buy" else -1
            ab.prior.same(price, open_prices[j] * (1 + direction * slip))
            assert notional == ab.prior.money_cents(price * shares)
            commission = ab.prior.money_cents(max(commission_floor, (notional / 100) * commission_rate))
            quantity[j] += direction * shares
            cash -= direction * notional + commission
            assert cash >= 0 and quantity[j] >= 0
        shares_by_day[day] = quantity.copy()
        values = [ab.prior.money_cents(shares * price) for shares, price in zip(quantity, close_prices, strict=True)]
        assert marked_nav == cash + receivable + sum(values), (day, marked_nav, cash, receivable, values)
        snapshots.append(dict(nav=marked_nav, cash=cash, receivable=receivable, values=values,
                              shares=shares_by_day[day]))
    return snapshots, by_trade_date


def route_metrics(route, dates):
    prior_nav, *nav = route["nav"]
    peak, worst = prior_nav, Fraction(0)
    for value in nav:
        peak = max(peak, value)
        worst = max(worst, Fraction(peak - value, peak))
    fills = route["fills"]
    assert all(dates[1] <= fill[0] <= dates[-1] for fill in fills)
    return {"return": Fraction(nav[-1] - prior_nav, prior_nav), "drawdown": worst,
            "turnover": Fraction(sum(fill[-1] for fill in fills) * len(nav), sum(nav)),
            "buy_510300": sum(fill[1:3] == ["510300", "buy"] for fill in fills), "fills": len(fills)}


def check_decisions(route, rule, dates, phase, snapshots, fill_by_day, forecast):
    rows = route["events"]
    scheduled = [i for i in range(phase, len(dates) - 1, 20) if dates[i] > BOUNDARY]
    assert [row["date"] for row in rows] == [dates[i] for i in scheduled]
    smooth, vol, cap = forecast
    peaks = np.maximum.accumulate([ab.CAPITAL_CENTS, *(item["nav"] for item in snapshots)])[1:]
    target_days = set()
    for i, event in zip(scheduled, rows, strict=True):
        day, next_day = dates[i:i + 2]
        assert event["next_open"] == next_day and event["next_quantity"] == snapshots[i + 1]["shares"]
        held = np.array(snapshots[i]["values"]) / snapshots[i]["nav"]
        drawdown = 1 - snapshots[i]["nav"] / peaks[i]
        ab.prior.same(event["held_weights"], held)
        _, _, logits, _, score, _, _, _, _, _, original_proposal = ab.prior.rebuild_proposal(
            smooth[i], vol[i], drawdown, held, cap[i]
        )
        ab.prior.same(event["scores"], score)
        active = rule == "B" or (rule == "C" and confirmation.is_confirmed(
            confirmation.trailing_rows(dates[:i + 1], smooth[:i + 1], held)
        ))
        selected, _ = ab.select(score, held, active)
        assert event["selected"] == [SYMBOLS[j] for j in selected]
        target = ab.expected_target(logits, original_proposal, selected, held, cap[i])
        submitted = route["targets"].get(day)
        if target is None:
            assert day not in route["targets"] and not fill_by_day.get(next_day)
        else:
            target_days.add(day)
            assert target.keys() == submitted.keys()
            ab.prior.same(list(submitted.values()), [target[symbol] for symbol in submitted])
            assert all(row[2] != "buy" or row[1] in submitted for row in fill_by_day.get(next_day, ()))
    assert set(route["targets"]) == target_days
    expected_opens = {dates[i + 1] for i in scheduled if dates[i] in target_days}
    first_open = dates[dates.index(BOUNDARY) + 1]
    assert {day for day in fill_by_day if day > first_open} <= expected_opens
    return len(rows)


def check_effects(effects, calculated):
    assert set(effects) == {"B", "C"}
    for challenger, metrics in effects.items():
        assert set(metrics) == set(calculated["A"]["A"])
        for key, actual in metrics.items():
            aa, ax, xa, xx = (calculated[d][r][key] for d, r in (
                ("A", "A"), ("A", challenger), (challenger, "A"), (challenger, challenger)))
            rule_baseline, rule_candidate = ax - aa, xx - xa
            state_baseline, state_candidate = xa - aa, xx - ax
            expected = dict(total=xx - aa, state=(state_baseline + state_candidate) / 2,
                            rule=(rule_baseline + rule_candidate) / 2, interaction=rule_candidate - rule_baseline,
                            rule_from_A=rule_baseline, rule_from_own=rule_candidate,
                            state_under_A=state_baseline, state_under_own=state_candidate)
            assert set(actual) == set(expected)
            for field, value in expected.items():
                ab.prior.same(actual[field], float(value))
            ab.prior.same(actual["state"] + actual["rule"], actual["total"])


def check_diagonal(route, archived, metrics, start):
    assert route["nav"] == archived["nav"][start:]
    assert route["fills"] == [row for row in archived["fills"] if row[0] > BOUNDARY]
    assert route["targets"] == {day: target for day, target in archived["targets"].items() if day > BOUNDARY}
    assert set(route["metrics"]) == set(metrics)
    for key, value in metrics.items():
        ab.prior.same(route["metrics"][key], value)


def check_summary(summary, phases):
    assert set(summary) == ab.prior.FEES
    for fee, stats in summary.items():
        for donor, recipients in stats["route_medians"].items():
            assert set(recipients) == set(RULES)
            for rule, metrics in recipients.items():
                for metric, value in metrics.items():
                    expected = median(row[fee]["routes"][donor][rule]["metrics"][metric] for row in phases)
                    ab.prior.same(value, expected)
        for rule, groups in stats["effect_medians"].items():
            for metric, terms in groups.items():
                for term, value in terms.items():
                    expected = median(row[fee]["effects"][rule][metric][term] for row in phases)
                    ab.prior.same(value, expected)


def verify(path):
    data = ab.read(path)
    c_file = CONFIRMATION / "results.json"
    assert data["archive_sha256"] == {"AB": ab.digest(AB), "C": ab.digest(c_file)}
    assert data["script_sha256"] == ab.digest(HERE / "replay.py")
    assert data["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    previous, confirmed = ab.read(AB), ab.read(c_file)
    held = ab.read(ab.HELD_TRACE / "results.json")
    prices = ab.read(ab.HOLDINGS)
    assert data["frozen_manifest"] == previous["frozen_manifest"] == confirmed["frozen_manifest"] == held["frozen_manifest"] == prices["frozen_manifest"]
    baseline, confirmed, trace, prices = (archive["windows"]["late"] for archive in (previous, confirmed, held, prices))
    dates = baseline["dates"]
    assert dates == confirmed["dates"] == trace["dates"] == prices["dates"] == sorted(set(dates))
    start = dates.index(BOUNDARY)
    assert dates[start:] == data["dates"] and dates[-1] == LAST_DAY
    assert tuple(data["symbols"]) == SYMBOLS
    actions = load_actions(dates[0])
    forecast = ab.prior.forecast("late", dates, trace["daily"])
    totals = dict(routes=0, boundary_balances=0, carried_targets=0, reconciled_2022_balances=0,
                  decisions=0, decompositions=0, diagonal_matches=0)
    assert len(data["phases"]) == 20
    for phase, cases in enumerate(data["phases"]):
        assert set(cases) == ab.prior.FEES
        for fee, case in cases.items():
            prior_ab, cell = baseline["paths"][fee][phase], baseline["periods"]["2022"][phase][fee]
            archived = dict(A=prior_ab["original"], B=prior_ab["challenger"], C=confirmed["paths"][fee][phase])
            diagonal_metrics = dict(A=cell["original"], B=cell["challenger"], C=confirmed["periods"]["2022"][phase][fee]["confirmed"])
            assert set(case["routes"]) == set(case["starts"]) == set(RULES)
            calculated = {}
            for donor, route_by_rule in case["routes"].items():
                assert set(route_by_rule) == set(RULES)
                donor_start = case["starts"][donor]
                legacy = archived[donor]
                pending = legacy["targets"].get(BOUNDARY)
                assert donor_start["pending"] == pending
                assert donor_start["peak_nav"] == max(ab.CAPITAL_CENTS, *legacy["nav"][:start + 1])
                totals["carried_targets"] += int(pending is not None)
                pre_fills = [fill for fill in legacy["fills"] if fill[0] <= BOUNDARY]
                first_trades = [fill for fill in legacy["fills"] if fill[0] == dates[start + 1]]
                calculated[donor] = {}
                for rule, route in route_by_rule.items():
                    assert len(route["nav"]) == len(data["dates"])
                    nav = legacy["nav"][:start] + route["nav"]
                    fills = pre_fills + route["fills"]
                    states, trades = account_balances(nav, fills, dates, prices["opening"], prices["closing"], actions, fee)
                    assert states[start] == {key: donor_start[key] for key in states[start]}
                    assert trades[dates[start + 1]] == first_trades and nav[start + 1] == legacy["nav"][start + 1]
                    first_review = dates.index(route["events"][0]["date"])
                    assert nav[:first_review + 1] == legacy["nav"][:first_review + 1]
                    assert [row for row in fills if row[0] <= dates[first_review]] == [
                        row for row in legacy["fills"] if row[0] <= dates[first_review]
                    ]
                    actual = route_metrics(route, data["dates"])
                    for key, value in actual.items():
                        ab.prior.same(route["metrics"][key], float(value))
                    calculated[donor][rule] = actual
                    totals["decisions"] += check_decisions(route, rule, dates, phase, states, trades, forecast)
                    totals["routes"] += 1
                    totals["reconciled_2022_balances"] += len(data["dates"]) - 1
                    if donor == rule:
                        check_diagonal(route, legacy, diagonal_metrics[donor], start)
                        totals["diagonal_matches"] += 1
                totals["boundary_balances"] += 1
            check_effects(case["effects"], calculated)
            totals["decompositions"] += 2
    check_summary(data["summary"], data["phases"])
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
