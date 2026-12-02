"""Check the frozen A/B ledger and rebuild the narrow selector experiment independently."""

import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
MATCHED = ARTIFACTS / "etf-matched-equal-allocation-20261128" / "results.json"
HELD_TRACE = ARTIFACTS / "etf-held-choice-path-20261128"
HOLDINGS = ARTIFACTS / "etf-matched-holding-attribution-20261128" / "results.json"
spec = importlib.util.spec_from_file_location("prior_independent_audit", HELD_TRACE / "verify.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)

PROTOCOL = {
    "early": ("2017-01-01", {"2017–2018": ("2017-01-01", "2018-12-31")}),
    "late": ("2020-01-01", {"2020–2021": ("2020-01-01", "2021-12-31"),
                           "2022": ("2022-01-01", "2022-12-31")}),
}
ARMS = ("original", "challenger")
SYMBOLS = prior.SYMBOLS
CAPITAL_CENTS = 10_000_000
LIMIT = 0.55
SPLIT_DAY = "2022-08-29"
SPLIT_RATIO = Decimal("1.14539")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def select(scores, held, active):
    """Reconstruct the retention stages without invoking the instrumented selector."""
    rank = prior.descending(scores)
    incumbents = [j for j in rank if held[j] > 1e-3]
    newcomer = next((scores[j] for j in rank if j not in incumbents), -float("inf"))
    hurdle = float(np.quantile(scores, 0.15))
    inside = {j for j in rank[:3] if scores[j] >= hurdle}
    excluded = next((j for j in incumbents if j == rank[2] and j in inside and newcomer - scores[j] >= LIMIT), None)
    retained = [j for j in incumbents if ((j in inside and (not active or j != excluded))
                                           or newcomer - scores[j] < LIMIT)][:2]
    if len(incumbents) >= 2 and not retained:
        retained = [incumbents[0]]
    result = retained + [j for j in rank if j not in retained][:2 - len(retained)]
    if len(incumbents) >= 2:
        assert len(set(result) & set(incumbents)) >= 1
    return sorted(result), excluded


def shares_and_fills(book, dates, opening, fee):
    by_day = defaultdict(list)
    for fill in book["fills"]:
        by_day[fill[0]].append(fill)
    assert by_day.keys() <= set(dates)
    units = [0] * len(SYMBOLS)
    quantities = []
    slip = 0.0005 if fee == "normal" else 0.001
    for date, prices in zip(dates, opening, strict=True):
        if date == SPLIT_DAY:
            j = SYMBOLS.index("510500")
            units[j] = int((units[j] * SPLIT_RATIO).to_integral_value(rounding=ROUND_CEILING))
        for _, symbol, side, amount, price, notional in by_day.get(date, ()):
            assert side in {"buy", "sell"} and type(amount) is int and amount > 0
            j = SYMBOLS.index(symbol)
            direction = 1 if side == "buy" else -1
            prior.same(price, prices[j] * (1 + direction * slip))
            assert notional == prior.money_cents(price * amount)
            units[j] += direction * amount
        assert all(n >= 0 for n in units)
        quantities.append(units.copy())
    return quantities, by_day


def metrics(book, dates, bounds):
    lo, hi = bounds
    indices = [i for i, day in enumerate(dates) if lo <= day <= hi]
    start, end = indices[0], indices[-1]
    nav = book["nav"][start:end + 1]
    prior_nav = book["nav"][start - 1]
    period_fills = [item for item in book["fills"] if dates[start] <= item[0] <= dates[end]]
    peak, worst = prior_nav, Fraction(0)
    for value in nav:
        peak = max(peak, value)
        worst = max(worst, Fraction(peak - value, peak))
    return {
        "return": Fraction(nav[-1] - prior_nav, prior_nav),
        "drawdown": worst,
        "turnover": Fraction(sum(item[-1] for item in period_fills) * len(nav), sum(nav)),
        "buy_510300": sum(item[1:3] == ["510300", "buy"] for item in period_fills),
        "fills": len(period_fills),
    }


def expected_target(logits, original_proposal, selected, held, risk_cap):
    # Cash and overall exposure depend only on the complete logits, drawdown and cap.
    proposal = np.zeros(len(SYMBOLS))
    tilt = 1.0 + 0.30 * np.tanh(np.asarray(logits, dtype=np.float64).clip(-10, 10)[selected])
    proposal[selected] = tilt / tilt.sum() * original_proposal.sum()
    output, trade, _, _ = prior.apply_band(proposal, held, risk_cap)
    return {symbol: float(weight) for symbol, weight in zip(SYMBOLS, output, strict=True) if weight > 1e-4} if trade else None


def check_path(book, arm, dates, phase, activation, fee, forecast, prices, trace):
    event_indices = list(range(phase, len(dates) - 1, 20))
    assert [event["date"] for event in book["events"]] == [dates[i] for i in event_indices]
    assert len(book["nav"]) == len(dates) and all(type(x) is int and x > 0 for x in book["nav"])
    quantity, fills = shares_and_fills(book, dates, prices["opening"], fee)
    peaks = np.maximum.accumulate([CAPITAL_CENTS, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    target_days, checks, changes = set(), 0, 0
    for i, event in zip(event_indices, book["events"], strict=True):
        assert event["next_open"] == dates[i + 1] and event["next_quantity"] == quantity[i + 1]
        active = arm == "challenger" and dates[i] >= activation
        assert event["active"] is active
        held = np.asarray([prior.money_cents(p * q) / book["nav"][i]
                           for p, q in zip(prices["closing"][i], quantity[i], strict=True)])
        prior.same(event["held_weights"], held)
        if trace is not None:
            assert event["next_quantity"] == trace[checks]["next_quantity"]
            prior.same(event["scores"], trace[checks]["policy"])

        drawdown = 1 - book["nav"][i] / peaks[i]
        _, _, logits, _, scores, _, _, _, _, _, original_proposal = prior.rebuild_proposal(
            smooth[i], vol[i], drawdown, held, cap[i]
        )
        prior.same(event["scores"], scores)
        baseline, _ = select(scores, held, False)
        chosen, excluded = select(scores, held, active)
        assert event["original_selected"] == [SYMBOLS[j] for j in baseline]
        assert event["selected"] == [SYMBOLS[j] for j in chosen]
        if baseline != chosen:
            assert active and excluded in baseline and excluded not in chosen
            changes += 1

        target = expected_target(logits, original_proposal, chosen, held, cap[i])
        sent = book["targets"].get(dates[i])
        if target is None:
            assert dates[i] not in book["targets"] and not fills.get(dates[i + 1])
        else:
            target_days.add(dates[i])
            assert target.keys() == sent.keys()
            prior.same(list(sent.values()), [target[symbol] for symbol in sent])
        if fills.get(dates[i + 1]):
            assert all(record[2] != "buy" or (sent is not None and record[1] in sent) for record in fills[dates[i + 1]])
        checks += 1
    assert target_days == set(book["targets"])
    assert set(fills) <= {event["next_open"] for event in book["events"] if event["date"] in target_days}
    return checks, changes


def common_history(arms, dates, activation):
    a, b = (arms[arm] for arm in ARMS)
    before = next(i for i, event in enumerate(a["events"]) if event["date"] >= activation)
    assert a["events"][:before] == b["events"][:before]
    first_decision = a["events"][before]["date"]
    assert first_decision == b["events"][before]["date"]
    limit = dates.index(first_decision) + 1
    assert a["nav"][:limit] == b["nav"][:limit]
    assert [fill for fill in a["fills"] if fill[0] <= first_decision] == [fill for fill in b["fills"] if fill[0] <= first_decision]
    assert {day: target for day, target in a["targets"].items() if day < first_decision} == {
        day: target for day, target in b["targets"].items() if day < first_decision
    }


def verify(path):
    result = read(path)
    matched, held_trace, holdings = read(MATCHED), read(HELD_TRACE / "results.json"), read(HOLDINGS)
    assert result["archive_sha256"] == digest(MATCHED)
    assert result["script_sha256"] == digest(HERE / "replay.py")
    assert result["protocol_sha256"] == digest(HERE / "protocol.md")
    assert result["frozen_manifest"] == matched["frozen_manifest"] == held_trace["frozen_manifest"] == holdings["frozen_manifest"]
    assert set(result["windows"]) == set(PROTOCOL)
    count = dict(paths=0, decisions=0, same_state_selection_changes=0, metric_cells=0,
                 shares_days=0, audited_fills=0)
    for name, window in result["windows"].items():
        older = matched["windows"][name]
        traced = held_trace["windows"][name]
        price = holdings["windows"][name]
        dates = window["dates"]
        activation, bounds = PROTOCOL[name]
        assert dates == older["dates"] == traced["dates"] == price["dates"] == sorted(set(dates))
        assert dates[-1] <= prior.CUTOFF and tuple(window["symbols"]) == SYMBOLS
        assert window["forecast_sha256"] == digest(prior.FORECASTS[name])
        inputs = prior.forecast(name, dates, traced["daily"])
        assert set(window["paths"]) == prior.FEES and set(window["periods"]) == set(bounds)
        for fee, phases in window["paths"].items():
            assert len(phases) == 20
            for phase, arms in enumerate(phases):
                assert set(arms) == set(ARMS)
                old = older["books"][fee]["full"][phase]["ai"]
                assert all(arms["original"][field] == old[field] for field in ("nav", "targets", "fills"))
                common_history(arms, dates, activation)
                for arm, book in arms.items():
                    original_trace = traced["paths"][fee]["full"][phase] if arm == "original" else None
                    decisions, changes = check_path(book, arm, dates, phase, activation, fee, inputs, price, original_trace)
                    count["paths"] += 1
                    count["decisions"] += decisions
                    count["same_state_selection_changes"] += changes
                    count["shares_days"] += len(dates)
                    count["audited_fills"] += len(book["fills"])
                for period, period_bounds in bounds.items():
                    saved = window["periods"][period][phase][fee]
                    actual = {arm: metrics(arms[arm], dates, period_bounds) for arm in ARMS}
                    actual["delta"] = {key: actual["challenger"][key] - before for key, before in actual["original"].items()}
                    for arm, group in actual.items():
                        for key, value in group.items():
                            prior.same(saved[arm][key], float(value))
                    count["metric_cells"] += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
