"""Cross three inherited 2021 portfolios with three 2022 allocation rules."""

import argparse
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("downside_crossover_audit", HERE / "verify.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
audit, ab, trace, opening = study.audit, study.ab, study.trace, study.opening
CAPITAL = 100_000
BOUNDARY = "2021-12-31"
RULES = ("D", "O", "P")
FEES = ("normal", "double_friction")
MODES = ("warm", "cold")


def start_account(seed, cut, dates, marks, actions, fee):
    values, _, _ = audit.balances(seed["nav"], seed["fills"], dates, marks, actions, CAPITAL, fee)
    shares, _ = ab.shares_and_fills(seed, dates, marks["opening"], fee)
    recorded = dict(zip(dates[:cut + 1], map(tuple, shares[:cut + 1]), strict=True))
    due = [
        (pay, trace.money_cents(recorded[record][j] * dividend))
        for day, rows in actions.items() if day <= BOUNDARY
        for j, record, pay, dividend, _ in rows if pay and pay > BOUNDARY and record in recorded
    ]
    receivable = sum(amount for _, amount in due)
    boundary_nav = seed["nav"][cut]
    cash = boundary_nav - sum(values[cut]) - receivable
    assert cash >= 0
    account = {
        "nav": boundary_nav, "cash": cash, "receivable": receivable, "shares": shares[cut],
        "peak_nav": max(CAPITAL * 100, *seed["nav"][:cut + 1]), "pending": seed["targets"].get(BOUNDARY),
    }
    return account, recorded, due


def rebook(seed, state, cut, dates, marks, quotes, actions, forecast, risks, fee, phase, rule):
    account, before, due = state
    recorded, receivables = before.copy(), due.copy()
    cash, peak, target = account["cash"], account["peak_nav"], account["pending"]
    positions = {symbol: qty for symbol, qty in zip(ab.SYMBOLS, account["shares"], strict=True) if qty}
    nav = seed["nav"][:cut + 1]
    fills = [fill for fill in seed["fills"] if fill[0] <= BOUNDARY]
    targets = {day: weights for day, weights in seed["targets"].items() if day <= BOUNDARY}
    smooth, vol, cap = forecast
    for i in range(cut + 1, len(dates)):
        day = dates[i]
        for j, record, pay, dividend, multiplier in actions.get(day, ()):
            entitlement = recorded.get(record, (0,) * len(ab.SYMBOLS))[j]
            if entitlement and pay:
                receivables.append((pay, trace.money_cents(entitlement * dividend)))
            if multiplier != 1 and entitlement:
                symbol = ab.SYMBOLS[j]
                assert (symbol, day, multiplier) == ("510500", "2022-08-29", 1.1454)
                assert positions.get(symbol, 0) == entitlement
                positions[symbol] = int((entitlement * Decimal("1.14539")).to_integral_value(rounding=ROUND_CEILING))
        cash += sum(amount for pay, amount in receivables if pay <= day)
        receivables = [(pay, amount) for pay, amount in receivables if pay > day]
        owed = sum(amount for _, amount in receivables)
        if target is not None:
            day_quotes = {symbol: quotes[day, symbol] for symbol in ab.SYMBOLS}
            opening_nav = (cash + owed) / 100 + sum(qty * day_quotes[symbol][0] for symbol, qty in positions.items())
            orders, positions, cash = opening.simulate_original(day, target, positions, opening_nav, cash, day_quotes, fee)
            fills.extend(opening.expected_fills(orders, None))
        shares = tuple(positions.get(symbol, 0) for symbol in ab.SYMBOLS)
        recorded[day] = shares
        values = [trace.money_cents(qty * px) for qty, px in zip(shares, marks["closing"][i], strict=True)]
        ending = cash + owed + sum(values)
        nav.append(ending)
        peak = max(peak, ending)
        target = None
        if i % 20 == phase and i + 1 < len(dates):
            held = np.asarray(values, dtype=float) / ending
            *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], 1 - ending / peak, held, cap[i])
            gated, trade, _, _ = trace.apply_band(proposal, held, cap[i])
            if trade:
                raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gated, strict=True) if weight > 1e-4}
                if rule == "D":
                    target = dict.fromkeys(raw, sum(raw.values()) / len(raw)) if raw else {}
                else:
                    target = study.inverse.inverse_pair(raw, risks[rule][i])
                targets[day] = target
    return {"nav": nav, "fills": fills, "targets": targets}


def compare_metrics(saved, computed):
    assert set(saved) == set(computed)
    for key, value in computed.items():
        trace.same(saved[key], float(value))


def run():
    archives = {
        "P": HERE / "results.json", "O": study.INVERSE_VOL / "results.json",
        "stress": opening.ARCHIVE / "results.json", "launch": study.inverse.LAUNCH / "results.json",
        "O_crossover": study.INVERSE_VOL / "crossover_2022.json",
    }
    digests = {key: ab.digest(path) for key, path in archives.items()}
    p, o, stress, launch, prior_cross = (ab.read(path) for path in archives.values())
    assert p["archives_sha256"] == {key: digests[key] for key in ("O", "stress", "launch")}
    assert prior_cross["result_sha256"] == digests["O"] and prior_cross["original_sha256"] == digests["stress"]
    history, markets = (ab.read(path) for path in (ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    assert all(doc["frozen_manifest"] == p["frozen_manifest"] for doc in (o, stress, launch, history, markets))
    p, o, warm, cold, traced, marks = (doc["windows"]["late"] for doc in (p, o, stress, launch, history, markets))
    dates = p["dates"]
    assert dates[-1] == trace.CUTOFF and list(ab.SYMBOLS) == p["symbols"]
    assert all(window["dates"] == dates for window in (o, warm, cold, traced, marks))
    assert p["forecast_sha256"] == o["forecast_sha256"] == ab.digest(trace.FORECASTS["late"])
    cut = dates.index(BOUNDARY)
    actions = audit.weighting.actions_in_window(dates)
    quotes = opening.opening_quotes(dates)
    forecast = trace.forecast("late", dates, traced["daily"])
    risks = {"O": study.inverse.verify_volatility(o, quotes, actions), "P": study.check_downside(p, quotes, actions)}
    period = ab.PROTOCOL["late"][1]["2022"]
    results = {}
    for mode, equal in zip(MODES, (warm, cold), strict=True):
        candidates, normal_risk, equal_risk = (window["capitals"][str(CAPITAL)] for window in (p, o, equal))
        results[mode] = [{} for _ in range(20)]
        for fee in FEES:
            for phase, cell in enumerate(results[mode]):
                seeds = {"D": equal_risk["paths"][fee][phase]["after_gate_equal"],
                         "O": normal_risk["paths"][fee][phase][mode], "P": candidates["paths"][fee][phase][mode]}
                starts, routes = {}, {}
                for donor, seed in seeds.items():
                    state = start_account(seed, cut, dates, marks, actions, fee)
                    starts[donor] = state[0]
                    for rule in RULES:
                        book = rebook(seed, state, cut, dates, marks, quotes, actions, forecast, risks, fee, phase, rule)
                        _, _, costs = audit.balances(book["nav"], book["fills"], dates, marks, actions, CAPITAL, fee)
                        metrics = audit.metrics(book, costs, dates, period)
                        route = donor + rule
                        if donor == rule:
                            assert book["nav"] == seed["nav"] and book["fills"] == seed["fills"]
                            assert book["targets"].keys() == seed["targets"].keys()
                            for day, weights in book["targets"].items():
                                audit.compare_weights(weights, seed["targets"][day])
                            archived_key = {"D": f"equal_{mode}", "O": f"inverse_{mode}", "P": mode}[rule]
                            compare_metrics(candidates["periods"]["2022"][phase][fee][archived_key], metrics)
                        if mode == "warm" and "P" not in route:
                            compare_metrics(prior_cross["cases"][phase][fee][route], metrics)
                        routes[route] = {key: float(value) if isinstance(value, Fraction) else value
                                         for key, value in metrics.items()}
                cell[fee] = {"starts": starts, "routes": routes}
    return {"capital": CAPITAL, "boundary_dates": dates[cut:], "symbols": list(ab.SYMBOLS),
            "archives_sha256": digests, "crossover_sha256": ab.digest(Path(__file__)),
            "forecast_sha256": p["forecast_sha256"], "frozen_manifest": history["frozen_manifest"], "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh JSON output path, or - for standard output")
    options = parser.parse_args()
    to_stdout = str(options.out) == "-"
    if not to_stdout and options.out.exists():
        parser.error("Choose a fresh output path")
    result = run()
    if to_stdout:
        json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))
        sys.stdout.write("\n")
    else:
        with options.out.open("x") as handle:
            json.dump(result, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
