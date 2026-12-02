"""Summarize actual close-cap exposure and extra orders from the paired books."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
STRESS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("independent_cost_audit", STRESS / "verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
ab, trace = audit.ab, audit.trace
FEES = ("normal", "double_friction")
ARMS = ("warm", "cold")
TOLERANCE = 1e-12


def risk_profile(book, dates, cap, bounds, states, orders, costs):
    nav = np.asarray(book["nav"], dtype=float)
    gross = np.asarray(states, dtype=float).sum(axis=1) / nav
    delta = gross - cap
    start, end = bounds
    span = np.asarray([start <= day <= end for day in dates])
    positive = np.maximum(delta[span], 0.0)
    next_open = dict(zip(dates, dates[1:]))
    emergency = {next_open[day] for day in book.get("emergency", {}) if start <= day <= end}
    return {
        "breach_days": int(np.sum(positive > TOLERANCE)),
        "excess_pp_days": float(100 * positive.sum()),
        "max_excess_pp": float(100 * positive.max()),
        "gross_mean": float(np.mean(gross[span])),
        "extra_signals": len(emergency),
        "extra_fills": sum(len(orders.get(day, ())) for day in emergency),
        "extra_buys": sum(fill[2] == "buy" for day in emergency for fill in orders.get(day, ())),
        "extra_cost_cents": sum(commission + slip for day, commission, slip, _ in costs if day in emergency),
    }


def summarize(result):
    control = ab.read(STRESS / "results.json")["windows"]
    holdings = ab.read(ab.HOLDINGS)["windows"]
    scores = ab.read(ab.HELD_TRACE / "results.json")["windows"]
    output = {}
    for name, window in result["windows"].items():
        dates = window["dates"]
        assert dates == control[name]["dates"] == holdings[name]["dates"] == scores[name]["dates"]
        assert dates[-1] <= trace.CUTOFF
        _, _, cap = trace.forecast(name, dates, scores[name]["daily"])
        actions = audit.weighting.actions_in_window(dates)
        _, bounds = ab.PROTOCOL[name]
        for amount, scope in window["capitals"].items():
            risk = {period: {arm: {fee: [] for fee in FEES} for arm in ("original", *ARMS)}
                    for period in bounds}
            source = control[name]["capitals"][amount]
            for fee in FEES:
                for phase, paths in enumerate(scope["paths"][fee]):
                    books = {"original": source["paths"][fee][phase]["original"], **paths}
                    for arm, book in books.items():
                        states, orders, costs = audit.balances(
                            book["nav"], book["fills"], dates, holdings[name], actions, int(amount), fee
                        )
                        for period, span in bounds.items():
                            risk[period][arm][fee].append(risk_profile(book, dates, cap, span, states, orders, costs))

            for period, rows in scope["periods"].items():
                cells = output.setdefault(period, {}).setdefault(amount, {})
                for arm in ARMS:
                    joint = [phase for phase, row in enumerate(rows) if all(
                        row[fee][arm]["return"] > row[fee]["original"]["return"]
                        and row[fee][arm]["drawdown"] <= row[fee]["original"]["drawdown"] for fee in FEES
                    )]
                    data = cells[arm] = {"joint": joint, "fees": {}}
                    for fee in FEES:
                        base, candidate = (risk[period][key][fee] for key in ("original", arm))
                        assert len(base) == len(candidate) == len(rows) == 20
                        baselines, outcomes = (Counter() for _ in (0, 1))
                        for lhs, rhs in zip(base, candidate, strict=True):
                            baselines.update(lhs)
                            outcomes.update(rhs)
                        fields = ("return", "drawdown", "turnover", "buy_510300", "commission_cents", "slippage_cents")
                        diffs = {field: [row[fee][arm][field] - row[fee]["original"][field] for row in rows]
                                 for field in fields}
                        data["fees"][fee] = {
                            "risk_sum_A": dict(baselines), "risk_sum_K": dict(outcomes),
                            "risk_anchor_A": base[0], "risk_anchor_K": candidate[0],
                            "max_excess_A": max(row["max_excess_pp"] for row in base),
                            "max_excess_K": max(row["max_excess_pp"] for row in candidate),
                            "higher_return": sum(value > 0 for value in diffs["return"]),
                            "lower_drawdown": sum(value < 0 for value in diffs["drawdown"]),
                            "median_delta": {key: median(values) for key, values in diffs.items()},
                            "anchor_delta": {key: values[0] for key, values in diffs.items()},
                        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    options = parser.parse_args()
    print(json.dumps(summarize(ab.read(options.result)), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
