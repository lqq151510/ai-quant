"""Attribute equal, inverse-total-risk and inverse-downside weights on fixed proposals."""

import argparse
from collections import defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


HERE = Path(__file__).resolve().parent
DOWNSIDE = HERE.parent / "etf-selected-pair-downside-20261202"
spec = importlib.util.spec_from_file_location("verified_downside_paths", DOWNSIDE / "risk_and_return.py")
down = importlib.util.module_from_spec(spec)
spec.loader.exec_module(down)
risk = down.risk

ARMS = ("D", "O", "P")
COMPARISONS = (("P_minus_O", "P", "O"), ("P_minus_D", "P", "D"), ("O_minus_D", "O", "D"))
EPS = 1e-12


def portfolio_paths(values, weights, dates):
    nav = 1 + (values - 1) @ weights
    assert (nav > 0).all() and nav[0] == 1
    drawdown = 1 - nav / np.maximum.accumulate(nav)
    trough = int(np.argmax(drawdown))
    peak = int(np.argmax(nav[:trough + 1]))
    return nav, (peak, trough), dict(gross_return=float(nav[-1] - 1),
                                      downside=float(down.downside(np.diff(nav) / nav[:-1])),
                                      mdd=float(drawdown[trough]), peak=dates[peak], trough=dates[trough])


def attribution(values, left, right, weights, navs, extrema, stats, symbols):
    w_left, w_right = (weights[arm] for arm in (left, right))
    nav_left, nav_right = (navs[arm] for arm in (left, right))
    peak, trough = extrema[right]
    terminal_legs = (w_left - w_right) * (values[-1] - 1)
    common_drawdown = (1 - nav_left[trough] / nav_left[peak]) - stats[right]["mdd"]
    drawdown_legs = (values[peak] - values[trough]) * (w_left / nav_left[peak] - w_right / nav_right[peak])
    terminal_diff = stats[left]["gross_return"] - stats[right]["gross_return"]
    mdd_diff = stats[left]["mdd"] - stats[right]["mdd"]
    residual = mdd_diff - common_drawdown
    assert abs(terminal_legs.sum() - terminal_diff) <= EPS
    assert abs(drawdown_legs.sum() - common_drawdown) <= EPS and residual >= -EPS
    assert abs(drawdown_legs.sum() + residual - mdd_diff) <= EPS
    return dict(terminal_diff=terminal_diff, downside_diff=stats[left]["downside"] - stats[right]["downside"],
                mdd_diff=mdd_diff, same_span_mdd_diff=common_drawdown, peak_timing_residual=residual,
                legs={symbol: dict(weight_diff=float(delta), terminal=float(ret), same_span_drawdown=float(dd))
                      for symbol, delta, ret, dd in zip(symbols, w_left - w_right, terminal_legs, drawdown_legs,
                                                       strict=True)})


def forward_diagnostics(values, dates, weights, symbols):
    assert values.shape == (21, 2) and len(dates) == 21 and tuple(weights) == ARMS
    navs, extrema, stats = {}, {}, {}
    for arm in ARMS:
        navs[arm], extrema[arm], stats[arm] = portfolio_paths(values, weights[arm], dates)
    pairs = {key: attribution(values, left, right, weights, navs, extrema, stats, symbols)
             for key, left, right in COMPARISONS}
    return dict(entry=dates[0], exit=dates[-1], asset_returns=dict(zip(symbols, (values[-1] - 1).tolist(), strict=True)),
                portfolios=stats, pairs=pairs)


def mature_paths(name, dates, opening, actions, quality, bounds):
    assert dates[-1] <= risk.audit.trace.CUTOFF
    assert set(quality[name]) == set(bounds)
    positions = {day: i for i, day in enumerate(dates)}
    paths = {}
    for period, data in quality[name].items():
        first, last = bounds[period]
        for row in data["rows"]:
            i = positions[row["signal"]]
            start, stop = positions[row["entry"]], positions[row["exit"]]
            assert start == i + 1 and stop == i + 21
            assert first <= dates[i] < dates[stop] <= last
            values = down.holder_values(opening, dates, actions, start, stop)
            assert values.shape == (21, len(risk.audit.ab.SYMBOLS))
            np.testing.assert_allclose(values[-1] - 1, row["returns"], rtol=0, atol=1e-10)
            paths[period, row["signal"]] = values
    return paths


def proposals(result, marks, quality):
    for name, window in result["windows"].items():
        dates, symbols = window["dates"], window["symbols"]
        assert dates == marks[name]["dates"] and symbols == marks[name]["symbols"]
        assert tuple(symbols) == tuple(risk.audit.ab.SYMBOLS)
        returns = risk.opening_returns(dates, marks[name])
        opening = np.asarray(marks[name]["opening"])
        actions = risk.audit.weighting.actions_in_window(dates)
        index = {day: i for i, day in enumerate(dates)}
        _, bounds = risk.audit.ab.PROTOCOL[name]
        paths = mature_paths(name, dates, opening, actions, quality, bounds)
        for amount, scope in window["capitals"].items():
            for fee, offsets in scope["paths"].items():
                for phase, modes in enumerate(offsets):
                    for mode, book in modes.items():
                        for day, raw in book["trigger_targets"].items():
                            p = book["targets"][day]
                            if len(raw) != 2 or p == raw:
                                continue
                            period = next((label for label, (first, last) in bounds.items() if first <= day <= last), None)
                            if period is None:
                                continue
                            i = index[day]
                            names = list(raw)
                            columns = [symbols.index(symbol) for symbol in names]
                            sample = returns[i - 19:i + 1, columns]
                            assert i >= 21 and sample.shape == (20, 2) and np.isfinite(sample).all()
                            total = sum(raw.values())
                            sigmas = sample.std(axis=0)
                            down_sigmas = down.downside(sample)
                            assert (down_sigmas > 0).all()
                            weights = {
                                "D": np.full(2, total / 2),
                                "O": total * sigmas[::-1] / sigmas.sum() if (sigmas > 0).all()
                                else np.asarray(list(raw.values())),
                                "P": np.asarray([p[symbol] for symbol in names]),
                            }
                            np.testing.assert_allclose(weights["P"], total * down_sigmas[::-1] / down_sigmas.sum(),
                                                       rtol=0, atol=EPS)
                            assert all((w > 0).all() and abs(w.sum() - total) <= EPS for w in weights.values())
                            values = paths.get((period, day))
                            future = None if values is None else forward_diagnostics(
                                values[:, columns], dates[i + 1:i + 22], weights, names
                            )
                            yield dict(period=period, capital=amount, fee=fee, mode=mode, phase=phase,
                                       signal=day, symbols=names, gross=total,
                                       weights={arm: row.tolist() for arm, row in weights.items()},
                                       past_downside={arm: float(down.downside(sample @ row))
                                                      for arm, row in weights.items()},
                                       future=future)


def summarize_pair(rows, key, left, right):
    historical = [row["past_downside"][left] - row["past_downside"][right] for row in rows]
    future = [row["future"]["pairs"][key] for row in rows if row["future"] is not None]
    assert future
    by_leg = defaultdict(list)
    for outcome in future:
        for symbol, leg in outcome["legs"].items():
            direction = "overweight" if leg["weight_diff"] > EPS else (
                "underweight" if leg["weight_diff"] < -EPS else "unchanged"
            )
            by_leg[symbol, direction].append(leg)
    legs = [dict(symbol=symbol, direction=direction, observations=len(records),
                 mean_weight_diff=mean(leg["weight_diff"] for leg in records),
                 mean_terminal=mean(leg["terminal"] for leg in records),
                 mean_same_span_drawdown=mean(leg["same_span_drawdown"] for leg in records))
            for (symbol, direction), records in sorted(by_leg.items())]
    return dict(lower_past_downside=sum(value < 0 for value in historical),
                median_past_downside_diff=median(historical),
                mean_future_gross_diff=mean(row["terminal_diff"] for row in future),
                lower_future_downside=sum(row["downside_diff"] < -EPS for row in future),
                median_future_downside_diff=median(row["downside_diff"] for row in future),
                lower_future_drawdown=sum(row["mdd_diff"] < -EPS for row in future),
                median_future_mdd_diff=median(row["mdd_diff"] for row in future),
                mean_future_mdd_diff=mean(row["mdd_diff"] for row in future),
                mean_same_span_mdd_diff=mean(row["same_span_mdd_diff"] for row in future),
                mean_peak_timing_residual=mean(row["peak_timing_residual"] for row in future),
                legs=legs)


def summarize(records, reference):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in ("period", "capital", "fee", "mode"))].append(row)
    expected = {tuple(row[key] for key in ("period", "capital", "fee", "mode")): row for row in reference}
    assert groups.keys() == expected.keys()
    output = []
    for (period, amount, fee, mode), rows in sorted(groups.items()):
        old = expected[period, amount, fee, mode]
        signals = len(rows)
        observations = sum(row["future"] is not None for row in rows)
        assert signals == old["signals"] and observations == old["future_observations"]
        pairs = {name: summarize_pair(rows, name, left, right) for name, left, right in COMPARISONS}
        check = pairs["P_minus_O"]
        for key in ("lower_future_downside", "median_future_downside_diff", "lower_future_drawdown",
                    "mean_future_gross_diff"):
            assert abs(check[key] - old[key]) <= EPS
        assert abs(check["lower_past_downside"] - old["lower_downside_estimate"]) <= EPS
        assert abs(check["median_future_mdd_diff"] - old["median_future_drawdown_diff"]) <= EPS
        assert abs(check["median_past_downside_diff"] - old["median_downside_estimate_diff"]) <= EPS
        output.append(dict(period=period, capital=amount, fee=fee, mode=mode, signals=signals,
                           observations=observations, comparisons=pairs))
    return output


def verify_boundary():
    values = np.array([[1., 1.], [.9, 1.1], [1.2, .8], [1.1, 1.05]])
    dates = ["a", "b", "c", "d"]
    weights = {"P": np.array([.6, .2]), "O": np.array([.2, .6])}
    navs, extrema, stats = {}, {}, {}
    for arm, row in weights.items():
        navs[arm], extrema[arm], stats[arm] = portfolio_paths(values, row, dates)
    assert extrema["P"] == (0, 1) and extrema["O"] == (1, 2)
    pair = attribution(values, "P", "O", weights, navs, extrema, stats, ("one", "two"))
    assert abs(pair["terminal_diff"] - .02) <= EPS
    assert pair["legs"]["one"]["terminal"] > 0 > pair["legs"]["two"]["terminal"]
    assert pair["peak_timing_residual"] > 0


def run():
    verify_boundary()
    files = {"P_result": DOWNSIDE / "results.json", "P_risk": DOWNSIDE / "risk.json",
             "P_diagnostics": DOWNSIDE / "risk_and_return.py", "O_diagnostics": Path(risk.__file__),
             "prices": risk.audit.ab.HOLDINGS, "labels": down.QUALITY, "script": Path(__file__)}
    result, reference, marks, quality = (
        risk.audit.ab.read(files[key]) for key in ("P_result", "P_risk", "prices", "labels")
    )
    records = list(proposals(result, marks["windows"], quality["windows"]))
    assert len(records) == sum(row["signals"] for row in reference)
    return dict(input_sha256={key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()},
                donor="P_changed_proposals", last_data_date=max(w["dates"][-1] for w in result["windows"].values()),
                summary=summarize(records, reference), records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    data = run()
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
