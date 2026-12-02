"""Measure same-proposal down-risk and fixed 20-session gross outcomes."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


HERE = Path(__file__).resolve().parent
O = HERE.parent / "etf-selected-pair-inverse-vol-20261201"
QUALITY = HERE.parent / "etf-causal-score-centering-20261201" / "quality.json"
spec = importlib.util.spec_from_file_location("bounded_open_returns", O / "risk_check.py")
risk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(risk)


def downside(sample):
    return np.sqrt(np.mean(np.minimum(sample, 0) ** 2, axis=0))


def holder_values(opening, dates, actions, start, stop):
    shares, cash = np.ones(opening.shape[1]), np.zeros(opening.shape[1])
    values = [np.ones(opening.shape[1])]
    for i in range(start + 1, stop + 1):
        for k, record, _, dividend, multiplier in actions.get(dates[i], ()):
            if record >= dates[start]:
                cash[k] += shares[k] * dividend
                if multiplier != 1:
                    assert dates[i] == risk.audit.ab.SPLIT_DAY
                    shares[k] *= float(risk.audit.ab.SPLIT_RATIO)
        values.append((shares * opening[i] + cash) / opening[start])
    return np.asarray(values)


def realized_changes(values, p, o):
    nav = 1 + (values - 1) @ np.stack((p, o), axis=1)
    daily = np.diff(nav, axis=0) / nav[:-1]
    daily_downside = downside(daily)
    drawdown = np.max(1 - nav / np.maximum.accumulate(nav, axis=0), axis=0)
    return nav[-1, 0] - nav[-1, 1], daily_downside[0] - daily_downside[1], drawdown[0] - drawdown[1]


def evaluate(result):
    prices = risk.audit.ab.read(risk.audit.ab.HOLDINGS)["windows"]
    quality = risk.audit.ab.read(QUALITY)["windows"]
    groups = defaultdict(list)
    for name, window in result["windows"].items():
        dates, symbols = window["dates"], window["symbols"]
        assert dates == prices[name]["dates"] and dates[-1] <= risk.audit.trace.CUTOFF
        assert tuple(symbols) == tuple(prices[name]["symbols"]) == tuple(risk.audit.ab.SYMBOLS)
        returns = risk.opening_returns(dates, prices[name])
        opening = np.asarray(prices[name]["opening"])
        actions = risk.audit.weighting.actions_in_window(dates)
        indices = {day: i for i, day in enumerate(dates)}
        _, bounds = risk.audit.ab.PROTOCOL[name]
        fixed_values = {}
        historical_fixed_values = {}
        for period, output in quality[name].items():
            for row in output["rows"]:
                signal = indices[row["signal"]]
                start, stop = indices[row["entry"]], indices[row["exit"]]
                assert start == signal + 1 and stop - start == 20
                assert bounds[period][0] <= row["signal"] < row["exit"] <= bounds[period][1]
                values = holder_values(opening, dates, actions, start, stop)
                np.testing.assert_allclose(values[-1] - 1, row["returns"], rtol=0, atol=1e-10)
                fixed_values[period, row["signal"]] = values
                if signal >= 21:
                    historical_fixed_values[period, row["signal"]] = holder_values(
                        opening, dates, actions, signal - 20, signal
                    )
        for amount, scope in window["capitals"].items():
            for fee, phases in scope["paths"].items():
                for modes in phases:
                    for mode, book in modes.items():
                        for day, original in book["trigger_targets"].items():
                            target = book["targets"][day]
                            if len(original) != 2 or target == original:
                                continue
                            i = indices[day]
                            cols = [symbols.index(symbol) for symbol in original]
                            sample = returns[i - 19:i + 1, cols]
                            assert i >= 21 and sample.shape == (20, 2) and np.isfinite(sample).all()
                            observed_down = downside(sample)
                            observed_vol = sample.std(axis=0)
                            assert (observed_down > 0).all()
                            gross = sum(original.values())
                            p = np.asarray([target[symbol] for symbol in original])
                            valid_volatility = (observed_vol > 0).all()
                            o = (gross * observed_vol[::-1] / observed_vol.sum() if valid_volatility
                                 else np.asarray(list(original.values())))
                            np.testing.assert_allclose(p, gross * observed_down[::-1] / observed_down.sum(),
                                                       rtol=0, atol=1e-12)
                            reversal = valid_volatility and (
                                (observed_down[0] - observed_down[1]) * (observed_vol[0] - observed_vol[1]) < 0
                            )
                            expected_down_difference = downside(sample @ p) - downside(sample @ o)
                            for period, (first, last) in bounds.items():
                                if first <= day <= last:
                                    known = fixed_values.get((period, day))
                                    future = past_held = None
                                    if known is not None:
                                        future = realized_changes(known[:, cols], p, o)
                                        historical = historical_fixed_values[period, day]
                                        _, past_held, _ = realized_changes(historical[:, cols], p, o)
                                    groups[period, amount, fee, mode].append(
                                        (reversal, expected_down_difference, future, past_held)
                                    )

    output = []
    for (period, amount, fee, mode), rows in sorted(groups.items()):
        paired = [(past, tuple(map(float, outcome))) for _, past, outcome, _ in rows if outcome is not None]
        observed = [outcome for _, outcome in paired]
        output.append(dict(period=period, capital=amount, fee=fee, mode=mode, signals=len(rows),
                           opposite_low_risk=int(sum(row[0] for row in rows)),
                           median_downside_estimate_diff=float(median(row[1] for row in rows)),
                           lower_downside_estimate=int(sum(row[1] < 0 for row in rows)),
                           future_observations=len(observed),
                           lower_past_downside_matched=int(sum(past < -1e-12 for past, _ in paired)),
                           lower_past_same_holding_matched=int(sum(row[3] is not None and row[3] < -1e-12
                                                                  for row in rows)),
                           lower_past_and_future_downside=int(sum(past < -1e-12 and outcome[1] < -1e-12
                                                                  for past, outcome in paired)),
                           mean_future_gross_diff=mean(row[0] for row in observed) if observed else None,
                           median_future_downside_diff=median(row[1] for row in observed) if observed else None,
                           median_future_drawdown_diff=median(row[2] for row in observed) if observed else None,
                           lower_future_downside=sum(row[1] < -1e-12 for row in observed),
                           lower_future_drawdown=sum(row[2] < -1e-12 for row in observed)))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(risk.audit.ab.read(args.result)), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
