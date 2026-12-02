"""Compare same-target historical risk estimates for original, equal and inverse vol."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
STRESS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("bounded_pair_risk_audit", STRESS / "verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def opening_returns(dates, prices):
    opening = np.asarray(prices["opening"], dtype=float)
    returns = np.full(opening.shape, np.nan)
    actions = audit.weighting.actions_in_window(dates)
    for i in range(2, len(dates)):
        dividend = np.zeros(opening.shape[1])
        entitlement = np.ones(opening.shape[1])
        for k, record, _, cash, multiplier in actions.get(dates[i], ()):
            if record >= dates[i - 1]:
                dividend[k] = cash
                if multiplier != 1:
                    assert dates[i] == audit.ab.SPLIT_DAY and prices["symbols"][k] == "510500"
                    entitlement[k] = float(audit.ab.SPLIT_RATIO)
        returns[i] = (opening[i] * entitlement + dividend) / opening[i - 1] - 1
    return returns


def evaluate(result):
    prices = audit.ab.read(audit.ab.HOLDINGS)["windows"]
    groups = defaultdict(list)
    for name, window in result["windows"].items():
        dates, symbols = window["dates"], window["symbols"]
        assert dates == prices[name]["dates"] and dates[-1] <= audit.trace.CUTOFF
        returns = opening_returns(dates, prices[name])
        day_index = {day: i for i, day in enumerate(dates)}
        _, bounds = audit.ab.PROTOCOL[name]
        for amount, scope in window["capitals"].items():
            for fee, offsets in scope["paths"].items():
                for modes in offsets:
                    for mode, book in modes.items():
                        for day, raw in book["trigger_targets"].items():
                            target = book["targets"][day]
                            if len(raw) != 2 or target == raw:
                                continue
                            i = day_index[day]
                            columns = [symbols.index(symbol) for symbol in raw]
                            observations = returns[i - 19:i + 1, columns]
                            assert i >= 21 and observations.shape == (20, 2) and np.isfinite(observations).all()
                            gross = sum(raw.values())
                            weighted = np.asarray([target[symbol] for symbol in raw])
                            sigmas = observations.std(axis=0)
                            np.testing.assert_allclose(weighted * sigmas, np.repeat(weighted[0] * sigmas[0], 2),
                                                       atol=1e-12, rtol=0)
                            original_risk, equal_risk, inverse_risk = [
                                np.std(observations @ weights) for weights in
                                (list(raw.values()), [gross / 2] * 2, weighted)
                            ]
                            assert inverse_risk <= equal_risk + 1e-12 and equal_risk > 0
                            for period, span in bounds.items():
                                if span[0] <= day <= span[1]:
                                    groups[period, amount, fee, mode].append(
                                        (inverse_risk / equal_risk - 1, inverse_risk < original_risk,
                                         max(weighted) / gross)
                                    )
    return [
        dict(period=period, capital=amount, fee=fee, mode=mode, targets=len(rows),
             median_relative_risk_change_vs_equal=float(median(row[0] for row in rows)),
             lower_estimated_risk_than_original=int(sum(row[1] for row in rows)),
             median_max_share_of_target=float(median(row[2] for row in rows)))
        for (period, amount, fee, mode), rows in sorted(groups.items())
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(audit.ab.read(args.result)), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
