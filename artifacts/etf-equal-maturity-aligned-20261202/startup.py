"""Compare target, fill and account-state differences caused by maturity alignment."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
P = HERE.parent / "etf-selected-pair-downside-20261202"
spec = importlib.util.spec_from_file_location("pinned_share_reconstruction", P / "verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
ab = audit.ab
EPSILON = 1e-12
FIRST_MATURE = 21


def same_target(left, right):
    if left is None or right is None:
        return left is right
    return left.keys() == right.keys() and all(abs(left[symbol] - right[symbol]) < EPSILON for symbol in left)


def first_target_difference(left, right):
    return next((day for day in sorted(left.keys() | right.keys())
                 if not same_target(left.get(day), right.get(day))), None)


def by_date(trades):
    result = defaultdict(list)
    for order in trades:
        result[order[0]].append(order)
    return {day: sorted(orders) for day, orders in result.items()}


def first_fill_difference(left, right):
    return next((day for day in sorted(left.keys() | right.keys())
                 if left.get(day, ()) != right.get(day, ())), None)


def before_date(fills, day):
    return [row for row in fills if row[0] <= day]


def portfolio_at(book, values, i):
    return dict(nav_cents=book["nav"][i], shares=values[i], peak_nav_cents=max(book["nav"][:i + 1]))


def annotate(book, immediate, original, dates, marks, fee, phase, risk, symbols):
    index = {day: i for i, day in enumerate(dates)}
    first_schedule = next(i for i in range(phase, len(dates) - 1, 20) if i >= FIRST_MATURE)
    symbol_index = {symbol: j for j, symbol in enumerate(symbols)}
    first_eligible = next((
        day for day, weights in book["trigger_targets"].items()
        if index[day] >= FIRST_MATURE and len(weights) == 2 and
        all(weight > 0 and risk[index[day]][symbol_index[symbol]] is not None and
            risk[index[day]][symbol_index[symbol]] > 0 for symbol, weight in weights.items())
    ), None)
    check_day = first_eligible if first_eligible else dates[-1]
    check_index = index[check_day]
    assert list(book["trigger_targets"]) == sorted(book["trigger_targets"])
    assert first_eligible is None or index[first_eligible] >= first_schedule
    assert book["nav"][:check_index + 1] == original["nav"][:check_index + 1]
    assert before_date(book["fills"], check_day) == before_date(original["fills"], check_day)
    assert all(same_target(book["targets"].get(day), original["targets"].get(day)) for day in
               set(book["targets"]) | set(original["targets"]) if day < check_day)

    qty, _ = ab.shares_and_fills(book, dates, marks["opening"], fee)
    qty_d, _ = ab.shares_and_fills(immediate, dates, marks["opening"], fee)
    fills_d, fills, fills_a = [by_date(path["fills"]) for path in (immediate, book, original)]
    first_aligned_change = first_target_difference(book["targets"], original["targets"])
    first_aligned_fill = first_fill_difference(fills, fills_a)
    if first_aligned_change is not None:
        assert first_eligible is not None and first_eligible <= first_aligned_change
    if first_aligned_fill is not None:
        assert first_aligned_change is not None and first_aligned_change < first_aligned_fill
    before_same = sorted(before_date(book["fills"], check_day)) == sorted(before_date(immediate["fills"], check_day))
    snapshot_indices = {"first_joint_eligibility": check_index}
    snapshot_indices.update({
        day: i for i, day in enumerate(dates) if i == len(dates) - 1 or dates[i + 1][:4] != day[:4]
    })
    states = {}
    for label, i in snapshot_indices.items():
        states[label] = dict(day=dates[i], aligned=portfolio_at(book, qty, i), immediate=portfolio_at(immediate, qty_d, i))
    return dict(
        first_mature_schedule=dates[first_schedule], first_eligible_target=first_eligible,
        first_transformed_target=first_aligned_change, first_fill_diff_vs_A=first_aligned_fill,
        first_target_diff_vs_D=first_target_difference(book["targets"], immediate["targets"]),
        first_fill_diff_vs_D=first_fill_difference(fills, fills_d),
        prefix_fills_same_as_D=before_same, prefix_nav_same_as_D=book["nav"][:check_index + 1] ==
        immediate["nav"][:check_index + 1],
        all_fills_same_as_D=fills == fills_d, all_nav_same_as_D=book["nav"] == immediate["nav"],
        same_journal_row_order_as_D=book["fills"] == immediate["fills"],
        snapshots=states,
    )


def evaluate(path):
    launch_path = audit.inverse.LAUNCH / "results.json"
    result, launch, quotes = (ab.read(file) for file in (path, launch_path, ab.HOLDINGS))
    assert ab.digest(launch_path) == result["archives_sha256"]["launch"]
    assert result["frozen_manifest"] == launch["frozen_manifest"] == quotes["frozen_manifest"]
    windows = {}
    for name, window in result["windows"].items():
        source, marks = launch["windows"][name], quotes["windows"][name]
        dates, symbols = window["dates"], window["symbols"]
        assert dates == source["dates"] == marks["dates"] and dates[-1] <= "2022-12-30"
        assert symbols == source["symbols"] == marks["symbols"]
        windows[name] = {}
        for amount, group in window["capitals"].items():
            old = source["capitals"][amount]["paths"]
            windows[name][amount] = {
                fee: [
                    annotate(book, previous["after_gate_equal"], previous["original"], dates, marks,
                             fee, phase, window["volatility"], symbols)
                    for phase, (book, previous) in enumerate(zip(paths, old[fee], strict=True))
                ]
                for fee, paths in group["paths"].items()
            }
    return dict(windows=windows, input_sha256={"Dm": ab.digest(path), "D": ab.digest(launch_path),
                                              "marks": ab.digest(ab.HOLDINGS)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    result = evaluate(opts.result)
    with opts.out.open("x") as output:
        json.dump(result, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")
