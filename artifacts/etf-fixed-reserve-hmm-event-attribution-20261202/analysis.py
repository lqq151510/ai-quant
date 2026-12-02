"""Summarize the isolated one-order fixed-reserve experiment."""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
HORIZONS = ("fixed20", "next_approval")
FEES = ("normal", "double_friction")
ARMS = ("C", "H")
STATES = {0: "bull", 1: "oscillation", 2: "crisis"}
SINGLE_FEE_GROUPS = ("state", "fee", "period", "mode")
DUAL_FEE_GROUPS = ("state", "period", "mode")
DELTA_FIELDS = ("net", "drawdown", "turnover", "price", "dividend", "commission", "slippage")


def average(values):
    values = list(values)
    return sum(values, Fraction()) / len(values) if values else None


def ppts(value):
    return None if value is None else float(value * 100)


def group_keys(state, fee, period, mode):
    # Include pooled, range-only, and range-by-start results.
    yield state, fee, "all", "all"
    yield state, fee, period, "all"
    yield state, fee, period, mode


def observations(rows, horizon, components):
    for row in rows:
        endpoint = row["horizons"][horizon]
        base = dict(state=STATES[int(row["state_id"])], fee=row["fee"], mode=row["mode"],
                    period=row["analysis_period"], scope=row["period"], region=row["region"],
                    capital=row["total_capital"], phase=row["phase"], signal=row["signal"],
                    entry=row["open"], end=None, sessions=None)
        if endpoint is None:
            yield base
            continue
        base.update(end=endpoint["end_date"], sessions=endpoint["sessions"])
        original_nav = row["opening"]["nav_cents"]
        assert original_nav > 0 and base["entry"] < base["end"] <= "2022-12-30"
        if horizon == "fixed20":
            assert base["sessions"] == 20

        def calculate(arm):
            pnl_by_component = {part: sum(asset[part] for asset in arm["pnl_cents"].values())
                                for part in components}
            net = Fraction(arm["nav_cents"] - original_nav, original_nav)
            assert Fraction(*arm["net_return_fraction"]) == net
            assert sum(pnl_by_component.values()) == arm["nav_cents"] - original_nav
            return dict(net=net, drawdown=Fraction(*arm["max_drawdown_fraction"]),
                        turnover=Fraction(arm["turnover_cents"], original_nav),
                        buy_510300=arm["buy_510300"],
                        **{part: Fraction(amount, original_nav) for part, amount in pnl_by_component.items()})

        arms = {arm: calculate(endpoint["arms"][arm]) for arm in ARMS}
        base["arms"] = arms
        base["delta"] = {metric: arms["H"][metric] - arms["C"][metric] for metric in DELTA_FIELDS}
        assert base["delta"]["net"] == sum(base["delta"][part] for part in components)
        yield base


def date_summary(complete):
    by_date = defaultdict(list)
    for row in complete:
        by_date[row["signal"]].append(row)
    dates = []
    intervals = set()
    for label, rows in sorted(by_date.items()):
        # Secondary endpoints may differ among lanes on exactly the same signal date.
        intervals.update((row["entry"], row["end"]) for row in rows)
        dates.append(dict(signal=label, observations=len(rows),
                          **{metric + "_pp": ppts(average(row["delta"][metric] for row in rows))
                             for metric in DELTA_FIELDS}))
    last_end = ""
    disjoint = 0
    for entry, end in sorted(intervals, key=lambda interval: (interval[1], interval[0])):
        if entry > last_end:
            disjoint += 1
            last_end = end
    connected = 0
    last_end = ""
    for entry, end in sorted(intervals):
        if entry > last_end:
            connected += 1
        last_end = max(end, last_end)
    return dates, disjoint, connected


def summarize_group(key, rows):
    assert len({lane_key(row) for row in rows}) == len(rows)
    complete = [row for row in rows if row["end"] is not None]
    dates, disjoint, connected = date_summary(complete)
    sessions = [row["sessions"] for row in complete]
    result = dict(zip(SINGLE_FEE_GROUPS, key, strict=True))
    result.update(events=len(rows), complete=len(complete), censored=len(rows) - len(complete),
                  event_dates=len({row["signal"] for row in rows}), complete_dates=len(dates),
                  mutually_disjoint_windows=disjoint, overlap_components=connected,
                  min_sessions=min(sessions) if sessions else None,
                  median_sessions=median(sessions) if sessions else None,
                  max_sessions=max(sessions) if sessions else None)
    dates_delta = defaultdict(list)
    for row in complete:
        dates_delta[row["signal"]].append(row["delta"])
    for metric in DELTA_FIELDS:
        deltas = [row["delta"][metric] for row in complete]
        result[metric + "_event_mean_pp"] = ppts(average(deltas))
        result[metric + "_event_median_pp"] = ppts(median(deltas)) if deltas else None
        result[metric + "_date_mean_pp"] = ppts(average(
            average(delta[metric] for delta in metrics) for metrics in dates_delta.values()))
    for arm in ARMS:
        result[arm + "_buy_510300_count"] = sum(row["arms"][arm]["buy_510300"] for row in complete)
        for metric in ("net", "drawdown", "turnover"):
            result[arm + "_" + metric + "_mean_pp"] = ppts(
                average(row["arms"][arm][metric] for row in complete))
    result.update(
        net_improved=sum(row["delta"]["net"] > 0 for row in complete),
        drawdown_improved=sum(row["delta"]["drawdown"] < 0 for row in complete),
        both_improved=sum(row["delta"]["net"] > 0 and row["delta"]["drawdown"] < 0
                          for row in complete),
        return_up_drawdown_no_worse=sum(row["delta"]["net"] > 0 and row["delta"]["drawdown"] <= 0
                                        for row in complete),
        identical_net_and_drawdown=sum(row["delta"]["net"] == row["delta"]["drawdown"] == 0
                                       for row in complete),
    )
    return result, dates


def lane_key(row):
    return tuple(row[field] for field in ("region", "mode", "scope", "capital", "phase", "signal"))


def paired_counts(rows):
    cases = defaultdict(dict)
    for row in rows:
        cell = cases[lane_key(row)]
        assert row["fee"] not in cell
        cell[row["fee"]] = row
    counts = defaultdict(lambda: defaultdict(int))
    dates = defaultdict(set)
    for cell in cases.values():
        label = next(iter(cell.values()))
        for state, _, period, mode in group_keys(label["state"], None, label["period"], label["mode"]):
            key = (state, period, mode)
            count = counts[key]
            count["opportunities"] += 1
            complete = [row for row in cell.values() if row["end"] is not None]
            if len(complete) < 2:
                count["one_or_both_incomplete_or_missing"] += 1
                continue
            first, second = (cell[fee] for fee in FEES)
            assert (first["state"], first["entry"]) == (second["state"], second["entry"])
            if first["end"] != second["end"]:
                count["mismatched_end"] += 1
                continue
            count["paired_complete"] += 1
            dates[key].add(label["signal"])
            count["net_improved_both_fees"] += all(row["delta"]["net"] > 0 for row in complete)
            count["drawdown_improved_both_fees"] += all(row["delta"]["drawdown"] < 0 for row in complete)
            count["net_improved_and_drawdown_no_worse_both_fees"] += all(
                row["delta"]["net"] > 0 and row["delta"]["drawdown"] <= 0 for row in complete)
    fields = ("opportunities", "one_or_both_incomplete_or_missing", "mismatched_end", "paired_complete",
              "net_improved_both_fees", "drawdown_improved_both_fees",
              "net_improved_and_drawdown_no_worse_both_fees")
    return [dict(zip(DUAL_FEE_GROUPS, key, strict=True), complete_dates=len(dates[key]),
                 **{field: count[field] for field in fields}) for key, count in sorted(counts.items())]


def summarize(rows, horizon, components):
    normalized = list(observations(rows, horizon, components))
    groups = defaultdict(list)
    for row in normalized:
        for key in group_keys(row["state"], row["fee"], row["period"], row["mode"]):
            groups[key].append(row)
    summary, daily = [], []
    for key, examples in sorted(groups.items()):
        stats, dates = summarize_group(key, examples)
        summary.append(stats)
        daily.extend(dict(zip(SINGLE_FEE_GROUPS, key, strict=True), **day) for day in dates)
    return dict(groups=summary, dates=daily, paired=paired_counts(normalized))


def write_csv(destination, rows):
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=HERE / "events.json")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    raw = args.events.read_bytes()
    input_data = json.loads(raw)
    assert input_data["cutoff"] == "2022-12-30"
    assert set(input_data["components"]) == {"price", "dividend", "commission", "slippage"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "cutoff": input_data["cutoff"],
        "events_sha256": sha256(raw).hexdigest(),
        "horizons": {
            horizon: summarize(input_data["rows"], horizon, input_data["components"])
            for horizon in HORIZONS
        },
    }
    (args.output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    write_csv(args.output_dir / "comparison.csv", [
        dict(horizon=horizon, **row)
        for horizon, result in results["horizons"].items() for row in result["groups"]
    ])


if __name__ == "__main__":
    main()
