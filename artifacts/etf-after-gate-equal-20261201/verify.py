"""Independently rebuild the emission decision on the equal-weight account."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
COMPARISON = ARTIFACTS / "etf-two-selected-weighting-20261201" / "results.json"
INDEPENDENT = ARTIFACTS / "etf-2022-inherited-state-20261201" / "verify.py"
spec = importlib.util.spec_from_file_location("bounded_independent_share_audit", INDEPENDENT)
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)
ab = ledger.ab
trace = ab.prior
OPPONENTS = ("original", "sent_equal", "proposal_equal")
ARM = "after_gate_equal"
FIELDS = ("return", "drawdown", "turnover", "buy_510300", "fills")


def check_target(expected, observed):
    assert observed is not None and expected.keys() == observed.keys()
    trace.same(list(observed.values()), [expected[symbol] for symbol in observed])


def check_prefix(path, original, dates, first):
    assert path["nav"][:first + 1] == original["nav"][:first + 1]
    before = dates[first]
    assert [fill for fill in path["fills"] if fill[0] <= before] == [
        fill for fill in original["fills"] if fill[0] <= before
    ]
    assert {date: weights for date, weights in path["targets"].items() if date < before} == {
        date: weights for date, weights in original["targets"].items() if date < before
    }


def check_decisions(path, original, dates, phase, start, fee, forecast, prices, actions):
    snapshots, fills = ledger.account_balances(path["nav"], path["fills"], dates, prices["opening"],
                                               prices["closing"], actions, fee)
    indices = list(range(phase, len(dates) - 1, 20))
    assert [dates[i] for i in indices] == [row["date"] for row in original["events"]]
    first = next(i for i in indices if dates[i] >= start)
    check_prefix(path, original, dates, first)
    targets, raw_targets = path["targets"], path["trigger_targets"]
    assert targets.keys() == raw_targets.keys()
    peaks = np.maximum.accumulate([ab.CAPITAL_CENTS, *path["nav"]])[1:]
    smooth, vol, caps = forecast
    seen, rescaled = set(), 0

    for i in indices:
        date, next_open = dates[i:i + 2]
        mark = snapshots[i]
        weights = np.asarray(mark["values"], dtype=float) / mark["nav"]
        drawdown = 1 - mark["nav"] / peaks[i]
        *_, proposal = trace.rebuild_proposal(smooth[i], vol[i], drawdown, weights, caps[i])
        gate_weights, trade, _, _ = trace.apply_band(proposal, weights, caps[i])
        if not trade:
            assert date not in targets and next_open not in fills
            continue

        seen.add(date)
        raw = {symbol: float(weight) for symbol, weight in zip(ab.SYMBOLS, gate_weights, strict=True)
               if weight > 1e-4}
        check_target(raw, raw_targets.get(date))
        total = sum(raw.values())
        if date >= start and raw:
            count = len(raw)
            assert count <= 2
            expected = {symbol: total / count for symbol in raw}
            rescaled += max(raw.values()) - min(raw.values()) > 2e-12
        else:
            expected = raw
        emitted = targets.get(date)
        check_target(expected, emitted)
        trace.same(sum(emitted.values()), total)
        assert all(fill[2] != "buy" or fill[1] in emitted for fill in fills.get(next_open, ()))

    assert seen == set(targets)
    assert set(fills) <= {dates[i + 1] for i in indices if dates[i] in seen}
    return dict(decisions=len(indices), emitted_targets=len(seen), changed_weight_targets=int(rescaled),
                daily_balances=len(snapshots), fills=len(path["fills"]))


def check_summary(saved, rows, opponent):
    fee_summary = saved["by_fee"]
    for fee, summary in fee_summary.items():
        deltas = [row[fee][f"delta_{opponent}"] for row in rows]
        for field in FIELDS:
            values = [delta[field] for delta in deltas]
            trace.same(summary["median"][field], float(median(values)))
            trace.same(summary["range"][field], [float(min(values)), float(max(values))])
        assert summary["higher_return"] == sum(delta["return"] > 0 for delta in deltas)
        assert summary["no_deeper_drawdown"] == sum(delta["drawdown"] <= 0 for delta in deltas)
        assert summary["higher_turnover"] == sum(delta["turnover"] > 0 for delta in deltas)
        assert summary["buy_510300_totals"] == {
            "original": sum(row[fee][opponent]["buy_510300"] for row in rows),
            "challenger": sum(row[fee][ARM]["buy_510300"] for row in rows),
        }
    assert saved["joint"] == [phase for phase, row in enumerate(rows) if all(
        row[fee][f"delta_{opponent}"]["return"] > 0 and row[fee][f"delta_{opponent}"]["drawdown"] <= 0
        for fee in trace.FEES
    )]


def verify(path):
    result, archived = ab.read(path), ab.read(COMPARISON)
    traced, holdings = ab.read(ab.HELD_TRACE / "results.json"), ab.read(ab.HOLDINGS)
    assert result["comparison_sha256"] == ab.digest(COMPARISON)
    assert archived["script_sha256"] == ab.digest(COMPARISON.with_name("replay.py"))
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert result["frozen_manifest"] == archived["frozen_manifest"] == traced["frozen_manifest"] == holdings["frozen_manifest"]
    assert set(result["windows"]) == set(ab.PROTOCOL)
    audits = dict(paths=0, decisions=0, emitted_targets=0, changed_weight_targets=0, daily_balances=0,
                  fills=0, paired_metric_cells=0)

    for name, window in result["windows"].items():
        old, prices = archived["windows"][name], holdings["windows"][name]
        dates = window["dates"]
        assert dates == old["dates"] == prices["dates"] == traced["windows"][name]["dates"] == sorted(set(dates))
        assert dates[-1] <= trace.CUTOFF and tuple(window["symbols"]) == tuple(old["symbols"]) == ab.SYMBOLS
        assert window["forecast_sha256"] == old["forecast_sha256"] == ab.digest(trace.FORECASTS[name])
        start, bounds = ab.PROTOCOL[name]
        forecast = trace.forecast(name, dates, traced["windows"][name]["daily"])
        actions = ledger.load_actions(dates[0])
        independently_computed = {period: [{} for _ in range(20)] for period in bounds}
        assert set(window["periods"]) == set(window["summary"]) == set(bounds)
        assert set(window["paths"]) == trace.FEES
        for fee, routes in window["paths"].items():
            assert len(routes) == 20
            for phase, route in enumerate(routes):
                old_paths = old["paths"][fee][phase]
                counts = check_decisions(route, old_paths["original"], dates, phase, start, fee, forecast, prices, actions)
                for field, count in counts.items():
                    audits[field] += count
                audits["paths"] += 1

                for period, span in bounds.items():
                    old_cell = old["periods"][period][phase][fee]
                    saved = window["periods"][period][phase][fee]
                    actual = {group: ab.metrics(account, dates, span)
                              for group, account in (old_paths | {ARM: route}).items()}
                    for opponent in OPPONENTS:
                        assert saved[opponent] == old_cell[opponent]
                        actual[f"delta_{opponent}"] = {key: actual[ARM][key] - actual[opponent][key] for key in FIELDS}
                    for group, values in actual.items():
                        for key, value in values.items():
                            trace.same(saved[group][key], float(value))
                    independently_computed[period][phase][fee] = actual
                    audits["paired_metric_cells"] += 1

        for period, rows in independently_computed.items():
            assert set(window["summary"][period]) == set(OPPONENTS)
            for opponent in OPPONENTS:
                check_summary(window["summary"][period][opponent], rows, opponent)
    return audits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
