"""Independently check the frozen ETF weight variants and share books."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from statistics import median

import duckdb
import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("independent_ledger_audit", HERE.parent / "etf-2022-inherited-state-20261201" / "verify.py")
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)
ab = ledger.ab
SYMBOLS = ab.SYMBOLS
ARMS = ("sent_equal", "proposal_equal")


def actions_in_window(dates):
    with duckdb.connect() as database:
        rows = database.execute(
            """
            SELECT symbol, CAST(record_date AS DATE), CAST(ex_date AS DATE), CAST(pay_date AS DATE),
                   cash_per_share, share_multiplier
            FROM read_parquet(?)
            WHERE CAST(ex_date AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
            ORDER BY ex_date, symbol
            """,
            [str(ledger.ACTIONS), dates[0], dates[-1]],
        ).fetchall()
    actions = defaultdict(list)
    for symbol, record, ex, pay, distribution, multiplier in rows:
        assert symbol in SYMBOLS and record < ex and (pay is None or pay >= ex)
        if multiplier != 1:
            assert (symbol, ex.isoformat(), multiplier) == ("510500", ab.SPLIT_DAY, 1.1454)
        actions[ex.isoformat()].append((SYMBOLS.index(symbol), record.isoformat(),
                                       pay.isoformat() if pay else None, distribution, multiplier))
    return actions


def verify_prewarm(original, alternative, dates, start):
    cut = dates.index(start)
    assert original["nav"][:cut + 1] == alternative["nav"][:cut + 1]
    for name in ("fills", "targets"):
        if name == "fills":
            assert [item for item in original[name] if item[0] <= start] == [
                item for item in alternative[name] if item[0] <= start
            ]
        else:
            assert {day: target for day, target in original[name].items() if day < start} == {
                day: target for day, target in alternative[name].items() if day < start
            }


def verify_sent_equal(original, candidate, activation):
    assert original.keys() == candidate.keys()
    changes = 0
    for day, target in original.items():
        weights = candidate[day]
        assert weights.keys() == target.keys()
        if day < activation or not target:
            assert weights == target
        else:
            allocation = sum(target.values()) / len(target)
            assert len(weights) <= 2 and all(weight > 0 for weight in weights.values())
            ab.prior.same(list(weights.values()), [allocation] * len(target))
            changes += weights != target
    return changes


def verify_proposals(book, dates, phase, activation, states, forecast):
    schedule = range(phase, len(dates) - 1, 20)
    assert [row["date"] for row in book["events"]] == [dates[i] for i in schedule]
    peaks = np.maximum.accumulate([ab.CAPITAL_CENTS, *book["nav"]])[1:]
    smooth, vol, cap = forecast
    changed, target_days = 0, set()
    for i, row in zip(schedule, book["events"], strict=True):
        day, next_day = dates[i:i + 2]
        active = day >= activation
        assert row["active"] is active
        assert row["next_open"] == next_day and row["next_quantity"] == states[i + 1]["shares"]
        held = np.asarray(states[i]["values"]) / states[i]["nav"]
        drawdown = 1 - states[i]["nav"] / peaks[i]
        _, _, _, _, score, _, _, _, _, _, ordinary = ab.prior.rebuild_proposal(smooth[i], vol[i], drawdown, held, cap[i])
        ab.prior.same(row["scores"], score)
        ab.prior.same(row["held_weights"], held)
        ab.prior.same(row["ordinary_proposal"], ordinary)
        selected, _ = ab.select(score, held, False)
        names = [SYMBOLS[j] for j in selected]
        assert row["selected"] == row["original_selected"] == names
        proposal = ordinary
        if active:
            proposal = np.zeros(len(SYMBOLS))
            proposal[selected] = ordinary.sum() / len(selected)
            assert np.array_equal(proposal > 0, ordinary > 0)
            changed += not np.array_equal(proposal, ordinary)
        ab.prior.same(row["proposal"], proposal)
        output, trade, _, _ = ab.prior.apply_band(proposal, held, cap[i])
        if trade:
            expected = {s: float(weight) for s, weight in zip(SYMBOLS, output, strict=True) if weight > 1e-4}
            target = book["targets"][day]
            assert target.keys() == expected.keys()
            ab.prior.same(list(target.values()), [expected[s] for s in target])
            target_days.add(day)
        else:
            assert day not in book["targets"]
    assert set(book["targets"]) == target_days
    return changed


def verify_metrics(window, archive, paths, dates, bounds, phase, fee):
    for period, limits in bounds.items():
        saved = window["periods"][period][phase][fee]
        assert saved["original"] == archive["periods"][period][phase][fee]["original"]
        actual = {arm: ab.metrics(book, dates, limits) for arm, book in paths.items()}
        for arm in ARMS:
            actual[f"delta_{arm}"] = {key: value - actual["original"][key] for key, value in actual[arm].items()}
        for arm, values in actual.items():
            for key, value in values.items():
                ab.prior.same(saved[arm][key], float(value))


def verify_summary(window):
    for period, phases in window["periods"].items():
        for arm in ARMS:
            delta_key = f"delta_{arm}"
            summary = window["summary"][period][arm]
            assert summary["joint"] == [i for i, fees in enumerate(phases) if all(
                item[delta_key]["return"] > 0 and item[delta_key]["drawdown"] <= 0 for item in fees.values()
            )]
            for fee, stats in summary["by_fee"].items():
                values = [case[fee] for case in phases]
                for key in values[0][delta_key]:
                    deltas = [item[delta_key][key] for item in values]
                    ab.prior.same(stats["median"][key], median(deltas))
                    ab.prior.same(stats["range"][key], [min(deltas), max(deltas)])
                assert stats["higher_return"] == sum(row[delta_key]["return"] > 0 for row in values)
                assert stats["no_deeper_drawdown"] == sum(row[delta_key]["drawdown"] <= 0 for row in values)
                assert stats["higher_turnover"] == sum(row[delta_key]["turnover"] > 0 for row in values)
                assert stats["buy_510300_totals"] == {
                    label: sum(row[key]["buy_510300"] for row in values)
                    for label, key in (("original", "original"), ("challenger", arm))
                }


def verify(path):
    result = ab.read(path)
    baseline, previous, prices = (ab.read(p) for p in (ledger.AB, ab.HELD_TRACE / "results.json", ab.HOLDINGS))
    assert result["archive_sha256"] == ab.digest(ledger.AB)
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert result["frozen_manifest"] == baseline["frozen_manifest"] == previous["frozen_manifest"] == prices["frozen_manifest"]
    assert set(result["windows"]) == set(ab.PROTOCOL)
    totals = dict(books=0, closes=0, proposals=0, changed_proposals=0, equalized_submissions=0, metric_cells=0)
    for name, window in result["windows"].items():
        archived, trace, price = (obj["windows"][name] for obj in (baseline, previous, prices))
        dates = window["dates"]
        assert dates == archived["dates"] == trace["dates"] == price["dates"] == sorted(set(dates))
        assert dates[-1] <= ledger.LAST_DAY and tuple(window["symbols"]) == SYMBOLS
        assert window["forecast_sha256"] == ab.digest(ab.prior.FORECASTS[name])
        activation, bounds = ab.PROTOCOL[name]
        assert set(window["periods"]) == set(bounds) and set(window["paths"]) == ab.prior.FEES
        forecast = ab.prior.forecast(name, dates, trace["daily"])
        actions = actions_in_window(dates)
        for fee, phases in window["paths"].items():
            assert len(phases) == 20
            for phase, paths in enumerate(phases):
                assert set(paths) == {"original", *ARMS}
                original = paths["original"]
                assert original == archived["paths"][fee][phase]["original"]
                first = next(dates[i] for i in range(phase, len(dates) - 1, 20) if dates[i] >= activation)
                for arm, book in paths.items():
                    states, fills = ledger.account_balances(book["nav"], book["fills"], dates, price["opening"],
                                                            price["closing"], actions, fee)
                    on_next_open = {dates[i + 1]: book["targets"][dates[i]] for i in range(phase, len(dates) - 1, 20)
                                    if dates[i] in book["targets"]}
                    assert len(on_next_open) == len(book["targets"]) and set(fills) <= set(on_next_open)
                    assert all(fill[2] != "buy" or fill[1] in on_next_open[day] for day, rows in fills.items() for fill in rows)
                    if arm != "original":
                        verify_prewarm(original, book, dates, first)
                    if arm == "sent_equal":
                        assert not book["events"]
                        totals["equalized_submissions"] += verify_sent_equal(original["targets"], book["targets"], activation)
                    elif arm == "proposal_equal":
                        totals["changed_proposals"] += verify_proposals(book, dates, phase, activation, states, forecast)
                        totals["proposals"] += len(book["events"])
                    totals["books"] += 1
                    totals["closes"] += len(dates)
                verify_metrics(window, archived, paths, dates, bounds, phase, fee)
                totals["metric_cells"] += len(bounds)
        verify_summary(window)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
