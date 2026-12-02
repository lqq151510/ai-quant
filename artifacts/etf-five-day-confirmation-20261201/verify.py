"""Independently verify five-day confirmation and its unchanged share-ledger mechanics."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "etf-third-buffer-ab-20261201"
spec = importlib.util.spec_from_file_location("independent_ab_audit", BASELINE / "verify.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
SYMBOLS = ab.SYMBOLS
SESSIONS = 5
LOOKBACK_FIELDS = {"date", "incumbent", "challenger", "gap", "eligible"}


def historical_score(smooth, holding_weights):
    """Recreate asset logits with today's holdings, independently of past cash and drawdown."""
    signal = np.asarray(smooth, dtype=np.float32)
    held = holding_weights > 1e-3
    inertia = held & (signal >= np.median(signal))
    active = (signal >= sorted(signal)[-2]) | inertia
    logits = np.where(active, signal * 2.5 + 1.5 + np.where(inertia, 1.35, 0.0), -4.5).astype(np.float32)
    return 0.60 * smooth + 0.40 * np.tanh(np.clip(logits.astype(float), -10, 10)) + 0.35 * held


def pair_row(scores, held, date):
    rank = ab.prior.descending(scores)
    incumbent = rank[2]
    challenger = next((j for j in rank if held[j] <= 1e-3), None)
    if held[incumbent] <= 1e-3 or challenger is None:
        return dict(date=date, incumbent=None, challenger=None, gap=None, eligible=False)
    gap = float(scores[challenger] - scores[incumbent])
    return dict(date=date, incumbent=SYMBOLS[incumbent], challenger=SYMBOLS[challenger], gap=gap,
                eligible=gap >= ab.LIMIT)


def trailing_rows(dates_through_today, signals_through_today, held):
    return [pair_row(historical_score(smooth, held), held, date) for date, smooth in
            zip(dates_through_today[-SESSIONS:], signals_through_today[-SESSIONS:], strict=True)]


def is_confirmed(rows):
    pairs = {(row["incumbent"], row["challenger"]) for row in rows}
    return len(rows) == SESSIONS and len(pairs) == 1 and all(row["eligible"] for row in rows)


def check_trailing(observed, expected):
    assert len(observed) == len(expected)
    for actual, verified in zip(observed, expected, strict=True):
        assert actual.keys() == LOOKBACK_FIELDS
        for field in LOOKBACK_FIELDS - {"gap"}:
            assert actual[field] == verified[field], (actual, verified)
        if verified["gap"] is None:
            assert actual["gap"] is None
        else:
            ab.prior.same(actual["gap"], verified["gap"])


def check_warmup(book, original, dates, activation):
    initial = next(i for i, row in enumerate(book["events"]) if row["date"] >= activation)
    rows, old_rows = book["events"][:initial], original["events"][:initial]
    for row, old_row in zip(rows, old_rows, strict=True):
        assert all(row[key] == old_row[key] for key in old_row)
    first_decision = book["events"][initial]["date"]
    assert first_decision == original["events"][initial]["date"]
    end = dates.index(first_decision) + 1
    assert book["nav"][:end] == original["nav"][:end]
    assert [fill for fill in book["fills"] if fill[0] <= first_decision] == [
        fill for fill in original["fills"] if fill[0] <= first_decision
    ]
    assert {d: target for d, target in book["targets"].items() if d < first_decision} == {
        d: target for d, target in original["targets"].items() if d < first_decision
    }


def check_path(book, dates, phase, activation, fee, forecast, prices):
    scheduled = list(range(phase, len(dates) - 1, 20))
    events = book["events"]
    assert [row["date"] for row in events] == [dates[i] for i in scheduled]
    assert len(book["nav"]) == len(dates) and all(type(x) is int and x > 0 for x in book["nav"])
    quantity, fills = ab.shares_and_fills(book, dates, prices["opening"], fee)
    peaks = np.maximum.accumulate([ab.CAPITAL_CENTS, *book["nav"]])[1:]
    smooth, volatility, caps = forecast
    seen_targets = set()
    audits = dict(decisions=len(events), active=0, lookback_rows=0, confirmed=0, immediate_changes=0,
                  live_changes=0, reconstructed_days=len(dates), fills=len(book["fills"]))
    for i, event in zip(scheduled, events, strict=True):
        date, next_day = dates[i:i + 2]
        assert event["next_open"] == next_day and event["next_quantity"] == quantity[i + 1]
        active = date >= activation
        assert event["active"] is active
        held = np.asarray([ab.prior.money_cents(p * q) / book["nav"][i]
                           for p, q in zip(prices["closing"][i], quantity[i], strict=True)])
        ab.prior.same(event["held_weights"], held)
        drawdown = 1 - book["nav"][i] / peaks[i]
        _, _, logits, _, scores, _, _, _, _, _, original_proposal = ab.prior.rebuild_proposal(
            smooth[i], volatility[i], drawdown, held, caps[i]
        )
        ab.prior.same(event["scores"], scores)
        ab.prior.same(historical_score(smooth[i], held), scores)
        original, _ = ab.select(scores, held, False)
        immediate, _ = ab.select(scores, held, active)
        assert event["original_selected"] == [SYMBOLS[j] for j in original]
        if active:
            assert event["immediate_selected"] == [SYMBOLS[j] for j in immediate]
            # Independent rebuild sees no data after the current close, even though the archive is longer.
            expected = trailing_rows(dates[:i + 1], smooth[:i + 1], held)
            check_trailing(event["lookback"], expected)
            confirmed = is_confirmed(expected)
            assert event["confirmed"] is confirmed
        else:
            assert {"immediate_selected", "lookback", "confirmed"}.isdisjoint(event)
            expected, confirmed = [], False
        selected = immediate if confirmed else original
        assert event["selected"] == [SYMBOLS[j] for j in selected]
        audits["active"] += active
        audits["lookback_rows"] += len(expected)
        audits["confirmed"] += confirmed
        audits["immediate_changes"] += immediate != original
        audits["live_changes"] += selected != original

        target = ab.expected_target(logits, original_proposal, selected, held, caps[i])
        sent = book["targets"].get(date)
        if target is None:
            assert date not in book["targets"] and not fills.get(next_day)
        else:
            seen_targets.add(date)
            assert target.keys() == sent.keys()
            ab.prior.same(list(sent.values()), [target[symbol] for symbol in sent])
        if fills.get(next_day):
            assert all(record[2] != "buy" or (sent is not None and record[1] in sent) for record in fills[next_day])
    assert seen_targets == set(book["targets"])
    assert set(fills) <= {event["next_open"] for event in events if event["date"] in seen_targets}
    return audits


def check_periods(periods, dates, phase, fee, book, baseline, prior_paths, bounds):
    for period, period_bounds in bounds.items():
        old_cell = baseline[period][phase][fee]
        cell = periods[period][phase][fee]
        actual = {arm: ab.metrics(path, dates, period_bounds) for arm, path in (prior_paths | {"confirmed": book}).items()}
        for arm in ("original", "challenger"):
            assert cell[arm] == old_cell[arm]
            actual[f"delta_vs_{arm}"] = {key: actual["confirmed"][key] - before for key, before in actual[arm].items()}
        for arm, group in actual.items():
            for key, value in group.items():
                ab.prior.same(cell[arm][key], float(value))


def check_summary(periods, summaries):
    assert set(periods) == set(summaries)
    for period, phases in periods.items():
        assert len(phases) == 20
        for arm in ("original", "challenger"):
            field = f"delta_vs_{arm}"
            summary = summaries[period][f"vs_{arm}"]
            wins = []
            for phase, case in enumerate(phases):
                if all(cell[field]["return"] > 0 and cell[field]["drawdown"] <= 0 for cell in case.values()):
                    wins.append(phase)
            assert summary["joint"] == wins
            for fee, stats in summary["by_fee"].items():
                data = [row[fee] for row in phases]
                for metric in data[0][field]:
                    deltas = [row[field][metric] for row in data]
                    ab.prior.same(stats["median"][metric], median(deltas))
                    ab.prior.same(stats["range"][metric], [min(deltas), max(deltas)])
                assert stats["higher_return"] == sum(row[field]["return"] > 0 for row in data)
                assert stats["no_deeper_drawdown"] == sum(row[field]["drawdown"] <= 0 for row in data)
                assert stats["higher_turnover"] == sum(row[field]["turnover"] > 0 for row in data)
                assert stats["buy_510300_totals"] == {key: sum(row[arm_key]["buy_510300"] for row in data)
                                                      for key, arm_key in (("original", arm), ("challenger", "confirmed"))}


def verify(path):
    baseline_path = BASELINE / "results.json"
    result = ab.read(path)
    assert result["baseline_sha256"] == ab.digest(baseline_path)
    baseline = ab.read(baseline_path)
    holdings, traces = ab.read(ab.HOLDINGS), ab.read(ab.HELD_TRACE / "results.json")
    assert result["script_sha256"] == ab.digest(HERE / "replay.py")
    assert result["protocol_sha256"] == ab.digest(HERE / "protocol.md")
    assert result["confirmation_days"] == SESSIONS
    assert result["frozen_manifest"] == baseline["frozen_manifest"] == holdings["frozen_manifest"] == traces["frozen_manifest"]
    count = {key: 0 for key in ("paths", "decisions", "active", "lookback_rows", "confirmed", "immediate_changes",
                               "live_changes", "reconstructed_days", "fills", "metric_cells")}
    assert set(result["windows"]) == set(baseline["windows"])
    for name, window in result["windows"].items():
        previous, traced, prices = baseline["windows"][name], traces["windows"][name], holdings["windows"][name]
        dates = window["dates"]
        assert dates == previous["dates"] == traced["dates"] == prices["dates"] == sorted(set(dates))
        assert dates[-1] <= ab.prior.CUTOFF and tuple(window["symbols"]) == SYMBOLS
        assert window["forecast_sha256"] == ab.digest(ab.prior.FORECASTS[name])
        activation, bounds = ab.PROTOCOL[name]
        inputs = ab.prior.forecast(name, dates, traced["daily"])
        assert set(window["paths"]) == ab.prior.FEES and set(window["periods"]) == set(bounds)
        for fee, phases in window["paths"].items():
            assert len(phases) == 20
            for phase, book in enumerate(phases):
                prior_paths = previous["paths"][fee][phase]
                check_warmup(book, prior_paths["original"], dates, activation)
                observed = check_path(book, dates, phase, activation, fee, inputs, prices)
                check_periods(window["periods"], dates, phase, fee, book, previous["periods"], prior_paths, bounds)
                for key, value in observed.items():
                    count[key] += value
                count["paths"] += 1
                count["metric_cells"] += len(bounds)
        check_summary(window["periods"], window["summary"])
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
