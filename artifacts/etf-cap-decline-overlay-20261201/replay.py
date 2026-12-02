"""Replay urgent reductions on unscheduled closes when the raw HMM cap falls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STRESS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("pinned_cost_stress", STRESS / "replay.py")
stress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress)
prior = stress.prior
ARMS = ("warm", "cold")
CUTOFF = pd.Timestamp("2022-12-30")
EPSILON = 1e-12


def emergency_target(held, gross, prior_cap, cap):
    if prior_cap - cap <= EPSILON or gross <= cap + EPSILON or cap >= 1.0:
        return None
    if cap == 0.0:
        return {}
    return {symbol: value * (cap / gross) for symbol, value in held.items()}


def verify_boundary():
    held = {"a": 0.60, "b": 0.30}
    total = sum(held.values())
    target = emergency_target(held, total, 0.95, 0.60)
    assert target.keys() == held.keys()
    assert abs(target["a"] - 0.40) < EPSILON and abs(target["b"] - 0.20) < EPSILON
    assert emergency_target(held, total, 0.50, 0.0) == {}
    assert emergency_target({}, 0.0, 0.50, 0.0) is None
    assert emergency_target(held, total, 0.60, 0.60) is None
    assert emergency_target(held, total, 0.50, 0.60) is None
    assert emergency_target(held, total, 0.60 + EPSILON / 2, 0.60) is None
    assert emergency_target({"a": 0.60}, 0.60, 0.95, 0.60) is None
    assert emergency_target({"a": 0.60}, 0.60, 0.95, 0.70) is None
    assert emergency_target({"a": 0.60}, 0.60, 0.95, 0.60 - EPSILON / 2) is None
    assert emergency_target(held, total, 1.0, 1.0) is None


def replay(ctx, lib, schedule, indices, caps, cost, arm):
    callback = ctx.factory(decisions=schedule)
    targets, emergency = {}, {}

    def signal(state):
        day = state.date
        if day in schedule:
            target = callback(state)
        else:
            index = indices[day]
            if index == 0 or (arm == "warm" and day.year < ctx.score_start_year):
                return None
            before, cap = caps[index - 1:index + 1]
            held = {symbol: value for symbol, value in state.weights.items() if value > 0}
            gross = sum(held.values())
            target = emergency_target(held, gross, before, cap)
            if target is not None:
                emergency[day.isoformat()] = dict(prior_cap=before, cap=cap, gross=gross, held_weights=held)
                assert abs(sum(target.values()) - cap) <= EPSILON
                assert all(0 < value < held[symbol] for symbol, value in target.items())
        if target is not None:
            targets[day] = dict(target)
        return target

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, targets, indices)
    assert set(emergency) == {day.isoformat() for day in targets if day not in schedule}
    if next(iter(schedule)) == ctx.calendar[0].date():
        static = lib.base.refresh.static_ledger(ctx.engine, targets, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = stress.after.previous.record(book, targets, [])
    result.pop("events")
    return book, dict(result, emergency=emergency)


def checked_prefix(original, candidate, days, first):
    stop = days.index(first)
    assert original["nav"][:stop + 1] == candidate["nav"][:stop + 1]
    assert [row for row in original["fills"] if row[0] <= first] == [
        row for row in candidate["fills"] if row[0] <= first
    ]
    assert {day: target for day, target in original["targets"].items() if day < first} == {
        day: target for day, target in candidate["targets"].items() if day < first
    }


def run_window(root, window, capital, archived):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    core = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(core) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= CUTOFF
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    indices = {day: index for index, day in enumerate(ctx.calendar.date[:-1])}
    first_warm = next(str(day) for day in indices if day.year >= ctx.score_start_year)
    forecast_sha = prior.digest(ctx.forecast_path)
    assert archived["dates"] == days and archived["symbols"] == ctx.symbols
    assert archived["forecast_sha256"] == forecast_sha
    with np.load(ctx.forecast_path, allow_pickle=False) as forecast:
        assert pd.DatetimeIndex(forecast["dates"]).equals(ctx.calendar)
        raw_caps = forecast["hmm_cap"]
        assert raw_caps.shape == (len(days),) and np.isfinite(raw_caps).all()
        assert ((0 <= raw_caps) & (raw_caps <= 1)).all()
        caps = tuple(map(float, raw_caps))
    ref = archived["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, entry in enumerate(ref["paths"][fee]):
            original = entry["original"]
            schedule = lib.base.schedule(ctx, phase)
            outputs = {arm: replay(ctx, lib, schedule, indices, caps, cost, arm) for arm in ARMS}
            books = {arm: output[1] for arm, output in outputs.items()}
            checked_prefix(original, books["warm"], days, first_warm)
            for candidate in books.values():
                if candidate["emergency"]:
                    checked_prefix(original, candidate, days, next(iter(candidate["emergency"])))
                else:
                    assert all(candidate[key] == original[key] for key in ("nav", "targets", "fills"))
            paths[fee].append(books)
            for period, span in bounds.items():
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                periods[period][phase][fee] = dict(original=ref["periods"][period][phase][fee]["original"],
                                                  **values)
    print(f"{window} {capital}: 80 books, pre-activation and first-emergency prefixes matched", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), dict(paths=paths, periods=periods)


def run():
    verify_boundary()
    path = STRESS / "results.json"
    archive = json.loads(path.read_bytes())
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    assert archive["script_sha256"] == prior.digest(STRESS / "replay.py")
    assert archive["protocol_sha256"] == prior.digest(STRESS / "protocol.md")
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-cap-decline-overlay-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {
                (window, capital): pool.submit(run_window, root, window, capital, archive["windows"][window])
                for window in windows for capital in stress.CAPITALS
            }
            for (window, capital), task in tasks.items():
                identity, result = task.result()
                record = windows[window]
                assert not record["capitals"] or all(record[key] == value for key, value in identity.items())
                record.update(identity)
                record["capitals"][str(capital)] = result
    inputs = [Path(__file__), HERE / "protocol.md"]
    return dict(windows=windows, capitals=stress.CAPITALS, archive_sha256=prior.digest(path),
                frozen_manifest=frozen.MANIFEST_SHA256, input_sha256={p.name: prior.digest(p) for p in inputs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    result = run()
    with args.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
