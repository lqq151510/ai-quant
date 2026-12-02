"""Replay proportional recovery between reviews after a raw HMM cap cut."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CUT = HERE.parent / "etf-cap-decline-overlay-20261201"
spec = importlib.util.spec_from_file_location("pinned_cap_decline", CUT / "replay.py")
cut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cut)
stress, prior = cut.stress, cut.prior
ARMS, CUTOFF, EPSILON = cut.ARMS, cut.CUTOFF, cut.EPSILON


def recovery_target(held, gross, prior_cap, cap, ceiling):
    if ceiling is None or not held or cap - prior_cap <= EPSILON:
        return None
    budget = min(cap, ceiling)
    if budget <= gross + EPSILON:
        return None
    return {symbol: value * (budget / gross) for symbol, value in held.items()}


def verify_boundary():
    cut.verify_boundary()
    held = {"a": 0.30, "b": 0.20}
    gross = sum(held.values())
    for cap, budget in ((0.65, 0.65), (0.95, 0.75)):
        target = recovery_target(held, gross, 0.60, cap, 0.75)
        assert target.keys() == held.keys()
        assert abs(sum(target.values()) - budget) <= EPSILON
        assert abs(target["a"] * held["b"] - target["b"] * held["a"]) <= EPSILON
    assert recovery_target(held, gross, 0.55, 0.70, None) is None
    assert recovery_target({}, 0.0, 0.0, 0.70, 0.75) is None
    assert recovery_target(held, gross, 0.55, 0.70, 0.50) is None
    assert recovery_target(held, gross, 0.55, 0.55 + EPSILON / 2, 0.75) is None
    assert recovery_target(held, gross, 0.70, 0.60, 0.75) is None


def replay(ctx, lib, schedule, indices, caps, cost, arm):
    callback = ctx.factory(decisions=schedule)
    targets, emergency, recovery = {}, {}, {}
    ceiling = None

    def signal(state):
        nonlocal ceiling
        day = state.date
        if day in schedule:
            ceiling = None
            target = callback(state)
        else:
            index = indices[day]
            if index == 0 or (arm == "warm" and day.year < ctx.score_start_year):
                return None
            before, cap = caps[index - 1:index + 1]
            held = {symbol: value for symbol, value in state.weights.items() if value > 0}
            gross = sum(held.values())
            target = cut.emergency_target(held, gross, before, cap)
            event = dict(prior_cap=before, cap=cap, gross=gross, held_weights=held)
            if target is not None:
                if ceiling is None:
                    ceiling = gross
                emergency[day.isoformat()] = event
                assert abs(sum(target.values()) - cap) <= EPSILON
                assert all(0 < value < held[symbol] for symbol, value in target.items())
            else:
                target = recovery_target(held, gross, before, cap, ceiling)
                if target is not None:
                    recovery[day.isoformat()] = dict(event, ceiling=ceiling)
                    assert abs(sum(target.values()) - min(cap, ceiling)) <= EPSILON
                    assert all(value > held[symbol] for symbol, value in target.items())
        if target is not None:
            targets[day] = dict(target)
        return target

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, targets, indices)
    assert emergency.keys().isdisjoint(recovery)
    assert set(emergency) | set(recovery) == {day.isoformat() for day in targets if day not in schedule}
    if next(iter(schedule)) == ctx.calendar[0].date():
        static = lib.base.refresh.static_ledger(ctx.engine, targets, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = stress.after.previous.record(book, targets, [])
    result.pop("events")
    return book, dict(result, emergency=emergency, recovery=recovery)


def check_cut_prefix(baseline, candidate, days):
    if candidate["recovery"]:
        first = next(iter(candidate["recovery"]))
        cut.checked_prefix(baseline, candidate, days, first)
        assert {day: event for day, event in baseline["emergency"].items() if day < first} == {
            day: event for day, event in candidate["emergency"].items() if day < first
        }
    else:
        assert all(candidate[key] == baseline[key] for key in ("nav", "targets", "fills", "emergency"))


def run_window(root, window, capital, original, baseline):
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
    for source in (original, baseline):
        assert source["dates"] == days and source["symbols"] == ctx.symbols
        assert source["forecast_sha256"] == forecast_sha
    with np.load(ctx.forecast_path, allow_pickle=False) as forecast:
        assert pd.DatetimeIndex(forecast["dates"]).equals(ctx.calendar)
        raw_caps = forecast["hmm_cap"]
        assert raw_caps.shape == (len(days),) and np.isfinite(raw_caps).all()
        assert ((0 <= raw_caps) & (raw_caps <= 1)).all()
        caps = tuple(map(float, raw_caps))
    ref = original["capitals"][str(capital)]
    cuts = baseline["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, cut_books in enumerate(cuts["paths"][fee]):
            schedule = lib.base.schedule(ctx, phase)
            outputs = {arm: replay(ctx, lib, schedule, indices, caps, cost, arm) for arm in ARMS}
            books = {arm: output[1] for arm, output in outputs.items()}
            cut.checked_prefix(ref["paths"][fee][phase]["original"], books["warm"], days, first_warm)
            for arm in ARMS:
                check_cut_prefix(cut_books[arm], books[arm], days)
            paths[fee].append(books)
            for period, span in bounds.items():
                control = cuts["periods"][period][phase][fee]
                assert control["original"] == ref["periods"][period][phase][fee]["original"]
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                periods[period][phase][fee] = dict(original=control["original"],
                                                  cut_warm=control["warm"], cut_cold=control["cold"], **values)
    print(f"{window} {capital}: 80 books, pre-activation and first-recovery prefixes matched", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), dict(paths=paths, periods=periods)


def run():
    verify_boundary()
    folder = stress.HERE
    files = {"K": CUT / "results.json", "stress": folder / "results.json"}
    archives = {name: json.loads(path.read_bytes()) for name, path in files.items()}
    hashes = {name: prior.digest(path) for name, path in files.items()}
    baseline, original = archives["K"], archives["stress"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for archive in archives.values():
        assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    assert baseline["archive_sha256"] == hashes["stress"]
    assert baseline["input_sha256"] == {name: prior.digest(CUT / name) for name in ("replay.py", "protocol.md")}
    assert original["script_sha256"] == prior.digest(folder / "replay.py")
    assert original["protocol_sha256"] == prior.digest(folder / "protocol.md")
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-cap-recovery-overlay-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {
                (window, capital): pool.submit(run_window, root, window, capital,
                                               original["windows"][window], baseline["windows"][window])
                for window in windows for capital in stress.CAPITALS
            }
            for (window, capital), task in tasks.items():
                identity, result = task.result()
                record = windows[window]
                assert not record["capitals"] or all(record[key] == value for key, value in identity.items())
                record.update(identity)
                record["capitals"][str(capital)] = result
    inputs = [Path(__file__), HERE / "protocol.md"]
    return dict(windows=windows, capitals=stress.CAPITALS, archives_sha256=hashes,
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
