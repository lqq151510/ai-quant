"""Replay emitted two-ETF targets with their offsetting trade legs removed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / "etf-after-gate-launch-sensitivity-20261201"
spec = importlib.util.spec_from_file_location("pinned_cash_launch", LAUNCH / "replay.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
stress, prior = launch.stress, launch.prior
MODES = ("warm", "cold")
NAME = "one_way_target"
BASELINES = ("original", "after_gate_equal")
EPSILON = 1e-12


def one_way_target(current, target, active):
    if not active or not target:
        return target
    names = [symbol for symbol, weight in target.items() if weight > 0.0]
    if len(names) != 2 or set(names) != {symbol for symbol, weight in current.items() if weight > 0.0}:
        return target
    first, second = names
    change1 = target[first] - current[first]
    change2 = target[second] - current[second]
    if not (min(change1, change2) < -EPSILON and max(change1, change2) > EPSILON):
        return target

    # The interval endpoints correspond to holding either leg at its close weight.
    total = sum(target.values())
    lower, upper = sorted((current[first], total - current[second]))
    projected = dict(target)
    projected[first] = min(max(target[first], lower), upper)
    projected[second] = total - projected[first]
    assert projected[first] > 0.0 and projected[second] > 0.0
    new_buy_sell = sum(abs(projected[symbol] - current[symbol]) for symbol in names)
    assert abs(new_buy_sell - abs(change1 + change2)) < EPSILON
    assert abs(sum(projected.values()) - total) < EPSILON
    return projected


def verify_boundary():
    equal = {"a": .40, "b": .40}
    cases = (
        (equal, {"a": .50, "b": .35}, {"a": .45, "b": .40}),
        (equal, {"a": .35, "b": .50}, {"a": .40, "b": .45}),
        (equal, {"a": .50, "b": .25}, {"a": .40, "b": .35}),
        (equal, {"a": .25, "b": .50}, {"a": .35, "b": .40}),
        (equal, {"a": .50, "b": .30}, equal),
    )
    for current, target, expected in cases:
        actual = one_way_target(current, target, True)
        assert actual.keys() == expected.keys()
        assert all(abs(actual[symbol] - expected[symbol]) < EPSILON for symbol in expected)

    passthrough = (
        ({}, {"a": .50, "b": .35}),
        (equal, None),
        (equal, {}),
        (equal, {"a": .30, "c": .45}),
        (equal, {"a": .50, "b": 0.0}),
        (equal, {"a": .45, "b": .45}),
        (equal, {"a": .35, "b": .35}),
        (equal, {"a": .50, "b": .40 - EPSILON / 2}),
        (equal, {"a": .40 + EPSILON / 2, "b": .35}),
        (equal, {"a": .50, "b": .40}),
    )
    for current, target in passthrough:
        assert one_way_target(current, target, True) is target
    inactive = {"a": .50, "b": .35}
    assert one_way_target(equal, inactive, False) is inactive


def replay(ctx, lib, phase, cost):
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    sent, trigger = {}, {}

    def signal(state):
        target = callback(state)
        if target is None:
            return None
        day = state.date
        trigger[day] = dict(target)
        sent[day] = one_way_target(state.weights, trigger[day], day.year >= ctx.score_start_year)
        return sent[day]

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if phase == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    path = stress.after.previous.record(book, sent, [])
    path.pop("events")
    path["trigger_targets"] = {str(day): target for day, target in trigger.items()}
    return book, path


def summarize(rows, opponent):
    return stress.summarize([{fee: {"original": row[opponent], "after_gate_equal": row[NAME],
                                    "delta": row[f"delta_{opponent}"]}
                              for fee, row in phase.items()} for phase in rows])


def run_window(root, mode, window, capital, archived):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    core = prior.context(root, window, lib)
    active_year = core.calendar[0].year if mode == "cold" else core.score_start_year
    ctx = SimpleNamespace(**(vars(core) | {"capital": float(capital), "score_start_year": active_year}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    forecast_sha = prior.digest(ctx.forecast_path)
    assert archived["forecast_sha256"] == forecast_sha
    assert archived["dates"] == days and archived["symbols"] == ctx.symbols
    source = archived["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    if mode == "cold":
        period, span = launch.PREPARATION[window]
        bounds = {period: span, **bounds}
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {}
    for fee in stress.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        paths[fee] = []
        for phase, case in enumerate(source["paths"][fee]):
            book, path = replay(ctx, lib, phase, cost)
            base = case["original"]
            first = next(str(day) for day in lib.base.schedule(ctx, phase) if day.year >= active_year)
            stop = days.index(first)
            assert path["nav"][:stop + 1] == base["nav"][:stop + 1]
            assert [row for row in path["fills"] if row[0] <= first] == [row for row in base["fills"] if row[0] <= first]
            assert {day: t for day, t in path["targets"].items() if day < first} == {
                day: t for day, t in base["targets"].items() if day < first
            }
            paths[fee].append(path)
            for period, span in bounds.items():
                previous = source["periods"][period][phase][fee]
                performance = launch.evaluate(ctx, book, span, cost)
                periods[period][phase][fee] = dict(
                    **{arm: previous[arm] for arm in BASELINES}, **{NAME: performance},
                    **{f"delta_{arm}": {m: performance[m] - previous[arm][m] for m in stress.METRICS}
                       for arm in BASELINES},
                )
    print(f"{mode} {window} {capital}: 60 one-way target paths checked", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), dict(
        paths=paths, periods=periods, summary={
            period: {arm: summarize(rows, arm) for arm in BASELINES} for period, rows in periods.items()
        },
    )


def run():
    verify_boundary()
    folders = {"stress": launch.PREVIOUS, "launch": LAUNCH}
    files = {name: folder / "results.json" for name, folder in folders.items()}
    archived = {name: json.loads(path.read_bytes()) for name, path in files.items()}
    hashes = {name: prior.digest(path) for name, path in files.items()}
    assert archived["launch"]["baseline_sha256"] == hashes["stress"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for name, source in archived.items():
        assert source["frozen_manifest"] == frozen.MANIFEST_SHA256 and source["capitals"] == list(stress.CAPITALS)
        assert source["script_sha256"] == prior.digest(folders[name] / "replay.py")
        assert source["protocol_sha256"] == prior.digest(folders[name] / "protocol.md")
    modes = {mode: {"windows": {name: {"capitals": {}} for name in prior.PERIODS}} for mode in MODES}
    with TemporaryDirectory(prefix="etf-one-way-target-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {(mode, window, capital): pool.submit(
                run_window, root, mode, window, capital,
                archived["launch" if mode == "cold" else "stress"]["windows"][window])
                for mode in MODES for window in prior.PERIODS for capital in stress.CAPITALS}
            for (mode, window, capital), task in tasks.items():
                identity, result = task.result()
                context = modes[mode]["windows"][window]
                assert not context["capitals"] or all(context[k] == v for k, v in identity.items())
                context.update(identity)
                context["capitals"][str(capital)] = result
    return dict(modes=modes, capitals=stress.CAPITALS, archives_sha256=hashes,
                frozen_manifest=frozen.MANIFEST_SHA256, script_sha256=prior.digest(Path(__file__)),
                protocol_sha256=prior.digest(HERE / "protocol.md"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a fresh output file")
    result = run()
    with args.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
