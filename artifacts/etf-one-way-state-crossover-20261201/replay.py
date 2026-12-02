"""Cross original and one-way ETF policies using continuous simulated accounts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
ONE_WAY = HERE.parent / "etf-one-way-target-20261201"
spec = importlib.util.spec_from_file_location("pinned_one_way", ONE_WAY / "replay.py")
one_way = importlib.util.module_from_spec(spec)
spec.loader.exec_module(one_way)
launch, stress, prior = one_way.launch, one_way.stress, one_way.prior
CUTOFF = pd.Timestamp("2022-12-30")
PHASES = range(20)


def replay_ha(ctx, lib, phase, costs, schedule):
    """Start with H, then continue with A on the same unsliced ledger."""
    base_policy = ctx.factory(decisions=schedule)
    sent, original = {}, {}

    def signal(state):
        proposed = base_policy(state)
        if proposed is None:
            return None
        day = state.date
        original[day] = dict(proposed)
        sent[day] = one_way.one_way_target(state.weights, original[day], day.year < ctx.score_start_year)
        return sent[day]

    args = dict(initial_cash=ctx.capital, cost=costs, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if phase == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    path = stress.after.previous.record(book, sent, [])
    path.pop("events")
    path["trigger_targets"] = {str(day): target for day, target in original.items()}
    return book, path


def targets_before(path, field, first):
    return {day: target for day, target in path[field].items() if day < first}


def check_prefix(left, right, first, stop):
    assert left["nav"][:stop + 1] == right["nav"][:stop + 1]
    # Any pending target from an earlier close still executes at its scheduled open.
    assert [fill for fill in left["fills"] if fill[0] <= first] == [
        fill for fill in right["fills"] if fill[0] <= first
    ]
    assert targets_before(left, "targets", first) == targets_before(right, "targets", first)


def run_window(root, window, capital, sources):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    core = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(core) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= CUTOFF
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    assert ctx.score_start_year == {"early": 2017, "late": 2020}[window]
    days = list(map(str, ctx.calendar.date))
    forecast_sha = prior.digest(ctx.forecast_path)
    for source in sources:
        assert source["dates"] == days and source["symbols"] == ctx.symbols
        assert source["forecast_sha256"] == forecast_sha
    a, warm, cold = (source["capitals"][str(capital)] for source in sources)

    schedules = {phase: lib.base.schedule(ctx, phase) for phase in PHASES}
    first_signals = {
        phase: next((str(day), index) for day, index in schedule.items() if day.year >= ctx.score_start_year)
        for phase, schedule in schedules.items()
    }
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in PHASES] for period in bounds}
    paths = {fee: [] for fee in stress.FEES}
    for fee in stress.FEES:
        costs = stress.fee_model(ctx.engine, fee)
        for phase in PHASES:
            book, ha = replay_ha(ctx, lib, phase, costs, schedules[phase])
            aa, ah, hh = a["paths"][fee][phase]["original"], warm["paths"][fee][phase], cold["paths"][fee][phase]
            first, stop = first_signals[phase]
            assert days[stop] == first
            check_prefix(aa, ah, first, stop)
            check_prefix(hh, ha, first, stop)
            assert targets_before(hh, "trigger_targets", first) == targets_before(ha, "trigger_targets", first)
            assert ha["targets"].keys() == ha["trigger_targets"].keys()
            assert all(ha["targets"][day] == target for day, target in ha["trigger_targets"].items() if day >= first)
            paths[fee].append(ha)
            for period, span in bounds.items():
                baseline = a["periods"][period][phase][fee]["original"]
                inherited_a = warm["periods"][period][phase][fee]
                inherited_h = cold["periods"][period][phase][fee]
                assert baseline == inherited_a["original"] == inherited_h["original"]
                periods[period][phase][fee] = {
                    "AA": baseline,
                    "AH": inherited_a[one_way.NAME],
                    "HA": launch.evaluate(ctx, book, span, costs),
                    "HH": inherited_h[one_way.NAME],
                }
    print(f"{window} {capital}: 60 continuous HA and matched archive prefixes checked", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), dict(paths=paths, periods=periods)


def run():
    one_way.verify_boundary()
    folders = {"H": ONE_WAY, "stress": launch.PREVIOUS}
    files = {name: folder / "results.json" for name, folder in folders.items()}
    archives = {name: json.loads(path.read_bytes()) for name, path in files.items()}
    hashes = {name: prior.digest(path) for name, path in files.items()}
    assert archives["H"]["archives_sha256"]["stress"] == hashes["stress"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for name, source in archives.items():
        assert source["frozen_manifest"] == frozen.MANIFEST_SHA256 and source["capitals"] == list(stress.CAPITALS)
        assert source["script_sha256"] == prior.digest(folders[name] / "replay.py")
        assert source["protocol_sha256"] == prior.digest(folders[name] / "protocol.md")
    windows = {name: {"capitals": {}} for name in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-one-way-state-crossover-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {}
            for window in windows:
                sources = (
                    archives["stress"]["windows"][window],
                    archives["H"]["modes"]["warm"]["windows"][window],
                    archives["H"]["modes"]["cold"]["windows"][window],
                )
                for capital in stress.CAPITALS:
                    tasks[window, capital] = pool.submit(run_window, root, window, capital, sources)
            for (window, capital), task in tasks.items():
                identity, result = task.result()
                context = windows[window]
                assert not context["capitals"] or all(context[key] == value for key, value in identity.items())
                context.update(identity)
                context["capitals"][str(capital)] = result
    return dict(windows=windows, capitals=stress.CAPITALS, archives_sha256=hashes,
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
