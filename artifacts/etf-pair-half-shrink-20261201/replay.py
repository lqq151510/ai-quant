"""Test one fixed half-shrink of emitted ETF targets under both launch modes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / "etf-after-gate-launch-sensitivity-20261201"
spec = importlib.util.spec_from_file_location("pinned_cash_launch", LAUNCH / "replay.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
stress, prior = launch.stress, launch.prior
MODES = ("warm", "cold")
NAME = "half_equal"
BASELINES = ("original", "after_gate_equal", "second_deadband", "directional_filter")


def half_target(target, use_equal):
    if not use_equal or not target:
        return dict(target)
    assert all(weight > 0 for weight in target.values())
    mean = sum(target.values()) / len(target)
    result = {symbol: .5 * (weight + mean) for symbol, weight in target.items()}
    assert abs(sum(result.values()) - sum(target.values())) < 1e-12
    return result


# Reuse the exact A/D continuous runner but substitute one transformation of an emitted target.
replay = FunctionType(stress.replay.__code__, dict(
    stress.replay.__globals__, after=SimpleNamespace(**(vars(stress.after) | {"follow_target": half_target}))
))


def source_metrics(mode, controls, period, phase, fee):
    if mode == "cold":
        case = controls["launch"]["periods"][period][phase][fee]
        return {arm: case[arm] for arm in BASELINES}
    for archive in ("E", "F"):
        case = controls[archive]["periods"][period][phase][fee]
        assert all(case[arm] == controls["stress"]["periods"][period][phase][fee][arm]
                   for arm in BASELINES[:2])
    return {arm: controls[archive]["periods"][period][phase][fee][arm]
            for archive, keys in (("stress", BASELINES[:2]), ("E", (BASELINES[2],)), ("F", (BASELINES[3],)))
            for arm in keys}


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
    for source in archived.values():
        assert source["forecast_sha256"] == forecast_sha
        assert source["dates"] == days and source["symbols"] == ctx.symbols
    controls = {name: data["capitals"][str(capital)] for name, data in archived.items()}
    source = controls["launch" if mode == "cold" else "stress"]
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
            book, path = replay(ctx, lib, phase, cost, "after_gate_equal")
            base = case["original"]
            first = next(str(day) for day in lib.base.schedule(ctx, phase) if day.year >= ctx.score_start_year)
            stop = days.index(first)
            assert path["nav"][:stop + 1] == base["nav"][:stop + 1]
            assert [row for row in path["fills"] if row[0] <= first] == [row for row in base["fills"] if row[0] <= first]
            assert {day: t for day, t in path["targets"].items() if day < first} == {
                day: t for day, t in base["targets"].items() if day < first
            }
            paths[fee].append(path)
            for period, span in bounds.items():
                previous = source_metrics(mode, controls, period, phase, fee)
                performance = launch.evaluate(ctx, book, span, cost)
                periods[period][phase][fee] = dict(
                    **previous, **{NAME: performance},
                    **{f"delta_{arm}": {m: performance[m] - previous[arm][m] for m in stress.METRICS}
                       for arm in BASELINES},
                )
    print(f"{mode} {window} {capital}: 60 half-shrink paths checked", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), dict(
        paths=paths, periods=periods, summary={
            period: {arm: summarize(rows, arm) for arm in BASELINES} for period, rows in periods.items()
        },
    )


def run():
    folders = {"stress": launch.PREVIOUS, "E": launch.directional.PREVIOUS, "F": launch.LAST, "launch": LAUNCH}
    files = {name: folder / "results.json" for name, folder in folders.items()}
    archived = {name: json.loads(path.read_bytes()) for name, path in files.items()}
    hashes = {name: prior.digest(path) for name, path in files.items()}
    assert archived["E"]["baseline_sha256"] == archived["F"]["stress_sha256"] == hashes["stress"]
    assert archived["F"]["baseline_sha256"] == hashes["E"]
    assert archived["launch"]["baseline_sha256"] == hashes["stress"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for name, source in archived.items():
        assert source["frozen_manifest"] == frozen.MANIFEST_SHA256 and source["capitals"] == list(stress.CAPITALS)
        assert source["script_sha256"] == prior.digest(folders[name] / "replay.py")
        assert source["protocol_sha256"] == prior.digest(folders[name] / "protocol.md")
    assert half_target({"a": .5, "b": .3}, True) == {"a": .45, "b": .35}
    assert half_target({}, True) == {} and half_target({"a": .7}, True) == {"a": .7}
    modes = {mode: {"windows": {name: {"capitals": {}} for name in prior.PERIODS}} for mode in MODES}
    with TemporaryDirectory(prefix="etf-pair-half-shrink-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {(mode, window, capital): pool.submit(
                run_window, root, mode, window, capital,
                {name: archived[name]["windows"][window]
                 for name in (("launch",) if mode == "cold" else ("stress", "E", "F"))}
            ) for mode in MODES for window in prior.PERIODS for capital in stress.CAPITALS}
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
