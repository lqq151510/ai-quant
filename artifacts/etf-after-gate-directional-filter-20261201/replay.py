"""Keep small, one-direction targets while retaining the mixed-direction deadband."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-after-gate-second-deadband-20261201"
spec = importlib.util.spec_from_file_location("pinned_final_target_replay", PREVIOUS / "replay.py")
deadband = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deadband)
stress, prior = deadband.stress, deadband.prior
NAME = "directional_filter"
COMPARISONS = ("original", "after_gate_equal", "second_deadband")
ZERO = 1e-12


def classify(current, target, cap, threshold, symbols):
    result = deadband.classify(current, target, cap, threshold, symbols)
    if result["reason"] == "skip_small":
        changes = [target.get(symbol, 0.0) - current.get(symbol, 0.0) for symbol in symbols]
        increases = any(value > ZERO for value in changes)
        decreases = any(value < -ZERO for value in changes)
        if increases != decreases:
            result["reason"] = "one_way"
    return result


def verify_boundary():
    symbols = ("a", "b")
    current = {"a": .25, "b": .25}
    assert classify(current, {"a": .29, "b": .29}, 1., .16, symbols)["reason"] == "one_way"
    assert classify(current, {"a": .25, "b": .22}, 1., .16, symbols)["reason"] == "one_way"
    assert classify(current, {"a": .26, "b": .24}, 1., .16, symbols)["reason"] == "skip_small"
    assert classify(current, dict(current), 1., .16, symbols)["reason"] == "skip_small"
    assert classify(current, {"a": .25, "b": .24}, .49, .16, symbols)["reason"] == "risk"
    assert classify(current, {"a": .26}, 1., .16, symbols)["reason"] == "membership"
    deadband.verify_boundary()


# Use the pinned E runner with a distinct function namespace. Only its final reason
# changes; its original signals, cap treatment, ledger execution and warmup checks stay in force.
replay = FunctionType(deadband.replay.__code__, dict(deadband.replay.__globals__, classify=classify))


def summarize(rows, baseline):
    return stress.summarize([{fee: {"original": row[baseline], "after_gate_equal": row[NAME],
                                    "delta": row[f"delta_{baseline}"]}
                              for fee, row in phase.items()} for phase in rows])


def run_window(root, window, capital, robustness, previous):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    context = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(context) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    forecast_sha = prior.digest(ctx.forecast_path)
    for archive in (robustness, previous):
        assert forecast_sha == archive["forecast_sha256"]
        assert days == archive["dates"] and ctx.symbols == archive["symbols"]
    reference = robustness["capitals"][str(capital)]
    controls = previous["capitals"][str(capital)]["periods"]
    periods = {period: [{} for _ in range(20)] for period in prior.PERIODS[window]}
    paths = {}
    for fee in stress.FEES:
        paths[fee] = []
        for phase, account in enumerate(reference["paths"][fee]):
            book, cost, path = replay(ctx, lib, phase, fee, account["original"], days)
            paths[fee].append(path)
            for period, bounds in prior.PERIODS[window].items():
                old = controls[period][phase][fee]
                assert all(old[key] == reference["periods"][period][phase][fee][key]
                           for key in ("original", "after_gate_equal"))
                performance = stress.period_metrics(ctx, book, bounds, cost)
                periods[period][phase][fee] = dict(
                    **{key: old[key] for key in COMPARISONS}, **{NAME: performance},
                    **{f"delta_{key}": {m: performance[m] - old[key][m] for m in stress.METRICS}
                       for key in COMPARISONS},
                )
    print(f"{window} {capital}: 60 same-direction reinstatement books", flush=True)
    payload = dict(paths=paths, periods=periods, summary={
        period: {arm: summarize(rows, arm) for arm in COMPARISONS} for period, rows in periods.items()
    })
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), payload


def run():
    previous_file = PREVIOUS / "results.json"
    stress_file = deadband.PREVIOUS / "results.json"
    old = json.loads(previous_file.read_bytes())
    archived = json.loads(stress_file.read_bytes())
    source_hash = prior.digest(stress_file)
    assert old["baseline_sha256"] == source_hash
    for directory, report in ((PREVIOUS, old), (deadband.PREVIOUS, archived)):
        assert report["script_sha256"] == prior.digest(directory / "replay.py")
        assert report["protocol_sha256"] == prior.digest(directory / "protocol.md")
        assert report["capitals"] == list(stress.CAPITALS)
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert old["frozen_manifest"] == archived["frozen_manifest"] == frozen.MANIFEST_SHA256
    verify_boundary()
    windows = {name: {"capitals": {}} for name in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-directional-deadband-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {(name, capital): pool.submit(run_window, root, name, capital,
                                                  archived["windows"][name], old["windows"][name])
                     for name in windows for capital in stress.CAPITALS}
            for (name, capital), task in tasks.items():
                context, result = task.result()
                window = windows[name]
                assert not window["capitals"] or all(window[k] == v for k, v in context.items())
                window.update(context)
                window["capitals"][str(capital)] = result
    return dict(windows=windows, capitals=stress.CAPITALS, baseline_sha256=prior.digest(previous_file),
                stress_sha256=source_hash, frozen_manifest=frozen.MANIFEST_SHA256,
                script_sha256=prior.digest(Path(__file__)), protocol_sha256=prior.digest(HERE / "protocol.md"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    arguments = cli.parse_args()
    if arguments.out.exists():
        cli.error("Choose a fresh results file")
    result = run()
    with arguments.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
