"""Clip inverse-volatility weights between equal weights and the original proposal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INVERSE = HERE.parent / "etf-selected-pair-inverse-vol-20261201"
spec = importlib.util.spec_from_file_location("pinned_inverse_volatility", INVERSE / "replay.py")
inverse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inverse)
stress, prior = inverse.stress, inverse.prior
ARMS, CUTOFF, FIRST_MATURE = inverse.ARMS, inverse.CUTOFF, inverse.FIRST_MATURE
launch_runner = prior.load_module(inverse.LAUNCH / "replay.py", "pinned_cash_launch_metrics")


def agreement_target(proposed, volatility):
    candidate = inverse.inverse_target(proposed, volatility)
    if candidate is proposed:
        return proposed
    first, second = proposed
    gross = sum(proposed.values())
    equal = gross / 2
    original = proposed[first]
    low, high = sorted((equal, original))
    projected = min(high, max(low, candidate[first]))
    if projected == original:
        return proposed
    return {first: projected, second: gross - projected}


# Keep the same frozen callback, open fills, and position checks as O.
source = inverse.replay
replay = FunctionType(source.__code__, dict(source.__globals__, inverse_target=agreement_target),
                      source.__name__, source.__defaults__, source.__closure__)


def verify_boundary():
    inverse.verify_boundary()
    proposed = {"high": .75, "low": .25}
    cases = (
        ({"high": 2., "low": 1.}, {"high": .50, "low": .50}),
        ({"high": 2., "low": 3.}, {"high": .60, "low": .40}),
        ({"high": 1., "low": 4.}, proposed),
        ({"high": 1., "low": 3.}, proposed),
    )
    for volatility, expected in cases:
        target = agreement_target(proposed, volatility)
        assert target.keys() == proposed.keys()
        np.testing.assert_allclose(list(target.values()), list(expected.values()), rtol=0, atol=inverse.EPSILON)
        reverse = agreement_target(dict(reversed(proposed.items())), volatility)
        np.testing.assert_allclose([reverse[name] for name in proposed], list(expected.values()),
                                   rtol=0, atol=inverse.EPSILON)
        if expected is proposed:
            assert target is proposed
    equal = {"high": .50, "low": .50}
    assert agreement_target(equal, {"high": 1., "low": 2.}) is equal
    for invalid in ({}, {"high": 1., "low": 0.}, {"high": 1., "low": np.nan}, {"high": 1., "low": np.inf}):
        assert agreement_target(proposed, invalid) is proposed
    for target in (None, {}, {"high": .9}):
        assert agreement_target(target, {"high": 1.}) is target


def run_window(root, window, capital, sources):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    core = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(core) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= CUTOFF
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    forecast_sha = prior.digest(ctx.forecast_path)
    for source_window in sources.values():
        assert source_window["dates"] == days and source_window["symbols"] == ctx.symbols
        assert source_window["forecast_sha256"] == forecast_sha
    first = {"warm": next(i for i, day in enumerate(ctx.calendar) if day.year >= ctx.score_start_year),
             "cold": FIRST_MATURE}
    volatility, _ = inverse.market_statistics(root, ctx)
    np.testing.assert_array_equal(volatility, np.asarray(sources["O"]["volatility"], dtype=float))
    controls = {name: value["capitals"][str(capital)] for name, value in sources.items()}
    ref, launch, baseline = (controls[name] for name in ("stress", "launch", "O"))
    bounds = prior.PERIODS[window]
    prep_period, prep_span = launch_runner.PREPARATION[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    preparation = [{} for _ in range(20)]
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, entry in enumerate(ref["paths"][fee]):
            original = entry["original"]
            assert original == launch["paths"][fee][phase]["original"]
            schedule = lib.base.schedule(ctx, phase)
            outputs = {arm: replay(ctx, lib, schedule, first[arm], volatility, cost) for arm in ARMS}
            books = {arm: output[1] for arm, output in outputs.items()}
            for arm, path in books.items():
                inverse.base.checked_prefix(original, path, days, days[first[arm]])
                changed = next((day for day, proposed in path["trigger_targets"].items()
                                if proposed != path["targets"][day]), None)
                if changed is None:
                    assert all(path[key] == original[key] for key in ("nav", "targets", "fills"))
                else:
                    inverse.base.checked_prefix(original, path, days, changed)
            paths[fee].append(books)
            for period, span in bounds.items():
                warm = ref["periods"][period][phase][fee]
                cold = launch["periods"][period][phase][fee]
                previous = baseline["periods"][period][phase][fee]
                assert warm["original"] == cold["original"] == previous["original"]
                assert warm["after_gate_equal"] == previous["equal_warm"]
                assert cold["after_gate_equal"] == previous["equal_cold"]
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                periods[period][phase][fee] = dict(original=previous["original"],
                                                  equal_warm=previous["equal_warm"], equal_cold=previous["equal_cold"],
                                                  inverse_warm=previous["warm"], inverse_cold=previous["cold"], **values)
            earlier = launch["periods"][prep_period][phase][fee]
            preparation[phase][fee] = dict(original=earlier["original"], equal_cold=earlier["after_gate_equal"],
                                           cold=launch_runner.evaluate(ctx, outputs["cold"][0], prep_span, cost))
    print(f"{window} {capital}: 80 books; score-gated projection and ledger prefixes matched", flush=True)
    return (
        dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha,
             volatility=np.where(np.isfinite(volatility), volatility, None).tolist()),
        dict(paths=paths, periods=periods, preparation={prep_period: preparation}),
    )


def run():
    verify_boundary()
    folders = {"O": INVERSE, "stress": stress.HERE, "launch": inverse.LAUNCH}
    paths = {name: folder / "results.json" for name, folder in folders.items()}
    archives = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
    hashes = {name: prior.digest(path) for name, path in paths.items()}
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for name, archive in archives.items():
        assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
        if name == "O":
            assert archive["input_sha256"] == {key: prior.digest(folders[name] / key)
                                              for key in ("replay.py", "protocol.md")}
        else:
            assert archive["script_sha256"] == prior.digest(folders[name] / "replay.py")
            assert archive["protocol_sha256"] == prior.digest(folders[name] / "protocol.md")
    assert archives["launch"]["baseline_sha256"] == hashes["stress"]
    assert archives["O"]["archives_sha256"] == {key: hashes[key] for key in ("stress", "launch")}
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-tilt-agreement-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {
                (window, capital): pool.submit(run_window, root, window, capital,
                                               {name: archive["windows"][window]
                                                for name, archive in archives.items()})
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
