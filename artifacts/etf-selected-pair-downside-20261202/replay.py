"""Replay inverse downside volatility in the frozen two-ETF weighting route."""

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


def matured_downside(outcomes):
    result = np.full(outcomes.shape, np.nan)
    for index in range(FIRST_MATURE, len(outcomes)):
        sample = outcomes[index - FIRST_MATURE:index - 1]
        valid = np.isfinite(sample).all(axis=0)
        losses = np.minimum(sample[:, valid], 0.0)
        result[index, valid] = np.sqrt(np.square(losses).mean(axis=0))
    return (result,)


# Supply a different statistic to the same label timing checks in a private namespace.
source = inverse.market_statistics
market_statistics = FunctionType(source.__code__, dict(source.__globals__, matured_statistics=matured_downside),
                                 source.__name__, source.__defaults__, source.__closure__)


def verify_boundary():
    inverse.verify_boundary()
    raw = np.column_stack((np.full(26, -.02), np.full(26, .50), np.full(26, -.03)))
    raw[0, 2] = np.inf
    raw[1:20:2, 0] = .10
    downside, = matured_downside(raw)
    assert np.isnan(downside[:FIRST_MATURE]).all()
    assert abs(downside[FIRST_MATURE, 0] - .02 * np.sqrt(.5)) < inverse.EPSILON
    assert downside[FIRST_MATURE, 1] == 0.0 and np.isnan(downside[FIRST_MATURE, 2])
    assert abs(downside[FIRST_MATURE + 1, 2] - .03) < inverse.EPSILON
    revised = raw.copy()
    revised[FIRST_MATURE - 1:, 0] = -.40
    changed, = matured_downside(revised)
    np.testing.assert_array_equal(downside[:FIRST_MATURE + 1], changed[:FIRST_MATURE + 1])
    assert downside[FIRST_MATURE + 1, 0] < changed[FIRST_MATURE + 1, 0]
    raw_target = {"a": .30, "b": .20}
    assert inverse.inverse_target(raw_target, {"a": downside[FIRST_MATURE, 0], "b": 0.0}) is raw_target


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
    downside, = market_statistics(root, ctx)
    controls = {name: value["capitals"][str(capital)] for name, value in sources.items()}
    ref, launch, baseline = (controls[name] for name in ("stress", "launch", "O"))
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, entry in enumerate(ref["paths"][fee]):
            original = entry["original"]
            assert original == launch["paths"][fee][phase]["original"]
            schedule = lib.base.schedule(ctx, phase)
            outputs = {arm: inverse.replay(ctx, lib, schedule, first[arm], downside, cost) for arm in ARMS}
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
    print(f"{window} {capital}: 80 books; mature downside and frozen ledger prefixes matched", flush=True)
    return (
        dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha,
             downside=np.where(np.isfinite(downside), downside, None).tolist()),
        dict(paths=paths, periods=periods),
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
    with TemporaryDirectory(prefix="etf-selected-pair-downside-") as temporary:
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
