"""Replay inverse volatility after the frozen policy emits a two-ETF target."""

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
DECLINE = HERE.parent / "etf-cap-decline-overlay-20261201"
LAUNCH = HERE.parent / "etf-after-gate-launch-sensitivity-20261201"
spec = importlib.util.spec_from_file_location("pinned_cap_decline", DECLINE / "replay.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
stress, prior = base.stress, base.prior
ARMS, CUTOFF, EPSILON = base.ARMS, base.CUTOFF, base.EPSILON
HISTORY = 20
FIRST_MATURE = HISTORY + 1


def one_day_labels(timeline, bars, calendar, actions):
    # Allow one-day estimates locally without changing the research training horizons.
    original = timeline.label_windows
    globals_with_one = dict(original.__globals__, HORIZONS=(*original.__globals__["HORIZONS"], 1))
    windows = FunctionType(original.__code__, globals_with_one, original.__name__,
                           original.__defaults__, original.__closure__)
    original = timeline.open_labels
    labels = FunctionType(original.__code__, dict(original.__globals__, label_windows=windows),
                          original.__name__, original.__defaults__, original.__closure__)
    return labels(bars, calendar, 1, actions)


def matured_statistics(outcomes):
    size, count = outcomes.shape
    volatility = np.full((size, count), np.nan)
    covariance = np.full((size, count, count), np.nan)
    for index in range(FIRST_MATURE, size):
        sample = outcomes[index - FIRST_MATURE:index - 1]
        valid = np.flatnonzero(np.isfinite(sample).all(axis=0))
        if not len(valid):
            continue
        complete = sample[:, valid]
        volatility[index, valid] = complete.std(axis=0, ddof=0)
        centered = complete - complete.mean(axis=0)
        covariance[index][np.ix_(valid, valid)] = centered.T @ centered / HISTORY
    return volatility, covariance


def inverse_target(proposed, volatility):
    if proposed is None or len(proposed) != 2 or not all(weight > 0 for weight in proposed.values()):
        return proposed
    if any(symbol not in volatility or not np.isfinite(volatility[symbol]) or volatility[symbol] <= 0
           for symbol in proposed):
        return proposed
    left, right = proposed
    sigma_left, sigma_right = (volatility[symbol] for symbol in proposed)
    normalizer = max(sigma_left, sigma_right)
    scaled_left, scaled_right = sigma_left / normalizer, sigma_right / normalizer
    total = sum(proposed.values())
    scaled_sum = scaled_left + scaled_right
    return {left: float(total * (scaled_right / scaled_sum)),
            right: float(total * (scaled_left / scaled_sum))}


def verify_boundary():
    proposed = {"a": .75, "b": .15}
    target = inverse_target(proposed, {"a": .2, "b": .1})
    assert abs(target["a"] - .3) < EPSILON and abs(target["b"] - .6) < EPSILON
    target = inverse_target(proposed, {"a": .1, "b": .1})
    assert abs(target["a"] - .45) < EPSILON and abs(target["b"] - .45) < EPSILON
    assert inverse_target(None, {}) is None
    liquidation, single = {}, {"a": .9}
    assert inverse_target(liquidation, {}) is liquidation
    assert inverse_target(single, {"a": .1}) is single
    assert inverse_target(proposed, {"a": .1}) is proposed
    for sigma in (0, np.nan, np.inf, -1):
        assert inverse_target(proposed, {"a": .2, "b": sigma}) is proposed

    raw = np.column_stack((np.arange(26, dtype=float), np.ones(26), 2 * np.arange(26, dtype=float)))
    raw[0, 2] = np.nan
    vol, cov = matured_statistics(raw)
    assert np.isnan(vol[:FIRST_MATURE]).all()
    assert vol[FIRST_MATURE, 0] == np.std(np.arange(HISTORY, dtype=float))
    assert vol[FIRST_MATURE, 1] == 0 and np.isnan(vol[FIRST_MATURE, 2])
    assert cov[FIRST_MATURE, 0, 0] == np.var(np.arange(HISTORY, dtype=float))
    assert np.isfinite(vol[FIRST_MATURE + 1, 2])
    revised = raw.copy()
    revised[FIRST_MATURE - 1:, 0] *= 100
    altered = matured_statistics(revised)
    for original, changed in zip((vol, cov), altered, strict=True):
        np.testing.assert_array_equal(original[:FIRST_MATURE + 1], changed[:FIRST_MATURE + 1])
    assert vol[FIRST_MATURE + 1, 0] != altered[0][FIRST_MATURE + 1, 0]


def market_statistics(root, ctx):
    from quant_research import timeline

    assert Path(timeline.__file__).resolve() == root / "research_v1/quant_research/timeline.py"
    labels = one_day_labels(timeline, ctx.bars, ctx.calendar, ctx.actions)
    outcomes = labels.pivot(index="date", columns="symbol", values="target_return").loc[
        ctx.calendar, ctx.symbols
    ].to_numpy()
    assert outcomes.shape == (len(ctx.calendar), len(ctx.symbols))
    assert not np.isfinite(outcomes[-2:]).any()
    complete = matured_statistics(outcomes)
    for stop in (len(outcomes) // 2, len(outcomes) - 1):
        earlier = outcomes[:stop].copy()
        earlier[-2:] = np.nan
        for original, prefix in zip(complete, matured_statistics(earlier), strict=True):
            np.testing.assert_array_equal(original[:stop], prefix)
    return complete


def replay(ctx, lib, schedule, first, volatility, cost):
    callback = ctx.factory(decisions=schedule)
    targets, trigger_targets = {}, {}

    def signal(state):
        proposed = callback(state)
        if proposed is None:
            return None
        index = schedule[state.date]
        target = proposed
        if index >= first:
            target = inverse_target(proposed, dict(zip(ctx.symbols, volatility[index], strict=True)))
        assert target.keys() == proposed.keys() and abs(sum(target.values()) - sum(proposed.values())) <= EPSILON
        assert all((target[symbol] > 0) == (value > 0) for symbol, value in proposed.items())
        targets[state.date] = dict(target)
        trigger_targets[state.date.isoformat()] = dict(proposed)
        return target

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, targets, schedule)
    if next(iter(schedule)) == ctx.calendar[0].date():
        static = lib.base.refresh.static_ledger(ctx.engine, targets, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = stress.after.previous.record(book, targets, [])
    result.pop("events")
    return book, dict(result, trigger_targets=trigger_targets)


def run_window(root, window, capital, archived, launch_archive):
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
    for source in (archived, launch_archive):
        assert source["dates"] == days and source["symbols"] == ctx.symbols
        assert source["forecast_sha256"] == forecast_sha
    first = {"warm": next(i for i, day in enumerate(ctx.calendar) if day.year >= ctx.score_start_year),
             "cold": FIRST_MATURE}
    volatility, covariance = market_statistics(root, ctx)
    ref = archived["capitals"][str(capital)]
    launch = launch_archive["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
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
                base.checked_prefix(original, path, days, days[first[arm]])
                changed = next((day for day, proposed in path["trigger_targets"].items()
                                if proposed != path["targets"][day]), None)
                if changed is None:
                    assert all(path[key] == original[key] for key in ("nav", "targets", "fills"))
                else:
                    base.checked_prefix(original, path, days, changed)
            paths[fee].append(books)
            for period, span in bounds.items():
                warm = ref["periods"][period][phase][fee]
                cold = launch["periods"][period][phase][fee]
                assert warm["original"] == cold["original"]
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                periods[period][phase][fee] = dict(original=warm["original"], equal_warm=warm["after_gate_equal"],
                                                  equal_cold=cold["after_gate_equal"], **values)
    print(f"{window} {capital}: 80 books; mature vol and frozen policy prefixes matched", flush=True)
    return (
        dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha,
             volatility=np.where(np.isfinite(volatility), volatility, None).tolist(),
             covariance=np.where(np.isfinite(covariance), covariance, None).tolist()),
        dict(paths=paths, periods=periods),
    )


def run():
    verify_boundary()
    folders = {"stress": stress.HERE, "launch": LAUNCH}
    paths = {name: folder / "results.json" for name, folder in folders.items()}
    archives = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
    hashes = {name: prior.digest(path) for name, path in paths.items()}
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for name, source in archives.items():
        assert source["capitals"] == list(stress.CAPITALS) and source["frozen_manifest"] == frozen.MANIFEST_SHA256
        assert source["script_sha256"] == prior.digest(folders[name] / "replay.py")
        assert source["protocol_sha256"] == prior.digest(folders[name] / "protocol.md")
    assert archives["launch"]["baseline_sha256"] == hashes["stress"]
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-selected-pair-inverse-vol-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {
                (window, capital): pool.submit(run_window, root, window, capital,
                                               archives["stress"]["windows"][window],
                                               archives["launch"]["windows"][window])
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
