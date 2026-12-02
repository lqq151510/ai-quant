"""Replay rank-only centering of the frozen per-ETF raw scores."""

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
DECLINE = HERE.parent / "etf-cap-decline-overlay-20261201"
spec = importlib.util.spec_from_file_location("pinned_cap_decline", DECLINE / "replay.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
stress, prior = base.stress, base.prior
ARMS, CUTOFF = base.ARMS, base.CUTOFF
LOOKBACK = 230
MIN_HISTORY = 20


def center_scores(raw, symbols, first):
    assert raw.dtype == np.float32 and raw.ndim == 2 and raw.shape[1] == len(symbols)
    assert len(set(symbols)) == len(symbols) and 0 <= first and np.isfinite(raw).all()
    centered = raw.copy()
    for index in range(max(first, MIN_HISTORY), len(raw)):
        current = raw[index]
        mean = raw[max(0, index - LOOKBACK):index].mean(axis=0, dtype=np.float64)
        innovation = current.astype(np.float64) - mean
        order = sorted(range(len(symbols)), key=lambda i: (-innovation[i], -float(current[i]), symbols[i]))
        centered[index, order] = np.sort(current)[::-1]
    return centered


def verify_boundary():
    symbols = ("b", "a", "c", "d")
    raw = np.tile([0, 0, 100, 100], (MIN_HISTORY + 2, 1)).astype(np.float32)
    raw[MIN_HISTORY:] = [5, 5, 9, 7]
    test = center_scores(raw, symbols, 0)
    np.testing.assert_array_equal(test[:MIN_HISTORY], raw[:MIN_HISTORY])
    np.testing.assert_array_equal(test[MIN_HISTORY], [7, 9, 5, 5])
    np.testing.assert_array_equal(center_scores(raw, symbols, MIN_HISTORY + 1)[MIN_HISTORY], raw[MIN_HISTORY])
    raw[:MIN_HISTORY, 0] = 1
    raw[MIN_HISTORY, 0] = 6
    np.testing.assert_array_equal(center_scores(raw, symbols, 0)[MIN_HISTORY], [9, 7, 6, 5])

    raw = np.tile([0, 0, 100, 100], (LOOKBACK + 2, 1)).astype(np.float32)
    raw[0, :2] = [1e6, -1e6]
    raw[LOOKBACK:] = [5, 5, 9, 7]
    test = center_scores(raw, symbols, 0)
    np.testing.assert_array_equal(test[LOOKBACK], [5, 9, 7, 5])
    np.testing.assert_array_equal(test[LOOKBACK + 1], [7, 9, 5, 5])
    np.testing.assert_array_equal(center_scores(raw[:-1], symbols, 0), test[:-1])
    np.testing.assert_array_equal(np.sort(test, axis=1), np.sort(raw, axis=1))


def make_factories(lib, ctx):
    with np.load(ctx.forecast_path, allow_pickle=False) as archive:
        assert pd.DatetimeIndex(archive["dates"]).equals(ctx.calendar)
        assert archive["symbols"].tolist() == ctx.symbols
        raw = archive["adaptive"]
        inputs = dict(dates=ctx.calendar, oos_uncertainty=archive["uncertainty"],
                      vol_feats=archive["vol_feats"], oos_hmm_exposure=archive["hmm_cap"])
    assert raw.shape == (len(ctx.calendar), len(ctx.symbols))
    starts = {"warm": next(i for i, day in enumerate(ctx.calendar) if day.year >= ctx.score_start_year), "cold": 0}
    factories, routes, first_changes = {}, {}, {}
    make = lib.base.original_ledger.policy_constructor(ctx.engine)
    _, original_smooth = make(SimpleNamespace(oos_alpha=raw, **inputs), ctx.symbols, 20, 2)
    for arm in ARMS:
        first = starts[arm]
        route = center_scores(raw, ctx.symbols, first)
        assert route.dtype == raw.dtype
        np.testing.assert_array_equal(np.sort(route, axis=1), np.sort(raw, axis=1))
        np.testing.assert_array_equal(route[:max(first, MIN_HISTORY)], raw[:max(first, MIN_HISTORY)])
        for stop in (first, max(first, MIN_HISTORY) + 1, (first + len(raw)) // 2, len(raw) - 1):
            prefix = center_scores(raw[:stop], ctx.symbols, first)
            np.testing.assert_array_equal(prefix, route[:stop])
        factory, smooth = make(SimpleNamespace(oos_alpha=route, **inputs), ctx.symbols, 20, 2)
        changed = np.flatnonzero(np.any(route != raw, axis=1))
        untouched = int(changed[0]) if len(changed) else len(raw)
        np.testing.assert_array_equal(smooth[:untouched], original_smooth[:untouched])
        factories[arm], routes[arm] = factory, route.tolist()
        first_changes[arm] = str(ctx.calendar[untouched].date()) if untouched < len(raw) else None
    return factories, routes, first_changes


def replay(ctx, lib, factory, schedule, cost):
    callback = factory(decisions=schedule)
    targets = {}

    def signal(state):
        target = callback(state)
        if target is not None:
            assert state.date in schedule
            targets[state.date] = dict(target)
        return target

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, targets, schedule)
    if next(iter(schedule)) == ctx.calendar[0].date():
        static = lib.base.refresh.static_ledger(ctx.engine, targets, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = stress.after.previous.record(book, targets, [])
    result.pop("events")
    return book, result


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
    forecast_sha = prior.digest(ctx.forecast_path)
    assert archived["dates"] == days and archived["symbols"] == ctx.symbols
    assert archived["forecast_sha256"] == forecast_sha
    factories, scores, first_changes = make_factories(lib, ctx)
    ref = archived["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, entry in enumerate(ref["paths"][fee]):
            original = entry["original"]
            schedule = lib.base.schedule(ctx, phase)
            outputs = {arm: replay(ctx, lib, factories[arm], schedule, cost) for arm in ARMS}
            books = {arm: output[1] for arm, output in outputs.items()}
            for arm in ARMS:
                if first_changes[arm] is None:
                    assert books[arm] == {key: original[key] for key in books[arm]}
                else:
                    base.checked_prefix(original, books[arm], days, first_changes[arm])
            paths[fee].append(books)
            for period, span in bounds.items():
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                periods[period][phase][fee] = dict(original=ref["periods"][period][phase][fee]["original"],
                                                  **values)
    print(f"{window} {capital}: 80 books, first score change and no-lookahead prefixes matched", flush=True)
    return (
        dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha, scores=scores),
        dict(paths=paths, periods=periods),
    )


def run():
    verify_boundary()
    folder = stress.HERE
    path = folder / "results.json"
    archive = json.loads(path.read_bytes())
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    assert archive["script_sha256"] == prior.digest(folder / "replay.py")
    assert archive["protocol_sha256"] == prior.digest(folder / "protocol.md")
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-causal-score-centering-") as temporary:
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
