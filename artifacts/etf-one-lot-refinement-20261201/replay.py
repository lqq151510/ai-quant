"""Compare frozen opening fills with one constrained additional lot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from opening import make_rebalance


HERE = Path(__file__).resolve().parent
STRESS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("pinned_cost_stress", STRESS / "replay.py")
stress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress)
prior = stress.prior
ARMS = ("original", "warm", "cold")
CUTOFF = pd.Timestamp("2022-12-30")


def replay(ctx, lib, schedule, cost, arm):
    simulate = ctx.engine.simulate
    ledger = SimpleNamespace(**simulate.__globals__)
    callback = ctx.factory(decisions=schedule)
    days = tuple(ctx.calendar.date)
    previous_day = dict(zip(days[1:], days))
    targets, openings = {}, {}

    def active(day):
        return arm != "warm" or previous_day[day].year >= ctx.score_start_year

    def signal(state):
        proposed = callback(state)
        if proposed is not None:
            targets[state.date] = dict(proposed)
        return proposed

    rebalance = make_rebalance(ledger, active, openings, apply=arm != "original")
    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    with patch.dict(simulate.__globals__, {"_rebalance": rebalance}):
        book = simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, targets, schedule)
    result = stress.after.previous.record(book, targets, [])
    result.pop("events")
    result["openings"] = openings
    assert set(openings) == {str(days[schedule[day] + 1]) for day in targets}
    return book, result


def checked_prefix(original, warm, days, first):
    stop = days.index(first)
    assert original["nav"][:stop + 1] == warm["nav"][:stop + 1]
    assert [fill for fill in original["fills"] if fill[0] <= first] == [
        fill for fill in warm["fills"] if fill[0] <= first
    ]
    assert {day: target for day, target in original["targets"].items() if day < first} == {
        day: target for day, target in warm["targets"].items() if day < first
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
    forecast_sha = prior.digest(ctx.forecast_path)
    assert archived["dates"] == days and archived["symbols"] == ctx.symbols
    assert archived["forecast_sha256"] == forecast_sha
    ref = archived["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, original in enumerate(ref["paths"][fee]):
            schedule = lib.base.schedule(ctx, phase)
            first = next(str(day) for day in schedule if day.year >= ctx.score_start_year)
            outputs = {arm: replay(ctx, lib, schedule, cost, arm) for arm in ARMS}
            books = {arm: record[1] for arm, record in outputs.items()}
            assert all(books["original"][key] == original["original"][key] for key in ("nav", "targets", "fills"))
            checked_prefix(books["original"], books["warm"], days, first)
            paths[fee].append(books)
            for period, span in bounds.items():
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                assert values["original"] == ref["periods"][period][phase][fee]["original"]
                periods[period][phase][fee] = values
    print(f"{window} {capital}: 120 books, original archive and warmup prefix matched", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), dict(paths=paths, periods=periods)


def run():
    path = STRESS / "results.json"
    archive = json.loads(path.read_bytes())
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    assert archive["script_sha256"] == prior.digest(STRESS / "replay.py")
    assert archive["protocol_sha256"] == prior.digest(STRESS / "protocol.md")
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-one-lot-refinement-") as temporary:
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
    paths = [Path(__file__), HERE / "opening.py", HERE / "protocol.md"]
    return dict(windows=windows, capitals=stress.CAPITALS, archive_sha256=prior.digest(path),
                frozen_manifest=frozen.MANIFEST_SHA256, input_sha256={p.name: prior.digest(p) for p in paths})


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
