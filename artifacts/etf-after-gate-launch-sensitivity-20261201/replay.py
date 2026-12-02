"""Enable the frozen weighting candidates from cash and score the old warmup periods."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
LAST = HERE.parent / "etf-after-gate-directional-filter-20261201"
spec = importlib.util.spec_from_file_location("pinned_directional_filter", LAST / "replay.py")
directional = importlib.util.module_from_spec(spec)
spec.loader.exec_module(directional)
deadband, stress, prior = directional.deadband, directional.stress, directional.prior
ARMS = ("original", "after_gate_equal", "second_deadband", "directional_filter")
PREPARATION = {
    "early": ("2016H2", (date(2016, 7, 1), date(2016, 12, 31))),
    "late": ("2019", (date(2019, 1, 1), date(2019, 12, 31))),
}


def evaluate(ctx, book, bounds, cost):
    if bool((book.equity.date < bounds[0]).any()):
        return stress.period_metrics(ctx, book, bounds, cost)

    # The first slice has no previous close; the denominator is the starting cash.
    # The row is only passed to the summary helper, always outside the metric interval.
    opening = pd.DataFrame({"date": [bounds[0] - timedelta(days=1)], "nav": [ctx.capital]})
    equity = pd.concat([opening, book.equity[["date", "nav"]]], ignore_index=True)
    return stress.period_metrics(ctx, SimpleNamespace(equity=equity, orders=book.orders), bounds, cost)


def summarize(rows, arm):
    return stress.summarize([{fee: {"original": row["original"], "after_gate_equal": row[arm],
                                    "delta": row[f"delta_{arm}"]}
                              for fee, row in phase.items()} for phase in rows])


def run_window(root, window, capital, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    core = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(core) | {"capital": float(capital), "score_start_year": core.calendar[0].year}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    assert days == archive["dates"] and ctx.symbols == archive["symbols"]
    forecast_sha = prior.digest(ctx.forecast_path)
    assert forecast_sha == archive["forecast_sha256"]
    previous = archive["capitals"][str(capital)]
    prep_period, prep_span = PREPARATION[window]
    bounds = {prep_period: prep_span, **prior.PERIODS[window]}
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {}
    for fee in stress.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        paths[fee] = []
        for phase, case in enumerate(previous["paths"][fee]):
            saved = case["original"]
            results, books = {}, {}
            for arm in ARMS[:2]:
                books[arm], results[arm] = stress.replay(ctx, lib, phase, cost, arm)
                assert results[arm]["nav"][:phase + 1] == [capital * 100] * (phase + 1)
            assert results["original"] == saved
            for arm, runner in zip(ARMS[2:], (deadband.replay, directional.replay), strict=True):
                books[arm], used_cost, results[arm] = runner(ctx, lib, phase, fee, saved, days)
                assert used_cost == cost
            first = ctx.calendar[phase].date()
            for arm in ARMS[1:]:
                lib.base.refresh.same_prefix(books["original"], books[arm], first)
            paths[fee].append(results)
            for period, span in bounds.items():
                values = {arm: evaluate(ctx, book, span, cost) for arm, book in books.items()}
                if period != prep_period:
                    assert values["original"] == previous["periods"][period][phase][fee]["original"]
                periods[period][phase][fee] = dict(
                    **values,
                    **{f"delta_{arm}": {m: values[arm][m] - values["original"][m] for m in stress.METRICS}
                       for arm in ARMS[1:]},
                )
    print(f"{window} {capital}: 240 frozen cash-launch books checked", flush=True)
    result = dict(paths=paths, periods=periods, summary={
        period: {arm: summarize(cases, arm) for arm in ARMS[1:]} for period, cases in periods.items()
    })
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), result


def run():
    baseline = PREVIOUS / "results.json"
    archive = json.loads(baseline.read_bytes())
    for directory in (PREVIOUS, LAST, directional.PREVIOUS):
        source = archive if directory == PREVIOUS else json.loads((directory / "results.json").read_bytes())
        assert source["script_sha256"] == prior.digest(directory / "replay.py")
        assert source["protocol_sha256"] == prior.digest(directory / "protocol.md")
        assert source["capitals"] == list(stress.CAPITALS)
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    directional.verify_boundary()
    windows = {name: {"capitals": {}} for name in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-cash-launch-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {(name, capital): pool.submit(run_window, root, name, capital, archive["windows"][name])
                     for name in windows for capital in stress.CAPITALS}
            for (name, capital), task in tasks.items():
                identity, payload = task.result()
                result = windows[name]
                assert not result["capitals"] or all(result[k] == v for k, v in identity.items())
                result.update(identity)
                result["capitals"][str(capital)] = payload
    return dict(windows=windows, capitals=stress.CAPITALS, baseline_sha256=prior.digest(baseline),
                frozen_manifest=frozen.MANIFEST_SHA256, script_sha256=prior.digest(Path(__file__)),
                protocol_sha256=prior.digest(HERE / "protocol.md"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    arguments = cli.parse_args()
    if arguments.out.exists():
        cli.error("Choose a fresh result file")
    result = run()
    with arguments.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
