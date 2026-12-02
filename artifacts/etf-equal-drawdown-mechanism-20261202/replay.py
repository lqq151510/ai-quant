"""Retain original ETF proportions on an emitted net exposure reduction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import importlib.util

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ALIGNED = HERE.parent / "etf-equal-maturity-aligned-20261202"
spec = importlib.util.spec_from_file_location("maturity_aligned_threshold", ALIGNED / "replay.py")
aligned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aligned)
inverse, prior, stress = aligned.inverse, aligned.prior, aligned.stress
MODES = ("warm", "cold")


def allocation(proposed, estimates, held):
    equal = aligned.maturity_equal(proposed, estimates)
    if equal is proposed:
        return proposed, False
    if fsum(held.values()) > fsum(proposed.values()):
        return proposed, True
    return equal, False


def boundaries():
    raw, vol = {"a": .375, "b": .125}, {"a": .06, "b": .04}
    assert allocation(raw, vol, {"a": .40, "b": .20}) == (raw, True)
    assert allocation(raw, vol, {"a": .25, "b": .25}) == ({"a": .25, "b": .25}, False)
    assert allocation(raw, vol, {}) == ({"a": .25, "b": .25}, False)
    assert allocation(raw, {"a": .06}, {}) == (raw, False)
    for target in (None, {}, {"a": .5}):
        assert allocation(target, vol, {"a": .80}) == (target, False)


def replay(ctx, lib, schedule, start, volatility, cost):
    callback = ctx.factory(decisions=schedule)
    sent, raw, reductions = {}, {}, []

    def signal(state):
        target = callback(state)
        if target is None:
            return None
        day, i = state.date, schedule[state.date]
        adjusted = target
        if i >= start:
            estimates = dict(zip(ctx.symbols, volatility[i], strict=True))
            adjusted, is_reduction = allocation(target, estimates, state.weights)
            if is_reduction:
                reductions.append(day.isoformat())
        assert target.keys() == adjusted.keys() and abs(fsum(target.values()) - fsum(adjusted.values())) <= 1e-12
        raw[day.isoformat()] = dict(target)
        sent[day] = dict(adjusted)
        return adjusted

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if next(iter(schedule)) == ctx.calendar[0].date():
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    record = stress.after.previous.record(book, sent, [])
    record.pop("events")
    return book, dict(record, trigger_targets=raw, kept_on_reduction=reductions)


def run_window(root, window, capital, sources):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    frozen = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(frozen) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= aligned.CUTOFF
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    dates = list(map(str, ctx.calendar.date))
    forecast = prior.digest(ctx.forecast_path)
    for source in sources.values():
        assert source["dates"] == dates and source["symbols"] == ctx.symbols and source["forecast_sha256"] == forecast
    volatility, _ = inverse.market_statistics(root, ctx)
    np.testing.assert_array_equal(volatility, np.asarray(sources["aligned"]["volatility"], dtype=float))
    first = {"warm": next(i for i, day in enumerate(ctx.calendar) if day.year >= ctx.score_start_year),
             "cold": aligned.FIRST_MATURE}
    prep_period, prep_span = aligned.launch_runner.PREPARATION[window]
    controls = {name: data["capitals"][str(capital)] for name, data in sources.items()}
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    preparation = {prep_period: [{} for _ in range(20)]}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, reference in enumerate(controls["stress"]["paths"][fee]):
            schedule = lib.base.schedule(ctx, phase)
            outputs = {mode: replay(ctx, lib, schedule, first[mode], volatility, cost) for mode in MODES}
            original = reference["original"]
            records = {mode: path for mode, (_, path) in outputs.items()}
            for mode, path in records.items():
                inverse.base.checked_prefix(original, path, dates, dates[first[mode]])
                changed = next((day for day in path["targets"] if path["targets"][day] != path["trigger_targets"][day]), None)
                if changed is None:
                    assert all(path[key] == original[key] for key in ("nav", "targets", "fills"))
                else:
                    inverse.base.checked_prefix(original, path, dates, changed)
            paths[fee].append(records)
            for period, span in bounds.items():
                a = controls["stress"]["periods"][period][phase][fee]
                d = controls["aligned"]["periods"][period][phase][fee]
                assert a["original"] == d["original"]
                periods[period][phase][fee] = dict(
                    original=a["original"], equal_warm=a["after_gate_equal"], equal_cold=d["maturity_equal"],
                    **{mode: stress.period_metrics(ctx, book, span, cost) for mode, (book, _) in outputs.items()},
                )
            prep = controls["aligned"]["periods"][prep_period][phase][fee]
            preparation[prep_period][phase][fee] = dict(
                original=prep["original"], equal_cold=prep["maturity_equal"],
                cold=aligned.launch_runner.evaluate(ctx, outputs["cold"][0], prep_span, cost),
            )
    print(f"{window} {capital}: 80 net-reduction comparisons checked", flush=True)
    market = dict(dates=dates, symbols=ctx.symbols, forecast_sha256=forecast,
                  volatility=np.where(np.isfinite(volatility), volatility, None).tolist())
    return market, dict(paths=paths, periods=periods, preparation=preparation)


def run():
    boundaries()
    paths = {name: folder / "results.json" for name, folder in (("aligned", ALIGNED), ("stress", stress.HERE))}
    inputs = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
    hashes = {name: prior.digest(path) for name, path in paths.items()}
    assert inputs["aligned"]["archives_sha256"]["stress"] == hashes["stress"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert all(source["frozen_manifest"] == frozen.MANIFEST_SHA256 and source["capitals"] == list(stress.CAPITALS)
               for source in inputs.values())
    windows = {name: {"capitals": {}} for name in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-equal-reduction-gate-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            jobs = {
                (window, capital): pool.submit(run_window, root, window, capital,
                                               {key: item["windows"][window] for key, item in inputs.items()})
                for window in windows for capital in stress.CAPITALS
            }
            for (window, capital), future in jobs.items():
                market, case = future.result()
                row = windows[window]
                assert not row["capitals"] or all(row[key] == value for key, value in market.items())
                row.update(market)
                row["capitals"][str(capital)] = case
    return dict(windows=windows, capitals=stress.CAPITALS, archives_sha256=hashes,
                frozen_manifest=frozen.MANIFEST_SHA256,
                input_sha256={file.name: prior.digest(file) for file in (Path(__file__), HERE / "protocol.md")})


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
