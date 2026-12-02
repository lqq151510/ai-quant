"""Keep the live trade decision and equalize the target only after it is emitted."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-two-selected-weighting-20261201"
spec = importlib.util.spec_from_file_location("pinned_two_etf_weighting", PREVIOUS / "replay.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base, prior = previous.base, previous.prior
OPPONENTS = ("original", "sent_equal", "proposal_equal")
NAME = "after_gate_equal"


def follow_target(target, use_equal):
    if use_equal and target:
        assert all(weight > 0 for weight in target.values())
        return dict.fromkeys(target, sum(target.values()) / len(target))
    return dict(target)


def replay(ctx, lib, phase, fee, baseline, days):
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    sent, trigger = {}, {}

    def signal(state):
        day = state.date
        decision = callback(state)
        if decision is None:
            return None
        assert day in schedule
        trigger[day] = dict(decision)
        adjusted = follow_target(decision, day.year >= ctx.score_start_year)
        assert adjusted.keys() == decision.keys()
        assert abs(sum(adjusted.values()) - sum(decision.values())) < 1e-12
        sent[day] = adjusted
        return adjusted

    args = lib.base.sim_args(ctx, fee)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if phase == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = previous.record(book, sent, [])
    result.pop("events")
    result["trigger_targets"] = {str(day): weights for day, weights in trigger.items()}
    first = next(str(day) for day in schedule if day.year >= ctx.score_start_year)
    stop = days.index(first)
    assert result["nav"][:stop + 1] == baseline["nav"][:stop + 1]
    assert [f for f in result["fills"] if f[0] <= first] == [f for f in baseline["fills"] if f[0] <= first]
    assert {d: t for d, t in result["targets"].items() if d < first} == {
        d: t for d, t in baseline["targets"].items() if d < first
    }
    return book, result


def comparative_summary(cases, arm):
    return base.summarize([{fee: {"original": entry[arm], "challenger": entry[NAME],
                                  "delta": entry[f"delta_{arm}"]}
                            for fee, entry in case.items()} for case in cases])


def run_window(root, window, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_policy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, window, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    assert days == archive["dates"] and ctx.symbols == archive["symbols"]
    forecast_sha = prior.digest(ctx.forecast_path)
    assert forecast_sha == archive["forecast_sha256"]
    paths = {}
    periods = {period: [{} for _ in range(20)] for period in prior.PERIODS[window]}
    for fee in prior.FEES:
        paths[fee] = []
        for phase, slot in enumerate(archive["paths"][fee]):
            book, result = replay(ctx, lib, phase, fee, slot["original"], days)
            paths[fee].append(result)
            for period, bounds in prior.PERIODS[window].items():
                old = archive["periods"][period][phase][fee]
                metrics = base.period_metrics(ctx, book, bounds)
                values = {arm: old[arm] for arm in OPPONENTS}
                periods[period][phase][fee] = dict(
                    **values, **{NAME: metrics},
                    **{f"delta_{arm}": {key: metrics[key] - values[arm][key] for key in base.METRICS}
                       for arm in OPPONENTS}
                )
    print(f"{window}: 40 independent post-trigger equal-weight paths checked", flush=True)
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha, paths=paths, periods=periods,
                summary={period: {arm: comparative_summary(cases, arm) for arm in OPPONENTS}
                         for period, cases in periods.items()})


def run():
    data = PREVIOUS / "results.json"
    archive = json.loads(data.read_bytes())
    assert archive["script_sha256"] == prior.digest(PREVIOUS / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-after-gate-equal-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {name: pool.submit(run_window, root, name, archive["windows"][name])
                    for name in prior.PERIODS}
            windows = {name: job.result() for name, job in jobs.items()}
    return dict(windows=windows, comparison_sha256=prior.digest(data), frozen_manifest=frozen.MANIFEST_SHA256,
                script_sha256=prior.digest(Path(__file__)), protocol_sha256=prior.digest(HERE / "protocol.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh result file")
    result = run()
    with args.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
