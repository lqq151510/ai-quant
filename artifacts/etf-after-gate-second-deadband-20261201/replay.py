"""Apply the existing turnover tolerance to the actual equal-weight target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("capital_robustness_replay", PREVIOUS / "replay.py")
stress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress)
prior, after = stress.prior, stress.after
NAME = "second_deadband"
COMPARISONS = ("original", "after_gate_equal")


def classify(current, target, cap, threshold, symbols):
    l1 = sum(abs(target.get(s, 0.0) - current.get(s, 0.0)) for s in symbols)
    if not target:
        reason = "clear"
    elif {s for s, w in current.items() if w > 0} != {s for s, w in target.items() if w > 0}:
        reason = "membership"
    elif sum(current.values()) > cap + 1e-12:
        reason = "risk"
    elif l1 < threshold:
        reason = "skip_small"
    else:
        reason = "large"
    return dict(reason=reason, l1=l1, cap=cap)


def verify_boundary():
    symbols = ("a", "b")
    assert classify({"a": .16}, {"a": .32}, 1., .16, symbols)["reason"] == "large"
    assert classify({"a": .16}, {"a": .3199}, 1., .16, symbols)["reason"] == "skip_small"
    assert classify({"a": .16}, {"a": .15}, .15, .16, symbols)["reason"] == "risk"
    assert classify({"a": .001}, {}, 0., .16, symbols)["reason"] == "clear"
    assert classify({"a": .1}, {"a": .095, "b": .005}, 1., .16, symbols)["reason"] == "membership"


def replay(ctx, lib, phase, fee, baseline, days):
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    stream = inspect.getclosurevars(ctx.factory).nonlocals["oos_stream"]
    threshold = ctx.engine.policy_rebalance_thresholds(len(ctx.symbols))[0]
    assert threshold == .16
    sent, triggers, trace = {}, {}, {}

    def signal(state):
        decision = callback(state)
        if decision is None:
            return None
        day = state.date
        triggers[day] = dict(decision)
        active = day.year >= ctx.score_start_year
        target = after.follow_target(decision, active)
        if active:
            cap = float(stream.oos_hmm_exposure[schedule[day]])
            assert sum(target.values()) <= cap + 1e-12
            trace[day] = classify(state.weights, target, cap, threshold, ctx.symbols)
            if trace[day]["reason"] == "skip_small":
                return None
        sent[day] = target
        return target

    cost = stress.fee_model(ctx.engine, fee)
    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if phase == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = after.previous.record(book, sent, [])
    result.pop("events")
    result["trigger_targets"] = {str(day): target for day, target in triggers.items()}
    result["filter"] = {str(day): values for day, values in trace.items()}
    first = next(str(day) for day in schedule if day.year >= ctx.score_start_year)
    stop = days.index(first)
    assert result["nav"][:stop + 1] == baseline["nav"][:stop + 1]
    assert [f for f in result["fills"] if f[0] <= first] == [f for f in baseline["fills"] if f[0] <= first]
    assert {day: t for day, t in result["targets"].items() if day < first} == {
        day: t for day, t in baseline["targets"].items() if day < first
    }
    return book, cost, result


def summarize(rows, baseline):
    return stress.summarize([{fee: {"original": row[baseline], "after_gate_equal": row[NAME],
                                    "delta": row[f"delta_{baseline}"]}
                              for fee, row in phase.items()} for phase in rows])


def run_window(root, window, capital, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    original = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(original) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    forecast_sha = prior.digest(ctx.forecast_path)
    assert forecast_sha == archive["forecast_sha256"]
    assert days == archive["dates"] and ctx.symbols == archive["symbols"]
    source = archive["capitals"][str(capital)]
    periods = {period: [{} for _ in range(20)] for period in prior.PERIODS[window]}
    paths = {}
    for fee in stress.FEES:
        paths[fee] = []
        for phase, account in enumerate(source["paths"][fee]):
            book, cost, path = replay(ctx, lib, phase, fee, account["original"], days)
            paths[fee].append(path)
            for period, bounds in prior.PERIODS[window].items():
                old = source["periods"][period][phase][fee]
                metrics = stress.period_metrics(ctx, book, bounds, cost)
                periods[period][phase][fee] = dict(
                    **{key: old[key] for key in COMPARISONS}, **{NAME: metrics},
                    **{f"delta_{key}": {m: metrics[m] - old[key][m] for m in stress.METRICS}
                       for key in COMPARISONS},
                )
    print(f"{window} {capital}: 60 final-target filters replayed", flush=True)
    payload = dict(paths=paths, periods=periods, summary={
        period: {base: summarize(rows, base) for base in COMPARISONS} for period, rows in periods.items()
    })
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), payload


def run():
    baseline = PREVIOUS / "results.json"
    archived = json.loads(baseline.read_bytes())
    assert archived["script_sha256"] == prior.digest(PREVIOUS / "replay.py")
    assert archived["protocol_sha256"] == prior.digest(PREVIOUS / "protocol.md")
    assert archived["capitals"] == list(stress.CAPITALS)
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archived["frozen_manifest"] == frozen.MANIFEST_SHA256
    verify_boundary()
    windows = {name: {"capitals": {}} for name in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-final-deadband-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {(name, capital): pool.submit(run_window, root, name, capital, archived["windows"][name])
                     for name in windows for capital in stress.CAPITALS}
            for (name, capital), task in tasks.items():
                context, result = task.result()
                window = windows[name]
                assert not window["capitals"] or all(window[k] == v for k, v in context.items())
                window.update(context)
                window["capitals"][str(capital)] = result
    return dict(windows=windows, capitals=stress.CAPITALS, baseline_sha256=prior.digest(baseline),
                script_sha256=prior.digest(Path(__file__)), protocol_sha256=prior.digest(HERE / "protocol.md"),
                frozen_manifest=frozen.MANIFEST_SHA256)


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
