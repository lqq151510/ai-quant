"""Compare fitted within-pair weights with two controlled equal-weight variants."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from unittest.mock import patch

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "etf-third-buffer-ab-20261201"
spec = importlib.util.spec_from_file_location("pinned_third_buffer_replay", BASE / "replay.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
prior = base.prior
ARMS = ("sent_equal", "proposal_equal")


def uniform_allocator(original):
    tree = ast.parse(inspect.getsource(original))
    expected = ast.dump(ast.parse("tilt = 1.0 + 0.30 * np.tanh(asset_logits[top_idx])").body[0])
    (assignment,) = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                     and ast.dump(node) == expected]
    assignment.value = ast.parse("np.ones_like(asset_logits[top_idx])", mode="eval").body
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), "<equal-weight ETF proposals>", "exec"), namespace)
    return namespace[original.__name__]


def archived_targets(ctx, archived, equal=False):
    result = {}
    for iso, target in archived["targets"].items():
        day = pd.Timestamp(iso).date()
        total = sum(target.values())
        if equal and total and day.year >= ctx.score_start_year:
            selected = [symbol for symbol, weight in target.items() if weight > 0]
            result[day] = dict.fromkeys(selected, total / len(selected))
        else:
            result[day] = dict(target)
    return result


def record(book, targets, events):
    fills = [[str(r.date), r.symbol, r.side, int(r.filled_qty), float(r.price), int(round(r.notional * 100))]
             for r in book.orders.loc[book.orders.filled_qty > 0].itertuples()]
    return dict(nav=prior.cents(book.equity.nav), targets={str(d): t for d, t in targets.items()},
                fills=fills, events=events)


def proposal_book(ctx, lib, phase, fee, uniform):
    engine = ctx.engine
    original = engine._weights_from_policy_logits
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    observed, sent, events = {}, {}, []
    active = False

    def trace_selector(scores, weights, k, **kwargs):
        assert scores.shape == weights.shape == (4,) and k == 2
        selected = engine.select_buffered_top_k(scores, weights, k, **kwargs)
        names = [ctx.symbols[i] for i in selected]
        observed.update(scores=scores.tolist(), held_weights=weights.tolist(),
                        original_selected=names, selected=names)
        return selected

    def instrument(fn):
        tracked = FunctionType(fn.__code__, dict(fn.__globals__, select_buffered_top_k=trace_selector),
                               fn.__name__, fn.__defaults__, fn.__closure__)
        tracked.__kwdefaults__ = fn.__kwdefaults__
        return tracked

    ordinary_traced, uniform_traced = map(instrument, (original, uniform))

    def trace_allocation(*args, **kwargs):
        proposal = (uniform_traced if active else ordinary_traced)(*args, **kwargs)
        ordinary = original(*args, **kwargs) if active else proposal
        np.testing.assert_array_equal(ordinary > 0, proposal > 0)
        assert abs(float(ordinary.sum() - proposal.sum())) < 1e-12
        if active:
            assert len(set(proposal[proposal > 0])) <= 1
        observed.update(proposal=proposal.tolist(), ordinary_proposal=ordinary.tolist())
        return proposal

    def signal(state):
        nonlocal active
        day = state.date
        if day not in schedule:
            return None
        active = day.year >= ctx.score_start_year
        observed.clear()
        with patch.dict(callback.__globals__, {"_weights_from_policy_logits": trace_allocation}):
            target = callback(state)
        assert observed
        events.append(dict(date=str(day), next_open=str(ctx.calendar[schedule[day] + 1].date()),
                           active=active, **observed))
        if target is not None:
            sent[day] = dict(target)
        return target

    args = lib.base.sim_args(ctx, fee)
    book = engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if phase == 0:
        static = lib.base.refresh.static_ledger(engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    positions = {}
    for row in book.positions.itertuples():
        positions.setdefault(str(row.date), {})[row.symbol] = int(row.quantity)
    for row in events:
        row["next_quantity"] = [positions.get(row["next_open"], {}).get(s, 0) for s in ctx.symbols]
    return book, record(book, sent, events)


def comparative_summary(rows, arm):
    return base.summarize([{fee: {"original": entry["original"], "challenger": entry[arm],
                                  "delta": entry[f"delta_{arm}"]}
                            for fee, entry in case.items()} for case in rows])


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
    uniform = uniform_allocator(ctx.engine._weights_from_policy_logits)
    paths = {}
    periods = {period: [{} for _ in range(20)] for period in prior.PERIODS[window]}
    for fee in prior.FEES:
        paths[fee] = []
        for phase, slot in enumerate(archive["paths"][fee]):
            args = lib.base.sim_args(ctx, fee)
            schedule = lib.base.schedule(ctx, phase)
            a = slot["original"]
            targets_a = archived_targets(ctx, a)
            targets_b = archived_targets(ctx, a, equal=True)
            assert targets_a.keys() == targets_b.keys()
            for day, target in targets_b.items():
                assert target.keys() == targets_a[day].keys()
                assert abs(sum(target.values()) - sum(targets_a[day].values())) < 1e-12
            replays = {"original": lib.base.refresh.static_ledger(
                           ctx.engine, targets_a, ctx.calendar, ctx.bars, ctx.actions, args),
                       "sent_equal": lib.base.refresh.static_ledger(
                           ctx.engine, targets_b, ctx.calendar, ctx.bars, ctx.actions, args)}
            lib.reconcile(ctx, replays["original"], targets_a, schedule)
            lib.reconcile(ctx, replays["sent_equal"], targets_b, schedule)
            assert record(replays["original"], targets_a, a["events"]) == a
            book_c, path_c = proposal_book(ctx, lib, phase, fee, uniform)
            replays["proposal_equal"] = book_c
            first = next(day for day in schedule if day.year >= ctx.score_start_year)
            for arm in ARMS:
                lib.base.refresh.same_prefix(replays["original"], replays[arm], first)
            paths[fee].append(dict(original=a, sent_equal=record(replays["sent_equal"], targets_b, []),
                                   proposal_equal=path_c))
            for period, bounds in prior.PERIODS[window].items():
                values = {arm: base.period_metrics(ctx, book, bounds) for arm, book in replays.items()}
                assert values["original"] == archive["periods"][period][phase][fee]["original"]
                periods[period][phase][fee] = dict(
                    **values, **{f"delta_{arm}": {key: values[arm][key] - values["original"][key]
                                                 for key in base.METRICS} for arm in ARMS}
                )
    print(f"{window}: 120 books, archived baseline and both equal weighting variants checked", flush=True)
    summary = {period: {arm: comparative_summary(cases, arm) for arm in ARMS} for period, cases in periods.items()}
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha, paths=paths,
                periods=periods, summary=summary)


def run():
    old = BASE / "results.json"
    archive = json.loads(old.read_bytes())
    assert archive["script_sha256"] == prior.digest(BASE / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-two-selected-weighting-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {name: pool.submit(run_window, root, name, archive["windows"][name])
                    for name in prior.PERIODS}
            windows = {name: job.result() for name, job in jobs.items()}
    return dict(windows=windows, archive_sha256=prior.digest(old), frozen_manifest=frozen.MANIFEST_SHA256,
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
