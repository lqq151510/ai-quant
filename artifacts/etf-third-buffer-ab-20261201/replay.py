"""Replay one change to the terminal third-place incumbent buffer on archived ETF inputs."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import inspect
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import FunctionType
from unittest.mock import patch

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent / "etf-matched-equal-allocation-20261128"
STAGGER = HERE.parent / "etf-staggered-rebalance-20261128"
spec = importlib.util.spec_from_file_location("archived_etf_inputs", STAGGER / "replay.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
METRICS = ("return", "drawdown", "turnover", "buy_510300", "fills")


def patched_selector(original):
    # Compile the same selector with only the third-ranked incumbent's retention clause changed.
    tree = ast.parse(inspect.getsource(original))
    before = ast.dump(ast.parse("in_buffer or within_margin", mode="eval").body)
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.dump(node.test) == before]
    (clause,) = matches
    clause.test = ast.parse("(in_buffer and idx != ranked_desc[k]) or within_margin", mode="eval").body
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), "<third-place buffer experiment>", "exec"), namespace)
    return namespace[original.__name__]


def check_threshold(original, alternate):
    held = np.array([0.45, 0., 0.45, 0.])
    with_two_trailing_holds = np.array([0., 0., 0.45, 0.45])
    margin = 0.55
    cases = [
        (np.nextafter(margin, 0.), held, [0, 2]),
        (margin, held, [0, 1]),
        (np.nextafter(margin, 1.), held, [0, 1]),
        (margin, with_two_trailing_holds, [0, 2]),
    ]
    for score, weights, expected in cases:
        scores = np.array([2., score, 0., -2.])
        assert alternate(scores, weights, 2, swap_margin=margin, max_drop=1).tolist() == expected
        assert original(scores, weights, 2, swap_margin=margin, max_drop=1).tolist() == [0, 2]


def replay(ctx, lib, phase, fee, arm, alternate):
    engine = ctx.engine
    original = engine.select_buffered_top_k
    allocator = engine._weights_from_policy_logits
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    events, sent = [], {}
    active = False
    observed = {}

    def select(scores, weights, k, **kwargs):
        assert scores.shape == weights.shape == (4,) and k == 2
        assert kwargs == {"swap_margin": .55, "max_drop": 1}
        before = original(scores, weights, k, **kwargs)
        after = alternate(scores, weights, k, **kwargs) if active else before
        held = set(np.flatnonzero(weights > 1e-3))
        if len(held) >= k:
            assert len(held.intersection(after)) >= k - 1
        if not np.array_equal(before, after):
            ranking = np.argsort(scores)[::-1]
            removed = set(before) - set(after)
            added = set(after) - set(before)
            third = int(ranking[2])
            assert removed == {third} and len(added) == 1 and third in held
            assert max(scores[i] for i in ranking if i not in held) - scores[third] >= .55
        observed.update(scores=scores.tolist(), held_weights=weights.tolist(),
                        original_selected=[ctx.symbols[i] for i in before],
                        selected=[ctx.symbols[i] for i in after])
        return after

    tracked = FunctionType(allocator.__code__, dict(allocator.__globals__, select_buffered_top_k=select),
                           allocator.__name__, allocator.__defaults__, allocator.__closure__)
    tracked.__kwdefaults__ = allocator.__kwdefaults__

    def signal(state):
        nonlocal active
        if state.date not in schedule:
            return callback(state)
        active = arm == "challenger" and state.date.year >= ctx.score_start_year
        observed.clear()
        with patch.dict(callback.__globals__, {"_weights_from_policy_logits": tracked}):
            target = callback(state)
        assert observed
        if target is not None:
            sent[state.date] = dict(target)
        events.append(dict(date=state.date.isoformat(), active=active, **observed,
                           next_open=ctx.calendar[schedule[state.date] + 1].date().isoformat()))
        return target

    args = lib.base.sim_args(ctx, fee)
    book = engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    assert [row["date"] for row in events] == list(map(str, schedule))
    if phase == 0:
        static = lib.base.refresh.static_ledger(engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    positions = {}
    for row in book.positions.itertuples():
        positions.setdefault(str(row.date), {})[row.symbol] = int(row.quantity)
    for row in events:
        quantities = positions.get(row["next_open"], {})
        row["next_quantity"] = [quantities.get(symbol, 0) for symbol in ctx.symbols]
    fills = [[str(r.date), r.symbol, r.side, int(r.filled_qty), float(r.price), int(round(r.notional * 100))]
             for r in book.orders.loc[book.orders.filled_qty > 0].itertuples()]
    result = dict(nav=prior.cents(book.equity.nav), targets={str(d): t for d, t in sent.items()},
                  fills=fills, events=events)
    return result, book


def period_metrics(ctx, book, bounds):
    equity, orders = book.equity, book.orders
    start, end = bounds
    previous = equity.loc[equity.date < start, "nav"].iloc[-1]
    inside = equity[equity.date.between(start, end)]
    trades = orders[orders.date.between(start, end)]
    values = ctx.engine.summarize(inside, trades, float(previous))
    return {"return": values["net_return"], "drawdown": values["max_drawdown"],
            "turnover": values["traded_notional_over_average_nav"],
            "buy_510300": int((trades.symbol.eq("510300") & trades.side.eq("buy") & trades.filled_qty.gt(0)).sum()),
            "fills": values["filled_orders"]}


def summarize(cases):
    by_fee = {}
    for fee in prior.FEES:
        deltas = [row[fee]["delta"] for row in cases]
        by_fee[fee] = dict(
            median={key: median(d[key] for d in deltas) for key in METRICS},
            range={key: [min(d[key] for d in deltas), max(d[key] for d in deltas)] for key in METRICS},
            higher_return=sum(d["return"] > 0 for d in deltas),
            no_deeper_drawdown=sum(d["drawdown"] <= 0 for d in deltas),
            higher_turnover=sum(d["turnover"] > 0 for d in deltas),
            buy_510300_totals={arm: sum(row[fee][arm]["buy_510300"] for row in cases)
                               for arm in ("original", "challenger")},
        )
    return dict(by_fee=by_fee, joint=[i for i, row in enumerate(cases) if
                                     all(row[fee]["delta"]["return"] > 0 and row[fee]["delta"]["drawdown"] <= 0
                                         for fee in prior.FEES)])


def run_window(root, name, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "archived_etf_policy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, name, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    dates = list(map(str, ctx.calendar.date))
    assert dates == archive["dates"] and ctx.symbols == archive["symbols"]
    selector = ctx.engine.select_buffered_top_k
    alternate = patched_selector(selector)
    check_threshold(selector, alternate)
    bounds = prior.PERIODS[name]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {}
    for fee in prior.FEES:
        paths[fee] = []
        for phase, slot in enumerate(archive["books"][fee]["full"]):
            a, book_a = replay(ctx, lib, phase, fee, "original", alternate)
            b, book_b = replay(ctx, lib, phase, fee, "challenger", alternate)
            for key in ("nav", "targets", "fills"):
                assert a[key] == slot["ai"][key], (name, fee, phase, key)
            first = next(row["date"] for row in b["events"] if row["active"])
            lib.base.refresh.same_prefix(book_a, book_b, pd.Timestamp(first).date())
            assert [(row["date"], row["next_open"]) for row in a["events"]] == [
                (row["date"], row["next_open"]) for row in b["events"]]
            assert all(old == new for old, new in zip(a["events"], b["events"], strict=True)
                       if new["date"] < first)
            paths[fee].append(dict(original=a, challenger=b))
            for period, span in bounds.items():
                left, right = period_metrics(ctx, book_a, span), period_metrics(ctx, book_b, span)
                reference = archive["periods"][period]["single"]["anchors"][phase][fee]["ai"]
                assert all(abs(left[key] - reference[key]) <= 1e-12
                           for key in ("return", "drawdown", "turnover", "fills"))
                periods[period][phase][fee] = dict(original=left, challenger=right,
                                                  delta={key: right[key] - left[key] for key in METRICS})
    print(f"{name}: 40 A and 40 B paths checked", flush=True)
    return dict(dates=dates, symbols=ctx.symbols, paths=paths, periods=periods,
                forecast_sha256=prior.digest(ctx.forecast_path),
                summary={period: summarize(cases) for period, cases in periods.items()})


def run():
    archive_path = MATCHED / "results.json"
    archive = json.loads(archive_path.read_bytes())
    assert archive["script_sha256"] == prior.digest(MATCHED / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-third-buffer-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            pending = {name: pool.submit(run_window, root, name, archive["windows"][name]) for name in prior.PERIODS}
            windows = {name: job.result() for name, job in pending.items()}
    return dict(windows=windows, archive_sha256=prior.digest(archive_path), frozen_manifest=frozen.MANIFEST_SHA256,
                script_sha256=prior.digest(Path(__file__)), protocol_sha256=prior.digest(HERE / "protocol.md"))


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
