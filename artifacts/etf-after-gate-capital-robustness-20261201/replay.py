"""Stress frozen order-after-gate equal weighting under four virtual balances and three fee schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP
import importlib.util
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-after-gate-equal-20261201"
spec = importlib.util.spec_from_file_location("pinned_after_gate_replay", PREVIOUS / "replay.py")
after = importlib.util.module_from_spec(spec)
spec.loader.exec_module(after)
base, prior = after.base, after.prior
CAPITALS = (25_000, 50_000, 100_000, 200_000)
FEES = ("normal", "double_friction", "no_minimum")
ARMS = ("original", "after_gate_equal")
METRICS = (*base.METRICS, "commission_cents", "slippage_cents", "minimum_fee_fills")


def fee_model(engine, fee):
    normal = engine.Costs()
    if fee == "double_friction":
        return normal.stressed()
    if fee == "no_minimum":
        return replace(normal, minimum_commission=0.0)
    assert fee == "normal"
    return normal


def amount_cents(amount):
    return int((Decimal(str(amount)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def replay(ctx, lib, phase, cost, arm):
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    sent, trigger = {}, {}

    def signal(state):
        target = callback(state)
        if target is None:
            return None
        day = state.date
        trigger[day] = dict(target)
        sent[day] = after.follow_target(target, arm == "after_gate_equal" and day.year >= ctx.score_start_year)
        return sent[day]

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    if phase == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    path = after.previous.record(book, sent, [])
    path.pop("events")
    path["trigger_targets"] = {str(day): target for day, target in trigger.items()}
    return book, path


def period_metrics(ctx, book, bounds, cost):
    metrics = base.period_metrics(ctx, book, bounds)
    orders = book.orders[book.orders.date.between(*bounds) & book.orders.filled_qty.gt(0)]
    commission = slippage = hits = 0
    for row in orders.itertuples():
        assert row.stamp_tax == row.transfer_fee == 0
        commission += amount_cents(row.commission)
        raw = amount_cents(ctx.bars_index[row.date][row.symbol].open * int(row.filled_qty))
        executed = amount_cents(row.notional)
        slippage += executed - raw if row.side == "buy" else raw - executed
        hits += row.notional * cost.commission_rate < cost.minimum_commission
    assert slippage >= 0
    return dict(**metrics, commission_cents=commission, slippage_cents=slippage, minimum_fee_fills=hits)


def summarize(cases):
    by_fee = {}
    for fee in FEES:
        rows = [row[fee] for row in cases]
        by_fee[fee] = dict(
            median={k: median(row["delta"][k] for row in rows) for k in METRICS},
            higher_return=sum(row["delta"]["return"] > 0 for row in rows),
            no_deeper_drawdown=sum(row["delta"]["drawdown"] <= 0 for row in rows),
            lower_turnover=sum(row["delta"]["turnover"] < 0 for row in rows),
            costs={arm: {metric: sum(row[arm][metric] for row in rows)
                         for metric in ("commission_cents", "slippage_cents", "minimum_fee_fills", "fills")}
                   for arm in ARMS},
        )
    joint = [phase for phase, row in enumerate(cases)
             if all(row[fee]["delta"]["return"] > 0 and row[fee]["delta"]["drawdown"] <= 0 for fee in prior.FEES)]
    return dict(by_fee=by_fee, joint=joint, passes=0 in joint and len(joint) >= 11)


def run_window(root, window, capital, archive_a, archive_d):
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
    for reference in (archive_a, archive_d):
        assert forecast_sha == reference["forecast_sha256"]
        assert days == reference["dates"] and ctx.symbols == reference["symbols"]
    paths = {}
    periods = {period: [{} for _ in range(20)] for period in prior.PERIODS[window]}
    for fee in FEES:
        paths[fee] = []
        cost = fee_model(ctx.engine, fee)
        for phase in range(20):
            books, case = {}, {}
            for arm in ARMS:
                books[arm], case[arm] = replay(ctx, lib, phase, cost, arm)
            first = next(d for d in lib.base.schedule(ctx, phase) if d.year >= ctx.score_start_year)
            lib.base.refresh.same_prefix(books["original"], books["after_gate_equal"], first)
            paths[fee].append(case)
            if capital == 100_000 and fee in prior.FEES:
                for arm, reference in zip(ARMS, (archive_a["paths"][fee][phase]["original"],
                                                archive_d["paths"][fee][phase]), strict=True):
                    assert all(case[arm][field] == reference[field] for field in ("nav", "targets", "fills"))
            for period, bounds in prior.PERIODS[window].items():
                values = {arm: period_metrics(ctx, book, bounds, cost) for arm, book in books.items()}
                periods[period][phase][fee] = dict(
                    **values, delta={m: values["after_gate_equal"][m] - values["original"][m] for m in METRICS}
                )
    print(f"{window} {capital}: 120 books checked", flush=True)
    payload = dict(paths=paths, periods=periods, summary={p: summarize(rows) for p, rows in periods.items()})
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha), payload


def run():
    input_files = {"weighting": after.PREVIOUS / "results.json", "after_gate": PREVIOUS / "results.json"}
    archives = {key: json.loads(path.read_bytes()) for key, path in input_files.items()}
    hashes = {key: prior.digest(path) for key, path in input_files.items()}
    assert archives["after_gate"]["comparison_sha256"] == hashes["weighting"]
    assert all(archives[k]["script_sha256"] == prior.digest(path.with_name("replay.py"))
               for k, path in input_files.items())
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert all(archive["frozen_manifest"] == frozen.MANIFEST_SHA256 for archive in archives.values())
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-after-gate-capital-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            jobs = {(window, capital): pool.submit(
                run_window, root, window, capital, archives["weighting"]["windows"][window],
                archives["after_gate"]["windows"][window]) for window in windows for capital in CAPITALS}
            for (window, capital), task in jobs.items():
                context, result = task.result()
                record = windows[window]
                assert not record["capitals"] or all(record[k] == v for k, v in context.items())
                record.update(context)
                record["capitals"][str(capital)] = result
    return dict(windows=windows, archive_sha256=hashes, frozen_manifest=frozen.MANIFEST_SHA256,
                script_sha256=prior.digest(Path(__file__)), protocol_sha256=prior.digest(HERE / "protocol.md"),
                capitals=CAPITALS)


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
