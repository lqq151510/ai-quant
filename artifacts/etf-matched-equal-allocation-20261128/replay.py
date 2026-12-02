"""Replay original AI and same-target-exposure equal ETF allocation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-staggered-rebalance-20261128"
spec = importlib.util.spec_from_file_location("previous_staggered_replay", PREVIOUS / "replay.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
ARMS = ("ai", "equal")
STRUCTURES = ("single", "staggered")
METRICS = ("return", "drawdown", "turnover")


def replay(ctx, lib, fee, offset, donor=None):
    schedule = lib.base.schedule(ctx, offset)
    original = ctx.factory(decisions=schedule)
    sent = {}

    def signal(state):
        if state.date not in schedule:
            return None
        if donor is None:
            target = original(state)
        elif state.date in donor:
            total = sum(donor[state.date].values())
            target = dict.fromkeys(ctx.symbols, total / len(ctx.symbols)) if total else {}
        else:
            target = None
        if target is not None:
            sent[state.date] = dict(target)
        return target

    args = lib.base.sim_args(ctx, fee)
    result = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, result, sent, schedule)
    if donor is not None:
        assert set(sent) == set(donor)
        for day, original_target in donor.items():
            assert abs(sum(sent[day].values()) - sum(original_target.values())) < 1e-12
    if offset == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, result, ctx.calendar[-1].date())
    fills = result.orders.loc[result.orders.filled_qty.gt(0)]
    records = [[str(r.date), r.symbol, r.side, int(r.filled_qty), float(r.price), int(round(r.notional * 100))]
               for r in fills.itertuples()]
    return dict(nav=prior.cents(result.equity.nav), fills=records,
                targets={str(day): target for day, target in sent.items()}), sent


def metrics(accounts, days, bounds):
    nav = np.sum([a["nav"] for a in accounts], axis=0)
    first, last = np.flatnonzero((days >= bounds[0]) & (days <= bounds[1]))[[0, -1]]
    wealth = nav[first - 1:last + 1]
    low, high = str(days[first]), str(days[last])
    notionals = [fill[-1] for a in accounts for fill in a["fills"] if low <= fill[0] <= high]
    return {"return": float(wealth[-1] / wealth[0] - 1),
            "drawdown": float((1 - wealth / np.maximum.accumulate(wealth)).max()),
            "turnover": float(sum(notionals) / wealth[1:].mean()),
            "fills": len(notionals)}


def period_report(books, days, bounds):
    result = {}
    for structure in STRUCTURES:
        rows = []
        for anchor in range(20):
            values = {}
            for fee, structures in books.items():
                source = structures["full" if structure == "single" else "sleeve"]
                offsets = [anchor] if structure == "single" else range(anchor % 5, 20, 5)
                figures = {arm: metrics([source[offset][arm] for offset in offsets], days, bounds) for arm in ARMS}
                figures["delta"] = {key: figures["equal"][key] - figures["ai"][key] for key in METRICS}
                values[fee] = figures
            rows.append(values)

        summary = {}
        for fee in prior.FEES:
            by_fee = [r[fee]["delta"] for r in rows]
            summary[fee] = {
                key: {"median_delta": median(r[key] for r in by_fee), "min_delta": min(r[key] for r in by_fee),
                      "max_delta": max(r[key] for r in by_fee)} for key in METRICS
            }
            summary[fee].update(higher_return=sum(r["return"] > 0 for r in by_fee),
                                no_deeper_drawdown=sum(r["drawdown"] <= 0 for r in by_fee),
                                lower_turnover=sum(r["turnover"] < 0 for r in by_fee))
        passing = [i for i, row in enumerate(rows) if all(
            v["delta"]["return"] > 0 and v["delta"]["drawdown"] <= 0 for v in row.values()
        )]
        result[structure] = dict(anchors=rows, passing_anchors=passing,
                                 distinct_passing_schedules=len({i % 5 for i in passing}) if structure == "staggered"
                                 else len(passing), passes_gate=0 in passing and len(passing) >= 11, summary=summary)
    return result


def run_window(root, key, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "archived_original_policy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, key, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    assert list(map(str, ctx.calendar.date)) == archive["dates"]
    assert prior.digest(ctx.forecast_path) == archive["source_digest"]
    small = SimpleNamespace(**(vars(ctx) | {"capital": ctx.capital / 4}))
    books = {}
    for fee in prior.FEES:
        books[fee] = {}
        for size, account in (("full", ctx), ("sleeve", small)):
            pairs = []
            for offset, old in enumerate(archive["books"][fee]["single" if size == "full" else "sleeve"]):
                ai, targets = replay(account, lib, fee, offset)
                assert ai["nav"] == old["nav"]
                assert len(ai["fills"]) == old["filled_orders"]
                equal, _ = replay(account, lib, fee, offset, donor=targets)
                pairs.append(dict(ai=ai, equal=equal))
            books[fee][size] = pairs
    print(f"{key}: 160 ledgers complete, 80 prior AI paths matched", flush=True)
    days = np.asarray(ctx.calendar.date)
    return dict(symbols=ctx.symbols, dates=list(map(str, days)), books=books,
                periods={name: period_report(books, days, bounds) for name, bounds in prior.PERIODS[key].items()})


def run():
    archive_path = PREVIOUS / "results.json"
    archive = json.loads(archive_path.read_bytes())
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    assert archive["source_sha256"] == prior.digest(PREVIOUS / "replay.py")
    with TemporaryDirectory(prefix="etf-matched-equal-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {key: pool.submit(run_window, root, key, archive["windows"][key]) for key in prior.PERIODS}
            windows = {key: job.result() for key, job in jobs.items()}
    return dict(windows=windows, archive_sha256=prior.digest(archive_path),
                frozen_manifest=frozen.MANIFEST_SHA256, script_sha256=prior.digest(Path(__file__)),
                protocol_sha256=prior.digest(HERE / "protocol.md"))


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
