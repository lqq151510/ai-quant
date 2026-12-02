"""Attribute staggered ETF returns with independently funded share ledger replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "etf-staggered-rebalance-20261128"
spec = importlib.util.spec_from_file_location("staggered_prior", PREVIOUS / "replay.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
REFERENCES = ("single", "same_day", "equal")
FULL_FEES = ("normal", "double_friction")
MODES = ("zero", *(f"{fee}_{arm}" for fee in FULL_FEES for arm in ("commission", "slippage", "both")))


def execution_cost(ctx, mode):
    default = ctx.engine.Costs()
    if mode.startswith("double_friction"):
        default = default.stressed()
    arm = mode.rsplit("_", 1)[-1]
    return replace(
        default,
        commission_rate=default.commission_rate if arm in ("commission", "both") else 0,
        minimum_commission=default.minimum_commission if arm in ("commission", "both") else 0,
        slippage_bps=default.slippage_bps if arm in ("slippage", "both") else 0,
    )


def replay(ctx, lib, offset, mode, *, equal=False, donor=None, full_exposure=False):
    schedule = lib.base.schedule(ctx, offset)
    original = ctx.factory(decisions=schedule)
    sent = {}

    def signal(state):
        if state.date not in schedule:
            return None
        if donor is not None:
            if state.date not in donor:
                return None
            total = 1.0 if full_exposure else sum(donor[state.date].values())
            target = dict.fromkeys(ctx.symbols, total / len(ctx.symbols)) if total else {}
        elif equal:
            target = dict.fromkeys(ctx.symbols, 1 / len(ctx.symbols))
        else:
            target = original(state)
        if target is not None:
            sent[state.date] = dict(target)
        return target

    cost = execution_cost(ctx, mode)
    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    result = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, result, sent, schedule)
    if donor is not None:
        assert set(sent) == set(donor)
        assert all(abs(sum(value.values()) - (1.0 if full_exposure else sum(donor[d].values()))) < 1e-12
                   for d, value in sent.items())
    if cost.minimum_commission == cost.commission_rate == 0:
        assert result.orders.commission.eq(0).all()
    if offset == 0 and mode == "zero":
        static = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, result, ctx.calendar[-1].date())
    return prior.cents(result.equity.nav), sent


def returns_for(books, days, bounds, anchor):
    staggered = range(anchor % 5, 20, 5)

    def combine(paths):
        return prior.metrics([{"nav": path} for path in paths], days, bounds)["net_return"]

    totals = {}
    for mode, arms in books.items():
        totals[mode] = {
            "single": combine([arms["single"][anchor]]),
            "same_day": combine([arms["small"][anchor]] * 4),
            "staggered": combine([arms["small"][i] for i in staggered]),
            "equal": combine([arms["equal"][anchor]]),
        }
        if mode == "zero":
            for arm in ("small_equal", "emission_equal", "matched"):
                totals[mode][f"{arm}_same_day"] = combine([arms[arm][anchor]] * 4)
                totals[mode][f"{arm}_staggered"] = combine([arms[arm][i] for i in staggered])
    return totals


def attribution(returns, fee, reference):
    zero = returns["zero"]

    def difference(mode):
        return returns[mode]["staggered"] - returns[mode][reference]

    offset = difference("zero")
    full = difference(f"{fee}_both")
    commission_only = difference(f"{fee}_commission")
    slippage_only = difference(f"{fee}_slippage")
    timing = zero["small_equal_staggered"] - zero["small_equal_same_day"]
    emission = zero["emission_equal_staggered"] - zero["small_equal_staggered"]
    exposure = zero["matched_staggered"] - zero["emission_equal_staggered"]
    selection = zero["staggered"] - zero["matched_staggered"]
    if reference == "equal":
        size = zero["small_equal_same_day"] - zero[reference]
    else:
        emission -= zero["emission_equal_same_day"] - zero["small_equal_same_day"]
        exposure -= zero["matched_same_day"] - zero["emission_equal_same_day"]
        selection -= zero["same_day"] - zero["matched_same_day"]
        size = zero["same_day"] - zero[reference]
    commission = ((commission_only - offset) + (full - slippage_only)) / 2
    slippage = ((slippage_only - offset) + (full - commission_only)) / 2
    parts = dict(selection=selection, calendar=timing, emission=emission, exposure=exposure,
                 account_size=size, commission=commission, slippage=slippage)
    assert abs(sum(parts.values()) - full) < 1e-12
    return dict(gap_pp=100 * full, zero_gap_pp=100 * offset, fee_pp=100 * (full - offset),
                parts_pp={key: 100 * value for key, value in parts.items()})


def period_report(books, days, bounds):
    rows = []
    for anchor in range(20):
        ret = returns_for(books, days, bounds, anchor)
        rows.append(dict(anchor=anchor, returns=ret,
                         comparisons={fee: {ref: attribution(ret, fee, ref) for ref in REFERENCES}
                                      for fee in FULL_FEES}))
    return rows


def window(root, key, baseline):
    identity = prior.load_module(prior.IDENTITY / "books.py", "archived_identity")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, key, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1].year <= 2022
    assert ctx.bars.date.max() == ctx.calendar[-1]
    assert max(ctx.actions.ex_date) <= ctx.calendar[-1]
    small = SimpleNamespace(**(vars(ctx) | {"capital": ctx.capital / 4}))
    days = list(ctx.calendar.date)
    assert list(map(str, days)) == baseline["dates"]
    books = {mode: {arm: [] for arm in ("single", "small", "equal")} for mode in MODES}
    books["zero"].update(small_equal=[], emission_equal=[], matched=[])
    checks = 0
    for offset in range(20):
        for mode, arms in books.items():
            for arm, selected in (("single", ctx), ("small", small), ("equal", ctx)):
                nav, targets = replay(selected, lib, offset, mode, equal=arm == "equal")
                if mode.endswith("_both"):
                    fee = mode.removesuffix("_both")
                    old_arm = "sleeve" if arm == "small" else arm
                    assert nav == baseline["books"][fee][old_arm][offset]["nav"]
                    checks += 1
                if mode == "zero" and arm == "small":
                    arms["matched"].append(replay(small, lib, offset, mode, donor=targets)[0])
                    arms["emission_equal"].append(
                        replay(small, lib, offset, mode, donor=targets, full_exposure=True)[0]
                    )
                    arms["small_equal"].append(replay(small, lib, offset, mode, equal=True)[0])
                arms[arm].append(nav)
    ledger_count = sum(len(paths) for arms in books.values() for paths in arms.values())
    print(f"{key}: {ledger_count} books, {checks} prior paths matched", flush=True)
    return dict(dates=list(map(str, days)), source_digest=prior.digest(ctx.forecast_path), nav_cents=books,
                ledger_count=ledger_count, prior_matches=checks,
                periods={name: period_report(books, days, bounds) for name, bounds in prior.PERIODS[key].items()})


def run():
    archive = PREVIOUS / "results.json"
    baseline = json.loads(archive.read_bytes())
    assert baseline["source_sha256"] == prior.digest(PREVIOUS / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert baseline["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-staggered-attribution-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {name: pool.submit(window, root, name, baseline["windows"][name]) for name in prior.PERIODS}
            windows = {name: job.result() for name, job in jobs.items()}
    return dict(windows=windows, baseline_sha256=prior.digest(archive),
                frozen_manifest=frozen.MANIFEST_SHA256, source_sha256=prior.digest(Path(__file__)),
                protocol_sha256=prior.digest(HERE / "protocol.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new result file")
    result = run()
    with args.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
