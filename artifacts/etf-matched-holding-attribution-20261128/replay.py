"""Rebuild the matched share books and attribute daily P&L by ETF and holding segment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent / "etf-matched-equal-allocation-20261128"
STAGGER = HERE.parent / "etf-staggered-rebalance-20261128"
spec = importlib.util.spec_from_file_location("archived_etf_inputs", STAGGER / "replay.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
ARMS = ("ai", "equal")
FIELDS = ("price", "dividends", "slippage", "fees")


def cents(value):
    return int(round(float(value) * 100))


def open_cents(price, quantity):
    return int((Decimal(str(float(price) * quantity)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def replay_book(ctx, lib, fee, phase, archive, day_index, symbol_index, opening):
    schedule = lib.base.schedule(ctx, phase)
    targets = {date.fromisoformat(day): target for day, target in archive["targets"].items()}
    assert targets.keys() <= schedule.keys()
    args = lib.base.sim_args(ctx, fee)
    book = lib.base.refresh.static_ledger(ctx.engine, targets, ctx.calendar, ctx.bars, ctx.actions, args)
    lib.reconcile(ctx, book, targets, schedule)
    nav = np.asarray(prior.cents(book.equity.nav), dtype=np.int64)
    assert nav.tolist() == archive["nav"]

    quantity = np.zeros((len(day_index), len(symbol_index)), dtype=np.int64)
    market_value = np.zeros_like(quantity)
    for position in book.positions.itertuples():
        i, j = day_index[position.date.isoformat()], symbol_index[position.symbol]
        quantity[i, j] = position.quantity
        market_value[i, j] = cents(position.market_value)

    pnl = np.zeros((*quantity.shape, len(FIELDS)), dtype=np.int64)
    pnl[:, :, 0] = np.diff(market_value, axis=0, prepend=np.zeros_like(market_value[:1]))
    fees, fills, events = [], [], []
    for row in book.orders.loc[book.orders.filled_qty > 0].itertuples():
        day, qty, symbol = row.date.isoformat(), int(row.filled_qty), row.symbol
        i, j = day_index[day], symbol_index[symbol]
        side = -1 if row.side == "buy" else 1
        assert row.side in ("buy", "sell")
        traded = cents(row.notional)
        raw = open_cents(opening[i, j], qty)
        fee_cents = sum(cents(k) for k in (row.commission, row.stamp_tax, row.transfer_fee))
        assert cents(row.cash_delta) == side * traded - fee_cents
        pnl[i, j, 0] += side * raw
        pnl[i, j, 2] += side * (traded - raw)
        pnl[i, j, 3] -= fee_cents
        fees.append(fee_cents)
        fills.append([day, symbol, row.side, qty, float(row.price), traded])
    assert fills == archive["fills"]
    for event in book.cash_events.itertuples():
        day, symbol = event.date.isoformat(), event.symbol
        cash, receivable = cents(event.cash_delta), cents(event.receivable_delta)
        pnl[day_index[day], symbol_index[symbol], 1] += cash + receivable
        events.append([day, symbol, event.event, cash, receivable, int(event.quantity_delta)])
    np.testing.assert_array_equal(pnl.sum(axis=(1, 2)), np.diff(nav, prepend=cents(ctx.capital)))
    raw = dict(quantity=quantity.tolist(), fees_cents=fees, events=events)
    return raw, dict(nav=nav, market_value=market_value, pnl=pnl)


def summarize(days, books, source, bounds):
    low, high = (day.isoformat() for day in bounds)
    indices = [i for i, day in enumerate(days) if low <= day <= high]
    first, last = indices[0], indices[-1]
    assert first > 0
    date_indexes = {d: i for i, d in enumerate(days)}
    quarter_starts = [first]
    for i in range(first + 1, last + 1):
        before, after = date.fromisoformat(days[i - 1]), date.fromisoformat(days[i])
        if (before.year, (before.month - 1) // 3) != (after.year, (after.month - 1) // 3):
            quarter_starts.append(i)

    def scenario(size, offsets, fee):
        replays = {arm: {key: np.sum([books[fee][size][i][arm][key] for i in offsets], axis=0)
                         for key in ("nav", "market_value", "pnl")} for arm in ARMS}
        initial = {arm: int(replays[arm]["nav"][first - 1]) for arm in ARMS}
        targets = {day for i in offsets for day in source["books"][fee][size][i]["ai"]["targets"]}
        executions = sorted({date_indexes[day] + 1 for day in targets})
        interval_starts = [first, *(i for i in executions if first < i <= last)]

        def rollup(start, end):
            result = dict(start=days[start], end=days[end])
            selection = slice(start, end + 1)
            matrices = {arm: replays[arm]["pnl"][selection].sum(axis=0) * (100 / initial[arm]) for arm in ARMS}
            for arm, parts in matrices.items():
                result[f"{arm}_pp"] = parts.tolist()
            result["delta_pp"] = (matrices["ai"] - matrices["equal"]).tolist()
            result["average_close_weights"] = {
                arm: (replays[arm]["market_value"][selection] /
                      replays[arm]["nav"][selection, None]).mean(axis=0).tolist() for arm in ARMS
            }
            return result

        def segments(starts):
            return [rollup(a, b - 1) for a, b in zip(starts, [*starts[1:], last + 1], strict=True)]

        return dict(prior_nav_cents=initial, period=rollup(first, last),
                    intervals=segments(interval_starts), quarters=segments(quarter_starts))

    return {
        structure: [
            {fee: scenario(size, [phase] if size == "full" else range(phase % 5, 20, 5), fee) for fee in prior.FEES}
            for phase in range(20)
        ] for structure, size in (("single", "full"), ("staggered", "sleeve"))
    }


def replay_window(root, window, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_policy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, window, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    assert days == archive["dates"] and ctx.symbols == archive["symbols"]
    day_index = {day: i for i, day in enumerate(days)}
    symbol_index = {symbol: j for j, symbol in enumerate(ctx.symbols)}
    opening, closing = [np.array([
        [getattr(ctx.bars_index[day][symbol], field) for symbol in ctx.symbols] for day in ctx.calendar.date
    ]) for field in ("open", "close")]

    raw, computed = {}, {}
    small = SimpleNamespace(**(vars(ctx) | {"capital": ctx.capital / 4}))
    for fee in prior.FEES:
        raw[fee], computed[fee] = {}, {}
        for size, account in (("full", ctx), ("sleeve", small)):
            raw[fee][size], computed[fee][size] = [], []
            for phase, pair in enumerate(archive["books"][fee][size]):
                replayed = {arm: replay_book(account, lib, fee, phase, pair[arm], day_index, symbol_index, opening)
                            for arm in ARMS}
                raw[fee][size].append({arm: val[0] for arm, val in replayed.items()})
                computed[fee][size].append({arm: val[1] for arm, val in replayed.items()})
    periods = {name: summarize(days, computed, archive, bounds) for name, bounds in prior.PERIODS[window].items()}
    for name, structures in periods.items():
        for structure, cases in structures.items():
            for phase, by_fee in enumerate(cases):
                for fee, case in by_fee.items():
                    delta = np.asarray(case["period"]["delta_pp"])
                    old = archive["periods"][name][structure]["anchors"][phase][fee]["delta"]["return"]
                    assert abs(delta.sum() + 100 * old) < 1e-10
                    for key in ("intervals", "quarters"):
                        np.testing.assert_allclose(np.sum([row["delta_pp"] for row in case[key]], axis=0),
                                                   delta, atol=1e-10, rtol=0)
    print(f"{window}: 160 books matched in daily NAV and fills", flush=True)
    return dict(dates=days, symbols=ctx.symbols, opening=opening.tolist(), closing=closing.tolist(),
                books=raw, periods=periods)


def run():
    archive_path = MATCHED / "results.json"
    archive = json.loads(archive_path.read_bytes())
    assert archive["script_sha256"] == prior.digest(MATCHED / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-matched-holding-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {window: pool.submit(replay_window, root, window, archive["windows"][window])
                    for window in prior.PERIODS}
            windows = {window: job.result() for window, job in jobs.items()}
    return dict(windows=windows, components=FIELDS, archive_sha256=prior.digest(archive_path),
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
