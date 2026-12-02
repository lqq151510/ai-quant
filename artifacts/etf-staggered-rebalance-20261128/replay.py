"""Replay fixed staggered schedules in four separately funded ETF share ledgers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CARRY = HERE.parent / "etf-close-carry-2022-20261127"
IDENTITY = HERE.parent / "etf-score-identity-20261127"
CAUSAL = HERE.parent / "etf-causal-inputs-20261127"
PERIODS = {
    "early": {"2017–2018": (date(2017, 1, 1), date(2018, 12, 31))},
    "late": {"2020–2021": (date(2020, 1, 1), date(2021, 12, 31)),
             "2022": (date(2022, 1, 1), date(2022, 12, 31))},
}
CAPITAL = 100_000
FEES = ("normal", "double_friction")
REFERENCES = ("single", "same_day", "equal")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def context(root, window, lib):
    if window == "early":
        return lib.base.load(window)

    sys.path.insert(0, str(CARRY))
    import forecast_2022
    import split_event

    score_file = CARRY / "official_signals.npz"
    score_info = json.loads((CARRY / "official_forecast.json").read_bytes())
    assert digest(score_file) == score_info["npz_sha256"]
    ref, inputs, _ = forecast_2022.load_inputs(root, forecast_2022.END)
    from quant_research import ledger

    bars, calendar, actions = inputs[:3]
    calendar = calendar[calendar.year >= 2019]
    bars = bars[bars.date.isin(calendar)]
    assert bars.date.max() == calendar[-1] == pd.Timestamp("2022-12-30")
    assert pd.to_datetime(actions.ex_date).max() <= calendar[-1]
    actions = split_event.configure(ledger, actions)
    with np.load(score_file, allow_pickle=False) as scores:
        assert pd.DatetimeIndex(scores["dates"]).equals(calendar)
        symbols = scores["symbols"].tolist()
        assert symbols == list(forecast_2022.SYMBOLS)
        feed = SimpleNamespace(dates=calendar, oos_alpha=scores["adaptive"],
                               oos_uncertainty=scores["uncertainty"], vol_feats=scores["vol_feats"],
                               oos_hmm_exposure=scores["hmm_cap"])
    factory, _ = lib.base.original_ledger.policy_constructor(ref.engine)(feed, symbols, 20, 2)
    return SimpleNamespace(window=window, engine=ref.engine, calendar=calendar, bars=bars,
                           actions=actions, symbols=symbols, capital=CAPITAL,
                           bars_index=ledger.prepare_bars_index(bars), factory=factory,
                           score_start_year=2020, forecast_path=score_file)


def cents(values):
    return np.rint(values.to_numpy(dtype=float) * 100).astype(np.int64).tolist()


def account(ctx, lib, offset, fee, equal=False):
    schedule = lib.base.schedule(ctx, offset)
    adaptive = ctx.factory(decisions=schedule)
    emitted = {}

    def on_close(state):
        if state.date not in schedule:
            return None
        target = dict.fromkeys(ctx.symbols, .25) if equal else adaptive(state)
        if target is not None:
            emitted[state.date] = dict(target)
        return target

    sim_args = lib.base.sim_args(ctx, fee)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=on_close, **sim_args)
    _, errors = lib.reconcile(ctx, book, emitted, schedule)
    if offset == 0:
        static = lib.base.refresh.static_ledger(ctx.engine, emitted, ctx.calendar, ctx.bars, ctx.actions, sim_args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())

    orders = book.orders
    fills = orders.loc[orders.filled_qty > 0]
    assert orders.date.isin([ctx.calendar[schedule[d] + 1].date() for d in emitted]).all()
    daily = book.equity
    result = {key: cents(daily[key]) for key in ("nav", "cash", "market_value", "receivable")}
    result.update(filled_orders=int(len(fills)), reconciliation_max_error=max(errors.values()))
    result["period_execution"] = {}
    for period, (start, end) in PERIODS[ctx.window].items():
        subset = fills.loc[fills.date.between(start, end)]
        fees = subset[["commission", "stamp_tax", "transfer_fee"]].to_numpy().sum()
        slippage = sum(
            row.filled_qty * abs(row.price - ctx.bars_index[row.date][row.symbol].open)
            for row in subset.itertuples()
        )
        result["period_execution"][period] = dict(filled_orders=len(subset),
                                                   commission_and_tax=float(fees),
                                                   slippage=float(slippage))
    return result, book


def metrics(sleeves, days, period):
    nav = np.sum([book["nav"] for book in sleeves], axis=0)
    dates = np.asarray(days)
    first, last = np.flatnonzero((dates >= period[0]) & (dates <= period[1]))[[0, -1]]
    assert first > 0
    path = nav[first - 1:last + 1]
    peak = np.maximum.accumulate(path)
    return dict(net_return=float(path[-1] / path[0] - 1),
                max_drawdown=float(np.max(1 - path / peak)),
                starting_nav=float(path[0] / 100), ending_nav=float(path[-1] / 100))


def summarize(days, books, period, bounds):
    results = {}
    for anchor in range(20):
        phases = sorted((anchor + j * 5) % 20 for j in range(4))
        out = {}
        for fee, arms in books.items():
            small = arms["sleeve"]
            configurations = {
                "staggered": [small[p] for p in phases],
                "single": [arms["single"][anchor]],
                "same_day": [small[anchor]] * 4,
                "equal": [arms["equal"][anchor]],
            }
            out[fee] = {}
            for name, sleeves in configurations.items():
                execution = [s["period_execution"][period] for s in sleeves]
                out[fee][name] = metrics(sleeves, days, bounds)
                out[fee][name].update({key: sum(item[key] for item in execution) for key in execution[0]})
        results[anchor] = out

    comparisons = {}
    for reference in REFERENCES:
        passing, by_fee = [], {}
        for fee in FEES:
            diffs = []
            for out in results.values():
                a, b = (out[fee][name] for name in ("staggered", reference))
                diffs.append([100 * (a["net_return"] - b["net_return"]),
                              100 * (a["max_drawdown"] - b["max_drawdown"])])
            by_fee[fee] = dict(differences_pp=diffs, median_return_pp=median(d[0] for d in diffs),
                               median_drawdown_pp=median(d[1] for d in diffs))
        for anchor in results:
            pairs = [by_fee[fee]["differences_pp"][anchor] for fee in FEES]
            if all(ret > 0 and dd <= 0 for ret, dd in pairs):
                passing.append(anchor)
        comparisons[reference] = dict(passing_anchors=passing, by_fee=by_fee)
    eligible = sorted(set(comparisons["single"]["passing_anchors"]) &
                      set(comparisons["same_day"]["passing_anchors"]))
    return dict(anchors=results, comparisons=comparisons, passing_both=eligible,
                passes_gate=0 in eligible and len(eligible) >= 11)


def replay_window(root, window):
    identity = load_module(IDENTITY / "books.py", "archived_identity")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = context(root, window, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    small = SimpleNamespace(**{**vars(ctx), "capital": CAPITAL / 4})
    days = list(ctx.calendar.date)
    books = {fee: {key: [] for key in ("single", "sleeve", "equal")} for fee in FEES}
    for fee, arms in books.items():
        archive = identity.WORKER["old"][window]["phases"]
        for offset in range(20):
            for key, selected in (("single", ctx), ("sleeve", small), ("equal", ctx)):
                result, book = account(selected, lib, offset, fee, equal=key == "equal")
                if key != "sleeve":
                    # Match the full-sized historical control before testing timing effects.
                    prefix = book
                    if window == "late":
                        end = date(2021, 12, 31)
                        prefix = replace(book, equity=book.equity.loc[book.equity.date <= end],
                                         orders=book.orders.loc[book.orders.date <= end])
                    fee_key = "normal" if fee == "normal" else "double"
                    arm = "adaptive" if key == "single" else "ew4"
                    old = archive[offset]["fees"][fee_key][arm]
                    assert lib.replay.periods(ctx, prefix) == old["periods"], (window, fee, offset, key)
                arms[key].append(result)
    print(f"{window}: 120 ledgers reconciled", flush=True)
    return dict(dates=list(map(str, days)), source_digest=digest(ctx.forecast_path), books=books,
                periods={p: summarize(days, books, p, bounds) for p, bounds in PERIODS[window].items()})


def run():
    replay = load_module(CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    with TemporaryDirectory(prefix="etf-staggered-") as temp:
        root = replay.materialize(temp)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {window: pool.submit(replay_window, root, window) for window in PERIODS}
            windows = {window: job.result() for window, job in jobs.items()}
    return dict(windows=windows, initial_virtual_cash=CAPITAL, frozen_manifest=replay.MANIFEST_SHA256,
                source_sha256=digest(Path(__file__)), protocol_sha256=digest(HERE / "protocol.md"),
                passes_all_periods=all(period["passes_gate"] for window in windows.values()
                                      for period in window["periods"].values()))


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
