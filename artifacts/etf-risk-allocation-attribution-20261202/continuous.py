"""Attribute fixed versus adaptive weighting on a shared 2022 opening ledger."""

import argparse
from datetime import date
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from daily_pnl import decompose


HERE = Path(__file__).resolve().parent
P = HERE.parent / "etf-selected-pair-downside-20261202"
O = HERE.parent / "etf-selected-pair-inverse-vol-20261201"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cross = load(P / "crossover_2022.py", "verified_inherited_account")
prior = load(O / "crossover_2022.py", "verified_frozen_engine").prior
COMPONENTS = ("price", "dividend", "slippage", "commission")


def static_replay(ctx, lib, cost, targets):
    sent = {date.fromisoformat(day): weights for day, weights in targets.items()}
    args = dict(initial_cash=ctx.capital, bars_index=ctx.bars_index, cost=cost)
    book = lib.base.refresh.static_ledger(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args)
    assert ctx.calendar[-1].date().isoformat() == cross.trace.CUTOFF
    nav = [round(float(value) * 100) for value in book.equity.nav]
    fills = [
        [row.date.isoformat(), row.symbol, row.side, int(row.filled_qty), float(row.price),
         cross.trace.money_cents(row.notional)]
        for row in book.orders.loc[book.orders.filled_qty.gt(0)].itertuples()
    ]
    return dict(nav=nav, fills=fills, targets=targets)


def fixed_targets(seed, calendar_index, risk):
    fixed = {}
    for day, weights in seed["targets"].items():
        target = weights if day <= cross.BOUNDARY else cross.study.inverse.inverse_pair(weights, risk[calendar_index[day]])
        cross.trace.same(sum(target.values()), sum(weights.values()))
        assert target.keys() == weights.keys()
        fixed[day] = target
    return fixed


def drawdown_window(nav, first, last):
    peak = first
    chosen = first, first
    worst = Fraction(0)
    for i in range(first + 1, last + 1):
        if nav[i] > nav[peak]:
            peak = i
        loss = Fraction(nav[peak] - nav[i], nav[peak])
        if loss > worst:
            worst, chosen = loss, (peak, i)
    return chosen, worst


def window_loss(book, daily_pnl, first, last):
    nav = book["nav"]
    losses = -daily_pnl[first + 1:last + 1].sum(axis=0)
    assert int(losses.sum()) == nav[first] - nav[last]
    return dict(peak_nav_cents=nav[first], loss_cents=losses.tolist(),
                loss=float(Fraction(nav[first] - nav[last], nav[first])))


def route_summary(book, daily_pnl, metrics, first, last, dates):
    (peak, trough), worst = drawdown_window(book["nav"], first, last)
    assert worst == metrics["drawdown"]
    year = window_loss(book, daily_pnl, first, last)
    assert year["loss"] == -float(metrics["return"])
    assert metrics["slippage_cents"] == sum(row[2] for row in year["loss_cents"])
    assert metrics["commission_cents"] == sum(row[3] for row in year["loss_cents"])
    return dict(metrics={key: float(val) if isinstance(val, Fraction) else val for key, val in metrics.items()},
                worst_dates=[dates[peak], dates[trough]], year=year,
                own_worst=window_loss(book, daily_pnl, peak, trough))


def common_window(baseline, alternative, books, matrices, dates):
    first, last = baseline
    results = {key: window_loss(books[key], matrices[key], first, last) for key in ("D", alternative)}
    denominators = {key: val["peak_nav_cents"] for key, val in results.items()}
    delta = matrices["D"][first + 1:last + 1] / denominators["D"] - (
        matrices[alternative][first + 1:last + 1] / denominators[alternative]
    )
    day_loss = delta.sum(axis=(1, 2))
    worst_day = None
    if len(day_loss):
        idx = int(np.argmax(day_loss))
        worst_day = dict(date=dates[first + 1 + idx], excess_loss=float(day_loss[idx]),
                         components_pp=(delta[idx] * 100).tolist())
    return dict(dates=[dates[first], dates[last]], arms=results, largest_excess_loss_day=worst_day)


def describe_comparison(candidate, books, daily, metrics, first, last, dates, index):
    locked, adaptive = f"{candidate}_locked", f"{candidate}_adaptive"
    (d_peak, d_trough), d_worst = drawdown_window(books["D"]["nav"], first, last)
    (a_peak, a_trough), a_worst = drawdown_window(books[adaptive]["nav"], first, last)
    d_book, a_book = books["D"]["nav"], books[adaptive]["nav"]
    on_d_dates = Fraction(a_book[d_peak] - a_book[d_trough], a_book[d_peak]) - d_worst
    on_a_dates = a_worst - Fraction(d_book[a_peak] - d_book[a_trough], d_book[a_peak])
    gap = a_worst - d_worst
    assert on_d_dates <= gap <= on_a_dates
    stages = {}
    for label, left, right in (("fixed_weight", "D", locked), ("decision_feedback", locked, adaptive)):
        stages[label] = {key: float(metrics[right][key] - metrics[left][key])
                         for key in ("return", "drawdown", "turnover")}
    target_map = {key: {day: weights for day, weights in books[key]["targets"].items() if index[day] > first}
                  for key in (locked, adaptive)}
    fixed, dynamic = target_map[locked], target_map[adaptive]
    common = fixed.keys() & dynamic.keys()
    return dict(
        steps=stages,
        at_d_worst=common_window((d_peak, d_trough), adaptive, books, daily, dates),
        at_adaptive_worst=common_window((a_peak, a_trough), adaptive, books, daily, dates),
        timing_adjustment=float(gap - (on_d_dates + on_a_dates) / 2),
        targets=dict(added=sorted(dynamic.keys() - fixed.keys()), removed=sorted(fixed.keys() - dynamic.keys()),
                     changed_names=sorted(day for day in common if dynamic[day].keys() != fixed[day].keys()),
                     changed_total=sorted(day for day in common if abs(sum(dynamic[day].values()) -
                                                                      sum(fixed[day].values())) > 1e-12)),
    )


def run_cases(ctx, lib, archives):
    ab, audit, trace = cross.ab, cross.audit, cross.trace
    p, o, warm, cold, history, marks, benchmark = archives
    dates = p["dates"]
    assert list(map(str, ctx.calendar.date)) == dates == marks["dates"] == history["dates"]
    assert dates[-1] == trace.CUTOFF and prior.digest(ctx.forecast_path) == p["forecast_sha256"]
    assert list(ab.SYMBOLS) == p["symbols"] == ctx.symbols
    actions = audit.weighting.actions_in_window(dates)
    quotes = cross.opening.opening_quotes(dates)
    forecast = trace.forecast("late", dates, history["daily"])
    risks = {"O": cross.study.inverse.verify_volatility(o, quotes, actions),
             "P": cross.study.check_downside(p, quotes, actions)}
    bounds = ab.PROTOCOL["late"][1]["2022"]
    index = {day: i for i, day in enumerate(dates)}
    cut, end = index[cross.BOUNDARY], len(dates) - 1
    cases = {}
    for mode, control in zip(cross.MODES, (warm, cold), strict=True):
        paths = control["capitals"][str(cross.CAPITAL)]["paths"]
        cases[mode] = [{} for _ in range(20)]
        for fee in cross.FEES:
            cost = ctx.engine.Costs()
            if fee == "double_friction":
                cost = cost.stressed()
            for phase, cell in enumerate(cases[mode]):
                d = paths[fee][phase]["after_gate_equal"]
                start = cross.start_account(d, cut, dates, marks, actions, fee)
                state = benchmark["cases"][mode][phase][fee]
                assert start[0] == state["starts"]["D"]
                original = static_replay(ctx, lib, cost, d["targets"])
                assert all(original[key] == d[key] for key in ("nav", "targets", "fills"))
                books = {"D": original}
                for rule in cross.RULES[1:]:
                    locked = fixed_targets(d, index, risks[rule])
                    books[f"{rule}_locked"] = static_replay(ctx, lib, cost, locked)
                    books[f"{rule}_adaptive"] = cross.rebook(
                        d, start, cut, dates, marks, quotes, actions, forecast, risks, fee, phase, rule
                    )
                daily, metrics = {}, {}
                for key, book in books.items():
                    assert book["nav"][:cut + 1] == original["nav"][:cut + 1]
                    assert [fill for fill in book["fills"] if fill[0] <= cross.BOUNDARY] == [
                        fill for fill in original["fills"] if fill[0] <= cross.BOUNDARY
                    ]
                    _, _, costs = audit.balances(book["nav"], book["fills"], dates, marks, actions, cross.CAPITAL, fee)
                    daily[key] = decompose(book, dates, marks, actions, fee, cross.CAPITAL)
                    metrics[key] = audit.metrics(book, costs, dates, bounds)
                for key, route in (("D", "DD"), ("O_adaptive", "DO"), ("P_adaptive", "DP")):
                    cross.compare_metrics(state["routes"][route], metrics[key])
                cell[fee] = dict(
                    routes={key: route_summary(book, daily[key], metrics[key], cut, end, dates)
                            for key, book in books.items()},
                    comparisons={rule: describe_comparison(rule, books, daily, metrics, cut, end, dates, index)
                                 for rule in cross.RULES[1:]},
                )
    return dict(capital=cross.CAPITAL, components=COMPONENTS, symbols=ab.SYMBOLS, dates=dates[cut:], cases=cases)


def run():
    a, ab = cross, cross.ab
    sources = [P / "results.json", O / "results.json", a.opening.ARCHIVE / "results.json",
               a.study.inverse.LAUNCH / "results.json", ab.HELD_TRACE / "results.json",
               ab.HOLDINGS, P / "crossover_2022.json"]
    inputs = [ab.read(path) for path in sources]
    benchmark = inputs[-1]
    assert inputs[0]["frozen_manifest"] == benchmark["frozen_manifest"]
    for path, digest in zip(sources[:4], ("P", "O", "stress", "launch"), strict=True):
        assert ab.digest(path) == benchmark["archives_sha256"][digest]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "archived_price_snapshot")
    assert frozen.MANIFEST_SHA256 == benchmark["frozen_manifest"]
    with TemporaryDirectory(prefix="etf-risk-allocation-attribution-") as target:
        root = frozen.materialize(target)
        identity = prior.load_module(prior.IDENTITY / "books.py", "archived_signal_and_ledger")
        identity.initialize(root)
        lib = identity.WORKER["lib"]
        context = prior.context(root, "late", lib)
        ctx = SimpleNamespace(**(vars(context) | {"capital": float(cross.CAPITAL)}))
        archives = [item["windows"]["late"] for item in inputs[:-1]] + [benchmark]
        result = run_cases(ctx, lib, archives)
    return dict(
        **result,
        source_sha256={str(path.relative_to(HERE.parent)): ab.digest(path) for path in sources},
        script_sha256=ab.digest(Path(__file__)),
        daily_pnl_sha256=ab.digest(HERE / "daily_pnl.py"),
        protocol_sha256=ab.digest(HERE / "protocol.md"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    if options.out.exists():
        parser.error("Choose a fresh output path")
    result = run()
    with options.out.open("x") as output:
        json.dump(result, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")
