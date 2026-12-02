"""Cross three inherited accounts with the three frozen 2022 decision rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import importlib.util
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import FunctionType
from unittest.mock import patch

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FIVE = HERE.parent / "etf-five-day-confirmation-20261201"
spec = importlib.util.spec_from_file_location("confirmation_rules", FIVE / "replay.py")
confirm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(confirm)
base, prior = confirm.base, confirm.prior
AB = base.HERE
ARMS = ("A", "B", "C")
BOUNDARY = date(2021, 12, 31)
END = date(2022, 12, 30)


def cents(value):
    return int(round(float(value) * 100))


def source_books(archives, fee, phase):
    left = archives["AB"]["windows"]["late"]["paths"][fee][phase]
    right = archives["C"]["windows"]["late"]["paths"][fee][phase]
    return {"A": left["original"], "B": left["challenger"], "C": right}


def fills_for(book):
    return [[str(r.date), r.symbol, r.side, int(r.filled_qty), float(r.price), cents(r.notional)]
            for r in book.orders.loc[book.orders.filled_qty > 0].itertuples()]


def run_route(ctx, lib, phase, fee, donor, recipient, immediate, score, days, boundary_index):
    engine = ctx.engine
    schedule = lib.base.schedule(ctx, phase)
    original_selector = engine.select_buffered_top_k
    production = ctx.factory(decisions=schedule)
    source_targets = {date.fromisoformat(day): target for day, target in donor["targets"].items()
                      if day <= str(BOUNDARY)}
    sent, observations, events = {}, {}, []
    selected_day = None

    def select(scores, weights, k, **kwargs):
        assert scores.shape == weights.shape == (4,) and k == 2
        assert kwargs == {"swap_margin": .55, "max_drop": 1}
        chosen = original_selector(scores, weights, k, **kwargs)
        if recipient == "B":
            chosen = immediate(scores, weights, k, **kwargs)
        elif recipient == "C":
            i = schedule[selected_day]
            held = tuple(weights > 1e-3)
            np.testing.assert_array_equal(score(i, held), scores)
            lookback = [confirm.one_day(j, held, score(j, held), ctx.symbols, days, .55)
                        for j in range(i - confirm.DAYS + 1, i + 1)]
            assert lookback[-1]["date"] == str(selected_day)
            if confirm.has_confirmation(lookback):
                chosen = immediate(scores, weights, k, **kwargs)
        held_ids = set(np.flatnonzero(weights > 1e-3))
        if len(held_ids) >= 2:
            assert len(held_ids.intersection(chosen)) >= 1
        observations.update(scores=scores.tolist(), held_weights=weights.tolist(),
                            selected=[ctx.symbols[i] for i in chosen])
        return chosen

    allocator = engine._weights_from_policy_logits
    tracked = FunctionType(allocator.__code__, dict(allocator.__globals__, select_buffered_top_k=select),
                           allocator.__name__, allocator.__defaults__, allocator.__closure__)
    tracked.__kwdefaults__ = allocator.__kwdefaults__

    def signal(state):
        nonlocal selected_day
        day = state.date
        if day not in schedule:
            return None
        if day <= BOUNDARY:
            target = source_targets.get(day)
        else:
            observations.clear()
            selected_day = day
            with patch.dict(production.__globals__, {"_weights_from_policy_logits": tracked}):
                target = production(state)
            assert observations
            events.append(dict(date=str(day), next_open=days[schedule[day] + 1], **observations))
        if target is not None:
            sent[day] = dict(target)
        return target

    args = lib.base.sim_args(ctx, fee)
    book = engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    assert [(event["date"], event["next_open"]) for event in events] == [
        (str(d), days[i + 1]) for d, i in schedule.items() if d > BOUNDARY]
    nav = prior.cents(book.equity.nav)
    fills = fills_for(book)
    targets = {str(d): weights for d, weights in sent.items()}
    assert nav[:boundary_index + 1] == donor["nav"][:boundary_index + 1]
    assert [f for f in fills if f[0] <= str(BOUNDARY)] == [f for f in donor["fills"] if f[0] <= str(BOUNDARY)]
    assert {d: t for d, t in targets.items() if d <= str(BOUNDARY)} == {
        d: t for d, t in donor["targets"].items() if d <= str(BOUNDARY)
    }

    positions = {}
    for row in book.positions.itertuples():
        positions.setdefault(str(row.date), {})[row.symbol] = (int(row.quantity), cents(row.market_value))
    closing = [positions.get(str(BOUNDARY), {}).get(s, (0, 0)) for s in ctx.symbols]
    equity = book.equity.iloc[boundary_index]
    start = dict(nav=cents(equity.nav), cash=cents(equity.cash), receivable=cents(equity.receivable),
                 shares=[p[0] for p in closing], values=[p[1] for p in closing],
                 pending=source_targets.get(BOUNDARY), peak_nav=max(nav[:boundary_index + 1]))
    assert start["nav"] == start["cash"] + start["receivable"] + sum(start["values"])
    for row in events:
        row["next_quantity"] = [positions.get(row["next_open"], {}).get(s, (0, 0))[0] for s in ctx.symbols]
    path = dict(nav=nav[boundary_index:], fills=[f for f in fills if f[0] > str(BOUNDARY)],
                targets={d: t for d, t in targets.items() if d > str(BOUNDARY)}, events=events,
                metrics=base.period_metrics(ctx, book, (date(2022, 1, 1), END)))
    return start, path, book, (nav, fills, targets)


def effects(routes):
    changes = {}
    for arm in ("B", "C"):
        changes[arm] = {}
        for metric in base.METRICS:
            aa, xa, ax, xx = [
                routes[initial][rule]["metrics"][metric]
                for initial, rule in (("A", "A"), (arm, "A"), ("A", arm), (arm, arm))
            ]
            state_a, state_x = xa - aa, xx - ax
            rule_a, rule_x = ax - aa, xx - xa
            state, rule = (state_a + state_x) / 2, (rule_a + rule_x) / 2
            assert abs(state + rule - (xx - aa)) < 1e-12
            changes[arm][metric] = dict(total=xx - aa, state=state, rule=rule, interaction=rule_x - rule_a,
                                        rule_from_A=rule_a, rule_from_own=rule_x,
                                        state_under_A=state_a, state_under_own=state_x)
    return changes


def run_fee(root, fee, archives):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_model")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, "late", lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() == pd.Timestamp(END)
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    for archive in archives.values():
        assert days == archive["windows"]["late"]["dates"] and ctx.symbols == archive["windows"]["late"]["symbols"]
        assert prior.digest(ctx.forecast_path) == archive["windows"]["late"]["forecast_sha256"]
    boundary_index = days.index(str(BOUNDARY))
    immediate = base.patched_selector(ctx.engine.select_buffered_top_k)
    base.check_threshold(ctx.engine.select_buffered_top_k, immediate)
    score = confirm.score_at_close(ctx)

    rows = []
    for phase in range(20):
        donors = source_books(archives, fee, phase)
        starts, routes = {}, {}
        for donor, source in donors.items():
            routes[donor] = {}
            first_book = None
            for rule in ARMS:
                start, path, book, complete = run_route(ctx, lib, phase, fee, source, rule, immediate,
                                                        score, days, boundary_index)
                if first_book is None:
                    starts[donor], first_book = start, book
                else:
                    assert start == starts[donor]
                    first_review = date.fromisoformat(path["events"][0]["date"])
                    lib.base.refresh.same_prefix(first_book, book, first_review)
                if donor == rule:
                    assert complete == tuple(source[key] for key in ("nav", "fills", "targets"))
                    column = {"A": "original", "B": "challenger", "C": "confirmed"}[rule]
                    assert path["metrics"] == archives["C"]["windows"]["late"]["periods"]["2022"][phase][fee][column]
                routes[donor][rule] = path
        rows.append(dict(starts=starts, routes=routes, effects=effects(routes)))
    print(f"{fee}: 180 books checked against common starts and archived diagonals", flush=True)
    return rows, days[boundary_index:], ctx.symbols


def summarize(phases):
    output = {}
    for fee in prior.FEES:
        routes = {arm: {} for arm in ARMS}
        for initial in ARMS:
            for rule in ARMS:
                rows = [row[fee]["routes"][initial][rule]["metrics"] for row in phases]
                routes[initial][rule] = {key: median(r[key] for r in rows) for key in base.METRICS}
        contribution = {}
        for arm in ("B", "C"):
            contribution[arm] = {}
            for metric in base.METRICS:
                rows = [row[fee]["effects"][arm][metric] for row in phases]
                contribution[arm][metric] = {key: median(r[key] for r in rows) for key in rows[0]}
        output[fee] = dict(route_medians=routes, effect_medians=contribution)
    return output


def run():
    source_paths = {"AB": AB / "results.json", "C": FIVE / "results.json"}
    archives = {key: json.loads(path.read_bytes()) for key, path in source_paths.items()}
    for key, path in source_paths.items():
        assert archives[key]["script_sha256"] == prior.digest(path.with_name("replay.py"))
    hashes = {key: prior.digest(path) for key, path in source_paths.items()}
    assert archives["C"]["baseline_sha256"] == hashes["AB"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert all(archive["frozen_manifest"] == frozen.MANIFEST_SHA256 for archive in archives.values())
    with TemporaryDirectory(prefix="etf-inherited-state-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            tasks = {fee: pool.submit(run_fee, root, fee, archives) for fee in prior.FEES}
            output = {fee: task.result() for fee, task in tasks.items()}
    _, days, symbols = output["normal"]
    assert output["double_friction"][1:] == (days, symbols)
    phases = [{fee: output[fee][0][phase] for fee in prior.FEES} for phase in range(20)]
    return dict(dates=days, symbols=symbols, phases=phases, summary=summarize(phases),
                archive_sha256=hashes, script_sha256=prior.digest(Path(__file__)),
                protocol_sha256=prior.digest(HERE / "protocol.md"), frozen_manifest=frozen.MANIFEST_SHA256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    result = run()
    with args.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
