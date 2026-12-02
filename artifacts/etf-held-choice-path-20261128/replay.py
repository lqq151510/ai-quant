"""Observe the frozen four-ETF score, selection and execution path without changing decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STAGGER = HERE.parent / "etf-staggered-rebalance-20261128"
MATCHED = HERE.parent / "etf-matched-equal-allocation-20261128"
spec = importlib.util.spec_from_file_location("archived_etf_inputs", STAGGER / "replay.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def observe(callback, state, engine, symbols):
    # Trace actual return values, then restore the worker profiler before returning the original target.
    functions = (engine.build_alpha_risk_prior, engine._weights_from_policy_logits,
                 engine.select_buffered_top_k, engine.apply_turnover_deadband)
    codes = {function.__code__: name for function, name in zip(
        functions, ("prior", "allocate", "select", "deadband"), strict=True)}
    captured = {}

    def collect(frame, event, result):
        if event == "return" and frame.f_code in codes:
            name = codes[frame.f_code]
            assert name not in captured
            captured[name] = (frame.f_locals.copy(), result)

    previous = sys.getprofile()
    try:
        sys.setprofile(collect)
        target = callback(state)
    finally:
        sys.setprofile(previous)
    assert len(captured) == len(codes)

    prior_data, logits = captured["prior"]
    alloc, proposal = captured["allocate"]
    selector, selected = captured["select"]
    deadband, (output, trade) = captured["deadband"]
    np.testing.assert_array_equal(logits.squeeze(0).numpy(), alloc["logits"])
    np.testing.assert_array_equal(selector["scores"], alloc["policy_score"])
    np.testing.assert_array_equal(proposal, deadband["proposed_w"])
    assert target == ({s: float(w) for s, w in zip(symbols, output, strict=True) if w > 1e-4} if trade else None)

    scores = selector["scores"]
    ranking = selector["ranked_desc"].tolist()
    held = selector["held_indices"]
    best = selector["best_unheld"]
    margin = selector["swap_margin"]
    hurdle = selector["q_hurdle"]
    keep_m = selector["keep_m"]
    allowed = selector["allowed_drops"]
    buffered = {}
    retained = []
    for idx in held:
        rank = ranking.index(idx) + 1
        in_buffer = rank <= keep_m and scores[idx] >= hurdle
        gap = float(best - scores[idx])
        within_margin = gap < margin
        kept = len(retained) < 2 and (in_buffer or within_margin)
        if kept:
            retained.append(idx)
        buffered[symbols[idx]] = dict(rank=rank, in_buffer=bool(in_buffer),
                                      within_margin=bool(within_margin), gap=gap if np.isfinite(gap) else None,
                                      retained=bool(kept), forced=False)
    if len(held) >= 2:
        for idx in held:
            if len(retained) >= 2 - allowed:
                break
            if idx not in retained:
                retained.append(idx)
                buffered[symbols[idx]]["forced"] = True
    reconstructed = (retained + [idx for idx in ranking if idx not in retained])[:2]
    assert sorted(reconstructed) == selected.tolist()

    pre_bonus = .60 * alloc["alpha_t"] + .40 * np.tanh(alloc["asset_logits"])
    return target, dict(
        held_weights=alloc["prev_w"].tolist(), nav=float(state.nav), cash=float(state.cash),
        drawdown=float(state.drawdown), cap=float(alloc["hmm_cap"]), effective_cap=float(alloc["eff_cap"]),
        prior_active=prior_data["active_mask"].tolist(), prior_bonus=prior_data["inertia_bonus"].tolist(),
        logits=alloc["logits"][:-1].tolist(), pre_bonus=pre_bonus.tolist(), policy=scores.tolist(),
        policy_rank=[symbols[i] for i in ranking], selected=[symbols[i] for i in selected],
        q_hurdle=float(hurdle), keep_m=int(keep_m), swap_margin=float(margin), max_drop=int(allowed),
        buffer=buffered, proposal=proposal.tolist(), deadband_l1=deadband.get("l1_diff"),
        exposure_override=bool(deadband.get("exposure_override", False)), deadband_output=output.tolist(),
        target=target,
    )


def do_path(ctx, lib, fee, phase, archive):
    schedule = lib.base.schedule(ctx, phase)
    callback = ctx.factory(decisions=schedule)
    rows, sent = [], {}

    def on_close(state):
        if state.date not in schedule:
            return callback(state)
        target, row = observe(callback, state, ctx.engine, ctx.symbols)
        next_day = ctx.calendar[schedule[state.date] + 1].date().isoformat()
        row.update(date=state.date.isoformat(), next_open=next_day)
        rows.append(row)
        if target is not None:
            sent[state.date] = dict(target)
        return target

    args = lib.base.sim_args(ctx, fee)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=on_close, **args)
    lib.reconcile(ctx, book, sent, schedule)
    assert [row["date"] for row in rows] == list(map(str, schedule))
    assert {str(day): target for day, target in sent.items()} == archive["targets"]
    assert prior.cents(book.equity.nav) == archive["nav"]
    trades = [[str(r.date), r.symbol, r.side, int(r.filled_qty), float(r.price), int(round(r.notional * 100))]
              for r in book.orders.loc[book.orders.filled_qty > 0].itertuples()]
    assert trades == archive["fills"]

    by_day = {}
    for order in book.orders.itertuples():
        by_day.setdefault(str(order.date), []).append(
            [order.symbol, order.side, int(order.requested_qty), int(order.filled_qty), order.status, order.reason])
    positions = {}
    for row in book.positions.itertuples():
        positions.setdefault(str(row.date), {})[row.symbol] = int(row.quantity)
    for row in rows:
        row["orders"] = by_day.get(row["next_open"], [])
        for date_key, quantity_key in (("date", "current_quantity"), ("next_open", "next_quantity")):
            row[quantity_key] = [positions.get(row[date_key], {}).get(symbol, 0) for symbol in ctx.symbols]
    return rows


def replay_window(root, name, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_policy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    ctx = prior.context(root, name, lib)
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= pd.Timestamp("2022-12-30")
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    dates = list(map(str, ctx.calendar.date))
    assert dates == archive["dates"] and ctx.symbols == archive["symbols"]
    forecast = ctx.forecast_path
    with np.load(forecast, allow_pickle=False) as data:
        raw, unc = data["adaptive"], data["uncertainty"]
        assert list(map(str, pd.DatetimeIndex(data["dates"]).date)) == dates
    smooth = ctx.factory.__closure__
    smooth = dict(zip(ctx.factory.__code__.co_freevars, (cell.cell_contents for cell in smooth), strict=True))["smoothed_alpha"]
    daily = []
    for i, (prediction, uncertainty) in enumerate(zip(raw, unc, strict=True)):
        shrunk = prediction / (1.0 + .20 * (uncertainty / (float(np.median(uncertainty)) + 1e-6)))
        ema = shrunk if i == 0 else (1.0 - .045) * ema + .045 * shrunk
        np.testing.assert_array_equal(ema, smooth[i])
        daily.append(dict(raw=prediction.tolist(), uncertainty=uncertainty.tolist(),
                          shrunk=shrunk.tolist(), smooth=smooth[i].tolist()))
    small = SimpleNamespace(**(vars(ctx) | {"capital": ctx.capital / 4}))
    paths = {}
    for fee, books in archive["books"].items():
        paths[fee] = {
            size: [do_path(account, lib, fee, phase, pair["ai"]) for phase, pair in enumerate(books[size])]
            for size, account in (("full", ctx), ("sleeve", small))
        }
    count = sum(len(rows) for fee in paths.values() for size in fee.values() for rows in size)
    print(f"{name}: 80 archived AI books reproduced; {count} decisions traced", flush=True)
    base = HERE.parents[1]
    reference = forecast.relative_to(root) if forecast.is_relative_to(root) else forecast.relative_to(base)
    return dict(symbols=ctx.symbols, dates=dates, daily=daily, paths=paths,
                forecast_path=str(reference), forecast_sha256=prior.digest(forecast))


def run():
    archive_path = MATCHED / "results.json"
    archive = json.loads(archive_path.read_bytes())
    assert archive["script_sha256"] == prior.digest(MATCHED / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-held-choice-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {key: pool.submit(replay_window, root, key, archive["windows"][key]) for key in prior.PERIODS}
            windows = {key: job.result() for key, job in jobs.items()}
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
