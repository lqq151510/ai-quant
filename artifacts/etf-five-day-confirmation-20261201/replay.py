"""Test one week of persistent score advantage before allowing the existing buffer override."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import importlib.util
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "etf-third-buffer-ab-20261201"
spec = importlib.util.spec_from_file_location("archived_buffer_ab", BASE / "replay.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
prior = base.prior
DAYS = 5


def score_at_close(ctx):
    saved = inspect.getclosurevars(ctx.factory).nonlocals
    smooth, stream = saved["smoothed_alpha"], saved["oos_stream"]

    @cache
    def score(index, held):
        alpha = smooth[index]
        # The frozen rule uses cash and drawdown only to score the cash action.
        obs = np.concatenate([alpha, stream.vol_feats[index], held, [0.0, 0.0]]).astype(np.float32)
        logits = ctx.engine.build_alpha_risk_prior(obs, len(held), top_k=2).squeeze(0).numpy().astype(np.float64)
        return .60 * alpha + .40 * np.tanh(np.clip(logits[:-1], -10.0, 10.0)) + .35 * np.array(held)

    return score


def one_day(index, held, scores, symbols, days, margin):
    ranked = np.argsort(scores)[::-1].tolist()
    challenger = next((j for j in ranked if not held[j]), None)
    incumbent = ranked[2]
    if challenger is None or not held[incumbent]:
        return dict(date=days[index], incumbent=None, challenger=None, gap=None, eligible=False)
    gap = float(scores[challenger] - scores[incumbent])
    return dict(date=days[index], incumbent=symbols[incumbent], challenger=symbols[challenger],
                gap=gap, eligible=gap >= margin)


def has_confirmation(lookback):
    return len(lookback) == DAYS and all(row["eligible"] for row in lookback) and len(
        {(row["incumbent"], row["challenger"]) for row in lookback}
    ) == 1


def confirm_rules():
    eligible = dict(incumbent="old", challenger="new", eligible=True)
    assert has_confirmation([eligible] * DAYS)
    assert not has_confirmation([eligible] * (DAYS - 1))
    assert not has_confirmation([eligible] * (DAYS - 1) + [dict(eligible, eligible=False)])
    assert not has_confirmation([eligible] * (DAYS - 1) + [dict(eligible, challenger="other")])


def confirmation_selector(ctx, lib, phase, score, immediate, days):
    original = ctx.engine.select_buffered_top_k
    active_days = iter((day, i) for day, i in lib.base.schedule(ctx, phase).items()
                       if day.year >= ctx.score_start_year)
    evidence = {}

    def select(scores, weights, k, **kwargs):
        day, i = next(active_days)
        held = tuple(weights > 1e-3)
        # Check the cached reconstruction against the original policy on every active close.
        np.testing.assert_array_equal(score(i, held), scores)
        lookback = [
            one_day(j, held, score(j, held), ctx.symbols, days, kwargs["swap_margin"])
            for j in range(max(0, i - DAYS + 1), i + 1)
        ]
        assert lookback[-1]["date"] == str(day)
        accepted = has_confirmation(lookback)
        immediate_choice = immediate(scores, weights, k, **kwargs)
        evidence[str(day)] = dict(confirmed=accepted, lookback=lookback,
                                  immediate_selected=[ctx.symbols[j] for j in immediate_choice])
        return immediate_choice if accepted else original(scores, weights, k, **kwargs)

    return select, evidence


def paired_summary(rows, opponent):
    adapted = [{fee: {"original": entry[opponent], "challenger": entry["confirmed"],
                      "delta": entry[f"delta_vs_{opponent}"]}
                for fee, entry in row.items()} for row in rows]
    return base.summarize(adapted)


def run_window(root, window, archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_model")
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
    original = ctx.engine.select_buffered_top_k
    immediate = base.patched_selector(original)
    base.check_threshold(original, immediate)
    confirm_rules()
    score = score_at_close(ctx)
    cases = {period: [{} for _ in range(20)] for period in prior.PERIODS[window]}
    paths = {}
    for fee in prior.FEES:
        paths[fee] = []
        for phase, old in enumerate(archive["paths"][fee]):
            decorated, evidence = confirmation_selector(ctx, lib, phase, score, immediate, days)
            path, book = base.replay(ctx, lib, phase, fee, "challenger", decorated)
            active = [row for row in path["events"] if row["active"]]
            assert [row["date"] for row in active] == list(evidence)
            for row in active:
                row.update(evidence[row["date"]])
            first = active[0]["date"]
            stop = days.index(first)
            assert path["nav"][:stop + 1] == old["original"]["nav"][:stop + 1]
            for key in ("fills", "targets"):
                a, b = (item[key] for item in (path, old["original"]))
                if key == "fills":
                    assert [row for row in a if row[0] <= first] == [row for row in b if row[0] <= first]
                else:
                    assert {d: t for d, t in a.items() if d < first} == {d: t for d, t in b.items() if d < first}
            paths[fee].append(path)
            for period, bounds in prior.PERIODS[window].items():
                previous = archive["periods"][period][phase][fee]
                metrics = base.period_metrics(ctx, book, bounds)
                cases[period][phase][fee] = dict(
                    original=previous["original"], challenger=previous["challenger"], confirmed=metrics,
                    **{f"delta_vs_{arm}": {key: metrics[key] - previous[arm][key] for key in base.METRICS}
                       for arm in ("original", "challenger")},
                )
    print(f"{window}: 40 new confirmed paths and both archived comparisons checked", flush=True)
    summaries = {period: {f"vs_{arm}": paired_summary(rows, arm) for arm in ("original", "challenger")}
                 for period, rows in cases.items()}
    return dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha,
                paths=paths, periods=cases, summary=summaries)


def run():
    baseline = BASE / "results.json"
    archived = json.loads(baseline.read_bytes())
    assert archived["script_sha256"] == prior.digest(BASE / "replay.py")
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert archived["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-five-day-confirmation-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
            jobs = {window: pool.submit(run_window, root, window, archived["windows"][window])
                    for window in prior.PERIODS}
            windows = {window: job.result() for window, job in jobs.items()}
    return dict(windows=windows, baseline_sha256=prior.digest(baseline), frozen_manifest=frozen.MANIFEST_SHA256,
                script_sha256=prior.digest(Path(__file__)), protocol_sha256=prior.digest(HERE / "protocol.md"),
                confirmation_days=DAYS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    result = run()
    with args.out.open("x") as handle:
        json.dump(result, handle, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        handle.write("\n")
