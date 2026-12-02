"""Choose between fixed score streams using only matured labels of the same phase."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CENTER = HERE.parent / "etf-causal-score-centering-20261201"
spec = importlib.util.spec_from_file_location("pinned_causal_center", CENTER / "replay.py")
center = importlib.util.module_from_spec(spec)
spec.loader.exec_module(center)
stress, prior = center.stress, center.prior
ARMS, CUTOFF = center.ARMS, center.CUTOFF
HORIZON = 20
EXIT_OFFSET = HORIZON + 1
LOOKBACK = 230


def ranking_spread(scores, outcome, symbols):
    order = sorted(range(len(symbols)), key=lambda i: (-scores[i], symbols[i]))
    ranked = outcome[order]
    return float(ranked[:2].mean() - ranked[2:].mean())


def selection_plan(dates, reviewed, outcomes, original, centered, symbols, first):
    selection = {}
    for offset, index in enumerate(reviewed):
        evidence = []
        for past in reviewed[:offset]:
            exit_index = past + EXIT_OFFSET
            if past < index - LOOKBACK or exit_index > index:
                continue
            outcome = outcomes[past]
            if not np.isfinite(outcome).all():
                continue
            delta = ranking_spread(centered[past], outcome, symbols) - ranking_spread(original[past], outcome, symbols)
            evidence.append([dates[past], dates[exit_index], delta])
        mean_delta = float(np.mean([row[2] for row in evidence])) if evidence else None
        source = "centered" if index >= first and mean_delta is not None and mean_delta > 0 else "original"
        selection[dates[index]] = dict(source=source, mean_delta=mean_delta, evidence=evidence)
    return selection


def verify_boundary():
    symbols = ("d", "b", "c", "a")
    labels = np.array([0, .125, .25, .5])
    assert ranking_spread(np.ones(4), labels, symbols) == .1875
    dates = list(map(str, pd.bdate_range("2021-01-01", periods=233).date))
    outcomes = np.tile(labels, (len(dates), 1))
    original = np.tile([4, 3, 2, 1], (len(dates), 1))
    centered = original[:, ::-1]

    check = selection_plan(dates, [0, 20, 21, 40], outcomes, original, centered, symbols, 0)
    assert check[dates[20]] == dict(source="original", mean_delta=None, evidence=[])
    assert check[dates[21]] == dict(source="centered", mean_delta=.625, evidence=[[dates[0], dates[21], .625]])
    assert check[dates[40]] == check[dates[21]]
    assert selection_plan(dates, [0, 21], outcomes, original, centered, symbols, 22)[dates[21]]["source"] == "original"
    expired = selection_plan(dates, [0, 230, 231], outcomes, original, centered, symbols, 0)
    assert expired[dates[230]] == check[dates[21]]
    assert expired[dates[231]] == check[dates[20]]
    no_gain = selection_plan(dates, [0, 21], outcomes, original, original, symbols, 0)
    assert no_gain[dates[21]] == dict(source="original", mean_delta=0, evidence=[[dates[0], dates[21], 0]])
    outcomes[0, 2] = np.nan
    unknown = selection_plan(dates, [0, 21], outcomes, original, centered, symbols, 0)
    assert unknown[dates[21]] == check[dates[20]]


def make_selection(root, ctx, lib, dates, centered_archive):
    from quant_research import timeline

    assert Path(timeline.__file__).resolve() == root / "research_v1/quant_research/timeline.py"
    labels = timeline.open_labels(ctx.bars, ctx.calendar, HORIZON, ctx.actions)
    outcomes = labels.pivot(index="date", columns="symbol", values="target_return").loc[ctx.calendar, ctx.symbols].to_numpy()
    assert outcomes.shape == (len(dates), len(ctx.symbols))
    assert not np.isfinite(outcomes[-EXIT_OFFSET:]).any()
    with np.load(ctx.forecast_path, allow_pickle=False) as archive:
        assert pd.DatetimeIndex(archive["dates"]).equals(ctx.calendar)
        assert archive["symbols"].tolist() == ctx.symbols
        raw = archive["adaptive"]
        shared = dict(dates=ctx.calendar, oos_uncertainty=archive["uncertainty"],
                      vol_feats=archive["vol_feats"], oos_hmm_exposure=archive["hmm_cap"])
    inputs = {"original": raw}
    for arm in ARMS:
        inputs[arm] = np.asarray(centered_archive["scores"][arm], dtype=raw.dtype)
        np.testing.assert_array_equal(np.sort(inputs[arm], axis=1), np.sort(raw, axis=1))
    make = lib.base.original_ledger.policy_constructor(ctx.engine)
    factories, smoothed = {}, {}
    for arm, scores in inputs.items():
        factories[arm], smoothed[arm] = make(SimpleNamespace(oos_alpha=scores, **shared), ctx.symbols, HORIZON, 2)
    first_warm = next(i for i, day in enumerate(ctx.calendar) if day.year >= ctx.score_start_year)
    np.testing.assert_array_equal(smoothed["warm"][:first_warm], smoothed["original"][:first_warm])
    schedules = [lib.base.schedule(ctx, phase) for phase in range(20)]
    plans = {arm: [] for arm in ARMS}
    for arm in ARMS:
        first = first_warm if arm == "warm" else 0
        for schedule in schedules:
            reviewed = list(schedule.values())
            args = (smoothed["original"], smoothed[arm], ctx.symbols, first)
            full = selection_plan(dates, reviewed, outcomes, *args)
            for stop in ((first_warm + len(dates)) // 2, len(dates) - 1):
                truncated = outcomes[:stop].copy()
                truncated[-EXIT_OFFSET:] = np.nan
                past = [i for i in reviewed if i < stop]
                prefix = selection_plan(dates[:stop], past, truncated, *args)
                assert prefix == {dates[i]: full[dates[i]] for i in past}
            plans[arm].append(full)
    return factories, schedules, plans


def replay(ctx, lib, factories, schedule, selection, cost, arm):
    callbacks = {"original": factories["original"](decisions=schedule), "centered": factories[arm](decisions=schedule)}
    targets = {}

    def signal(state):
        choice = selection.get(state.date.isoformat())
        if choice is None:
            return None
        target = callbacks[choice["source"]](state)
        if target is not None:
            targets[state.date] = dict(target)
        return target

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, targets, schedule)
    if next(iter(schedule)) == ctx.calendar[0].date():
        static = lib.base.refresh.static_ledger(ctx.engine, targets, ctx.calendar, ctx.bars, ctx.actions, args)
        lib.base.refresh.same_prefix(static, book, ctx.calendar[-1].date())
    result = stress.after.previous.record(book, targets, [])
    result.pop("events")
    return book, result


def run_window(root, window, capital, archived, centered_archive):
    identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
    identity.initialize(root)
    lib = identity.WORKER["lib"]
    core = prior.context(root, window, lib)
    ctx = SimpleNamespace(**(vars(core) | {"capital": float(capital)}))
    assert Path(ctx.engine.__file__).resolve() == root / "src/application/walk_forward_engine.py"
    assert ctx.calendar[-1] == ctx.bars.date.max() <= CUTOFF
    assert pd.to_datetime(ctx.actions.ex_date).max() <= ctx.calendar[-1]
    days = list(map(str, ctx.calendar.date))
    forecast_sha = prior.digest(ctx.forecast_path)
    for source in (archived, centered_archive):
        assert source["dates"] == days and source["symbols"] == ctx.symbols
        assert source["forecast_sha256"] == forecast_sha
    factories, schedules, plans = make_selection(root, ctx, lib, days, centered_archive)
    ref = archived["capitals"][str(capital)]
    fixed = centered_archive["capitals"][str(capital)]
    bounds = prior.PERIODS[window]
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, schedule in enumerate(schedules):
            original = ref["paths"][fee][phase]["original"]
            outputs = {arm: replay(ctx, lib, factories, schedule, plans[arm][phase], cost, arm) for arm in ARMS}
            books = {arm: output[1] for arm, output in outputs.items()}
            for arm in ARMS:
                first = next((day for day, selection in plans[arm][phase].items() if selection["source"] == "centered"), None)
                if first is None:
                    assert books[arm] == {key: original[key] for key in books[arm]}
                else:
                    center.base.checked_prefix(original, books[arm], days, first)
            paths[fee].append(books)
            for period, span in bounds.items():
                control = fixed["periods"][period][phase][fee]
                assert control["original"] == ref["periods"][period][phase][fee]["original"]
                values = {arm: stress.period_metrics(ctx, outputs[arm][0], span, cost) for arm in ARMS}
                periods[period][phase][fee] = dict(original=control["original"], centered_warm=control["warm"],
                                                  centered_cold=control["cold"], **values)
    print(f"{window} {capital}: 80 books, first chosen M and mature-label prefixes matched", flush=True)
    return (
        dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha, selection=plans),
        dict(paths=paths, periods=periods),
    )


def run():
    verify_boundary()
    folder = stress.HERE
    files = {"M": CENTER / "results.json", "stress": folder / "results.json"}
    archives = {name: json.loads(path.read_bytes()) for name, path in files.items()}
    hashes = {name: prior.digest(path) for name, path in files.items()}
    centered_archive, original = archives["M"], archives["stress"]
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for archive in archives.values():
        assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
    assert centered_archive["archive_sha256"] == hashes["stress"]
    assert centered_archive["input_sha256"] == {name: prior.digest(CENTER / name) for name in ("replay.py", "protocol.md")}
    assert original["script_sha256"] == prior.digest(folder / "replay.py")
    assert original["protocol_sha256"] == prior.digest(folder / "protocol.md")
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-matured-score-selector-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {
                (window, capital): pool.submit(run_window, root, window, capital,
                                               original["windows"][window], centered_archive["windows"][window])
                for window in windows for capital in stress.CAPITALS
            }
            for (window, capital), task in tasks.items():
                identity, result = task.result()
                record = windows[window]
                assert not record["capitals"] or all(record[key] == value for key, value in identity.items())
                record.update(identity)
                record["capitals"][str(capital)] = result
    inputs = [Path(__file__), HERE / "protocol.md"]
    return dict(windows=windows, capitals=stress.CAPITALS, archives_sha256=hashes,
                frozen_manifest=frozen.MANIFEST_SHA256, input_sha256={p.name: prior.digest(p) for p in inputs})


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
