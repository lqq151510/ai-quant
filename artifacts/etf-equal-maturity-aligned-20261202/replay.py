"""Compare cash-start equal weighting with the inverse-volatility eligibility date."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INVERSE = HERE.parent / "etf-selected-pair-inverse-vol-20261201"
spec = importlib.util.spec_from_file_location("pinned_inverse_volatility", INVERSE / "replay.py")
inverse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inverse)
stress, prior = inverse.stress, inverse.prior
CUTOFF, FIRST_MATURE = inverse.CUTOFF, inverse.FIRST_MATURE
launch_runner = prior.load_module(inverse.LAUNCH / "replay.py", "pinned_cash_launch_metrics")
launch_audit = prior.load_module(inverse.LAUNCH / "verify.py", "pinned_cash_launch_audit")
audit = launch_audit.capital
FOLDERS = {"stress": stress.HERE, "launch": inverse.LAUNCH, "O": INVERSE,
           "P": HERE.parent / "etf-selected-pair-downside-20261202",
           "Q": HERE.parent / "etf-tilt-agreement-20261202"}
COLD_CONTROLS = {"O": "inverse_cold", "P": "downside_cold", "Q": "agreement_cold"}


def maturity_equal(proposed, volatility):
    if inverse.inverse_target(proposed, volatility) is proposed:
        return proposed
    half = sum(proposed.values()) / 2
    return dict.fromkeys(proposed, half)


# Exact O own-account callback and gate, with the qualified target changed to equal weights.
source = inverse.replay
replay = FunctionType(source.__code__, dict(source.__globals__, inverse_target=maturity_equal),
                      source.__name__, source.__defaults__, source.__closure__)


def verify_boundary():
    inverse.verify_boundary()
    raw = {"a": .6, "b": .2}
    assert maturity_equal(raw, {"a": .06, "b": .04}) == {"a": .4, "b": .4}
    assert maturity_equal(dict(reversed(raw.items())), {"a": .06, "b": .04}) == {"a": .4, "b": .4}
    for target in (None, {}, {"a": .7}, {"a": .7, "b": 0.}):
        assert maturity_equal(target, {"a": .06, "b": .04}) is target
    for invalid in (0, np.nan, np.inf):
        assert maturity_equal(raw, {"a": .06, "b": invalid}) is raw
    assert maturity_equal(raw, {"a": .06}) is raw


def initial_period_metrics(book, dates, span, marks, actions, capital, fee):
    _, _, costs = audit.balances(book["nav"], book["fills"], dates, marks, actions, capital, fee)
    result = launch_audit.metrics(book, costs, dates, tuple(day.isoformat() for day in span), capital)
    return {key: float(value) if key in ("return", "drawdown", "turnover") else value
            for key, value in result.items()}


def same_metrics(left, right):
    assert left.keys() == right.keys()
    for key, value in left.items():
        if key in ("return", "drawdown", "turnover"):
            assert abs(value - right[key]) <= 1e-12, (key, value, right[key])
        else:
            assert value == right[key], (key, value, right[key])


def run_window(root, window, capital, sources, marks):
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
    assert marks["dates"] == days and marks["symbols"] == ctx.symbols
    for bound in sources.values():
        assert bound["dates"] == days and bound["symbols"] == ctx.symbols
        assert bound["forecast_sha256"] == forecast_sha
    actions = audit.weighting.actions_in_window(days)
    volatility, _ = inverse.market_statistics(root, ctx)
    for name in ("O", "Q"):
        np.testing.assert_array_equal(volatility, np.asarray(sources[name]["volatility"], dtype=float))
    controls = {name: value["capitals"][str(capital)] for name, value in sources.items()}
    ref, cold = controls["stress"], controls["launch"]
    prep_period, prep_span = launch_runner.PREPARATION[window]
    bounds = {prep_period: prep_span, **prior.PERIODS[window]}
    periods = {period: [{} for _ in range(20)] for period in bounds}
    paths = {fee: [] for fee in prior.FEES}
    for fee in prior.FEES:
        cost = stress.fee_model(ctx.engine, fee)
        for phase, case in enumerate(ref["paths"][fee]):
            original = case["original"]
            assert original == cold["paths"][fee][phase]["original"]
            previous = {name: archive["paths"][fee][phase]["cold"] for name, archive in controls.items()
                        if name in COLD_CONTROLS}
            for path in previous.values():
                inverse.base.checked_prefix(original, path, days, days[FIRST_MATURE])
            schedule = lib.base.schedule(ctx, phase)
            book, path = replay(ctx, lib, schedule, FIRST_MATURE, volatility, cost)
            inverse.base.checked_prefix(original, path, days, days[FIRST_MATURE])
            changed = next((day for day, raw in path["trigger_targets"].items() if raw != path["targets"][day]), None)
            if changed is None:
                assert all(path[key] == original[key] for key in ("nav", "targets", "fills"))
            else:
                inverse.base.checked_prefix(original, path, days, changed)
            paths[fee].append(path)
            current = cold["periods"][prep_period][phase][fee]
            initial = {COLD_CONTROLS[name]: initial_period_metrics(saved, days, prep_span, marks, actions, capital, fee)
                       for name, saved in previous.items()}
            agreement = controls["Q"]["preparation"][prep_period][phase][fee]
            assert current["original"] == agreement["original"]
            assert current["after_gate_equal"] == agreement["equal_cold"]
            same_metrics(initial["agreement_cold"], agreement["cold"])
            initial["agreement_cold"] = agreement["cold"]
            dm = launch_runner.evaluate(ctx, book, prep_span, cost)
            same_metrics(dm, initial_period_metrics(path, days, prep_span, marks, actions, capital, fee))
            periods[prep_period][phase][fee] = dict(original=current["original"], equal_cold=current["after_gate_equal"],
                                                   **initial, maturity_equal=dm)
            for period, span in prior.PERIODS[window].items():
                a, d = (table["periods"][period][phase][fee] for table in (ref, cold))
                o, p, q = (controls[name]["periods"][period][phase][fee] for name in COLD_CONTROLS)
                assert a["original"] == d["original"] == o["original"] == p["original"] == q["original"]
                assert d["after_gate_equal"] == o["equal_cold"] == p["equal_cold"] == q["equal_cold"]
                assert o["cold"] == p["inverse_cold"] == q["inverse_cold"]
                periods[period][phase][fee] = dict(original=a["original"], equal_cold=d["after_gate_equal"],
                                                  inverse_cold=o["cold"], downside_cold=p["cold"],
                                                  agreement_cold=q["cold"],
                                                  maturity_equal=stress.period_metrics(ctx, book, span, cost))
    print(f"{window} {capital}: 40 new books, four causal startup prefixes and early metrics checked",
          flush=True)
    return (
        dict(dates=days, symbols=ctx.symbols, forecast_sha256=forecast_sha,
             volatility=np.where(np.isfinite(volatility), volatility, None).tolist()),
        dict(paths=paths, periods=periods),
    )


def run():
    verify_boundary()
    files = {name: folder / "results.json" for name, folder in FOLDERS.items()}
    archives = {name: json.loads(path.read_bytes()) for name, path in files.items()}
    hashes = {name: prior.digest(path) for name, path in files.items()}
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    for name, archive in archives.items():
        folder = FOLDERS[name]
        assert archive["capitals"] == list(stress.CAPITALS) and archive["frozen_manifest"] == frozen.MANIFEST_SHA256
        if name in COLD_CONTROLS:
            assert archive["input_sha256"] == {key: prior.digest(folder / key) for key in ("replay.py", "protocol.md")}
        else:
            assert archive["script_sha256"] == prior.digest(folder / "replay.py")
            assert archive["protocol_sha256"] == prior.digest(folder / "protocol.md")
    assert archives["launch"]["baseline_sha256"] == hashes["stress"]
    paths = {key: hashes[key] for key in ("stress", "launch")}
    assert archives["O"]["archives_sha256"] == paths
    paths["O"] = hashes["O"]
    assert archives["P"]["archives_sha256"] == archives["Q"]["archives_sha256"] == paths
    marks = audit.ab.read(audit.ab.HOLDINGS)
    assert marks["frozen_manifest"] == frozen.MANIFEST_SHA256
    windows = {window: {"capitals": {}} for window in prior.PERIODS}
    with TemporaryDirectory(prefix="etf-equal-maturity-aligned-") as temporary:
        root = frozen.materialize(temporary)
        with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
            tasks = {
                (window, capital): pool.submit(run_window, root, window, capital,
                                               {name: value["windows"][window] for name, value in archives.items()},
                                               marks["windows"][window])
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
