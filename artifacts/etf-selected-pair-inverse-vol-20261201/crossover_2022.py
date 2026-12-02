"""Separately vary the inherited 2021 book and allocation rule in 2022."""

import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("inverse_vol_study", HERE / "replay.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
prior, stress = study.prior, study.stress


def replay(ctx, lib, schedule, volatility, cost, donor, allocation):
    callback = ctx.factory(decisions=schedule)
    sent = {}

    def signal(state):
        day = state.date
        if day not in schedule:
            return None
        if day.year < 2022:
            target = donor["targets"].get(day.isoformat())
        else:
            target = callback(state)
            if target is not None:
                if allocation == "D":
                    target = stress.after.follow_target(target, True)
                else:
                    estimates = dict(zip(ctx.symbols, volatility[schedule[day]], strict=True))
                    target = study.inverse_target(target, estimates)
        if target is not None:
            sent[day] = target
        return target

    args = dict(initial_cash=ctx.capital, cost=cost, bars_index=ctx.bars_index)
    book = ctx.engine.simulate(ctx.bars, ctx.calendar, {}, ctx.actions, close_policy=signal, **args)
    lib.reconcile(ctx, book, sent, schedule)
    path = stress.after.previous.record(book, sent, [])
    path.pop("events")
    day = next(day.isoformat() for day in schedule if day.year == 2022)
    study.base.checked_prefix(donor, path, list(map(str, ctx.calendar.date)), day)
    return book, path


def run():
    source_path, baseline_path = HERE / "results.json", stress.HERE / "results.json"
    result, original = (json.loads(path.read_bytes()) for path in (source_path, baseline_path))
    assert result["archives_sha256"]["stress"] == prior.digest(baseline_path)
    late = result["windows"]["late"]
    o, d = (data["capitals"]["100000"] for data in (late, original["windows"]["late"]))

    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_pair_handoff")
    assert result["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-inverse-vol-handoff-") as temporary:
        root = frozen.materialize(temporary)
        identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_handoff_strategy")
        identity.initialize(root)
        lib = identity.WORKER["lib"]
        core = prior.context(root, "late", lib)
        ctx = SimpleNamespace(**(vars(core) | {"capital": 100000.0}))
        assert list(map(str, ctx.calendar.date)) == late["dates"] and late["dates"][-1] == "2022-12-30"
        volatility, _ = study.market_statistics(root, ctx)
        cases = [{} for _ in range(20)]
        for fee in prior.FEES:
            cost = stress.fee_model(ctx.engine, fee)
            for phase, row in enumerate(cases):
                schedule = lib.base.schedule(ctx, phase)
                donors = {"D": d["paths"][fee][phase]["after_gate_equal"], "O": o["paths"][fee][phase]["warm"]}
                metrics = o["periods"]["2022"][phase][fee]
                cell = row[fee] = {"DD": metrics["equal_warm"], "OO": metrics["warm"]}
                for sequence in ("DO", "OD", *(() if phase else ("DD", "OO"))):
                    book, path = replay(ctx, lib, schedule, volatility, cost, donors[sequence[0]], sequence[1])
                    measured = stress.period_metrics(ctx, book, prior.PERIODS["late"]["2022"], cost)
                    if sequence[0] == sequence[1]:
                        assert all(path[key] == donors[sequence[0]][key] for key in ("nav", "targets", "fills"))
                        assert measured == cell[sequence]
                    else:
                        cell[sequence] = measured
    return dict(result_sha256=prior.digest(source_path), original_sha256=prior.digest(baseline_path), cases=cases)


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
