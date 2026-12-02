"""Check the only 2022 centered selection for the original 100k offset."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("matured_score_study", HERE / "replay.py")
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
DAY = "2022-01-18"
ARM = "warm"
FEE = "normal"


def run():
    prior = experiment.prior
    result = json.loads((HERE / "results.json").read_bytes())
    archive_path = experiment.CENTER / "results.json"
    assert prior.digest(archive_path) == result["archives_sha256"]["M"]
    centered = json.loads(archive_path.read_bytes())["windows"]["late"]
    window = result["windows"]["late"]
    scope = window["capitals"]["100000"]
    plan = window["selection"][ARM][0]
    assert [day for day, choice in plan.items()
            if day.startswith("2022") and choice["source"] == "centered"] == [DAY]

    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_jan_diagnostic")
    assert result["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-single-january-choice-") as temporary:
        root = frozen.materialize(temporary)
        identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_jan_strategy")
        identity.initialize(root)
        lib = identity.WORKER["lib"]
        core = prior.context(root, "late", lib)
        ctx = SimpleNamespace(**(vars(core) | {"capital": 100000.0}))
        assert ctx.calendar[-1].strftime("%Y-%m-%d") == "2022-12-30"
        factories, schedules, reproduced = experiment.make_selection(root, ctx, lib, window["dates"], centered)
        assert reproduced[ARM][0] == plan
        cost = experiment.stress.fee_model(ctx.engine, FEE)
        _, original = experiment.replay(ctx, lib, factories, schedules[0], plan, cost, ARM)
        assert original == scope["paths"][FEE][0][ARM]
        amended = dict(plan)
        amended[DAY] = dict(plan[DAY], source="original")
        _, branch = experiment.replay(ctx, lib, factories, schedules[0], amended, cost, ARM)
    assert original == branch and DAY not in original["targets"]
    return dict(date=DAY, centered_target=original["targets"].get(DAY),
                original_target=branch["targets"].get(DAY), identical_full_paths=True,
                metrics=scope["periods"]["2022"][0][FEE][ARM])


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
