"""Score the frozen/raw and centered rankings on matured, bounded open-to-open labels."""

import argparse
import importlib.util
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STRESS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
spec = importlib.util.spec_from_file_location("cap_stress_scores", STRESS / "replay.py")
stress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress)
prior = stress.prior
ARMS = ("original", "warm", "cold")
PAIRS = tuple(combinations(range(4), 2))


def smooth(raw, uncertainty):
    shrunk = raw / (1 + .2 * (uncertainty / (np.median(uncertainty, axis=1)[:, None] + 1e-6)))
    result = np.empty(raw.shape, dtype=np.float64)
    previous = shrunk[0]
    for i, row in enumerate(shrunk):
        if i:
            previous = .955 * previous + .045 * row
        result[i] = previous
    return result


def score_order(scores, outcome, symbols):
    order = sorted(range(len(symbols)), key=lambda k: (-scores[k], symbols[k]))
    chosen = outcome[order]
    agreement = np.mean([(1 + np.sign((scores[i] - scores[j]) * (outcome[i] - outcome[j]))) / 2
                         for i, j in PAIRS])
    return dict(top=[symbols[k] for k in order[:2]],
                spread=float(chosen[:2].mean() - chosen[2:].mean()), accuracy=float(agreement))


def summarize(rows):
    result = {}
    assert rows
    for stage in ("raw", "smoothed"):
        stage_stats = result[stage] = {}
        base = [row[stage]["original"] for row in rows]
        for arm in ARMS:
            metrics = [row[stage][arm] for row in rows]
            stage_stats[arm] = dict(spread=float(np.mean([m["spread"] for m in metrics])),
                                    accuracy=float(np.mean([m["accuracy"] for m in metrics])),
                                    different_top_two=sum(set(a["top"]) != set(m["top"])
                                                          for a, m in zip(base, metrics, strict=True)))
    return result


def evaluate(ctx, window, record, make_policy):
    from quant_research.timeline import open_labels

    dates = list(map(str, ctx.calendar.date))
    assert dates == record["dates"] and dates[-1] <= "2022-12-30"
    assert record["forecast_sha256"] == prior.digest(ctx.forecast_path)
    assert pd.to_datetime(ctx.actions.ex_date).max() <= pd.Timestamp(dates[-1])
    labels = open_labels(ctx.bars, ctx.calendar, 20, ctx.actions)
    returns = labels.pivot(index="date", columns="symbol", values="target_return").loc[ctx.calendar, ctx.symbols].to_numpy()
    with np.load(ctx.forecast_path, allow_pickle=False) as source:
        raw, uncertainty = source["adaptive"], source["uncertainty"]
        assert pd.DatetimeIndex(source["dates"]).equals(ctx.calendar)
        model_inputs = dict(dates=ctx.calendar, oos_uncertainty=uncertainty,
                            vol_feats=source["vol_feats"], oos_hmm_exposure=source["hmm_cap"])
        if "realized" in source:
            np.testing.assert_array_equal(returns.astype(source["realized"].dtype), source["realized"])
    score = {"original": raw, **{arm: np.asarray(record["scores"][arm], dtype=raw.dtype) for arm in ARMS[1:]}}
    smoothed = {arm: smooth(values, uncertainty) for arm, values in score.items()}
    for arm, values in score.items():
        _, original_smoother = make_policy(SimpleNamespace(oos_alpha=values, **model_inputs), ctx.symbols, 20, 2)
        np.testing.assert_array_equal(smoothed[arm], original_smoother)
    output = {}
    for period, (start, stop) in prior.PERIODS[window].items():
        first, last = start.isoformat(), stop.isoformat()
        rows = []
        for i in range(len(dates) - 21):
            if not (first <= dates[i] and dates[i + 21] <= last):
                continue
            outcome = returns[i]
            if not np.isfinite(outcome).all():
                continue
            stages = {stage: {arm: score_order(series[i], outcome, ctx.symbols) for arm, series in stream.items()}
                      for stage, stream in (("raw", score), ("smoothed", smoothed))}
            rows.append(dict(signal=dates[i], entry=dates[i + 1], exit=dates[i + 21],
                             phase=i % 20, returns=outcome.tolist(), **stages))
        phases = [[r for r in rows if r["phase"] == i] for i in range(20)]
        output[period] = dict(rows=rows, all=summarize(rows), phases=[dict(n=len(r), **summarize(r)) for r in phases])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if options.out.exists():
        parser.error("Choose a fresh output path")
    experiment = json.loads(options.result.read_bytes())
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_score_label_inputs")
    assert experiment["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-bounded-score-quality-") as temporary:
        root = frozen.materialize(temporary)
        identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_score_label_engine")
        identity.initialize(root)
        lib = identity.WORKER["lib"]
        output = {}
        for name, window in experiment["windows"].items():
            ctx = prior.context(root, name, lib)
            output[name] = evaluate(ctx, name, window, lib.base.original_ledger.policy_constructor(ctx.engine))
    with options.out.open("x") as handle:
        json.dump(dict(source_sha256=prior.digest(options.result), windows=output), handle,
                  ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
