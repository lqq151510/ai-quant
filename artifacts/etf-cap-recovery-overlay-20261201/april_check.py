"""Isolate the first eligible April 2022 recovery on one matched K close."""

from datetime import date
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
K = HERE.parent / "etf-cap-decline-overlay-20261201"
spec = importlib.util.spec_from_file_location("cut_only_replay", K / "replay.py")
cut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cut)
spec = importlib.util.spec_from_file_location("cut_only_diagnostics", K / "diagnostics.py")
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


def run():
    old = diag.ab.read(K / "results.json")
    window = old["windows"]["late"]
    path = window["capitals"]["100000"]["paths"]["normal"][0]["warm"]
    first_cut, signal, opening = "2022-04-25", "2022-04-28", "2022-04-29"
    dates = window["dates"]
    i, j = dates.index(signal), dates.index(opening)
    assert j == i + 1 and signal not in path["targets"]
    prices = diag.ab.read(diag.ab.HOLDINGS)["windows"]["late"]
    actions = diag.audit.weighting.actions_in_window(dates)
    states, _, _ = diag.audit.balances(path["nav"], path["fills"], dates, prices, actions, 100000, "normal")
    with np.load(diag.trace.FORECASTS["late"], allow_pickle=False) as forecast:
        assert forecast["dates"].astype(str).tolist() == dates and dates[-1] <= diag.trace.CUTOFF
        hard_caps = forecast["hmm_cap"]
    held = dict(zip(window["symbols"], (value / path["nav"][i] for value in states[i]), strict=True))
    gross = sum(held.values())
    ceiling = path["emergency"][first_cut]["gross"]
    recovered = min(ceiling, float(hard_caps[i]))
    assert hard_caps[i] > hard_caps[i - 1] and recovered > gross
    target = {symbol: weight * recovered / gross for symbol, weight in held.items() if weight > 0}

    prior = cut.prior
    frozen = prior.load_module(prior.CAUSAL / "replay_frozen.py", "frozen_etf_inputs")
    assert old["frozen_manifest"] == frozen.MANIFEST_SHA256
    with TemporaryDirectory(prefix="etf-april-matched-") as temporary:
        root = frozen.materialize(temporary)
        identity = prior.load_module(prior.IDENTITY / "books.py", "frozen_etf_strategy")
        identity.initialize(root)
        lib = identity.WORKER["lib"]
        ctx = prior.context(root, "late", lib)
        assert prior.digest(ctx.forecast_path) == window["forecast_sha256"]
        schedule = lib.base.schedule(ctx, 0)
        assert all(date.fromisoformat(day) not in schedule for day in (first_cut, signal))
        sent = {date.fromisoformat(day): weights for day, weights in path["targets"].items()}
        args = dict(initial_cash=100000.0, cost=cut.stress.fee_model(ctx.engine, "normal"), bars_index=ctx.bars_index)
        static = lib.base.refresh.static_ledger
        matching = cut.stress.after.previous.record
        block = matching(static(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args), sent, [])
        assert all(block[field] == path[field] for field in ("nav", "targets", "fills"))
        sent[date.fromisoformat(signal)] = target
        restored = matching(static(ctx.engine, sent, ctx.calendar, ctx.bars, ctx.actions, args), sent, [])
    cut.checked_prefix(path, restored, dates, signal)
    gain = restored["nav"][j] - path["nav"][j]
    return dict(signal=signal, open_date=opening, gross=gross, recovery_target=recovered, ceiling=ceiling,
                prior_nav_cents=path["nav"][i], next_nav_cut_cents=path["nav"][j],
                next_nav_recovery_cents=restored["nav"][j], matched_gain_cents=gain,
                matched_gain_pp=float(Fraction(gain * 100, path["nav"][i])),
                added_fills=[trade for trade in restored["fills"] if trade[0] == opening])


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
