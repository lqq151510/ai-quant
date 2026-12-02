"""Independently rebuild the four-ETF score, selection and order path.

Read only the bounded forecast files and verified previous share ledgers.
The trading policy and trace functions are never imported.
"""

import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
ARCHIVE = ARTIFACTS / "etf-matched-equal-allocation-20261128" / "results.json"
HOLDINGS = ARTIFACTS / "etf-matched-holding-attribution-20261128" / "results.json"
FORECASTS = {
    "early": ARTIFACTS / "etf-refit-calendar-20261126" / "transfer.npz",
    "late": ARTIFACTS / "etf-close-carry-2022-20261127" / "official_signals.npz",
}
SYMBOLS = ("510050", "510300", "510500", "510880")
FEES = {"normal", "double_friction"}
SIZES = {"full": 10_000_000, "sleeve": 2_500_000}
CUTOFF = "2022-12-30"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same(actual, expected, *, tolerance=2e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def forecast(name, days, reported):
    with np.load(FORECASTS[name], allow_pickle=False) as data:
        assert data["dates"].astype(str).tolist() == days
        raw = data["adaptive"]
        uncertainty = data["uncertainty"]
        shrunk = raw / (1.0 + 0.20 * (uncertainty / (np.median(uncertainty, axis=1)[:, None] + 1e-6)))
        smooth = np.empty(raw.shape, dtype=np.float64)
        state = shrunk[0]
        for i, score in enumerate(shrunk):
            if i:
                state = 0.955 * state + 0.045 * score
            smooth[i] = state
        for key, values in (("raw", raw), ("uncertainty", uncertainty), ("shrunk", shrunk), ("smooth", smooth)):
            same([row[key] for row in reported], values)
        return smooth, data["vol_feats"], data["hmm_cap"]


def descending(score):
    # A larger index comes first on ties, matching the archived four-ETF rank.
    return sorted(range(len(score)), key=lambda j: (score[j], j), reverse=True)


def selector(score, held):
    order = descending(score)
    ordered_held = [j for j in order if held[j]]
    best_new = next((score[j] for j in order if not held[j]), None)
    hurdle = float(np.quantile(score, 0.15))
    flags, selection = {}, []
    for j in ordered_held:
        rank = order.index(j) + 1
        inside = rank <= 3 and score[j] >= hurdle
        gap = None if best_new is None else float(best_new - score[j])
        within = gap is None or gap < 0.55
        retained = len(selection) < 2 and (inside or within)
        flags[SYMBOLS[j]] = dict(rank=rank, in_buffer=inside, within_margin=within,
                                 gap=gap, retained=retained, forced=False)
        if retained:
            selection.append(j)
    if len(ordered_held) >= 2 and not selection:
        j = ordered_held[0]
        flags[SYMBOLS[j]]["forced"] = True
        selection.append(j)
    selection.extend([j for j in order if j not in selection][:2 - len(selection)])
    return hurdle, order, sorted(selection), flags


def rebuild_proposal(shrunk_smooth, volatility, drawdown, weights, cap):
    alpha32 = np.asarray(shrunk_smooth, dtype=np.float32)
    held32 = np.asarray(weights, dtype=np.float32) > 0.001
    second = sorted(alpha32)[-2]
    buffered = held32 & (alpha32 >= np.median(alpha32))
    active = (alpha32 >= second) | buffered
    bonus = np.where(buffered, 1.35, 0.0)
    logits = np.where(active, alpha32 * 2.5 + 1.5 + bonus, -4.5).astype(np.float32)
    assets = logits.astype(np.float64).clip(-10.0, 10.0)
    smooth_score = np.asarray(shrunk_smooth, dtype=np.float64)
    pre_bonus = 0.60 * smooth_score + 0.40 * np.tanh(assets)
    held = weights > 0.001
    scores = pre_bonus + 0.35 * held
    hurdle, order, selected, flags = selector(scores, held)

    drawdown32 = float(np.float32(drawdown))
    mean_vol = float(np.asarray(volatility, dtype=np.float32).mean())
    cash = -0.35 + 8.0 * max(0.0, drawdown32 - 0.05) + 0.35 * max(0.0, mean_vol)
    cash = float(np.clip(np.float32(cash), -10.0, 10.0))
    combined = np.r_[assets, cash]
    scaled = np.exp(combined - combined.max())
    extra_cash = max(0.0, cash + 0.35 - 8.0 * max(0.0, drawdown - 0.05)) * (0.5 / 8.0)
    target_cash = np.clip(scaled[-1] / scaled.sum() + 0.5 * max(0.0, drawdown) + extra_cash, 0.05, 0.40)
    effective_cap = min(cap, max(0.60, 0.65 - 0.060, cap - 0.060))
    exposure = float(np.clip(min(1 - target_cash, effective_cap), 0, effective_cap))
    tilt = 1.0 + 0.30 * np.tanh(assets[selected])
    proposal = np.zeros(len(SYMBOLS))
    proposal[selected] = tilt / tilt.sum() * exposure
    return active, bonus, logits, pre_bonus, scores, hurdle, order, selected, flags, effective_cap, proposal


def apply_band(proposal, held, cap):
    if not any(proposal) or cap == 0:
        return np.zeros_like(held), bool(any(held)), False, None
    if held.sum() < 1e-4:
        target = proposal * (cap / proposal.sum()) if proposal.sum() > cap else proposal
        return target, True, False, None
    if np.array_equal(proposal > 1e-3, held > 1e-3):
        blended = 0.65 * proposal + 0.35 * held
    else:
        kept = (proposal > 1e-4) & (held > 1e-4)
        blended = np.where(proposal > 1e-4, np.where(kept, 0.65 * proposal + 0.35 * held, proposal), 0.0)
    blended[blended < 0.015] = 0
    if blended.sum() > 1e-6 and proposal.sum() > 1e-6:
        blended *= proposal.sum() / blended.sum()
    override = held.sum() > cap + 1e-12 or blended.sum() > cap + 1e-12
    if blended.sum() > cap:
        blended *= cap / blended.sum()
    if override:
        return blended, True, True, None
    change = float(np.abs(blended - held).sum())
    return (blended, True, False, change) if change >= 0.16 else (held, False, False, change)


def money_cents(number):
    return int((Decimal(str(number)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def verify_case(rows, days, phase, forecast_data, old, quantities, closing, capital):
    indices = list(range(phase, len(days) - 1, 20))
    assert [row["date"] for row in rows] == [days[i] for i in indices]
    assert len(quantities) == len(closing) == len(old["nav"]) == len(days)
    smooth, volatility, caps = forecast_data
    peaks = np.maximum.accumulate([capital, *old["nav"]])[1:]
    executions = defaultdict(list)
    for day, symbol, side, amount, _, _ in old["fills"]:
        executions[day].append((symbol, side, amount))
    recorded = {}
    for i, row in zip(indices, rows, strict=True):
        assert row["next_open"] == days[i + 1]
        assert row["current_quantity"] == quantities[i] and row["next_quantity"] == quantities[i + 1]
        held = np.asarray([money_cents(p * q) / old["nav"][i] for p, q in zip(closing[i], quantities[i], strict=True)])
        same(row["held_weights"], held)
        dd = 1.0 - old["nav"][i] / peaks[i]
        active, bonus, logits, pre, score, hurdle, rank, selected, flags, effective_cap, proposal = rebuild_proposal(
            smooth[i], volatility[i], dd, held, caps[i]
        )
        assert row["prior_active"] == active.tolist()
        for key, expected in (("prior_bonus", bonus), ("logits", logits), ("pre_bonus", pre),
                              ("policy", score), ("q_hurdle", hurdle), ("proposal", proposal)):
            same(row[key], expected)
        assert row["policy_rank"] == [SYMBOLS[j] for j in rank]
        assert row["selected"] == [SYMBOLS[j] for j in selected]
        assert (row["keep_m"], row["swap_margin"], row["max_drop"]) == (3, 0.55, 1)
        assert row["buffer"].keys() == flags.keys()
        for symbol, details in flags.items():
            for key, expected in details.items():
                if isinstance(expected, float):
                    same(row["buffer"][symbol][key], expected)
                else:
                    assert row["buffer"][symbol][key] == expected

        target, trade, override, change = apply_band(proposal, held, caps[i])
        assert row["exposure_override"] == override
        if change is None:
            assert row["deadband_l1"] is None
        else:
            same(row["deadband_l1"], change)
        for key, expected in (("cap", caps[i]), ("effective_cap", effective_cap), ("drawdown", dd),
                              ("deadband_output", target), ("nav", old["nav"][i] / 100)):
            if key in row:
                same(row[key], expected)
        computed = {s: float(w) for s, w in zip(SYMBOLS, target, strict=True) if w > 1e-4} if trade else None
        if computed is None:
            assert row["target"] is None and not row["orders"]
        else:
            assert computed.keys() == row["target"].keys()
            same(list(row["target"].values()), [computed[s] for s in row["target"]])
            recorded[row["date"]] = row["target"]

        filled = []
        for symbol, side, requested, amount, status, reason in row["orders"]:
            assert symbol in SYMBOLS and side in {"buy", "sell"}
            assert type(requested) is int and type(amount) is int and 0 <= amount <= requested
            if amount:
                filled.append((symbol, side, amount))
            assert status in {"filled", "partial", "rejected", "no_order"} and isinstance(reason, str)
        assert filled == executions[row["next_open"]]
    assert recorded == old["targets"]


def verify(path):
    payload = json.loads(path.read_bytes())
    archived = json.loads(ARCHIVE.read_bytes())
    holding_attribution = json.loads(HOLDINGS.read_bytes())
    assert payload["archive_sha256"] == holding_attribution["archive_sha256"] == digest(ARCHIVE)
    assert payload["protocol_sha256"] == digest(HERE / "protocol.md")
    assert any(digest(item) == payload["script_sha256"] for item in HERE.glob("*.py") if item.resolve() != Path(__file__).resolve())
    assert payload["frozen_manifest"] == archived["frozen_manifest"] == holding_attribution["frozen_manifest"]
    assert set(payload["windows"]) == set(FORECASTS) == set(archived["windows"]) == set(holding_attribution["windows"])
    counts = dict(bounded_score_days=0, paths=0, decisions=0, target_days=0, fills=0)
    for name, window in payload["windows"].items():
        old, held = archived["windows"][name], holding_attribution["windows"][name]
        days = window["dates"]
        assert days == old["dates"] == held["dates"] == sorted(set(days)) and days[-1] <= CUTOFF
        assert tuple(window["symbols"]) == tuple(old["symbols"]) == tuple(held["symbols"]) == SYMBOLS
        if "forecast_sha256" in window:
            assert window["forecast_sha256"] == digest(FORECASTS[name])
        bounded = forecast(name, days, window["daily"])
        counts["bounded_score_days"] += len(days)
        assert set(window["paths"]) == set(old["books"]) == set(held["books"]) == FEES
        for fee in FEES:
            assert set(window["paths"][fee]) == set(old["books"][fee]) == set(held["books"][fee]) == set(SIZES)
            for size, capital in SIZES.items():
                paths, archive_paths, quantities = (window["paths"][fee][size], old["books"][fee][size], held["books"][fee][size])
                assert len(paths) == len(archive_paths) == len(quantities) == 20
                for phase, (rows, account, positions) in enumerate(zip(paths, archive_paths, quantities, strict=True)):
                    verify_case(rows, days, phase, bounded, account["ai"], positions["ai"]["quantity"], held["closing"], capital)
                    counts["paths"] += 1
                    counts["decisions"] += len(rows)
                    counts["target_days"] += len(account["ai"]["targets"])
                    counts["fills"] += len(account["ai"]["fills"])
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), ensure_ascii=False))
