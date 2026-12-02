"""Measure the agreement projection on frozen proposals at identical names and gross."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
P = HERE.parent / "etf-selected-pair-downside-20261202" / "results.json"
FIXED = HERE.parent / "etf-risk-allocation-attribution-20261202" / "fixed_proposals.json"
EPSILON = 1e-12


def evaluate():
    raw_p, raw_fixed = P.read_bytes(), FIXED.read_bytes()
    p, prior = json.loads(raw_p), json.loads(raw_fixed)
    digest = {"P": sha256(raw_p).hexdigest(), "fixed": sha256(raw_fixed).hexdigest()}
    assert prior["input_sha256"]["P_result"] == digest["P"]
    assert prior["last_data_date"] == "2022-12-30"
    groups = defaultdict(list)
    for row in prior["records"]:
        period, capital, fee, mode = (row[key] for key in ("period", "capital", "fee", "mode"))
        window = p["windows"]["early" if period == "2017–2018" else "late"]
        book = window["capitals"][capital]["paths"][fee][row["phase"]][mode]
        target, final = (book[key][row["signal"]] for key in ("trigger_targets", "targets"))
        a, b = row["symbols"]
        assert {a, b} == set(target) == set(final)
        gross = row["gross"]
        assert abs(gross - sum(target.values())) < EPSILON
        assert all(abs(final[symbol] - weight) < EPSILON
                   for symbol, weight in zip((a, b), row["weights"]["P"], strict=True))
        left, right = sorted((gross / 2, target[a]))
        inverse = row["weights"]["O"][0]
        q = max(left, min(right, inverse))
        other = max(min(gross / 2, target[b]), min(max(gross / 2, target[b]), row["weights"]["O"][1]))
        assert abs(q + other - gross) < EPSILON
        origin = "O" if abs(q - inverse) < EPSILON else "D" if abs(q - gross / 2) < EPSILON else "A"
        future = row["future"]
        gross_outcome = None
        if future:
            assert row["signal"] < future["entry"] < future["exit"] <= prior["last_data_date"]
            returns = future["asset_returns"]
            gross_outcome = [future["portfolios"][key]["gross_return"] for key in ("D", "O")]
            gross_outcome.append(q * returns[a] + (gross - q) * returns[b])
        groups[period, capital, fee, mode].append((origin, abs(q - gross / 2), abs(inverse - gross / 2),
                                                   gross_outcome))

    output = []
    for (period, capital, fee, mode), rows in sorted(groups.items()):
        complete = [(source, *outcome) for source, _, _, outcome in rows if outcome is not None]
        assert complete
        output.append(dict(
            period=period, capital=capital, fee=fee, mode=mode, signals=len(rows), matured=len(complete),
            allocation_counts={source: sum(r[0] == source for r in rows) for source in ("D", "A", "O")},
            retained_absolute_tilt=sum(r[1] for r in rows) / sum(r[2] for r in rows),
            mean_q_minus_d=mean(q - d for _, d, _, q in complete),
            mean_o_minus_d=mean(o - d for _, d, o, _ in complete),
            mean_q_minus_o=mean(q - o for _, _, o, q in complete),
            clipped_higher_than_o=sum(source != "O" and q > o + EPSILON for source, _, o, q in complete),
            clipped_lower_than_o=sum(source != "O" and q < o - EPSILON for source, _, o, q in complete),
        ))
    assert sum(row["signals"] for row in output) == 11131
    assert sum(row["matured"] for row in output) == 10658
    return dict(source_sha256=digest, cutoff=prior["last_data_date"], groups=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    result = evaluate()
    with options.out.open("x") as output:
        json.dump(result, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")
