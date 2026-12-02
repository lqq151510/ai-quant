"""Compare score timing with the same number of centered choices per phase."""

import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "etf-causal-score-centering-20261201" / "quality.json"


def summarize(rows, decisions, mode):
    assert rows
    comparisons = [
        row["smoothed"][mode]["spread"] - row["smoothed"]["original"]["spread"]
        for row in rows
    ]
    selected = [
        gap for row, gap in zip(rows, comparisons, strict=True)
        if decisions[row["signal"]]["source"] == "centered"
    ]
    return {
        "dates": len(rows), "chosen": len(selected),
        "selected_sum": fsum(selected), "fixed_sum": fsum(comparisons),
        "same_frequency_expected_sum": fsum(comparisons) * len(selected) / len(rows),
    }


def evaluate(result, reference):
    assert result["archives_sha256"]["M"] == reference["source_sha256"]
    output = {}
    for window, record in result["windows"].items():
        for period, data in reference["windows"][window].items():
            rows = data["rows"]
            by_phase = [[row for row in rows if row["phase"] == offset] for offset in range(20)]
            output[period] = {}
            for mode, decisions in record["selection"].items():
                phases = [summarize(sample, plan, mode) for sample, plan in zip(by_phase, decisions, strict=True)]
                count = sum(one["dates"] for one in phases)
                assert count == len(rows)
                total = {key: fsum(one[key] for one in phases) / count for key in
                         ("selected_sum", "fixed_sum", "same_frequency_expected_sum")}
                output[period][mode] = {
                    "dates": count, "chosen": sum(one["chosen"] for one in phases), **total,
                    "timing_difference": total["selected_sum"] - total["same_frequency_expected_sum"],
                    "phases": phases,
                }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    options = parser.parse_args()
    reference = SOURCE.read_bytes()
    result = json.loads(options.result.read_bytes())
    print(json.dumps(dict(reference_sha256=sha256(reference).hexdigest(),
                          summary=evaluate(result, json.loads(reference))),
                     ensure_ascii=False, allow_nan=False, separators=(",", ":")))
