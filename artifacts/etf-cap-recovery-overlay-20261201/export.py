"""Export the original, cut-only and capped recovery paired results."""

import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "etf-cap-decline-overlay-20261201" / "export.py"
spec = importlib.util.spec_from_file_location("cap_study_csv", SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

LABELS = {
    "original": "A 原规则",
    "cut_warm": "K 只提前减仓（预热接管）",
    "cut_cold": "K 只提前减仓（现金启用）",
    "warm": "L 提前减仓及恢复（预热接管）",
    "cold": "L 提前减仓及恢复（现金启用）",
    "delta_warm_a": "接管L减A",
    "delta_cold_a": "现金L减A",
    "delta_warm_k": "接管L减接管K",
    "delta_cold_k": "现金L减现金K",
}
DELTAS = {
    "delta_warm_a": ("warm", "original"),
    "delta_cold_a": ("cold", "original"),
    "delta_warm_k": ("warm", "cut_warm"),
    "delta_cold_k": ("cold", "cut_cold"),
}


def metric_cells(case):
    for group in LABELS:
        for metric, _, unit in base.METRICS:
            if group in DELTAS:
                left, right = DELTAS[group]
                value = case[left][metric] - case[right][metric]
            else:
                value = case[group][metric]
            yield base.format_metric(unit, value)


if __name__ == "__main__":
    base.__doc__ = __doc__
    base.GROUPS = tuple(LABELS.items())
    base.metric_cells = metric_cells
    base.main()
