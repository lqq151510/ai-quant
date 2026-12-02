"""Export original, fixed centered and matured-score selection account results."""

import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "etf-cap-decline-overlay-20261201" / "export.py"
spec = importlib.util.spec_from_file_location("paired_metrics_csv", SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

LABELS = {
    "original": "A 原评分",
    "centered_warm": "M 固定去均分再排名（预热接管）",
    "centered_cold": "M 固定去均分再排名（现金启用）",
    "warm": "N 用已到期结果选择评分（预热接管）",
    "cold": "N 用已到期结果选择评分（现金启用）",
    "delta_warm_a": "接管N减A",
    "delta_cold_a": "现金N减A",
    "delta_warm_m": "接管N减接管M",
    "delta_cold_m": "现金N减现金M",
}
DELTAS = {
    "delta_warm_a": ("warm", "original"),
    "delta_cold_a": ("cold", "original"),
    "delta_warm_m": ("warm", "centered_warm"),
    "delta_cold_m": ("cold", "centered_cold"),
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
