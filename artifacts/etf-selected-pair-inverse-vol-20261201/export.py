"""Export original, equal-weight and inverse-volatility paired account results."""

import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "etf-cap-decline-overlay-20261201" / "export.py"
spec = importlib.util.spec_from_file_location("paired_metrics_csv", SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

LABELS = {
    "original": "A 原倾斜",
    "equal_warm": "D 发单后均分（预热接管）",
    "equal_cold": "D 发单后均分（现金启用）",
    "warm": "O 逆波动分配（预热接管）",
    "cold": "O 逆波动分配（现金启用）",
    "delta_warm_a": "接管O减A",
    "delta_cold_a": "现金O减A",
    "delta_warm_d": "接管O减接管D",
    "delta_cold_d": "现金O减现金D",
}
DELTAS = {
    "delta_warm_a": ("warm", "original"),
    "delta_cold_a": ("cold", "original"),
    "delta_warm_d": ("warm", "equal_warm"),
    "delta_cold_d": ("cold", "equal_cold"),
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
