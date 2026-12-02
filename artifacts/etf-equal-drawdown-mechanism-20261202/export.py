"""Export the net-reduction rule against both matched equal-weight controls."""

import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "etf-tilt-agreement-20261202" / "export.py"
spec = importlib.util.spec_from_file_location("paired_export", SOURCE)
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


if __name__ == "__main__":
    paired.LABELS = {
        "original": "A 原规则",
        "equal_warm": "D 两只均分（预热）",
        "equal_cold": "Dm 成熟后两只均分",
        "warm": "R 减仓保留原比例（预热）",
        "cold": "R 减仓保留原比例（现金）",
        "delta_warm_a": "预热R减A",
        "delta_cold_a": "现金R减A",
        "delta_warm_d": "预热R减预热D",
        "delta_cold_d": "现金R减现金Dm",
    }
    paired.main()
