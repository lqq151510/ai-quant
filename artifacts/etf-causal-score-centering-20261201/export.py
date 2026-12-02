"""Export both causal score-centering starts and their frozen original control."""

import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "etf-cap-decline-overlay-20261201" / "export.py"
spec = importlib.util.spec_from_file_location("paired_metrics_csv", SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


if __name__ == "__main__":
    base.__doc__ = __doc__
    base.GROUPS = (
        ("original", "A 原评分"),
        ("warm", "M 去历史均分再排名（预热接管）"),
        ("cold", "M 去历史均分再排名（现金启用）"),
        ("delta_warm", "接管M减A"),
        ("delta_cold", "现金M减A"),
    )
    base.main()
