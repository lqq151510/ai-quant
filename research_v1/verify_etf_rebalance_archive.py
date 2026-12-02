"""Audit the published ETF research evidence with the Python standard library.

This checks the published files and recomputes selected paired results from the
CSV tables. Full ledger replay requires the separately recorded local inputs.
"""

import csv
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research_v1" / "etf_rebalance_archive_manifest.json"
CUTOFF = date(2022, 12, 30)
CASH = (25000, 50000, 100000, 200000)
FEES = ("正常", "双倍")
MAIN = ("2017–2018", "2020–2021", "2022")
ALL = ("2016H2", "2017–2018", "2019", "2020–2021", "2022")
PERIOD_BOUNDS = {
    "2016H2": ("2016-07-01", "2016-12-31"),
    "2017–2018": ("2017-01-01", "2018-12-31"),
    "2019": ("2019-01-01", "2019-12-31"),
    "2020–2021": ("2020-01-01", "2021-12-31"),
    "2022": ("2022-01-01", "2022-12-30"),
}
STUDIES = {
    "B": ("etf-third-buffer-ab-20261201", ("A", "B"), MAIN),
    "O": ("etf-selected-pair-inverse-vol-20261201", ("A", "D_warm", "D_cold", "O_warm", "O_cold"), MAIN),
    "P": ("etf-selected-pair-downside-20261202", ("A", "D_warm", "D_cold", "O_warm", "O_cold", "P_warm", "P_cold"), MAIN),
    "Q": ("etf-tilt-agreement-20261202", ("A", "D_warm", "D_cold", "O_warm", "O_cold", "Q_warm", "Q_cold"), ALL),
    "Dm": ("etf-equal-maturity-aligned-20261202", ("A", "D_cold", "Dm", "O_cold", "P_cold", "Q_cold"), ALL),
    "R": ("etf-equal-drawdown-mechanism-20261202", ("A", "D_warm", "Dm", "R_warm", "R_cold"), ALL),
}
SUPPLEMENTAL_ARMS = {"Q": {"A", "D_cold", "Q_cold"}, "R": {"A", "Dm", "R_cold"}}
ISO = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
SHA256 = re.compile(r"[0-9a-f]{64}")
DIRECTORY = re.compile(r"etf-[a-z0-9-]+")
FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def reject_duplicates(items):
        result = {}
        for key, value in items:
            require(key not in result, f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)


def verify_date(value, where):
    require(ISO.fullmatch(value), f"{where}: expected ISO date, found {value!r}")
    require(date.fromisoformat(value) <= CUTOFF, f"{where}: date beyond archive cutoff: {value}")


def verify_json_dates(value, where):
    if isinstance(value, str) and ISO.fullmatch(value):
        verify_date(value, where)
    elif isinstance(value, list):
        for entry in value:
            verify_json_dates(entry, where)
    elif isinstance(value, dict):
        for key, entry in value.items():
            verify_json_dates(key, where)
            verify_json_dates(entry, where)


def date_column(label):
    # Offset and holding-length columns are numeric, even when labelled in trading days.
    if "（" in label:
        label = label.split("（", 1)[0]
    normalized = label.strip().lower()
    return (
        "日期" in normalized
        or normalized.endswith(("首个交易日", "最后交易日", "信号日", "发单日", "成交日", "执行日", "到期日", "接续日"))
        or normalized == "date"
        or normalized.endswith("_date")
    )


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, ())
        require(bool(header) and len(set(header)) == len(header), f"{path}: invalid CSV header")
        fields = [i for i, label in enumerate(header) if date_column(label)]
        rows = []
        for line, row in enumerate(reader, 2):
            require(len(row) == len(header), f"{path}:{line}: incorrect number of columns")
            for i in fields:
                if row[i]:
                    verify_date(row[i], f"{path}:{line} {header[i]}")
            rows.append(row)
    return header, rows


def verify_manifest():
    manifest = read_json(MANIFEST)
    require(set(manifest) == {"cutoff", "studies"}, "Unexpected archive manifest fields")
    require(manifest["cutoff"] == CUTOFF.isoformat(), "Unexpected archive cutoff")
    require(isinstance(manifest["studies"], list) and manifest["studies"], "Empty study inventory")
    folders, included, csv_tables = set(), set(), {}
    local_inputs = 0
    for entry in manifest["studies"]:
        require(set(entry) == {"directory", "files", "local_replay_inputs"}, "Unexpected study manifest fields")
        directory = entry["directory"]
        parts = PurePosixPath(directory).parts
        require(len(parts) == 2 and parts[0] == "artifacts" and DIRECTORY.fullmatch(parts[1])
                and directory == f"artifacts/{parts[1]}", f"Unsafe study directory: {directory}")
        require(directory not in folders, f"Duplicate study directory: {directory}")
        folders.add(directory)
        folder = ROOT / directory
        require(folder.is_dir() and folder.resolve() == folder, f"Missing or linked study directory: {directory}")
        files, replay = entry["files"], entry["local_replay_inputs"]
        require(isinstance(files, dict) and files and isinstance(replay, dict), f"Invalid file inventory: {directory}")
        require(not (files.keys() & replay.keys()), f"File listed as both published and local: {directory}")
        for name, checksum in (files | replay).items():
            require(bool(FILENAME.fullmatch(name)) and isinstance(checksum, str) and bool(SHA256.fullmatch(checksum)),
                    f"Invalid file or digest in {directory}: {name!r}")
        local_inputs += len(replay)
        for name, checksum in files.items():
            path = folder / name
            require(path.is_file() and path.resolve() == path, f"Missing or linked published file: {path}")
            require(sha256(path.read_bytes()).hexdigest() == checksum, f"Digest mismatch: {path}")
            included.add(path)
            if path.suffix == ".csv":
                csv_tables[path] = read_csv(path)
            elif path.suffix == ".json":
                verify_json_dates(read_json(path), path)
    return folders, included, local_inputs, csv_tables


def decimal(value, where):
    parsed = Decimal(value)
    require(parsed.is_finite(), f"{where}: non-finite metric")
    return parsed


def paired_table(code, csv_tables):
    directory, arms, periods = STUDIES[code]
    path = ROOT / "artifacts" / directory / "comparison.csv"
    require(path in csv_tables, f"Missing paired CSV in manifest: {path}")
    header, rows = csv_tables[path]
    index = {key: header.index(key) for key in (
        "评估期", "评估首个交易日", "评估最后交易日", "调仓起点偏移（交易日）", "费用"
    )}
    capital_index = header.index("初始本金（元）") if code != "B" else None
    returns = [i for i, label in enumerate(header) if label.endswith(" 净收益（%）")]
    drawdowns = [i for i, label in enumerate(header) if label.endswith(" 最大回撤（%）")]
    require(len(returns) == len(drawdowns) == len(arms), f"{path}: incorrect number of absolute metric groups")
    buy = [i for i, label in enumerate(header) if "510300" in label and label.endswith("（笔）")][:len(arms)]
    if code == "B":
        require(len(buy) == 2, f"{path}: missing actual 510300 fill counts")
    table = {}
    spans = {}
    for line, row in enumerate(rows, 2):
        where = f"{path}:{line}"
        period = row[index["评估期"]]
        require(period in periods, f"{where}: unexpected period {period}")
        first, last = (row[index[key]] for key in ("评估首个交易日", "评估最后交易日"))
        for trading_date in (first, last):
            verify_date(trading_date, where)
        lo, hi = PERIOD_BOUNDS[period]
        require(lo <= first <= last <= hi, f"{where}: invalid period boundaries")
        spans.setdefault(period, (first, last))
        require(spans[period] == (first, last), f"{where}: inconsistent period boundaries")
        capital = int(row[capital_index]) if capital_index is not None else 100000
        phase = int(row[index["调仓起点偏移（交易日）"]])
        fee = row[index["费用"]]
        key = period, capital, phase, fee
        require(key not in table, f"{where}: duplicate paired row {key}")
        available = SUPPLEMENTAL_ARMS.get(code, set(arms)) if period not in MAIN else set(arms)
        values = {}
        for position, (arm, r, dd) in enumerate(zip(arms, returns, drawdowns, strict=True)):
            if arm not in available:
                require(not row[r] and not row[dd], f"{where}: unexpected supplemental metrics for {arm}")
                continue
            net, drawdown = decimal(row[r], where), decimal(row[dd], where)
            require(drawdown >= 0, f"{where}: negative drawdown")
            count = int(row[buy[position]]) if code == "B" else None
            require(count is None or count >= 0, f"{where}: negative actual buy count")
            values[arm] = net, drawdown, count
        table[key] = values
    capitals = (100000,) if code == "B" else CASH
    expected = {(period, capital, phase, fee) for period in periods for capital in capitals
                for phase in range(20) for fee in FEES}
    require(set(table) == expected, f"{path}: paired grid has missing or unexpected rows")
    return table


def qualifying(table, period, capital, candidate, baseline):
    phases = []
    for phase in range(20):
        pairs = [(table[period, capital, phase, fee][candidate], table[period, capital, phase, fee][baseline])
                 for fee in FEES]
        if all(m[0] > a[0] and m[1] <= a[1] for m, a in pairs):
            phases.append(phase)
    return phases


def checked_counts(tables):
    def check(code, candidate, baseline, expected, periods=MAIN):
        actual = [qualifying(tables[code], period, 100000, candidate, baseline) for period in periods]
        found = [(len(phases), 0 in phases) for phases in actual]
        require(found == expected, f"{code} {candidate} vs {baseline}: unexpected paired results: {found}")
        return [count for count, _ in found]

    result = {
        "B_vs_A": check("B", "B", "A", [(0, False), (11, False), (0, False)]),
        "O_warm_vs_A": check("O", "O_warm", "A", [(11, True), (16, True), (10, True)]),
        "P_warm_vs_A": check("P", "P_warm", "A", [(12, True), (15, True), (4, False)]),
        "Q_warm_vs_A": check("Q", "Q_warm", "A", [(15, True), (16, True), (15, True)]),
        "Q_warm_vs_D": check("Q", "Q_warm", "D_warm", [(8, True), (0, False), (0, False)]),
        "Dm_vs_A": check("Dm", "Dm", "A", [(20, True), (14, True), (0, False), (8, False), (13, True)], ALL),
        "R_warm_vs_D": check("R", "R_warm", "D_warm", [(5, False), (3, False), (0, False)]),
        "R_cold_vs_Dm": check("R", "R_cold", "Dm", [(1, False), (6, False), (10, True), (4, False), (0, False)], ALL),
    }
    for rival, expected in (("O_cold", 14), ("P_cold", 15), ("Q_cold", 11)):
        result[f"Dm_vs_{rival}_2022"] = check("Dm", "Dm", rival, [(expected, True)], ("2022",))[0]
    table = tables["B"]
    for fee in FEES:
        sample = [table["2020–2021", 100000, phase, fee] for phase in range(20)]
        require(all(row["B"][0] > row["A"][0] for row in sample), f"B: expected 20 higher returns under {fee}")
        require(sum(row["A"][2] for row in sample) == 0 and sum(row["B"][2] for row in sample) == 110,
                f"B: unexpected actual 510300 buy counts under {fee}")
    result["B_510300_buys_2020_2021_per_fee"] = [0, 110]

    table = tables["Dm"]
    for period in ALL:
        for fee in FEES:
            rows = [table[period, 100000, phase, fee] for phase in range(20)]
            for metric in range(2):
                require(median(row["Dm"][metric] - row["D_cold"][metric] for row in rows) == 0,
                        f"Dm: nonzero difference median vs first-order equal weighting in {period} {fee}")
    result["Dm_median_differences_vs_D_100k"] = "zero in all five periods and both fees"
    for candidate, baseline, periods in (("R_warm", "D_warm", MAIN), ("R_cold", "Dm", ALL)):
        for period in periods:
            for capital in CASH:
                phases = qualifying(tables["R"], period, capital, candidate, baseline)
                require(not (0 in phases and len(phases) >= 11),
                        f"R unexpectedly passed against matched equal weighting in {period} at {capital}")
    result["R_passing_matched_equal_groups"] = 0
    return result


def main():
    folders, files, local_inputs, tables = verify_manifest()
    paired = {code: paired_table(code, tables) for code in STUDIES}
    summary = {
        "cutoff": CUTOFF.isoformat(),
        "studies": len(folders),
        "published_files": len(files),
        "local_input_hashes": local_inputs,
        "paired_rows": sum(len(table) for table in paired.values()),
        "main_periods": MAIN,
        "all_periods": ALL,
        "joint_counts_100k": checked_counts(paired),
    }
    print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
