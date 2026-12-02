"""Reconcile A, maturity-aligned equal, and warmed equal drawdown episodes."""

import argparse
from collections import defaultdict
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
ATTRIBUTION = HERE.parent / "etf-risk-allocation-attribution-20261202"
STRESS = HERE.parent / "etf-after-gate-capital-robustness-20261201"
LAUNCH = HERE.parent / "etf-after-gate-launch-sensitivity-20261201"
MATURITY = HERE.parent / "etf-equal-maturity-aligned-20261202"
BOUNDS = {"2019": ("2019-01-01", "2019-12-31"), "2020–2021": ("2020-01-01", "2021-12-31")}
PERIOD_ANCHORS = {"2019": "2018-12-31", "2020–2021": "2019-12-31"}
EPS = 1e-12


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


daily = load(ATTRIBUTION / "daily_pnl.py", "verified_daily_etf_pnl")
audit = load(STRESS / "verify.py", "verified_ledger_audit")
ab = audit.ab


def worst_window(nav, first, last):
    peak, chosen = first, (first, first)
    largest_loss = Fraction(0)
    for index in range(first + 1, last + 1):
        if nav[index] > nav[peak]:
            peak = index
        loss = Fraction(nav[peak] - nav[index], nav[peak])
        if loss > largest_loss:
            largest_loss, chosen = loss, (peak, index)
    return chosen, largest_loss


def window_loss(nav, pnl, peak, trough):
    parts = -pnl[peak + 1:trough + 1].sum(axis=0)
    assert int(parts.sum()) == nav[peak] - nav[trough]
    return parts, Fraction(int(parts.sum()), nav[peak])


def compare_interval(left, right, navs, matrices, dates, peak, trough, details):
    left_pnl, left_loss = window_loss(navs[left], matrices[left], peak, trough)
    right_pnl, right_loss = window_loss(navs[right], matrices[right], peak, trough)
    a, b = navs[left][peak], navs[right][peak]
    components = [[Fraction(int(new), b) - Fraction(int(old), a) for old, new in zip(l, r, strict=True)]
                  for l, r in zip(left_pnl, right_pnl, strict=True)]
    gap = right_loss - left_loss
    assert sum(sum(row) for row in components) == gap
    result = dict(dates=[dates[peak], dates[trough]], nav_at_peak={left: a, right: b},
                  nav_at_trough={left: navs[left][trough], right: navs[right][trough]},
                  loss_cents={left: left_pnl.tolist(), right: right_pnl.tolist()},
                  loss={left: float(left_loss), right: float(right_loss)}, gap=float(gap),
                  delta_components=[[float(value) for value in row] for row in components])
    if details:
        left_daily, right_daily = (matrices[arm][peak + 1:trough + 1] for arm in (left, right))
        daily_gap = left_daily / a - right_daily / b
        totals = daily_gap.sum(axis=(1, 2))
        assert abs(float(totals.sum()) - float(gap)) <= EPS
        result["top_excess_loss_days"] = [
            dict(date=dates[peak + 1 + i], gap=float(totals[i]), delta_components=daily_gap[i].tolist())
            for i in sorted(range(len(totals)), key=lambda i: (-totals[i], i))[:3]
        ]
    return result, gap


def describe_case(alternative, own, navs, matrices, dates, details):
    a_peak, a_trough = own["A"][0]
    b_peak, b_trough = own[alternative][0]
    by_a, on_a = compare_interval("A", alternative, navs, matrices, dates, a_peak, a_trough, details)
    by_alt, on_alt = compare_interval("A", alternative, navs, matrices, dates, b_peak, b_trough, details)
    actual = own[alternative][1] - own["A"][1]
    assert on_a <= actual <= on_alt
    return dict(gap=float(actual), on_A_peak=by_a, on_alternative_peak=by_alt,
                timing_from_A=float(actual - on_a), timing_from_alternative=float(actual - on_alt),
                symmetric_timing=float(actual - (on_a + on_alt) / 2))


def decision_trace(book, states, dates, boundary):
    index = {day: i for i, day in enumerate(dates)}
    reviews = sorted(day for day in book["targets"] if day < boundary)[-2:]
    trace = []
    for day in reviews:
        i = index[day]
        assert i > 0 and i + 1 < len(dates)
        target, raw = book["targets"][day], book["trigger_targets"][day]
        at_close = sum(states[i - 1]) / book["nav"][i - 1]
        prior_close = sum(states[i - 2]) / book["nav"][i - 2] if i > 1 else 0.
        total = sum(raw.values())
        assert abs(total - sum(target.values())) <= EPS
        trace.append(dict(signal=day, next_open=dates[i + 1], previous_close_gross=prior_close,
                          signal_close_gross=at_close, raw_target=raw, final_target=target,
                          signal_close_weights={symbol: value / book["nav"][i - 1]
                                                for symbol, value in zip(daily.SYMBOLS, states[i - 1], strict=True)
                                                if value > 0},
                          gross_delta_vs_signal_close=total - at_close,
                          gross_delta_vs_previous_close=total - prior_close,
                          next_open_fills=[row for row in book["fills"] if row[0] == dates[i + 1]]))
    return trace


def describe_route(book, nav, pnl, dates, period_metrics, first, last, own, states=None):
    (peak, trough), worst = own
    loss, loss_rate = window_loss(nav, pnl, peak, trough)
    assert loss_rate == worst and abs(float(worst) - period_metrics["drawdown"]) <= EPS
    whole, whole_loss = window_loss(nav, pnl, first, last)
    assert abs(float(whole_loss) + period_metrics["return"]) <= EPS
    assert int(whole[:, 2].sum()) == period_metrics["slippage_cents"]
    assert int(whole[:, 3].sum()) == period_metrics["commission_cents"]
    result = dict(metrics=period_metrics, period_open_nav_cents=nav[first], period_close_nav_cents=nav[last],
                  period_loss_components_cents=whole.tolist(),
                  own_peak=dates[peak], own_trough=dates[trough], peak_nav_cents=nav[peak],
                  trough_nav_cents=nav[trough], drawdown=float(worst), loss_components_cents=loss.tolist())
    if states is not None:
        daily_loss = -pnl[peak + 1:trough + 1]
        totals = daily_loss.sum(axis=(1, 2))
        result["top_loss_days"] = [
            dict(date=dates[peak + 1 + i], loss_cents=int(totals[i]), loss_components_cents=daily_loss[i].tolist())
            for i in sorted(range(len(totals)), key=lambda i: (-totals[i], i))[:3]
        ]
        result["signals_before_peak"] = decision_trace(book, states, dates, dates[peak])
        result["signals_before_trough"] = decision_trace(book, states, dates, dates[trough])
    return result


def records(maturity, stress, launch, marks):
    days = maturity["dates"]
    assert days == stress["dates"] == launch["dates"] == marks["dates"]
    assert tuple(maturity["symbols"]) == tuple(marks["symbols"]) == daily.SYMBOLS
    assert maturity["forecast_sha256"] == stress["forecast_sha256"] == launch["forecast_sha256"]
    assert days == sorted(set(days)) and days[0] == "2019-01-02" and days[-1] == "2022-12-30"
    actions = audit.weighting.actions_in_window(days)
    dates = [PERIOD_ANCHORS["2019"], *days]
    ranges = {}
    for period, (start, stop) in BOUNDS.items():
        inside = [i for i, day in enumerate(dates) if start <= day <= stop]
        assert dates[inside[0] - 1] == PERIOD_ANCHORS[period]
        ranges[period] = (inside[0] - 1, inside[-1])
    for amount, scope in maturity["capitals"].items():
        capital = int(amount)
        archive = stress["capitals"][amount]
        cold = launch["capitals"][amount]
        for fee, modes in scope["paths"].items():
            for phase, book in enumerate(modes):
                ref = archive["paths"][fee][phase]
                assert ref["original"] == cold["paths"][fee][phase]["original"]
                books = {"A": ref["original"], "Dm": book, "Dwarm": ref["after_gate_equal"]}
                navs = {key: [capital * 100, *value["nav"]] for key, value in books.items()}
                matrices = {}
                for key, value in books.items():
                    pnl = daily.decompose(value, days, marks, actions, fee, capital)
                    matrices[key] = np.concatenate((np.zeros_like(pnl[:1]), pnl), axis=0)
                details = capital == 100_000 and phase == 0
                states = {key: audit.balances(value["nav"], value["fills"], days, marks, actions, capital, fee)[0]
                          for key, value in books.items()} if details else {}
                for period, (first, last) in ranges.items():
                    source = scope["periods"][period][phase][fee]
                    metrics = {"A": source["original"], "Dm": source["maturity_equal"]}
                    assert metrics["A"] == cold["periods"][period][phase][fee]["original"]
                    if period != "2019":
                        control = archive["periods"][period][phase][fee]
                        assert metrics["A"] == control["original"]
                        metrics["Dwarm"] = control["after_gate_equal"]
                    own = {key: worst_window(navs[key], first, last) for key in metrics}
                    yield dict(period=period, capital=capital, fee=fee, phase=phase,
                               baseline_date=dates[first], end=dates[last],
                               routes={key: describe_route(books[key], navs[key], matrices[key], dates, value,
                                                           first, last, own[key], states.get(key))
                                       for key, value in metrics.items()},
                               comparisons={key: describe_case(key, own, navs, matrices, dates, details)
                                            for key in metrics if key != "A"})


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for key, pair in row["comparisons"].items():
            other, a = row["routes"][key], row["routes"]["A"]
            same = (other["own_peak"], other["own_trough"]) == (a["own_peak"], a["own_trough"])
            groups[row["period"], row["capital"], row["fee"], key].append((same, pair))
    return [dict(period=period, capital=amount, fee=fee, variant=arm, observations=len(items),
                 identical_peak_and_trough=sum(same for same, _ in items),
                 greater_drawdown=sum(pair["gap"] > EPS for _, pair in items),
                 equal_drawdown=sum(abs(pair["gap"]) <= EPS for _, pair in items),
                 median_drawdown_gap=median(pair["gap"] for _, pair in items),
                 median_gap_on_A_peak=median(pair["on_A_peak"]["gap"] for _, pair in items),
                 median_gap_on_alternative_peak=median(pair["on_alternative_peak"]["gap"] for _, pair in items))
            for (period, amount, fee, arm), items in sorted(groups.items())]


def run():
    assert worst_window([100, 98, 99], 0, 2) == ((0, 1), Fraction(1, 50))
    assert worst_window([100, 90, 110, 105, 95, 117], 0, 5) == ((2, 4), Fraction(3, 22))
    folders = {"stress": STRESS, "launch": LAUNCH, "Dm": MATURITY}
    files = {name: folder / "results.json" for name, folder in folders.items()}
    hashes = {name: ab.digest(path) for name, path in files.items()}
    maturity, stress, launch = (ab.read(files[name]) for name in ("Dm", "stress", "launch"))
    assert all(doc["frozen_manifest"] == maturity["frozen_manifest"] for doc in (stress, launch))
    assert maturity["archives_sha256"]["stress"] == launch["baseline_sha256"] == hashes["stress"]
    assert maturity["archives_sha256"]["launch"] == hashes["launch"]
    assert maturity["input_sha256"] == {name: ab.digest(MATURITY / name) for name in ("replay.py", "protocol.md")}
    for name, archive in (("stress", stress), ("launch", launch)):
        assert archive["script_sha256"] == ab.digest(folders[name] / "replay.py")
        assert archive["protocol_sha256"] == ab.digest(folders[name] / "protocol.md")
    market = ab.read(ab.HOLDINGS)
    assert market["frozen_manifest"] == maturity["frozen_manifest"]
    rows = list(records(*(item["windows"]["late"] for item in (maturity, stress, launch, market))))
    assert len(rows) == 320 and sum(len(row["comparisons"]) for row in rows) == 480
    extra = {"script": Path(__file__), "daily_pnl": Path(daily.__file__), "marks": ab.HOLDINGS,
             "protocol": HERE / "protocol.md"}
    return dict(cutoff="2022-12-30", symbols=daily.SYMBOLS, components=daily.COMPONENTS,
                synthetic_cash_date=PERIOD_ANCHORS["2019"], records=rows, summary=summary(rows),
                archives_sha256=hashes, input_sha256={name: ab.digest(file) for name, file in extra.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    result = run()
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
