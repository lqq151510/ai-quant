"""Export the frozen ETF decision trace as one spreadsheet row per symbol and review."""

import argparse
import csv
import json
from pathlib import Path


HEADERS = [
    "评估期", "账户结构", "起点偏移（交易日）", "费用", "复核收盘日", "次日开盘日", "ETF代码",
    "原始评分", "原始名次", "不确定度", "收缩评分", "收缩后名次", "平滑评分", "平滑后名次",
    "风险先验激活", "风险先验旧仓加分", "风险先验原始输出", "最终旧仓加分前评分", "加分前名次",
    "最终选券评分", "缓冲前名次", "复核前收盘份额", "复核前收盘权重（%）", "属于规则旧仓",
    "缓冲名次上限", "分位门槛", "换仓分差门槛", "每次最多淘汰",
    "旧仓在缓冲区内", "新标的领先不足", "最佳未持有评分减旧仓评分", "旧仓按缓冲保留", "淘汰上限强制保留",
    "最终入选", "最终入选名单", "提议权重（%）", "免交易区比较的权重变动（百分点）", "仓位上限强制发单",
    "当日发单", "发单标的目标权重（%）", "次日申请买入（份）", "次日成交买入（份）",
    "次日申请卖出（份）", "次日成交卖出（份）", "撮合状态与原因", "次日收盘份额", "从零持仓买入",
]
STRUCTURES = {"full": "单账户", "sleeve": "小账户（分批组成）"}
FEES = {"normal": "正常", "double_friction": "双倍"}


def report_period(session):
    year = int(session[:4])
    if year in (2017, 2018):
        return "2017–2018"
    if year in (2020, 2021):
        return "2020–2021"
    return "2022" if year == 2022 else f"预热 {year}"


def rank(scores, index):
    """Use tied ranks for diagnostic stages without an archived selector order."""
    return 1 + sum(score > scores[index] for score in scores)


def answer(value):
    if value is None:
        return ""
    return "是" if value else "否"


def percent(value):
    return "" if value is None else repr(100 * value)


def decision_rows(symbols, daily, prefix, decision):
    order_groups = {symbol: [] for symbol in symbols}
    for symbol, side, requested, filled, status, reason in decision["orders"]:
        order_groups[symbol].append((side, requested, filled, status, reason))
    selected = decision["selected"]
    target = decision["target"]
    for j, symbol in enumerate(symbols):
        old = decision["buffer"].get(symbol, {})
        current = decision["current_quantity"][j]
        orders = order_groups[symbol]
        buy = [order for order in orders if order[0] == "buy"]
        sell = [order for order in orders if order[0] == "sell"]
        bought = sum(order[2] for order in buy)
        status = "；".join(f"{side} {state} {reason or ''}".strip() for side, _, _, state, reason in orders)
        yield [
            *prefix, decision["date"], decision["next_open"], symbol,
            daily["raw"][j], rank(daily["raw"], j), daily["uncertainty"][j],
            daily["shrunk"][j], rank(daily["shrunk"], j), daily["smooth"][j], rank(daily["smooth"], j),
            answer(decision["prior_active"][j]), decision["prior_bonus"][j], decision["logits"][j],
            decision["pre_bonus"][j], rank(decision["pre_bonus"], j),
            decision["policy"][j], decision["policy_rank"].index(symbol) + 1,
            current, percent(decision["held_weights"][j]), answer(symbol in decision["buffer"]),
            decision["keep_m"], decision["q_hurdle"], decision["swap_margin"], decision["max_drop"],
            answer(old.get("in_buffer")), answer(old.get("within_margin")), old.get("gap"),
            answer(old.get("retained")), answer(old.get("forced")),
            answer(symbol in selected), "、".join(selected), percent(decision["proposal"][j]),
            percent(decision["deadband_l1"]), answer(decision["exposure_override"]),
            answer(target is not None), percent(target.get(symbol, 0) if target is not None else None),
            sum(order[1] for order in buy), bought,
            sum(order[1] for order in sell), sum(order[2] for order in sell), status,
            decision["next_quantity"][j], answer(current == 0 and bought > 0),
        ]


def detail_rows(result):
    for window in result["windows"].values():
        daily_by_date = dict(zip(window["dates"], window["daily"], strict=True))
        for fee, by_size in window["paths"].items():
            for size, phases in by_size.items():
                for phase, decisions in enumerate(phases):
                    for decision in decisions:
                        day = decision["date"]
                        prefix = [report_period(day), STRUCTURES[size], phase, FEES[fee]]
                        yield from decision_rows(window["symbols"], daily_by_date[day], prefix, decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_bytes())
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADERS)
        writer.writerows(detail_rows(result))


if __name__ == "__main__":
    main()
