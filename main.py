# =========================
# 总览
# =========================
"""
目标：输入任意时间点 t，还原该时刻的盘口（L10 深度 + 成交统计）。

核心思路：
- 基准：取 <= t 的最近一条 level2 快照（snapshot_time），用它初始化盘口 L10 与累计字段。
- 回放：对 (snapshot_time, t] 区间内的逐笔委托 + 逐笔成交按时间顺序回放，更新盘口与成交统计。
- 兜底：若成交里的订单号 buy_no/sell_no 找不到对应委托，则用 other_info 推断主动方（aggressor），近似扣减一侧深度。

交易阶段：
- 非连续竞价（phase != TRADE）时，直接返回快照口径（集合竞价字段可能为“虚拟/指示性”），不回放逐笔。
"""

from typing import Tuple

import pandas as pd

from clean import (
    add_level,
    aggressor_side,
    clean_orders,
    clean_trades,
    has_value,
    to_naive_ts,
)

TOP_N = 10


# =========================
# 快照时间处理
# =========================
def parse_level2_time(df_level2: pd.DataFrame) -> pd.Series:
    """将 df_level2 的 date + time(HHMMSSmmm) 合成 pandas.Timestamp（time 统一补到 9 位）。"""
    # 容错：date/time 非法值会变成 <NA>，最终解析为 NaT（不报错）
    date_str = pd.to_numeric(df_level2["date"], errors="coerce").astype("Int64").astype("string").str.zfill(8)
    time_str = pd.to_numeric(df_level2["time"], errors="coerce").astype("Int64").astype("string").str.zfill(9)
    ts_str = (
        date_str
        + " "
        + time_str.str.slice(0, 2)
        + ":"
        + time_str.str.slice(2, 4)
        + ":"
        + time_str.str.slice(4, 6)
        + "."
        + time_str.str.slice(6, 9)
    )
    return pd.to_datetime(ts_str, format="%Y%m%d %H:%M:%S.%f", errors="coerce")


def get_latest_snapshot(df_level2: pd.DataFrame, t: pd.Timestamp) -> Tuple[pd.Series, pd.Timestamp]:
    """返回 df_level2 中 <= t 的最近快照行（以及该快照时间 snapshot_time）。"""
    ts = parse_level2_time(df_level2)
    valid = ts <= t
    if not valid.any():
        raise ValueError(f"No snapshot <= {t} in df_level2")
    idx = ts[valid].idxmax()
    return df_level2.loc[idx], ts.loc[idx]


def init_levels_from_snapshot(snapshot: pd.Series) -> Tuple[dict, dict]:
    """用快照的 L10 初始化买卖盘：bids/asks 结构为 {price -> 聚合量}。"""
    bids, asks = {}, {}
    for i in range(1, TOP_N + 1):
        bp, bv = float(snapshot[f"bp{i}"]), int(snapshot[f"bv{i}"])
        ap, av = float(snapshot[f"ap{i}"]), int(snapshot[f"av{i}"])
        if bp > 0 and bv > 0:
            add_level(bids, bp, bv)
        if ap > 0 and av > 0:
            add_level(asks, ap, av)
    return bids, asks


def phase_from_trading_phase_code(code) -> str:
    """
    根据 trading_phase_code 做“粗粒度”阶段判断：
    - T... -> TRADE（连续竞价）
    - C... -> AUCTION（集合竞价）
    - S... -> START（开始）
    - E... -> END（结束）
    """
    if isinstance(code, bytes):
        s = code.decode("utf-8", errors="ignore")
    else:
        s = str(code)
    s = s.strip()
    # csv 里常见 "b'T111'" 这种字面量字符串
    if (s.startswith("b'") and s.endswith("'")) or (s.startswith('b"') and s.endswith('"')):
        s = s[2:-1].strip()

    if not s:
        return "OTHER"
    return {"T": "TRADE", "C": "AUCTION", "S": "START", "E": "END"}.get(s[0].upper(), "OTHER")


# =========================
# 逐笔事件（委托 + 成交）
# =========================
def prepare_events(
    df_order: pd.DataFrame,
    df_trade: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    symbol=None,
) -> pd.DataFrame:
    """清洗 + 过滤 (start, end] + 合并成统一事件流（按 event_time/index 排序）。"""
    orders = clean_orders(df_order)
    trades = clean_trades(df_trade)

    if has_value(symbol):
        if "symbol" in orders.columns:
            orders = orders[orders["symbol"] == symbol]
        if "symbol" in trades.columns:
            trades = trades[trades["symbol"] == symbol]

    o = orders.loc[(orders["event_time"] > start) & (orders["event_time"] <= end)].copy()
    trd = trades.loc[(trades["event_time"] > start) & (trades["event_time"] <= end)].copy()

    o["kind"] = "order"
    trd["kind"] = "trade"

    return pd.concat([o, trd], ignore_index=True).sort_values(["event_time", "index"])


def top_levels(levels: dict, side: str, n: int = TOP_N) -> list[dict]:
    """将 {price->size} 深度字典整理成 TopN（不足补 0），用于输出/打印。"""
    prices = sorted(levels.keys(), reverse=(side == "buy"))[:n]
    rows = [{"level": i + 1, "price": float(p), "size": int(levels[p])} for i, p in enumerate(prices)]
    rows.extend({"level": i + 1, "price": 0.0, "size": 0} for i in range(len(rows), n))
    return rows


# =========================
# 核心：重建 t 时刻盘口
# =========================
def reconstruct_book_at_time(
    df_level2: pd.DataFrame,
    df_order: pd.DataFrame,
    df_trade: pd.DataFrame,
    t: pd.Timestamp,
) -> dict:
    """输入时间点 t，输出该时刻盘口：L10 深度 + last/volume/amount（含少量快照字段）。"""
    t = to_naive_ts(t)
    snapshot, snapshot_time = get_latest_snapshot(df_level2, t)

    bids, asks = init_levels_from_snapshot(snapshot)
    #解析交易阶段，准备输出 out
    phase = phase_from_trading_phase_code(snapshot.get("trading_phase_code"))

    # 快照字段：本版本不做逐笔更新（只输出快照口径）。
    out = {
        "symbol": snapshot.get("symbol"),
        "date": snapshot.get("date"),
        "snapshot_time": snapshot_time,
        "target_time": t,
        "trading_phase_code": snapshot.get("trading_phase_code"),
        "phase": phase,
        "status": int(snapshot.get("status", 0)),
        "pre_close": float(snapshot.get("pre_close", 0.0)),
        "open": float(snapshot.get("open", 0.0)),
        "high": float(snapshot.get("high", 0.0)),
        "low": float(snapshot.get("low", 0.0)),
        "high_limited": float(snapshot.get("high_limited", 0.0)),
        "low_limited": float(snapshot.get("low_limited", 0.0)),
        # 仅快照口径：避免“订单号覆盖不全”导致看起来很精确但其实不准。
        "total_bid_vol_snapshot": int(snapshot.get("total_bid_vol", 0)),
        "total_ask_vol_snapshot": int(snapshot.get("total_ask_vol", 0)),
        "weighted_avg_bid_price_snapshot": float(snapshot.get("weighted_avg_bid_price", 0.0)),
        "weighted_avg_ask_price_snapshot": float(snapshot.get("weighted_avg_ask_price", 0.0)),
    }

    # 逐笔会更新的字段：从快照起步，在 (snapshot_time, t] 内累加更新。
    last = float(snapshot.get("last", 0.0))
    volume = int(snapshot.get("volume", 0))
    # df_level2.amount 的口径是“万元”（amount*1e4/volume ~= price）
    amount = float(snapshot.get("amount", 0.0))
    num_trades = int(snapshot.get("num_trades", 0))

    if phase != "TRADE":
        out["note"] = "非连续竞价：仅快照口径，不回放逐笔"
        out.update(
            {
                "last": last,
                "num_trades": num_trades,
                "volume": volume,
                "amount": amount,
                "bids": top_levels(bids, "buy"),
                "asks": top_levels(asks, "sell"),
            }
        )
        return out

    events = prepare_events(df_order, df_trade, snapshot_time, t, out["symbol"])

    # 订单级：order_id -> {side, price, remaining}
    order_book = {}

    def consume_order(order_no, levels: dict, qty: int) -> bool:
        """按订单号精确扣减深度：命中返回 True；缺失/对不上返回 False。"""
        if not has_value(order_no):
            return False
        oid = str(order_no)
        info = order_book.get(oid)
        if not info:
            return False
        dec = min(qty, info["remaining"])
        info["remaining"] -= dec
        add_level(levels, info["price"], -dec)
        if info["remaining"] <= 0:
            order_book.pop(oid, None)
        return True

    for row in events.itertuples(index=False):
        if row.kind == "order":
            # 委托事件：更新 depth，并维护 order_id -> remaining 的映射（用于成交精确扣减）。
            if not has_value(getattr(row, "number", None)):
                continue
            order_id = str(row.number)
            order_type = str(row.order_type).lower()
            side = str(row.side).lower()
            qty = int(row.quantity) if has_value(row.quantity) and row.quantity > 0 else 0

            if order_type == "place":
                if not (has_value(row.price) and row.price > 0 and qty > 0):
                    continue
                if side not in {"buy", "sell"}:
                    continue
                price = float(row.price)

                if order_id in order_book:
                    continue  # 重复 place 行（多为脏数据）

                order_book[order_id] = {"side": side, "price": price, "remaining": qty}
                add_level(bids if side == "buy" else asks, price, qty)

            elif order_type == "cancel":
                if qty <= 0:
                    continue

                info = order_book.get(order_id)
                if info:
                    dec = min(qty, info["remaining"])
                    info["remaining"] -= dec
                    add_level(bids if info["side"] == "buy" else asks, info["price"], -dec)
                    if info["remaining"] <= 0:
                        order_book.pop(order_id, None)
                else:
                    # 撤单对不上订单号：退化为按价位扣减（近似）
                    if side in {"buy", "sell"} and has_value(row.price) and row.price > 0:
                        add_level(bids if side == "buy" else asks, float(row.price), -qty)

            continue

        # 成交事件：先更新 last/volume/amount；再尝试用 buy_no/sell_no 精确扣减深度。
        if not (has_value(row.price) and row.price > 0 and has_value(row.quantity) and row.quantity > 0):
            continue

        trade_qty = int(row.quantity)
        trade_price = float(row.price)

        last = trade_price
        volume += trade_qty
        amount += (trade_price * trade_qty) / 10000.0  # 万元
        num_trades += 1

        buy_no = getattr(row, "buy_no", None)
        sell_no = getattr(row, "sell_no", None)

        buy_hit = consume_order(buy_no, bids, trade_qty)
        sell_hit = consume_order(sell_no, asks, trade_qty)

        if buy_hit and sell_hit:
            continue

        # 兜底：若订单号缺失/对不上，用 aggressor 推断扣哪边（近似）。
        aggr = aggressor_side(getattr(row, "other_info", None))
        if aggr == "buy" and not sell_hit:
            add_level(asks, trade_price, -trade_qty)
        elif aggr == "sell" and not buy_hit:
            add_level(bids, trade_price, -trade_qty)
        else:
            if not buy_hit:
                add_level(bids, trade_price, -trade_qty)
            if not sell_hit:
                add_level(asks, trade_price, -trade_qty)

    out.update(
        {
            "last": last,
            "num_trades": num_trades,
            "volume": volume,
            "amount": amount,
            "bids": top_levels(bids, "buy"),
            "asks": top_levels(asks, "sell"),
        }
    )
    return out


# =========================
# 打印辅助
# =========================
def format_book_table(book: dict) -> str:
    """把 asks/bids 打印成一张 4 列对齐表（按 level 对齐）。"""
    asks = book["asks"]
    bids = book["bids"]

    levels = [str(a.get("level", i + 1)) for i, a in enumerate(asks)]
    ap = [f"{float(a.get('price', 0.0)):g}" for a in asks]
    av = [str(int(a.get("size", 0))) for a in asks]
    bp = [f"{float(b.get('price', 0.0)):g}" for b in bids]
    bv = [str(int(b.get("size", 0))) for b in bids]

    h0, h1, h2, h3, h4 = "level", "ask price", "ask size", "bid price", "bid size"
    w0 = max(len(h0), *(len(x) for x in levels))
    w1 = max(len(h1), *(len(x) for x in ap))
    w2 = max(len(h2), *(len(x) for x in av))
    w3 = max(len(h3), *(len(x) for x in bp))
    w4 = max(len(h4), *(len(x) for x in bv))

    lines = [f"{h0:>{w0}}  {h1:<{w1}}  {h2:>{w2}}  {h3:<{w3}}  {h4:>{w4}}"]
    for lv, a_p, a_v, b_p, b_v in zip(levels, ap, av, bp, bv):
        lines.append(f"{lv:>{w0}}  {a_p:<{w1}}  {a_v:>{w2}}  {b_p:<{w3}}  {b_v:>{w4}}")
    return "\n".join(lines)


def print_book_readable(book: dict) -> None:
    """先竖着打印基础字段，再打印一张紧凑的 L10 表格。"""
    base_keys = [
        "symbol",
        "date",
        "snapshot_time",
        "target_time",
        "trading_phase_code",
        "phase",
        "pre_close",
        "open",
        "high",
        "low",
        "high_limited",
        "low_limited",
        "total_bid_vol_snapshot",
        "total_ask_vol_snapshot",
        "weighted_avg_bid_price_snapshot",
        "weighted_avg_ask_price_snapshot",
        "last",
        "num_trades",
        "volume",
        "amount",
    ]
    extra_keys = []
    # note 只在非 TRADE 时打印，用来提醒“快照口径/不回放逐笔”
    if has_value(book.get("note")):
        extra_keys.append("note")

    w = max(len(k) for k in (base_keys + extra_keys))
    for k in base_keys:
        print(f"{k:<{w}}: {book.get(k)}")
    for k in extra_keys:
        print(f"{k:<{w}}: {book.get(k)}")
    print()
    print(format_book_table(book))


# =========================
# 运行示例
# =========================
def main(argv=None) -> None:
    """
    命令行入口：
    - 支持 --t 指定目标时间；不传则使用默认值
    - 支持覆盖 CSV 路径（方便换文件/换目录）
    """
    import argparse

    p = argparse.ArgumentParser(description="根据 level2 快照 + 逐笔委托/逐笔成交，重建指定时刻盘口（L10）")
    p.add_argument("--t", default="2024-02-07 10:45:08", help="目标时间，例如 '2024-02-07 10:45:08'")
    p.add_argument("--level2", default="df_level2.csv", help="level2 快照 CSV 路径")
    p.add_argument("--order", default="df_order.csv", help="逐笔委托 CSV 路径")
    p.add_argument("--trade", default="df_trade.csv", help="逐笔成交 CSV 路径")
    args = p.parse_args(argv)

    df_level2 = pd.read_csv(args.level2)
    # 只读用得到的列（大幅减少 df_order/df_trade 的 IO 与解析成本）
    order_cols = ["index", "order_time", "price", "quantity", "side", "order_type", "number", "symbol"]
    trade_cols = ["index", "trade_time", "price", "quantity", "buy_no", "sell_no", "other_info", "symbol"]
    df_order = pd.read_csv(args.order, usecols=order_cols)
    df_trade = pd.read_csv(args.trade, usecols=trade_cols)

    t = pd.Timestamp(args.t)
    book = reconstruct_book_at_time(df_level2, df_order, df_trade, t)
    print_book_readable(book)


if __name__ == "__main__":
    main()
