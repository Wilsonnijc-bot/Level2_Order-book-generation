# =========================
# 导入
# =========================
from typing import Optional

import pandas as pd


# =========================
# 小工具
# =========================
def to_naive_ts(ts) -> pd.Timestamp:
    """将时间统一转为“无时区”(naive) Timestamp，避免 tz-aware 与 tz-naive 直接比较报错。"""
    t = pd.Timestamp(ts)
    return t.tz_localize(None) if t.tzinfo is not None else t


def has_value(x) -> bool:
    """判断 x 是否有效：既不是 None，也不是 NaN/NaT。"""
    return x is not None and pd.notna(x)


# =========================
# 深度维护（price -> size）
# =========================
def add_level(levels: dict, price: float, qty: int) -> None:
    """维护一个价位：levels[price] += qty；若 <=0 则删除该价位。"""
    if qty == 0 or price <= 0:
        return
    levels[price] = levels.get(price, 0) + qty
    if levels[price] <= 0:
        levels.pop(price, None)


# =========================
# 数据清洗（CSV -> 统一表结构）
# =========================
def clean_ts(series: pd.Series) -> pd.Series:
    """将时间列转为 datetime：非法值 -> NaT；并去掉时区信息。"""
    return pd.to_datetime(series, errors="coerce").dt.tz_localize(None)


def clean_orders(df_order: pd.DataFrame) -> pd.DataFrame:
    """
    逐笔委托基础清洗：
    - event_time 由 order_time 得到
    - 数值列：index/price/quantity
    - 小写规范：side/order_type
    - 字符串：number
    """
    cols = ["index", "order_time", "price", "quantity", "side", "order_type", "number"]
    missing = [c for c in cols if c not in df_order.columns]
    if missing:
        raise KeyError(f"df_order missing columns: {missing}")

    out = df_order[cols + (["symbol"] if "symbol" in df_order.columns else [])].copy()
    out["event_time"] = clean_ts(out["order_time"])
    out["index"] = pd.to_numeric(out["index"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    out["side"] = out["side"].astype(str).str.lower()
    out["order_type"] = out["order_type"].astype(str).str.lower()
    # 用 pandas StringDtype 保留缺失为 <NA>，避免 NaN 变成字符串 "nan"
    out["number"] = out["number"].astype("string")

    return out.drop_duplicates()


def clean_trades(df_trade: pd.DataFrame) -> pd.DataFrame:
    """
    逐笔成交基础清洗：
    - event_time 由 trade_time 得到
    - 数值列：index/price/quantity
    - 字符串：buy_no/sell_no
    """
    cols = ["index", "trade_time", "price", "quantity", "buy_no", "sell_no"]
    missing = [c for c in cols if c not in df_trade.columns]
    if missing:
        raise KeyError(f"df_trade missing columns: {missing}")

    extra = []
    if "other_info" in df_trade.columns:
        extra.append("other_info")
    if "symbol" in df_trade.columns:
        extra.append("symbol")

    out = df_trade[cols + extra].copy()
    out["event_time"] = clean_ts(out["trade_time"])
    out["index"] = pd.to_numeric(out["index"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    # 用 pandas StringDtype 保留缺失为 <NA>，避免 NaN 变成字符串 "nan"
    out["buy_no"] = out["buy_no"].astype("string")
    out["sell_no"] = out["sell_no"].astype("string")

    return out.drop_duplicates()


# =========================
# 兜底推断
# =========================
def aggressor_side(other_info) -> Optional[str]:
    """
    从成交附加信息 other_info 中“粗略推断”主动方（buy/sell）。

    注意：这是缺订单号时的兜底逻辑，不是交易所严格撮合口径。
    """
    s = str(other_info).lower()
    if "buy" in s:
        return "buy"
    if "sell" in s:
        return "sell"
    return None
