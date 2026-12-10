"""Lấy dữ liệu chứng khoán Việt Nam từ các API công khai (Vietcap, VNDirect, Google News)."""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"}
VND = "https://api-finfo.vndirect.com.vn/v4"
TIMEOUT = 20
DATA_VERSION = 3  # tăng số này khi đổi cách đọc dữ liệu, để bộ nhớ đệm của ứng dụng tự làm mới

session = requests.Session()
session.headers.update(UA)


def _get(url: str, **kw):
    r = session.get(url, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r


# ---------------------------------------------------------------- Giá lịch sử
def price_history(symbol: str, days: int = 750) -> pd.DataFrame:
    """OHLCV theo ngày, đơn vị giá: nghìn đồng (để dễ đọc)."""
    try:
        df = _price_vci(symbol, days)
        if len(df):
            return df
    except Exception:
        pass
    return _price_vnd(symbol, days)


def _price_vci(symbol: str, days: int) -> pd.DataFrame:
    r = session.post(
        "https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart",
        json={"timeFrame": "ONE_DAY", "symbols": [symbol], "to": int(time.time()), "countBack": days},
        headers={"Referer": "https://trading.vietcap.com.vn/", "Origin": "https://trading.vietcap.com.vn"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    js = r.json()
    if not js or not js[0].get("t"):
        return pd.DataFrame()
    d = js[0]
    df = pd.DataFrame({
        "date": pd.to_datetime([int(t) for t in d["t"]], unit="s").normalize(),
        "open": d["o"], "high": d["h"], "low": d["l"], "close": d["c"], "volume": d["v"],
    })
    if symbol.upper() not in ("VNINDEX", "VN30", "HNXINDEX", "UPCOMINDEX"):
        df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]] / 1000
    return df.set_index("date").sort_index()


INDEXES = ("VNINDEX", "VN30", "HNXINDEX", "HNX30", "UPCOMINDEX")


def _price_vnd(symbol: str, days: int) -> pd.DataFrame:
    if symbol.upper() in INDEXES:
        js = _get(f"{VND}/vnmarket_prices?sort=date:desc&q=code:{symbol}&size={days}").json()["data"]
        df = pd.DataFrame(js)
        if df.empty:
            return df
        out = pd.DataFrame({"date": pd.to_datetime(df["date"]), "open": df["open"], "high": df["high"],
                            "low": df["low"], "close": df["close"], "volume": df["accumulatedVol"]})
        out = out.set_index("date").sort_index()
        return out[~out.index.duplicated(keep="last")]
    js = _get(f"{VND}/stock_prices?sort=date&q=code:{symbol}&size={days}").json()["data"]
    df = pd.DataFrame(js)
    if df.empty:
        return df
    # Dùng giá đã điều chỉnh (ad*) — chọn cột trước khi đổi tên để không bị trùng với cột open/high/low/close gốc
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]),
        "open": df["adOpen"], "high": df["adHigh"], "low": df["adLow"], "close": df["adClose"],
        "volume": df["nmVolume"],
    })
    out = out.set_index("date").sort_index()
    return out[~out.index.duplicated(keep="last")]


# ---------------------------------------------------------------- Thông tin DN
def company_info(symbol: str) -> dict:
    js = _get(f"{VND}/stocks?q=code:{symbol}").json()["data"]
    return js[0] if js else {}


RATIO_CODES = {
    "PRICE_TO_EARNINGS": "P/E",
    "PRICE_TO_BOOK": "P/B",
    "PRICE_TO_SALES": "P/S",
    "EPS_TR": "EPS 4 quý (đ)",
    "BVPS_CR": "BVPS (đ)",
    "ROAE_TR_AVG5Q": "ROE",
    "ROAA_TR_AVG5Q": "ROA",
    "DIVIDEND_YIELD": "Tỷ suất cổ tức",
    "BETA": "Beta",
    "MARKETCAP": "Vốn hóa (đ)",
    "OUTSTANDING_SHARES": "SL cổ phiếu lưu hành",
    "PRICE_HIGHEST_CR_52W": "Cao nhất 52 tuần (đ)",
    "PRICE_LOWEST_CR_52W": "Thấp nhất 52 tuần (đ)",
    "NMVOLUME_AVG_CR_10D": "KLGD TB 10 phiên",
}


def ratios(symbol: str) -> dict:
    codes = ",".join(RATIO_CODES)
    js = _get(f"{VND}/ratios/latest?filter=ratioCode:{codes}&where=code:{symbol}&order=reportDate&fields=ratioCode,value").json()["data"]
    return {x["ratioCode"]: x["value"] for x in js}


def ratio_history(symbol: str, code: str, size: int = 800) -> pd.Series:
    js = _get(f"{VND}/ratios?q=code:{symbol}~ratioCode:{code}&sort=reportDate:desc&size={size}").json()["data"]
    if not js:
        return pd.Series(dtype=float)
    s = pd.Series({pd.Timestamp(x["reportDate"]): x["value"] for x in js})
    return s.sort_index()


# ---------------------------------------------------------------- Báo cáo tài chính
# modelType: 2/90/102/412 = KQKD (DN thường / CK / ngân hàng / bảo hiểm); 1/89/101/411 = CĐKT
def _statement(symbol: str, models: str, report_type: str, periods: int) -> pd.DataFrame:
    js = _get(f"{VND}/financial_statements?q=code:{symbol}~reportType:{report_type}~modelType:{models}&sort=fiscalDate&size=3000").json()["data"]
    if not js:
        return pd.DataFrame()
    df = pd.DataFrame(js)
    model = int(df["modelType"].mode()[0])
    df = df[df["modelType"] == model]
    names = _item_names(symbol, model)
    df["item"] = df["itemCode"].astype(int).map(names)
    df = df.dropna(subset=["item"])
    pv = df.pivot_table(index="item", columns="fiscalDate", values="numericValue", aggfunc="first")
    cols = sorted(pv.columns)[-periods:]
    pv = pv[cols]
    order = [n for n in names.values() if n in pv.index]
    pv = pv.loc[list(dict.fromkeys(order))]
    pv.columns = [_period_label(c, report_type) for c in cols]
    return pv


def _item_names(symbol: str, model: int) -> dict:
    js = _get(f"{VND}/financial_models?sort=displayOrder:asc&q=codeList:{symbol}~modelType:{model}~displayLevel:0,1,2,3&size=500").json()["data"]
    return {int(x["itemCode"]): x["itemVnName"].strip() for x in js}


def _period_label(d: str, report_type: str) -> str:
    dt = pd.Timestamp(d)
    return f"Q{(dt.month - 1) // 3 + 1}/{dt.year}" if report_type == "QUARTER" else str(dt.year)


def income_statement(symbol: str, yearly: bool = False, periods: int = 8) -> pd.DataFrame:
    return _statement(symbol, "2,90,102,412", "ANNUAL" if yearly else "QUARTER", periods)


def balance_sheet(symbol: str, yearly: bool = False, periods: int = 8) -> pd.DataFrame:
    return _statement(symbol, "1,89,101,411", "ANNUAL" if yearly else "QUARTER", periods)


# ---------------------------------------------------------------- Tin tức
def news(symbol: str, company: str = "", limit: int = 20) -> list[dict]:
    q = f'"{symbol}" cổ phiếu' if not company else f'"{symbol}" OR "{company}" cổ phiếu'
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=vi&gl=VN&ceid=VN:vi"
    root = ET.fromstring(_get(url).content)
    items = []
    for it in root.iter("item"):
        try:
            dt = parsedate_to_datetime(it.findtext("pubDate"))
        except Exception:
            dt = None
        src = it.find("source")
        items.append({
            "title": it.findtext("title", ""),
            "link": it.findtext("link", ""),
            "date": dt,
            "source": src.text if src is not None else "",
        })
    items.sort(key=lambda x: x["date"].timestamp() if x["date"] else 0, reverse=True)
    return items[:limit]
