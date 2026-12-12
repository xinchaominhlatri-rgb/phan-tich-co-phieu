"""Chỉ báo kỹ thuật, chấm điểm tín hiệu, dự báo giá và định giá."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ================================================================ Chỉ báo kỹ thuật
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.loc[:, ~df.columns.duplicated()].copy()
    d = d[~d.index.duplicated(keep="last")]
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]

    for n in (10, 20, 50, 100, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    d["EMA12"] = c.ewm(span=12, adjust=False).mean()
    d["EMA26"] = c.ewm(span=26, adjust=False).mean()

    # RSI 14 (Wilder)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    # MACD
    d["MACD"] = d["EMA12"] - d["EMA26"]
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]

    # Bollinger Bands
    std = c.rolling(20).std()
    d["BB_mid"] = d["SMA20"]
    d["BB_up"] = d["SMA20"] + 2 * std
    d["BB_low"] = d["SMA20"] - 2 * std

    # Stochastic %K/%D
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    d["STOCH_K"] = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    d["STOCH_D"] = d["STOCH_K"].rolling(3).mean()

    # ATR & ADX
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up, dn = h.diff(), -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["ATR"]
    minus_di = 100 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["ATR"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["+DI"], d["-DI"] = plus_di, minus_di
    d["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # MFI 14
    tp = (h + l + c) / 3
    mf = tp * v
    pos = mf.where(tp > tp.shift(), 0).rolling(14).sum()
    neg = mf.where(tp < tp.shift(), 0).rolling(14).sum()
    d["MFI"] = 100 - 100 / (1 + pos / neg.replace(0, np.nan))

    # OBV
    d["OBV"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    d["VOL20"] = v.rolling(20).mean()
    return d


def support_resistance(df: pd.DataFrame, lookback: int = 120, window: int = 5) -> tuple[list[float], list[float]]:
    """Tìm hỗ trợ/kháng cự từ các đỉnh/đáy cục bộ gần đây."""
    d = df.tail(lookback)
    price = d["close"].iloc[-1]
    highs = d["high"][(d["high"] == d["high"].rolling(2 * window + 1, center=True).max())]
    lows = d["low"][(d["low"] == d["low"].rolling(2 * window + 1, center=True).min())]
    levels = sorted(set(np.round(pd.concat([highs, lows]).values, 2)))
    # gộp các mức sát nhau (<1.5%)
    merged: list[float] = []
    for lv in levels:
        if merged and abs(lv - merged[-1]) / merged[-1] < 0.015:
            merged[-1] = (merged[-1] + lv) / 2
        else:
            merged.append(lv)
    sup = sorted([x for x in merged if x < price], reverse=True)[:3]
    res = sorted([x for x in merged if x > price])[:3]
    return sup, res


# ================================================================ Chấm điểm tín hiệu
def signals(d: pd.DataFrame) -> pd.DataFrame:
    """Mỗi chỉ báo cho +1 (tích cực), -1 (tiêu cực), 0 (trung lập)."""
    last, prev = d.iloc[-1], d.iloc[-2]
    c = last["close"]
    rows = []

    def add(name, value, score, note):
        rows.append({"Chỉ báo": name, "Giá trị": value, "Điểm": score, "Diễn giải": note})

    for n in (20, 50, 200):
        ma = last[f"SMA{n}"]
        if pd.notna(ma):
            add(f"Giá vs SMA{n}", f"{ma:,.2f}", 1 if c > ma else -1,
                f"Giá {'trên' if c > ma else 'dưới'} đường trung bình {n} phiên")
    if pd.notna(last["SMA200"]):
        golden = last["SMA50"] > last["SMA200"]
        add("SMA50 vs SMA200", "Golden cross" if golden else "Death cross", 1 if golden else -1,
            "Xu hướng dài hạn tăng" if golden else "Xu hướng dài hạn giảm")

    rsi = last["RSI"]
    if rsi < 30:
        s, note = 1, "Quá bán – có thể hồi phục"
    elif rsi > 70:
        s, note = -1, "Quá mua – rủi ro điều chỉnh"
    else:
        s, note = (1 if rsi > 50 else -1) if abs(rsi - 50) > 5 else 0, "Động lượng " + ("tăng" if rsi > 55 else "giảm" if rsi < 45 else "trung tính")
    add("RSI(14)", f"{rsi:.1f}", s, note)

    bull = last["MACD"] > last["MACD_signal"]
    cross = (prev["MACD"] <= prev["MACD_signal"]) != (last["MACD"] <= last["MACD_signal"])
    add("MACD", f"{last['MACD']:.2f} / {last['MACD_signal']:.2f}", 1 if bull else -1,
        ("Vừa cắt lên" if bull else "Vừa cắt xuống") if cross else ("MACD trên Signal" if bull else "MACD dưới Signal"))

    k, dd = last["STOCH_K"], last["STOCH_D"]
    if k < 20:
        s, note = 1, "Vùng quá bán"
    elif k > 80:
        s, note = -1, "Vùng quá mua"
    else:
        s, note = (1 if k > dd else -1), "%K trên %D" if k > dd else "%K dưới %D"
    add("Stochastic", f"{k:.1f} / {dd:.1f}", s, note)

    if c < last["BB_low"]:
        s, note = 1, "Dưới dải dưới – quá bán"
    elif c > last["BB_up"]:
        s, note = -1, "Trên dải trên – quá mua"
    else:
        s, note = 0, "Trong dải Bollinger"
    add("Bollinger", f"{last['BB_low']:,.2f} – {last['BB_up']:,.2f}", s, note)

    adx = last["ADX"]
    trend_up = last["+DI"] > last["-DI"]
    s = (1 if trend_up else -1) if adx > 25 else 0
    add("ADX(14)", f"{adx:.1f}", s, ("Xu hướng mạnh " if adx > 25 else "Xu hướng yếu, ") + ("tăng" if trend_up else "giảm"))

    mfi = last["MFI"]
    s = 1 if mfi < 20 else -1 if mfi > 80 else 0
    add("MFI(14)", f"{mfi:.1f}", s, "Dòng tiền quá bán" if mfi < 20 else "Dòng tiền quá mua" if mfi > 80 else "Dòng tiền trung tính")

    obv_up = d["OBV"].iloc[-1] > d["OBV"].iloc[-20]
    add("OBV (20 phiên)", "Tăng" if obv_up else "Giảm", 1 if obv_up else -1,
        "Dòng tiền tích lũy" if obv_up else "Dòng tiền phân phối")

    vr = last["volume"] / last["VOL20"] if last["VOL20"] else np.nan
    chg = c - prev["close"]
    s = (1 if chg > 0 else -1) if vr > 1.5 else 0
    add("Khối lượng", f"{vr:.2f}x TB20", s, "Khối lượng đột biến " + ("khi tăng" if chg > 0 else "khi giảm") if vr > 1.5 else "Khối lượng bình thường")
    return pd.DataFrame(rows)


def verdict(score: float) -> tuple[str, str]:
    if score >= 0.5:
        return "TÍCH CỰC MẠNH", "#16a34a"
    if score >= 0.2:
        return "TÍCH CỰC", "#65a30d"
    if score > -0.2:
        return "TRUNG LẬP", "#ca8a04"
    if score > -0.5:
        return "TIÊU CỰC", "#ea580c"
    return "TIÊU CỰC MẠNH", "#dc2626"


# ================================================================ Dự báo
def monte_carlo(close: pd.Series, horizon: int = 20, sims: int = 5000, lookback: int = 250, seed: int = 42) -> pd.DataFrame:
    """Mô phỏng Monte Carlo (bootstrap lợi suất lịch sử) -> các phân vị giá tương lai."""
    rets = np.log(close).diff().dropna().tail(lookback).values
    rng = np.random.default_rng(seed)
    draws = rng.choice(rets, size=(sims, horizon), replace=True)
    paths = close.iloc[-1] * np.exp(np.cumsum(draws, axis=1))
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    idx = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon)
    out = pd.DataFrame(q.T, index=idx, columns=["P5", "P25", "P50", "P75", "P95"])
    out.attrs["prob_up"] = float((paths[:, -1] > close.iloc[-1]).mean())
    return out


def _features(d: pd.DataFrame) -> pd.DataFrame:
    c = d["close"]
    f = pd.DataFrame(index=d.index)
    for n in (1, 5, 10, 20, 60):
        f[f"ret{n}"] = c.pct_change(n)
    for n in (10, 20, 50, 200):
        f[f"dist_sma{n}"] = c / d[f"SMA{n}"] - 1
    f["rsi"] = d["RSI"]
    f["macd_hist"] = d["MACD_hist"] / c
    f["stoch"] = d["STOCH_K"]
    f["bb_pos"] = (c - d["BB_low"]) / (d["BB_up"] - d["BB_low"])
    f["adx"] = d["ADX"]
    f["di_diff"] = d["+DI"] - d["-DI"]
    f["mfi"] = d["MFI"]
    f["atr_pct"] = d["ATR"] / c
    f["vol_ratio"] = d["volume"] / d["VOL20"]
    f["vola20"] = c.pct_change().rolling(20).std()
    return f.replace([np.inf, -np.inf], np.nan)


class _Logit:
    """Hồi quy logistic có chuẩn hóa + L2, thuần numpy."""

    def __init__(self, l2: float = 1.0, iters: int = 400, lr: float = 0.3):
        self.l2, self.iters, self.lr = l2, iters, lr

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.med = X.median()
        Xv = X.fillna(self.med).values
        self.mu, self.sd = Xv.mean(0), Xv.std(0) + 1e-9
        Z = (Xv - self.mu) / self.sd
        Z = np.clip(Z, -5, 5)
        yv = y.values.astype(float)
        n, k = Z.shape
        self.w, self.b = np.zeros(k), 0.0
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = p - yv
            self.w -= self.lr * (Z.T @ g / n + self.l2 * self.w / n)
            self.b -= self.lr * g.mean()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Z = np.clip((X.fillna(self.med).values - self.mu) / self.sd, -5, 5)
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))


def ml_forecast(d: pd.DataFrame, horizon: int = 10) -> dict:
    """Mô hình học máy (hồi quy logistic) dự đoán xác suất giá TĂNG sau `horizon` phiên.
    Đánh giá walk-forward (huấn luyện trên quá khứ, kiểm tra trên tương lai) để biết độ tin cậy thực."""
    f = _features(d)
    fwd = d["close"].shift(-horizon) / d["close"] - 1
    y = (fwd > 0).astype(int)
    data = f.join(y.rename("y")).join(fwd.rename("fwd"))
    train = data.dropna()
    train = train.iloc[:-horizon] if len(train) > horizon else train  # tránh nhãn chưa xảy ra
    if len(train) < 200:
        return {"ok": False, "msg": "Không đủ dữ liệu lịch sử (cần ≥ ~1 năm)."}

    X, Y = train.drop(columns=["y", "fwd"]), train["y"]
    # Walk-forward: 5 đoạn kiểm định liên tiếp, chừa khoảng trống = horizon để tránh rò rỉ nhãn
    n, folds = len(X), 5
    test_size = n // (folds + 1)
    accs, base = [], []
    for i in range(folds):
        te_start = n - (folds - i) * test_size
        tr_end = te_start - horizon
        te = slice(te_start, te_start + test_size)
        m = _Logit().fit(X.iloc[:tr_end], Y.iloc[:tr_end])
        pred = (m.predict_proba(X.iloc[te]) > 0.5).astype(int)
        yt = Y.iloc[te].values
        accs.append((pred == yt).mean())
        base.append(max(yt.mean(), 1 - yt.mean()))

    model = _Logit().fit(X, Y)
    p_up = float(model.predict_proba(f.iloc[[-1]])[0])
    imp = pd.Series(model.w, index=X.columns)
    imp = imp.reindex(imp.abs().sort_values(ascending=False).index).head(6)
    return {
        "ok": True, "p_up": p_up, "acc": float(np.mean(accs)), "baseline": float(np.mean(base)),
        "importance": imp, "n": len(X), "up_rate": float(Y.mean()),
    }


def trend_projection(close: pd.Series, lookback: int = 60, horizon: int = 20) -> pd.Series:
    """Hồi quy tuyến tính trên log giá -> ngoại suy xu hướng."""
    y = np.log(close.tail(lookback).values)
    x = np.arange(len(y))
    a, b = np.polyfit(x, y, 1)
    xf = np.arange(len(y), len(y) + horizon)
    idx = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon)
    s = pd.Series(np.exp(a * xf + b), index=idx)
    s.attrs["slope_pct_day"] = (np.exp(a) - 1) * 100
    return s


# ================================================================ Định giá
def valuation(price_k: float, r: dict, pe_hist: pd.Series, pb_hist: pd.Series,
              growth: float, discount: float, years: int = 5, terminal_pe: float | None = None) -> pd.DataFrame:
    """Giá trị hợp lý (nghìn đồng/cp) theo nhiều phương pháp."""
    eps = r.get("EPS_TR") or np.nan
    bvps = r.get("BVPS_CR") or np.nan
    rows = []

    pe_med = pe_hist[(pe_hist > 0) & (pe_hist < 100)].median() if len(pe_hist) else np.nan
    pb_med = pb_hist[(pb_hist > 0) & (pb_hist < 30)].median() if len(pb_hist) else np.nan
    if eps > 0 and pd.notna(pe_med):
        rows.append(("P/E trung vị lịch sử", f"EPS {eps:,.0f} × P/E {pe_med:.1f}", eps * pe_med / 1000))
    if bvps > 0 and pd.notna(pb_med):
        rows.append(("P/B trung vị lịch sử", f"BVPS {bvps:,.0f} × P/B {pb_med:.2f}", bvps * pb_med / 1000))
    if eps > 0 and bvps > 0:
        rows.append(("Graham Number", "√(22.5 × EPS × BVPS)", np.sqrt(22.5 * eps * bvps) / 1000))
    if eps > 0:
        tpe = terminal_pe or (pe_med if pd.notna(pe_med) else 10)
        flows = [eps * (1 + growth) ** t / (1 + discount) ** t for t in range(1, years + 1)]
        tv = eps * (1 + growth) ** years * tpe / (1 + discount) ** years
        rows.append(("Chiết khấu EPS (DCF đơn giản)",
                     f"g={growth:.0%}, r={discount:.0%}, {years} năm, P/E cuối {tpe:.1f}",
                     (sum(flows) + tv) / 1000))
    df = pd.DataFrame(rows, columns=["Phương pháp", "Giả định", "Giá trị (nghìn đ)"])
    if len(df):
        df["Chênh lệch vs giá"] = df["Giá trị (nghìn đ)"] / price_k - 1
    return df


# ================================================================ Đỉnh đáy & cấu trúc thị trường
# Theo bộ tiêu chí 7 mục: (1) Swing High, (2) Swing Low, (3) chỉ dùng nến đã xác nhận,
# (4) ngưỡng biên độ tối thiểu tách đỉnh đáy chính khỏi dao động nhỏ, (5) xử lý hai đỉnh/đáy liền nhau,
# (6) gắn nhãn HH/LH/HL/LL, (7) kết luận cấu trúc từ N cặp đỉnh đáy gần nhất.
# Thuật toán cố định nên cùng dữ liệu luôn cho cùng kết quả.
def swing_points(d: pd.DataFrame, left: int = 3, right: int = 3, atr_mult: float = 1.5) -> pd.DataFrame:
    """Trả về các đỉnh/đáy chính: cột date, kind ('H'/'L'), price, label (HH/LH/HL/LL hoặc '')."""
    h, l = d["high"].values, d["low"].values
    atr = d["ATR"].values if "ATR" in d else np.full(len(d), np.nan)
    n = len(d)
    cands = []
    for i in range(left, n - right):  # chỉ nến có đủ `right` nến đóng phía sau -> đã xác nhận
        wh, wl = h[i - left:i + right + 1], l[i - left:i + right + 1]
        # Swing High: đỉnh cao nhất cửa sổ (nếu bằng nhau, lấy nến đầu tiên)
        if h[i] == wh.max() and np.argmax(wh) == left:
            cands.append((i, "H", h[i]))
        if l[i] == wl.min() and np.argmin(wl) == left:
            cands.append((i, "L", l[i]))

    pts: list[list] = []  # [i, kind, price]
    for i, kind, p in cands:
        if not pts:
            pts.append([i, kind, p])
            continue
        li, lk, lp = pts[-1]
        if kind == lk:
            # (5) hai đỉnh (hoặc hai đáy) liền nhau: giữ điểm cực trị hơn
            if (kind == "H" and p > lp) or (kind == "L" and p < lp):
                pts[-1] = [i, kind, p]
            continue
        # (4) điểm ngược chiều chỉ được tính khi biên độ đủ lớn
        thr = atr_mult * (atr[i] if np.isfinite(atr[i]) else 0)
        if abs(p - lp) >= thr:
            pts.append([i, kind, p])

    out = pd.DataFrame(pts, columns=["i", "kind", "price"])
    if out.empty:
        return out.assign(date=pd.Series(dtype="datetime64[ns]"), label=pd.Series(dtype=str))
    out["date"] = d.index[out["i"].values]
    labels = []
    last_h = last_l = None
    for _, row in out.iterrows():
        if row["kind"] == "H":
            labels.append("" if last_h is None else ("HH" if row["price"] > last_h else "LH"))
            last_h = row["price"]
        else:
            labels.append("" if last_l is None else ("HL" if row["price"] > last_l else "LL"))
            last_l = row["price"]
    out["label"] = labels
    return out


def market_structure(d: pd.DataFrame, pts: pd.DataFrame, pairs: int = 2) -> dict:
    """(7) Kết luận cấu trúc từ `pairs` cặp đỉnh/đáy gần nhất, kèm lý do và điểm vô hiệu."""
    res = {"trend": "CHƯA RÕ", "color": "#ca8a04", "reasons": [], "invalid": None, "warn": None,
           "last_high": None, "last_low": None}
    hs = pts[(pts["kind"] == "H") & (pts["label"] != "")].tail(pairs)
    ls = pts[(pts["kind"] == "L") & (pts["label"] != "")].tail(pairs)
    allh, alll = pts[pts["kind"] == "H"], pts[pts["kind"] == "L"]
    if len(allh):
        res["last_high"] = allh.iloc[-1]
    if len(alll):
        res["last_low"] = alll.iloc[-1]
    if len(hs) < pairs or len(ls) < pairs:
        res["reasons"].append(f"Chưa đủ {pairs} cặp đỉnh/đáy chính để kết luận.")
        return res

    def desc(rows):
        return ", ".join(f"{r.label} {r.price:,.2f} ({r.date:%d/%m/%Y})" for r in rows.itertuples())

    res["reasons"] += [f"Đỉnh gần nhất: {desc(hs)}", f"Đáy gần nhất: {desc(ls)}"]
    close = d["close"].iloc[-1]
    if (hs["label"] == "HH").all() and (ls["label"] == "HL").all():
        res.update(trend="TĂNG", color="#16a34a", invalid=float(ls.iloc[-1]["price"]))
        res["reasons"].append("Đỉnh sau cao hơn đỉnh trước và đáy sau cao hơn đáy trước → cấu trúc tăng.")
        if close < res["invalid"]:
            res["warn"] = (f"Giá đóng cửa {close:,.2f} đã xuống dưới đáy HL gần nhất {res['invalid']:,.2f} "
                           "→ cấu trúc tăng có thể đang bị phá vỡ (chưa xác nhận bằng đỉnh/đáy mới).")
    elif (hs["label"] == "LH").all() and (ls["label"] == "LL").all():
        res.update(trend="GIẢM", color="#dc2626", invalid=float(hs.iloc[-1]["price"]))
        res["reasons"].append("Đỉnh sau thấp hơn đỉnh trước và đáy sau thấp hơn đáy trước → cấu trúc giảm.")
        if close > res["invalid"]:
            res["warn"] = (f"Giá đóng cửa {close:,.2f} đã vượt đỉnh LH gần nhất {res['invalid']:,.2f} "
                           "→ cấu trúc giảm có thể đang bị phá vỡ (chưa xác nhận bằng đỉnh/đáy mới).")
    else:
        res["reasons"].append("Đỉnh và đáy không cùng theo một chiều tăng hoặc giảm → chưa rõ, không cố kết luận.")
    return res
