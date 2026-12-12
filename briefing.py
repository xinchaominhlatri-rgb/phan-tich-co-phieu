"""Bản tin sáng: quét danh sách mã, lọc theo cấu trúc đỉnh đáy và tín hiệu kỹ thuật, nêu lý do cho từng mã.

Đây là bộ lọc theo quy tắc cố định, không phải khuyến nghị mua bán.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

import analysis as A
import data as D

VN_TZ = timezone(timedelta(hours=7))
# Danh sách mặc định gần với rổ VN30 (rổ thay đổi mỗi kỳ xét duyệt — sửa trực tiếp trong ô nhập nếu cần)
DEFAULT_LIST = ("ACB BCM BID BVH CTG FPT GAS GVR HDB HPG LPB MBB MSN MWG PLX "
                "SAB SHB SSB SSI STB TCB TPB VCB VHM VIB VIC VJC VNM VPB VRE")
MIN_VALUE_BN = 10  # giá trị giao dịch TB 20 phiên tối thiểu (tỷ đồng) để tránh mã kém thanh khoản


def _now():
    return datetime.now(VN_TZ)


def _market_open(t):
    if t.weekday() >= 5:
        return False
    hm = t.hour * 60 + t.minute
    return 9 * 60 <= hm <= 11 * 60 + 30 or 13 * 60 <= hm <= 15 * 60


def _cache_key():
    """Ngoài giờ giao dịch: một bản tin cho cả ngày. Trong phiên: làm mới mỗi giờ."""
    t = _now()
    return t.strftime("%Y-%m-%d") + (f"-{t.hour}h" if _market_open(t) else "")


def _analyze(sym: str, sw: dict, pairs: int) -> dict:
    px = D.price_history(sym, 400)
    if px is None or len(px) < 220:
        return {"Mã": sym, "error": "Không đủ dữ liệu"}
    d = A.add_indicators(px)
    pts = A.swing_points(d, **sw)
    ms = A.market_structure(d, pts, pairs)
    sig = A.signals(d)
    sscore = float(sig["Điểm"].mean())
    last = d.iloc[-1]
    c, atr = float(last["close"]), float(last["ATR"])
    value_bn = float(last["VOL20"] * c * 1000 / 1e9)  # giá theo nghìn đồng

    score, why, risk = 0.0, [], []
    if ms["trend"] == "TĂNG":
        score += 2
        why.append("Cấu trúc tăng: " + "; ".join(r.split(": ", 1)[-1] for r in ms["reasons"][:2]))
    elif ms["trend"] == "GIẢM":
        score -= 2
        risk.append("Cấu trúc giảm (đỉnh sau thấp hơn, đáy sau thấp hơn)")
    if ms["warn"]:
        score -= 1.5
        risk.append(ms["warn"])
    for n in (50, 200):
        if pd.notna(last[f"SMA{n}"]):
            if c > last[f"SMA{n}"]:
                score += 0.5
                why.append(f"Giá trên SMA{n} ({last[f'SMA{n}']:,.2f})")
            else:
                score -= 0.5
                risk.append(f"Giá dưới SMA{n} ({last[f'SMA{n}']:,.2f})")
    score += 2 * sscore
    pos = sig[sig["Điểm"] > 0]["Chỉ báo"].tolist()
    if sscore >= 0.2:
        why.append(f"{len(pos)}/{len(sig)} chỉ báo kỹ thuật tích cực (điểm {sscore:+.2f})")
    elif sscore <= -0.2:
        risk.append(f"Đa số chỉ báo kỹ thuật tiêu cực (điểm {sscore:+.2f})")
    if last["RSI"] > 75:
        score -= 1
        risk.append(f"RSI {last['RSI']:.0f} — vùng quá mua, dễ rung lắc")

    inv = ms["invalid"]
    dist_atr = rr = None
    if ms["trend"] == "TĂNG" and inv is not None and c > inv:
        dist_atr = (c - inv) / atr if atr else None
        if dist_atr is not None and dist_atr <= 3:
            score += 1
            why.append(f"Giá cách điểm vô hiệu (đáy HL {inv:,.2f}) chỉ {dist_atr:.1f} ATR → biết rõ mức sai thì thoát")
        elif dist_atr is not None:
            risk.append(f"Giá đã cách đáy HL {inv:,.2f} tới {dist_atr:.1f} ATR → đã chạy xa điểm vô hiệu")
        lh = ms["last_high"]
        if lh is not None and lh["price"] > c:
            rr = (lh["price"] - c) / (c - inv)
    if value_bn < MIN_VALUE_BN:
        score -= 2
        risk.append(f"Thanh khoản thấp: TB 20 phiên ~{value_bn:,.0f} tỷ đ/phiên")
    if last["VOL20"] and last["volume"] / last["VOL20"] > 1.5:
        chg = c - d["close"].iloc[-2]
        (why if chg > 0 else risk).append(
            f"Khối lượng phiên gần nhất {last['volume'] / last['VOL20']:.1f}× TB20 khi giá {'tăng' if chg > 0 else 'giảm'}")

    if ms["trend"] == "TĂNG" and not ms["warn"] and score >= 3:
        group = "🟢 Đáng chú ý"
    elif ms["trend"] == "GIẢM" or ms["warn"] or score <= -1:
        group = "🔴 Thận trọng"
    else:
        group = "🟡 Theo dõi"
    return {
        "Mã": sym, "Nhóm": group, "Điểm": round(score, 2), "Cấu trúc": ms["trend"], "Giá": c,
        "% phiên": c / d["close"].iloc[-2] - 1, "Vô hiệu": inv, "Cách vô hiệu (ATR)": dist_atr,
        "Đỉnh gần nhất": ms["last_high"]["price"] if ms["last_high"] is not None else None,
        "Lời/lỗ tham khảo": rr, "RSI": float(last["RSI"]), "GTGD TB20 (tỷ)": value_bn,
        "why": why, "risk": risk, "session": d.index[-1],
    }


@st.cache_data(ttl=3600 * 26, max_entries=20, show_spinner=False)
def scan(symbols: tuple, sw_items: tuple, pairs: int, key: str, data_version: int = 0):
    sw = dict(sw_items)

    def one(s):
        try:
            return _analyze(s, sw, pairs)
        except Exception as e:  # noqa: BLE001
            return {"Mã": s, "error": str(e)[:120]}

    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, symbols))
    try:
        idx = A.add_indicators(D.price_history("VNINDEX", 400))
        mkt = A.market_structure(idx, A.swing_points(idx, **sw), pairs)
        mkt["close"] = float(idx["close"].iloc[-1])
        mkt["chg"] = float(idx["close"].iloc[-1] / idx["close"].iloc[-2] - 1)
        mkt["above200"] = bool(idx["close"].iloc[-1] > idx["SMA200"].iloc[-1])
    except Exception:  # noqa: BLE001
        mkt = None
    return rows, mkt, _now()


def _open_symbol(s):
    st.session_state["page"] = "🔎 Phân tích một mã"
    st.session_state["sym_input"] = s


def render(sw: dict, pairs: int) -> None:
    st.title("☀️ Bản tin sáng")
    st.warning("**Đây là bộ lọc kỹ thuật theo quy tắc cố định, không phải khuyến nghị đầu tư.** "
               "Ứng dụng chỉ liệt kê mã khớp tiêu chí và lý do; quyết định mua bán, khối lượng và quản trị rủi ro là của bạn.")

    syms_txt = st.sidebar.text_area("Danh sách mã quét", DEFAULT_LIST, height=120,
                                    help="Cách nhau bởi dấu cách hoặc dấu phẩy. Mặc định gần với rổ VN30.")
    symbols = tuple(dict.fromkeys(x.strip().upper() for x in syms_txt.replace(",", " ").split() if x.strip()))[:80]
    key = _cache_key()
    if st.sidebar.button("🔄 Quét lại ngay"):
        scan.clear()

    with st.spinner(f"Đang quét {len(symbols)} mã…"):
        rows, mkt, at = scan(symbols, tuple(sorted(sw.items())), pairs, key, D.DATA_VERSION)
    ok = [r for r in rows if "error" not in r]
    bad = [r for r in rows if "error" in r]
    if not ok:
        st.error("Không tải được dữ liệu. Thử lại sau ít phút.")
        return
    session = max(r["session"] for r in ok)
    st.caption(f"Bản tin lập lúc **{at:%H:%M %d/%m/%Y}** · dữ liệu đến hết phiên **{session:%d/%m/%Y}** · "
               f"quét {len(ok)} mã · tự lập lại mỗi ngày (trong giờ giao dịch: mỗi giờ).")

    if mkt:
        with st.container(border=True):
            st.markdown(f"**Bối cảnh thị trường — VN-Index {mkt['close']:,.2f} ({mkt['chg']:+.2%})**: "
                        f"cấu trúc <span style='color:{mkt['color']};font-weight:700'>{mkt['trend']}</span>, "
                        f"{'trên' if mkt['above200'] else 'dưới'} SMA200.", unsafe_allow_html=True)
            if mkt["warn"]:
                st.caption("⚠️ " + mkt["warn"])
            if mkt["trend"] == "GIẢM":
                st.caption("Khi thị trường chung đang giảm, kể cả mã có cấu trúc tăng cũng dễ bị kéo theo.")

    df = pd.DataFrame(ok).sort_values("Điểm", ascending=False)
    groups = ["🟢 Đáng chú ý", "🟡 Theo dõi", "🔴 Thận trọng"]
    k = st.columns(3)
    for i, g in enumerate(groups):
        k[i].metric(g, int((df["Nhóm"] == g).sum()))

    top = df[df["Nhóm"] == groups[0]]
    st.subheader(f"🟢 Mã đáng chú ý hôm nay ({len(top)})")
    st.caption("Tiêu chí: cấu trúc đỉnh đáy **tăng** (HH + HL), chưa thủng đáy gần nhất, tổng điểm ≥ 3 "
               "(cấu trúc, vị trí so với SMA50/200, 12 chỉ báo kỹ thuật, khoảng cách tới điểm vô hiệu, thanh khoản).")
    if top.empty:
        st.info("Hôm nay không có mã nào khớp đủ tiêu chí. Đứng ngoài cũng là một quyết định.")
    for _, r in top.head(10).iterrows():
        sym, price, chg = r["Mã"], r["Giá"], r["% phiên"]
        inv, hi, rr = r["Vô hiệu"], r["Đỉnh gần nhất"], r["Lời/lỗ tham khảo"]
        with st.container(border=True):
            a, b = st.columns([3, 1])
            a.markdown(f"### {sym} · {price:,.2f} <span style='font-size:15px;color:{'#16a34a' if chg >= 0 else '#dc2626'}'>"
                       f"({chg:+.2%})</span> · điểm {r['Điểm']:+.1f}", unsafe_allow_html=True)
            b.button("Xem chi tiết →", key=f"go_{sym}", on_click=_open_symbol, args=(sym,))
            st.markdown("**Vì sao lọt vào danh sách:**\n" + "\n".join(f"- {x}" for x in r["why"]))
            plan = []
            if pd.notna(inv):
                plan.append(f"Điểm vô hiệu: **{inv:,.2f}** ({inv / price - 1:+.1%})")
            if pd.notna(hi) and hi > price:
                plan.append(f"Đỉnh gần nhất: **{hi:,.2f}** ({hi / price - 1:+.1%})")
            if pd.notna(rr):
                plan.append(f"Khoảng tới đỉnh gần ÷ khoảng tới điểm vô hiệu: **{rr:.1f}**")
            if plan:
                st.markdown("**Mốc giá cần để ý:** " + " · ".join(plan))
            if r["risk"]:
                st.markdown("**Rủi ro / điểm trừ:**\n" + "\n".join(f"- {x}" for x in r["risk"]))

    st.subheader("Toàn bộ danh sách")
    show = df[["Mã", "Nhóm", "Điểm", "Cấu trúc", "Giá", "% phiên", "Vô hiệu", "Cách vô hiệu (ATR)", "RSI", "GTGD TB20 (tỷ)"]]
    st.dataframe(show.style.format({"Giá": "{:,.2f}", "% phiên": "{:+.2%}", "Vô hiệu": "{:,.2f}", "Điểm": "{:+.1f}",
                                    "Cách vô hiệu (ATR)": "{:.1f}", "RSI": "{:.0f}", "GTGD TB20 (tỷ)": "{:,.0f}"},
                                   na_rep="–"),
                 hide_index=True, use_container_width=True, height=min(38 * len(show) + 40, 700))

    caution = df[df["Nhóm"] == groups[2]]
    if len(caution):
        with st.expander(f"🔴 Lý do các mã nhóm Thận trọng ({len(caution)})"):
            for _, r in caution.iterrows():
                st.markdown(f"**{r['Mã']}** — " + "; ".join(r["risk"][:3]))

    c1, c2 = st.columns([2, 1])
    pick = c1.selectbox("Mở phân tích chi tiết", df["Mã"].tolist(), label_visibility="collapsed")
    c2.button("Mở phân tích →", on_click=_open_symbol, args=(pick,), use_container_width=True)
    if bad:
        st.caption("Không tải được: " + ", ".join(f"{r['Mã']} ({r['error']})" for r in bad))
    st.caption("Điểm chỉ dùng để sắp xếp, không phải xác suất thắng. Tiêu chí đỉnh đáy chỉnh ở thanh bên trái.")
