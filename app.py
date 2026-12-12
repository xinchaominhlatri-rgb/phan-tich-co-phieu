"""Công cụ hỗ trợ phân tích cổ phiếu Việt Nam — chạy: streamlit run app.py"""
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analysis as A
import data as D
import glossary as G

st.set_page_config(page_title="Phân tích cổ phiếu VN", page_icon="📈", layout="wide")
VN_TZ = timezone(timedelta(hours=7))


# ------------------------------------------------------------------ thời gian & phiên giao dịch
def now_vn():
    return datetime.now(VN_TZ)


def market_open(t=None):
    """Giờ giao dịch HOSE/HNX: T2–T6, 9:00–11:30 và 13:00–15:00 (gồm ATC)."""
    t = t or now_vn()
    if t.weekday() >= 5:
        return False
    hm = t.hour * 60 + t.minute
    return 9 * 60 <= hm <= 11 * 60 + 30 or 13 * 60 <= hm <= 15 * 60


def bucket(minutes_open, minutes_closed=60):
    """Khóa bộ nhớ đệm theo thời gian: trong phiên đổi nhanh, ngoài phiên đổi chậm.
    Khi khóa đổi, dữ liệu tự được tải lại từ nguồn."""
    m = minutes_open if market_open() else minutes_closed
    return int(now_vn().timestamp() // (m * 60))


# ------------------------------------------------------------------ cache
@st.cache_data(ttl=3600 * 12, max_entries=200, show_spinner=False)
def load_price(sym, bucket_key=0, data_version=0):
    df = D.price_history(sym, 1000)
    if df is None or df.empty:
        raise ValueError(f"Không có dữ liệu giá cho {sym}")  # lỗi không bị lưu đệm -> lần sau tự thử lại
    return df, now_vn()


@st.cache_data(ttl=3600, show_spinner=False)
def load_info(sym):
    return D.company_info(sym)


@st.cache_data(ttl=3600 * 12, max_entries=200, show_spinner=False)
def load_ratios(sym, bucket_key=0):
    return D.ratios(sym)


@st.cache_data(ttl=3600 * 6, show_spinner=False)
def load_ratio_hist(sym, code):
    return D.ratio_history(sym, code, 800)


@st.cache_data(ttl=3600 * 6, show_spinner=False)
def load_income(sym, yearly):
    return D.income_statement(sym, yearly, 8)


@st.cache_data(ttl=3600 * 6, show_spinner=False)
def load_balance(sym, yearly):
    return D.balance_sheet(sym, yearly, 8)


@st.cache_data(ttl=3600 * 12, max_entries=200, show_spinner=False)
def load_news(sym, name, bucket_key=0):
    return D.news(sym, name, 25), now_vn()


@st.cache_data(ttl=3600 * 12, max_entries=100, show_spinner=False)
def run_ml(sym, horizon, last_date, _d):
    return A.ml_forecast(_d, horizon)


def safe(fn, *a, default=None):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        st.session_state.setdefault("errors", []).append(f"{fn.__name__}: {e}")
        return default


def fmt_big(x):
    if x is None or pd.isna(x):
        return "–"
    for unit, div in (("nghìn tỷ", 1e12), ("tỷ", 1e9), ("triệu", 1e6)):
        if abs(x) >= div:
            return f"{x / div:,.2f} {unit}"
    return f"{x:,.0f}"


def pct(x):
    return "–" if x is None or pd.isna(x) else f"{x:.2%}"


# ------------------------------------------------------------------ sidebar
st.sidebar.title("📈 Phân tích cổ phiếu")
page = st.sidebar.radio("Trang", ["🔎 Phân tích một mã", "☀️ Bản tin sáng"], horizontal=True, label_visibility="collapsed", key="page")
with st.sidebar.expander("⛰️ Tiêu chí đỉnh đáy", expanded=False):
    sw_left = st.slider("Số nến bên trái", 2, 10, 3, help="Swing High: đỉnh cao nhất so với N nến bên trái và M nến bên phải (Swing Low tương tự).")
    sw_right = st.slider("Số nến bên phải (xác nhận)", 2, 10, 3,
                         help="Chỉ dùng nến đã đóng: một đỉnh/đáy chỉ được công nhận khi đã có đủ M nến sau nó.")
    sw_atr = st.slider("Biên độ tối thiểu (× ATR14)", 0.0, 4.0, 1.5, 0.25,
                       help="Đỉnh/đáy chính phải cách điểm ngược chiều trước đó ít nhất ngần này lần ATR. Nhỏ hơn là dao động nhỏ, bị bỏ qua.")
    sw_pairs = st.slider("Kết luận dựa trên số cặp đỉnh đáy", 1, 3, 2)
    st.caption("Hai đỉnh (hoặc hai đáy) liền nhau: giữ điểm cao hơn (thấp hơn).")
SW = dict(left=sw_left, right=sw_right, atr_mult=sw_atr)

if page == "☀️ Bản tin sáng":
    import briefing
    briefing.render(SW, sw_pairs)
    st.stop()

st.session_state.setdefault("sym_input", "FPT")
sym = st.sidebar.text_input("Mã chứng khoán", max_chars=10, key="sym_input").strip().upper()
st.sidebar.caption("Ví dụ: FPT, VNM, HPG, ACB, MWG, VCB, SSI…")
horizon = st.sidebar.slider("Tầm dự báo (phiên)", 5, 60, 20, 5)
st.sidebar.markdown("**Giả định định giá**")
growth = st.sidebar.slider("Tăng trưởng EPS/năm", -10, 40, 10, 1) / 100
discount = st.sidebar.slider("Lãi suất chiết khấu", 8, 20, 13, 1) / 100
st.sidebar.markdown("**Cập nhật dữ liệu**")
auto = st.sidebar.toggle("Tự động làm mới", value=True,
                         help="Trong giờ giao dịch, trang tự tải lại giá, chỉ số và tin tức theo chu kỳ bên dưới.")
every = st.sidebar.select_slider("Chu kỳ (trong phiên)", options=[1, 2, 5, 10, 15], value=5,
                                 format_func=lambda x: f"{x} phút", disabled=not auto)
if st.sidebar.button("🔄 Làm mới ngay"):
    st.cache_data.clear()
    st.session_state["last_auto"] = now_vn().timestamp()
st.sidebar.divider()
st.sidebar.caption("Dữ liệu: Vietcap, VNDirect, Google News. Công cụ chỉ mang tính tham khảo, "
                   "không phải khuyến nghị đầu tư.")

if not sym:
    st.stop()

# Tự động làm mới: một fragment chạy ngầm mỗi 30 giây, khi đến chu kỳ thì chạy lại cả trang.
# Dữ liệu mới được lấy vì khóa bộ nhớ đệm (bucket) đã đổi.
if auto:
    st.session_state.setdefault("last_auto", now_vn().timestamp())

    @st.fragment(run_every="30s")
    def _auto_refresh():
        period = (every if market_open() else 60) * 60
        if now_vn().timestamp() - st.session_state["last_auto"] >= period:
            st.session_state["last_auto"] = now_vn().timestamp()
            st.rerun(scope="app")

    with st.sidebar:
        _auto_refresh()

st.session_state["errors"] = []
with st.spinner(f"Đang tải dữ liệu {sym}…"):
    px, fetched_at = safe(load_price, sym, bucket(every if auto else 5), D.DATA_VERSION, default=(pd.DataFrame(), None))
    if px is None or px.empty or len(px) < 30:
        st.error(f"Không tìm thấy dữ liệu giá cho mã **{sym}**. Kiểm tra lại mã hoặc kết nối mạng.")
        st.stop()
    info = safe(load_info, sym, default={}) or {}
    r = safe(load_ratios, sym, bucket(15, 240), default={}) or {}
    d = A.add_indicators(px)

last, prev = d.iloc[-1], d.iloc[-2]
price, chg = last["close"], last["close"] - prev["close"]

def add_swings(fig, p, atr, row=None, n_text=8):
    """Đánh dấu đỉnh (▼ phía trên nến) và đáy (▲ phía dưới nến).
    Chỉ ghi chữ HH/HL/LH/LL cho `n_text` điểm gần nhất cho đỡ rối; các điểm cũ hơn rê chuột để xem."""
    kw = dict(row=row, col=1) if row else {}
    show_txt = set(p.tail(n_text).index)
    for kind, sym_, pos, col, sign in (("H", "triangle-down", "top center", "#dc2626", 1),
                                       ("L", "triangle-up", "bottom center", "#16a34a", -1)):
        q = p[p["kind"] == kind]
        if q.empty:
            continue
        off = atr.reindex(q["date"]).fillna(0).values * 0.4
        full = [f"{lb or ('Đỉnh' if kind == 'H' else 'Đáy')} {pr:,.2f}" for lb, pr in zip(q["label"], q["price"])]
        txt = [t if i in show_txt else "" for i, t in zip(q.index, full)]
        fig.add_trace(go.Scatter(x=q["date"], y=q["price"] + sign * off, mode="markers+text", text=txt,
                                 customdata=full, textposition=pos,
                                 textfont=dict(size=11, color=col), marker=dict(symbol=sym_, size=8, color=col),
                                 name="Đỉnh" if kind == "H" else "Đáy", showlegend=False, cliponaxis=False,
                                 hovertemplate="%{x|%d/%m/%Y}: %{customdata}<extra></extra>"), **kw)


RANGES = {"1 tháng": 22, "3 tháng": 66, "6 tháng": 130, "1 năm": 250, "2 năm": 500, "Tất cả": 1000}


def pick_range(key):
    """Nút chọn khoảng thời gian (dùng chung cho các biểu đồ)."""
    st.session_state.setdefault("range", "6 tháng")
    lab = st.radio("Khoảng thời gian", list(RANGES), horizontal=True, key=f"range_{key}",
                   index=list(RANGES).index(st.session_state["range"]), label_visibility="collapsed")
    st.session_state["range"] = lab
    return RANGES[lab]


# ------------------------------------------------------------------ header
st.title(f"{sym} — {info.get('companyName', '')}")
status = "🟢 Đang trong phiên giao dịch" if market_open() else "⚪ Ngoài giờ giao dịch"
st.caption(f"Sàn {info.get('floor', '–')} · {info.get('indexCode') or ''} · Niêm yết {info.get('listedDate', '–')} · "
           f"Phiên gần nhất {d.index[-1]:%d/%m/%Y} · Dữ liệu lấy lúc **{fetched_at:%H:%M:%S %d/%m}** · {status}"
           + (f" · tự làm mới mỗi {every} phút" if auto and market_open() else ""))

c = st.columns(6)
c[0].metric("Giá (nghìn đ)", f"{price:,.2f}", f"{chg:+,.2f} ({chg / prev['close']:+.2%})")
c[1].metric("Vốn hóa (tỷ đ)", f"{r['MARKETCAP'] / 1e9:,.0f}" if r.get("MARKETCAP") else "–")
c[2].metric("P/E", f"{r['PRICE_TO_EARNINGS']:.2f}" if r.get("PRICE_TO_EARNINGS") else "–")
c[3].metric("P/B", f"{r['PRICE_TO_BOOK']:.2f}" if r.get("PRICE_TO_BOOK") else "–")
c[4].metric("ROE", pct(r.get("ROAE_TR_AVG5Q")))
c[5].metric("KL phiên", fmt_big(last["volume"]), f"{last['volume'] / last['VOL20'] - 1:+.0%} vs TB20")

pts = A.swing_points(d, **SW)
ms = A.market_structure(d, pts, sw_pairs)

sig = A.signals(d)
score = sig["Điểm"].mean()
label, color = A.verdict(score)

tabs = st.tabs(["📊 Biểu đồ", "⛰️ Đỉnh đáy & cấu trúc", "🚦 Tín hiệu kỹ thuật", "🔮 Dự báo", "💰 Định giá & chỉ số", "📑 Báo cáo tài chính",
                "📰 Tin tức", "📖 Giải thích chỉ số"])

# ================================================================== 1. Biểu đồ
with tabs[0]:
    chart_days = pick_range("main")
    v = d.tail(chart_days)
    opts = st.multiselect("Lớp phủ", ["SMA20", "SMA50", "SMA200", "Bollinger", "Hỗ trợ/Kháng cự", "Đỉnh/đáy"],
                          default=["SMA20", "SMA50", "Đỉnh/đáy"])
    lower = st.multiselect("Khung phụ bên dưới", ["Khối lượng", "RSI", "MACD"], default=["Khối lượng", "RSI"])
    nrow = 1 + len(lower)
    rowof = {name: i + 2 for i, name in enumerate(lower)}
    fig = make_subplots(rows=nrow, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.7] + [0.3 / len(lower)] * len(lower) if lower else [1])
    fig.add_trace(go.Candlestick(x=v.index, open=v["open"], high=v["high"], low=v["low"], close=v["close"],
                                 name="Giá", increasing_line_color="#16a34a", decreasing_line_color="#dc2626"), 1, 1)
    for ma, col in (("SMA20", "#f59e0b"), ("SMA50", "#3b82f6"), ("SMA200", "#a855f7")):
        if ma in opts:
            fig.add_trace(go.Scatter(x=v.index, y=v[ma], name=ma, line=dict(width=1.3, color=col)), 1, 1)
    if "Bollinger" in opts:
        fig.add_trace(go.Scatter(x=v.index, y=v["BB_up"], name="BB trên", line=dict(width=1, color="#94a3b8", dash="dot")), 1, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["BB_low"], name="BB dưới", line=dict(width=1, color="#94a3b8", dash="dot"),
                                 fill="tonexty", fillcolor="rgba(148,163,184,0.08)"), 1, 1)
    sup, res = A.support_resistance(d)
    if "Hỗ trợ/Kháng cự" in opts:
        for lv in sup:
            fig.add_hline(y=lv, line=dict(color="#16a34a", width=1, dash="dash"), row=1, col=1,
                          annotation_text=f"HT {lv:,.2f}", annotation_position="left")
        for lv in res:
            fig.add_hline(y=lv, line=dict(color="#dc2626", width=1, dash="dash"), row=1, col=1,
                          annotation_text=f"KC {lv:,.2f}", annotation_position="left")
    if "Đỉnh/đáy" in opts:
        add_swings(fig, pts[pts["date"] >= v.index[0]], d["ATR"], row=1)
    if "Khối lượng" in rowof:
        rk = rowof["Khối lượng"]
        colors = np.where(v["close"] >= v["open"], "#16a34a", "#dc2626")
        fig.add_trace(go.Bar(x=v.index, y=v["volume"], marker_color=colors, name="Khối lượng", showlegend=False), rk, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["VOL20"], line=dict(color="#f59e0b", width=1), name="KL TB20", showlegend=False), rk, 1)
    if "RSI" in rowof:
        rk = rowof["RSI"]
        fig.add_trace(go.Scatter(x=v.index, y=v["RSI"], line=dict(color="#8b5cf6", width=1.3), name="RSI", showlegend=False), rk, 1)
        fig.add_hline(y=70, line=dict(color="#dc2626", width=0.8, dash="dot"), row=rk, col=1)
        fig.add_hline(y=30, line=dict(color="#16a34a", width=0.8, dash="dot"), row=rk, col=1)
    if "MACD" in rowof:
        rk = rowof["MACD"]
        fig.add_trace(go.Bar(x=v.index, y=v["MACD_hist"], marker_color=np.where(v["MACD_hist"] >= 0, "#16a34a", "#dc2626"),
                             name="MACD hist", showlegend=False), rk, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["MACD"], line=dict(color="#3b82f6", width=1.2), name="MACD", showlegend=False), rk, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["MACD_signal"], line=dict(color="#f59e0b", width=1.2), name="Signal", showlegend=False), rk, 1)
    fig.update_layout(height=560 + 150 * len(lower), xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.04, x=0),
                      hovermode="x unified")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(title_text="Giá", row=1, col=1)
    for name, rk in rowof.items():
        fig.update_yaxes(title_text={"Khối lượng": "KL"}.get(name, name), row=rk, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    st.caption("Kéo chuột quanh một vùng để phóng to, nhấp đúp để về như cũ. "
               "Chỉ 8 đỉnh/đáy gần nhất có ghi chữ, rê chuột vào ▲▼ cũ hơn để xem nhãn và giá.")

    # Hiệu suất so với VN-Index
    idx, _ = safe(load_price, "VNINDEX", bucket(every if auto else 5), D.DATA_VERSION, default=(pd.DataFrame(), None))
    perf = {}
    for name, n in (("1 tuần", 5), ("1 tháng", 21), ("3 tháng", 63), ("6 tháng", 126), ("1 năm", 250)):
        row = {sym: d["close"].iloc[-1] / d["close"].iloc[-n - 1] - 1 if len(d) > n else np.nan}
        if idx is not None and len(idx) > n:
            row["VN-Index"] = idx["close"].iloc[-1] / idx["close"].iloc[-n - 1] - 1
        perf[name] = row
    st.markdown("**Hiệu suất giá**")
    st.dataframe(pd.DataFrame(perf).style.format("{:+.2%}"), use_container_width=True)

# ================================================================== 2. Đỉnh đáy & cấu trúc
with tabs[1]:
    st.caption("Đỉnh đáy được xác định bằng **thuật toán cố định** theo bộ tiêu chí ở thanh bên trái "
               "(⛰️ Tiêu chí đỉnh đáy), nên cùng dữ liệu luôn cho cùng kết quả. Đây là cách *đọc* cấu trúc đã xảy ra, "
               "không phải dự báo đỉnh đáy tương lai.")
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f"<div style='padding:18px;border-radius:12px;background:{ms['color']}22;border:2px solid {ms['color']};text-align:center'>"
                    f"<div style='font-size:14px;opacity:.8'>Cấu trúc thị trường (khung ngày)</div>"
                    f"<div style='font-size:30px;font-weight:700;color:{ms['color']}'>{ms['trend']}</div>"
                    f"<div>dựa trên {sw_pairs} cặp đỉnh đáy chính gần nhất</div></div>", unsafe_allow_html=True)
        st.write("")
        for line in ms["reasons"]:
            st.markdown(f"- {line}")
        if ms["invalid"] is not None:
            st.markdown(f"**Điểm vô hiệu cấu trúc:** {ms['invalid']:,.2f} "
                        f"({ms['invalid'] / price - 1:+.1%} so với giá) — "
                        + ("đóng cửa dưới mức này thì cấu trúc tăng không còn." if ms["trend"] == "TĂNG"
                           else "đóng cửa trên mức này thì cấu trúc giảm không còn."))
        if ms["warn"]:
            st.warning(ms["warn"])
    with b:
        v2 = d.tail(pick_range("swing"))
        f2 = go.Figure(go.Candlestick(x=v2.index, open=v2["open"], high=v2["high"], low=v2["low"], close=v2["close"],
                                      name="Giá", increasing_line_color="#16a34a", decreasing_line_color="#dc2626"))
        vp = pts[pts["date"] >= v2.index[0]]
        if len(vp):
            f2.add_trace(go.Scatter(x=vp["date"], y=vp["price"], mode="lines", line=dict(color="#64748b", width=1, dash="dot"),
                                    name="Đường nối đỉnh đáy", hoverinfo="skip"))
        add_swings(f2, vp, d["ATR"])
        if ms["invalid"] is not None:
            f2.add_hline(y=ms["invalid"], line=dict(color=ms["color"], width=1, dash="dash"),
                         annotation_text=f"Vô hiệu {ms['invalid']:,.2f}", annotation_position="left")
        f2.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10),
                         showlegend=False)
        f2.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], showgrid=False)
        f2.update_yaxes(gridcolor="rgba(148,163,184,0.2)")
        st.plotly_chart(f2, use_container_width=True, config={"displaylogo": False})
    with st.expander(f"Danh sách {min(len(pts), 20)} đỉnh/đáy chính gần nhất"):
        t = pts.tail(20).iloc[::-1].copy()
        t["Loại"] = t["kind"].map({"H": "Đỉnh", "L": "Đáy"})
        t["Ngày"] = t["date"].dt.strftime("%d/%m/%Y")
        st.dataframe(t[["Ngày", "Loại", "label", "price"]].rename(columns={"label": "Nhãn", "price": "Giá"}),
                     hide_index=True, use_container_width=True)
    with st.expander("Kiểm tra lại kết quả (checklist)"):
        st.markdown("- Những điểm được đánh dấu có thực sự là đỉnh, đáy đáng chú ý không?\n"
                    "- Có bỏ sót điểm đảo chiều rõ ràng nào không? Nếu có, giảm *Biên độ tối thiểu* hoặc *Số nến*.\n"
                    "- Quá nhiều điểm nhỏ? Tăng *Biên độ tối thiểu*.\n"
                    "- Kết luận xu hướng có khớp với cấu trúc bạn thấy trên biểu đồ không?\n"
                    f"- Lưu ý: đỉnh/đáy mới nhất chỉ hiện sau khi đã có đủ {sw_right} nến xác nhận.")

# ================================================================== 3. Tín hiệu
with tabs[2]:
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f"<div style='padding:18px;border-radius:12px;background:{color}22;border:2px solid {color};text-align:center'>"
                    f"<div style='font-size:14px;opacity:.8'>Tổng hợp {len(sig)} chỉ báo</div>"
                    f"<div style='font-size:30px;font-weight:700;color:{color}'>{label}</div>"
                    f"<div>Điểm: {score:+.2f} (từ -1 đến +1)</div></div>", unsafe_allow_html=True)
        st.write("")
        n_pos, n_neg = (sig["Điểm"] > 0).sum(), (sig["Điểm"] < 0).sum()
        st.write(f"🟢 Tích cực: **{n_pos}** · 🔴 Tiêu cực: **{n_neg}** · ⚪ Trung lập: **{len(sig) - n_pos - n_neg}**")
        st.markdown("**Hỗ trợ gần:** " + (", ".join(f"{x:,.2f}" for x in sup) or "–"))
        st.markdown("**Kháng cự gần:** " + (", ".join(f"{x:,.2f}" for x in res) or "–"))
        st.markdown(f"**ATR(14):** {last['ATR']:,.2f} ({last['ATR'] / price:.1%} giá) — biên dao động trung bình/phiên")
    with b:
        show = sig.copy()
        show["Tín hiệu"] = show["Điểm"].map({1: "🟢 Tích cực", -1: "🔴 Tiêu cực", 0: "⚪ Trung lập"})
        st.dataframe(show[["Chỉ báo", "Giá trị", "Tín hiệu", "Diễn giải"]], hide_index=True, use_container_width=True, height=460)

# ================================================================== 3. Dự báo
with tabs[3]:
    st.info("Các mô hình dưới đây dựa trên dữ liệu quá khứ, **không đảm bảo** kết quả tương lai. "
            "Hãy chú ý độ chính xác kiểm định — thị trường chứng khoán rất khó dự đoán.")
    mc = A.monte_carlo(d["close"], horizon)
    tp = A.trend_projection(d["close"], 60, horizon)
    hist = d["close"].tail(120)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Giá thực tế", line=dict(color="#0f172a", width=2)))
    fig.add_trace(go.Scatter(x=mc.index, y=mc["P95"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mc.index, y=mc["P5"], fill="tonexty", fillcolor="rgba(59,130,246,0.12)",
                             line=dict(width=0), name="Vùng 90%"))
    fig.add_trace(go.Scatter(x=mc.index, y=mc["P75"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mc.index, y=mc["P25"], fill="tonexty", fillcolor="rgba(59,130,246,0.25)",
                             line=dict(width=0), name="Vùng 50%"))
    fig.add_trace(go.Scatter(x=mc.index, y=mc["P50"], name="Trung vị Monte Carlo", line=dict(color="#3b82f6", dash="dash")))
    fig.add_trace(go.Scatter(x=tp.index, y=tp, name="Ngoại suy xu hướng 60 phiên", line=dict(color="#f59e0b", dash="dot")))
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)

    end = mc.iloc[-1]
    k = st.columns(4)
    k[0].metric(f"Trung vị sau {horizon} phiên", f"{end['P50']:,.2f}", f"{end['P50'] / price - 1:+.1%}")
    k[1].metric("Vùng 90% (thấp – cao)", f"{end['P5']:,.1f} – {end['P95']:,.1f}")
    k[2].metric("Xác suất tăng (Monte Carlo)", f"{mc.attrs['prob_up']:.0%}")
    k[3].metric("Xu hướng 60 phiên", f"{tp.attrs['slope_pct_day'] * 21:+.1f}%/tháng")
    st.caption("Monte Carlo: mô phỏng 5.000 kịch bản bằng cách lấy mẫu ngẫu nhiên lợi suất ngày của 250 phiên gần nhất — "
               "tức là giả định cổ phiếu sẽ biến động giống 1 năm qua. Ngoại suy xu hướng: kéo dài đường hồi quy của 60 phiên gần nhất.")

    st.subheader(f"Mô hình học máy: xác suất giá tăng sau {horizon} phiên")
    with st.spinner("Đang huấn luyện mô hình…"):
        ml = run_ml(sym, horizon, str(d.index[-1].date()), d)
    if not ml["ok"]:
        st.warning(ml["msg"])
    else:
        m = st.columns(4)
        m[0].metric("Xác suất TĂNG", f"{ml['p_up']:.0%}")
        m[1].metric("Độ chính xác kiểm định", f"{ml['acc']:.1%}")
        m[2].metric("Mức đoán ngây thơ", f"{ml['baseline']:.1%}",
                    help="Độ chính xác nếu luôn đoán theo chiều phổ biến hơn. Mô hình chỉ có giá trị nếu vượt mức này.")
        edge = ml["acc"] - ml["baseline"]
        m[3].metric("Lợi thế mô hình", f"{edge:+.1%}")
        if edge < 0.02:
            st.warning("⚠️ Mô hình **không vượt trội** so với đoán ngẫu nhiên trên dữ liệu kiểm định → không nên dựa vào xác suất này.")
        else:
            st.success("Mô hình có lợi thế nhỏ trên dữ liệu kiểm định, nhưng vẫn nên kết hợp với phân tích cơ bản.")
        st.caption(f"Hồi quy logistic trên {ml['n']} phiên với 19 đặc trưng kỹ thuật, kiểm định walk-forward 5 lần. "
                   "Trọng số các đặc trưng ảnh hưởng nhất (dương = nghiêng về tăng, âm = nghiêng về giảm):")
        st.bar_chart(ml["importance"])

# ================================================================== 4. Định giá
with tabs[4]:
    pe_h = safe(load_ratio_hist, sym, "PRICE_TO_EARNINGS", default=pd.Series(dtype=float))
    pb_h = safe(load_ratio_hist, sym, "PRICE_TO_BOOK", default=pd.Series(dtype=float))
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Chỉ số cơ bản")
        rows = []
        for code, name in D.RATIO_CODES.items():
            val = r.get(code)
            if val is None:
                continue
            if code in ("ROAE_TR_AVG5Q", "ROAA_TR_AVG5Q", "DIVIDEND_YIELD"):
                s = pct(val)
            elif code in ("MARKETCAP",):
                s = fmt_big(val)
            elif code in ("PRICE_TO_EARNINGS", "PRICE_TO_BOOK", "PRICE_TO_SALES", "BETA"):
                s = f"{val:.2f}"
            else:
                s = f"{val:,.0f}"
            rows.append({"Chỉ số": name, "Giá trị": s})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=530)
    with right:
        st.subheader("Giá trị hợp lý ước tính")
        val = A.valuation(price, r, pe_h, pb_h, growth, discount)
        if val.empty:
            st.warning("Không đủ dữ liệu (EPS âm hoặc thiếu) để định giá.")
        else:
            fair = val["Giá trị (nghìn đ)"].mean()
            mos = fair / price - 1
            st.metric("Giá trị hợp lý bình quân", f"{fair:,.2f} nghìn đ", f"{mos:+.1%} so với giá hiện tại")
            st.dataframe(val.style.format({"Giá trị (nghìn đ)": "{:,.2f}", "Chênh lệch vs giá": "{:+.1%}"}),
                         hide_index=True, use_container_width=True)
            fig = go.Figure(go.Bar(x=val["Giá trị (nghìn đ)"], y=val["Phương pháp"], orientation="h",
                                   marker_color=np.where(val["Giá trị (nghìn đ)"] > price, "#16a34a", "#dc2626")))
            fig.add_vline(x=price, line=dict(color="#0f172a", dash="dash"), annotation_text=f"Giá {price:,.2f}")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Điều chỉnh giả định tăng trưởng và lãi suất chiết khấu ở thanh bên trái. "
                       "Lưu ý: P/E, P/B trung vị lấy từ ~3 năm gần nhất — nếu triển vọng doanh nghiệp đã thay đổi "
                       "(thị trường định giá lại), mức trung vị cũ có thể không còn phù hợp.")

    for title, s in (("P/E lịch sử", pe_h), ("P/B lịch sử", pb_h)):
        s = s[(s > 0) & (s < 100)] if s is not None and len(s) else s
        if s is None or not len(s):
            continue
        mu, sd = s.mean(), s.std()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.index, y=s, name=title, line=dict(color="#3b82f6")))
        for lvl, nm, dash in ((mu, "TB", "solid"), (mu + sd, "+1σ", "dot"), (mu - sd, "-1σ", "dot")):
            fig.add_hline(y=lvl, line=dict(color="#94a3b8", dash=dash), annotation_text=f"{nm} {lvl:.2f}")
        pctile = (s < s.iloc[-1]).mean()
        fig.update_layout(title=f"{title} — hiện tại {s.iloc[-1]:.2f}, rẻ hơn {1 - pctile:.0%} lịch sử 3 năm",
                          height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

# ================================================================== 5. BCTC
with tabs[5]:
    yearly = st.radio("Kỳ báo cáo", ["Quý", "Năm"], horizontal=True) == "Năm"
    inc = safe(load_income, sym, yearly, default=pd.DataFrame())
    if inc is None or inc.empty:
        st.warning("Không lấy được báo cáo tài chính.")
    else:
        def pick(df, *keys):
            for k in keys:
                m = [i for i in df.index if i.lower().startswith(k.lower())]
                if m:
                    return df.loc[m[0]]
            return None

        rev = pick(inc, "Doanh thu thuần", "Tổng thu nhập hoạt động", "Thu nhập lãi thuần", "Cộng doanh thu")
        np_ = pick(inc, "Lợi nhuận sau thuế của Công ty mẹ", "Lợi nhuận sau thuế của cổ đông",
                   "Lợi nhuận sau thuế thu nhập doanh nghiệp", "Lợi nhuận kế toán sau thuế")
        if rev is not None and np_ is not None:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=rev.index, y=rev / 1e9, name="Doanh thu (tỷ đ)", marker_color="#93c5fd"))
            fig.add_trace(go.Bar(x=np_.index, y=np_ / 1e9, name="LNST cổ đông mẹ (tỷ đ)", marker_color="#2563eb"))
            margin = (np_ / rev).replace([np.inf, -np.inf], np.nan)
            fig.add_trace(go.Scatter(x=margin.index, y=margin * 100, name="Biên LN ròng (%)",
                                     line=dict(color="#f59e0b")), secondary_y=True)
            fig.update_layout(height=380, barmode="group", margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True)
            if len(np_) >= 5 and not yearly:
                yoy = np_.iloc[-1] / np_.iloc[-5] - 1 if np_.iloc[-5] else np.nan
                ryoy = rev.iloc[-1] / rev.iloc[-5] - 1 if rev.iloc[-5] else np.nan
                st.write(f"Quý gần nhất so với cùng kỳ: Doanh thu **{ryoy:+.1%}**, LNST **{yoy:+.1%}**")
        st.markdown("**Kết quả kinh doanh (tỷ đồng)**")
        st.dataframe((inc / 1e9).style.format("{:,.1f}", na_rep="–"), use_container_width=True, height=500)
        bs = safe(load_balance, sym, yearly, default=pd.DataFrame())
        if bs is not None and not bs.empty:
            with st.expander("Bảng cân đối kế toán (tỷ đồng)"):
                st.dataframe((bs / 1e9).style.format("{:,.1f}", na_rep="–"), use_container_width=True, height=600)

# ================================================================== 6. Tin tức
with tabs[6]:
    items, news_at = safe(load_news, sym, info.get("shortName", ""), bucket(10, 30), default=([], None))
    if not items:
        st.warning("Không tải được tin tức.")
    for it in items:
        when = it["date"].astimezone(VN_TZ).strftime("%d/%m/%Y %H:%M") if it["date"] else ""
        title = it["title"].rsplit(" - ", 1)[0]
        st.markdown(f"**[{title}]({it['link']})**  \n<span style='opacity:.65;font-size:13px'>{it['source']} · {when}</span>",
                    unsafe_allow_html=True)
    if news_at:
        st.caption(f"Nguồn: Google News, lấy lúc {news_at:%H:%M %d/%m/%Y}")

# ================================================================== 7. Giải thích
with tabs[7]:
    G.render(sym, price, r, last)

if st.session_state.get("errors"):
    with st.sidebar.expander("⚠️ Một số dữ liệu không tải được"):
        for e in st.session_state["errors"]:
            st.caption(e)
