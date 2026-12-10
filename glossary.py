"""Trang giải thích ý nghĩa các chỉ số, kèm ví dụ bằng số liệu thật của mã đang xem."""
from __future__ import annotations

import unicodedata

import pandas as pd
import streamlit as st


def _n(x, f="{:,.2f}"):
    return "–" if x is None or (isinstance(x, float) and pd.isna(x)) else f.format(x)


def _strip(s: str) -> str:
    """Bỏ dấu tiếng Việt để tìm kiếm không phân biệt dấu."""
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


# Mỗi mục: (nhóm, tên, tóm tắt 1 dòng, nội dung chi tiết, hàm tạo ví dụ từ dữ liệu thật)
def _entries(sym: str, price: float, r: dict, last: pd.Series):
    pe, pb, ps = r.get("PRICE_TO_EARNINGS"), r.get("PRICE_TO_BOOK"), r.get("PRICE_TO_SALES")
    eps, bvps = r.get("EPS_TR"), r.get("BVPS_CR")
    roe, roa = r.get("ROAE_TR_AVG5Q"), r.get("ROAA_TR_AVG5Q")
    dy, beta, mc = r.get("DIVIDEND_YIELD"), r.get("BETA"), r.get("MARKETCAP")
    hi52, lo52 = r.get("PRICE_HIGHEST_CR_52W"), r.get("PRICE_LOWEST_CR_52W")

    V = "💰 Định giá & cơ bản"
    T = "📈 Phân tích kỹ thuật"
    F = "🔮 Dự báo & định giá trong ứng dụng"
    B = "📑 Báo cáo tài chính"

    return [
        # ------------------------------------------------------------ Cơ bản
        (V, "EPS — Lợi nhuận trên mỗi cổ phiếu",
         "Mỗi cổ phiếu \"làm ra\" bao nhiêu đồng lợi nhuận trong 12 tháng gần nhất.",
         """**Công thức:** EPS = Lợi nhuận sau thuế của cổ đông công ty mẹ (4 quý gần nhất) ÷ Số cổ phiếu lưu hành

- EPS **tăng đều qua các năm** là dấu hiệu doanh nghiệp đang lớn lên.
- EPS là nền tảng để tính P/E. Một mình EPS không nói lên cổ phiếu rẻ hay đắt.
- Cẩn thận khi EPS tăng đột biến do lợi nhuận bất thường (bán tài sản, hoàn nhập dự phòng) — xem tab Báo cáo tài chính.""",
         f"{sym}: EPS 4 quý = **{_n(eps, '{:,.0f}')} đ**/cổ phiếu." if eps else None),

        (V, "P/E — Giá trên lợi nhuận",
         "Nhà đầu tư đang trả bao nhiêu đồng cho 1 đồng lợi nhuận hằng năm.",
         """**Công thức:** P/E = Giá cổ phiếu ÷ EPS

- Có thể hiểu: *nếu lợi nhuận giữ nguyên, mất khoảng P/E năm để "hoàn vốn" bằng lợi nhuận.*
- **P/E thấp** → có thể rẻ, *hoặc* thị trường lo lợi nhuận sẽ giảm.
- **P/E cao** → có thể đắt, *hoặc* thị trường kỳ vọng tăng trưởng mạnh.
- Chỉ nên **so sánh P/E giữa các công ty cùng ngành** hoặc với P/E lịch sử của chính nó (xem biểu đồ P/E ở tab Định giá).
- Mặt bằng thị trường Việt Nam thường dao động quanh P/E 10–16.
- P/E vô nghĩa khi doanh nghiệp lỗ (EPS âm).""",
         (f"{sym}: P/E = {_n(pe)} → trả {_n(pe)} đồng cho mỗi đồng lợi nhuận/năm, "
          f"tương đương lợi suất lợi nhuận (1/P/E) ≈ **{1 / pe:.1%}/năm**.") if pe else None),

        (V, "BVPS — Giá trị sổ sách mỗi cổ phiếu",
         "Phần vốn chủ sở hữu (tài sản trừ nợ) tính cho mỗi cổ phiếu.",
         """**Công thức:** BVPS = Vốn chủ sở hữu ÷ Số cổ phiếu lưu hành

- Về lý thuyết, nếu công ty bán hết tài sản, trả hết nợ thì mỗi cổ phiếu nhận được khoảng BVPS.
- Giá trị sổ sách dựa trên số liệu kế toán, có thể khác giá trị thực (ví dụ đất đai ghi giá gốc từ lâu).""",
         f"{sym}: BVPS = **{_n(bvps, '{:,.0f}')} đ**, giá thị trường = {price * 1000:,.0f} đ." if bvps else None),

        (V, "P/B — Giá trên giá trị sổ sách",
         "Giá cổ phiếu gấp bao nhiêu lần giá trị sổ sách.",
         """**Công thức:** P/B = Giá cổ phiếu ÷ BVPS

- **P/B < 1**: mua cổ phiếu thấp hơn giá trị sổ sách — có thể là cơ hội, *hoặc* thị trường nghi ngờ chất lượng tài sản.
- **P/B cao**: chấp nhận được nếu doanh nghiệp có ROE cao (tạo ra nhiều lợi nhuận từ vốn).
- P/B đặc biệt quan trọng với **ngân hàng, chứng khoán, bảo hiểm, bất động sản** — các ngành mà tài sản là cốt lõi.
- Mối liên hệ: **P/B = P/E × ROE**. ROE càng cao, P/B hợp lý càng cao.""",
         f"{sym}: P/B = {_n(pb)} → giá gấp {_n(pb)} lần giá trị sổ sách." if pb else None),

        (V, "P/S — Giá trên doanh thu",
         "Giá cổ phiếu so với doanh thu mỗi cổ phiếu.",
         """**Công thức:** P/S = Vốn hóa ÷ Doanh thu 12 tháng

- Hữu ích khi doanh nghiệp **đang lỗ hoặc lợi nhuận biến động** (khi đó P/E không dùng được).
- Doanh nghiệp biên lợi nhuận thấp (bán lẻ, phân phối) thường có P/S thấp; phần mềm, dược thường cao.""",
         f"{sym}: P/S = {_n(ps)}." if ps else None),

        (V, "ROE — Tỷ suất lợi nhuận trên vốn chủ sở hữu",
         "Mỗi 100 đồng vốn cổ đông bỏ vào tạo ra bao nhiêu đồng lợi nhuận/năm.",
         """**Công thức:** ROE = Lợi nhuận sau thuế ÷ Vốn chủ sở hữu bình quân

- Là thước đo **hiệu quả sử dụng vốn** quan trọng nhất với cổ đông.
- **ROE > 15%** thường được xem là tốt; **> 20%** là rất tốt nếu duy trì được nhiều năm.
- ROE cao nhờ **vay nợ nhiều** thì rủi ro hơn ROE cao nhờ kinh doanh giỏi → so sánh với ROA.
- Trong ứng dụng: ROE trung bình 5 quý gần nhất.""",
         f"{sym}: ROE = **{roe:.1%}** → mỗi 100 đồng vốn chủ tạo ra khoảng {roe * 100:.1f} đồng lợi nhuận/năm." if roe else None),

        (V, "ROA — Tỷ suất lợi nhuận trên tổng tài sản",
         "Mỗi 100 đồng tài sản (cả vốn chủ lẫn vốn vay) tạo ra bao nhiêu lợi nhuận.",
         """**Công thức:** ROA = Lợi nhuận sau thuế ÷ Tổng tài sản bình quân

- Cho biết hiệu quả khai thác **toàn bộ** tài sản, không bị "thổi phồng" bởi đòn bẩy nợ.
- Ngân hàng có ROA thấp (~1–2%) là bình thường vì tài sản rất lớn so với vốn chủ.
- **ROE ÷ ROA ≈ mức đòn bẩy** (tài sản gấp bao nhiêu lần vốn chủ).""",
         (f"{sym}: ROA = **{roa:.1%}**; ROE/ROA ≈ {roe / roa:.1f} lần → tài sản gấp khoảng {roe / roa:.1f} lần vốn chủ."
          if roa and roe else None)),

        (V, "Tỷ suất cổ tức",
         "Tiền cổ tức nhận được mỗi năm so với giá cổ phiếu.",
         """**Công thức:** Tỷ suất cổ tức = Cổ tức tiền mặt/cổ phiếu trong năm ÷ Giá cổ phiếu

- Giống "lãi suất" bạn nhận được khi nắm giữ cổ phiếu. So sánh với lãi tiết kiệm ngân hàng.
- Cổ tức ổn định nhiều năm là dấu hiệu dòng tiền tốt.
- Tỷ suất cổ tức **quá cao bất thường** có thể do giá cổ phiếu đã giảm mạnh — cần xem lý do.
- Lưu ý: ở Việt Nam, cổ tức bằng cổ phiếu **không** được tính vào chỉ số này.""",
         f"{sym}: tỷ suất cổ tức = **{dy:.2%}**/năm." if dy else None),

        (V, "Beta — Độ nhạy với thị trường",
         "Cổ phiếu dao động mạnh hay yếu hơn VN-Index.",
         """- **Beta = 1**: biến động tương đương thị trường.
- **Beta > 1**: biến động mạnh hơn (VD beta 1,5: VN-Index tăng 10% thì cổ phiếu có xu hướng tăng ~15%, giảm cũng vậy). Thường gặp ở chứng khoán, bất động sản, thép.
- **Beta < 1**: phòng thủ hơn (điện, nước, tiêu dùng thiết yếu).
- Beta đo **rủi ro biến động**, không đo chất lượng doanh nghiệp.""",
         f"{sym}: Beta = {_n(beta)} → {'biến động mạnh hơn' if beta and beta > 1 else 'biến động nhẹ hơn'} thị trường." if beta else None),

        (V, "Vốn hóa thị trường",
         "Tổng giá trị thị trường của doanh nghiệp = Giá × Số cổ phiếu lưu hành.",
         """- **Vốn hóa lớn** (> 10.000 tỷ, nhóm VN30): thanh khoản cao, ổn định hơn, được quỹ ngoại quan tâm.
- **Vốn hóa vừa và nhỏ** (midcap, penny): tiềm năng tăng trưởng cao hơn nhưng rủi ro và biến động lớn, dễ bị đầu cơ.""",
         f"{sym}: vốn hóa ≈ **{mc / 1e9:,.0f} tỷ đồng**." if mc else None),

        (V, "Cao nhất / thấp nhất 52 tuần",
         "Vùng giá dao động trong 1 năm qua.",
         """- Cho biết giá hiện tại đang ở gần đỉnh hay đáy của năm.
- Gần đỉnh 52 tuần: xu hướng mạnh nhưng có thể đã tăng nhiều. Gần đáy: có thể rẻ, hoặc đang trong xu hướng giảm.""",
         (f"{sym}: thấp {lo52:,.0f} đ – cao {hi52:,.0f} đ; giá hiện tại nằm ở "
          f"**{(price * 1000 - lo52) / (hi52 - lo52):.0%}** của biên độ này." if hi52 and lo52 and hi52 > lo52 else None)),

        # ------------------------------------------------------------ Kỹ thuật
        (T, "SMA — Đường trung bình động",
         "Giá đóng cửa trung bình của N phiên gần nhất, giúp nhìn rõ xu hướng.",
         """- **SMA20** ≈ 1 tháng (xu hướng ngắn hạn), **SMA50** ≈ 1 quý (trung hạn), **SMA200** ≈ 1 năm (dài hạn).
- Giá **trên** đường MA → xu hướng tăng; **dưới** → xu hướng giảm.
- Đường MA thường đóng vai trò **hỗ trợ** (khi giá ở trên) hoặc **kháng cự** (khi giá ở dưới).
- **Golden cross**: SMA50 cắt lên SMA200 — tín hiệu xu hướng dài hạn chuyển tăng.
- **Death cross**: SMA50 cắt xuống SMA200 — tín hiệu xu hướng dài hạn chuyển giảm.""",
         (f"{sym}: giá {price:,.2f} · SMA20 {last['SMA20']:,.2f} · SMA50 {last['SMA50']:,.2f} · SMA200 {last['SMA200']:,.2f} (nghìn đ)."
          if pd.notna(last.get("SMA200")) else None)),

        (T, "RSI — Chỉ số sức mạnh tương đối",
         "Đo tốc độ tăng/giảm giá trong 14 phiên, thang 0–100.",
         """- **RSI > 70**: *quá mua* — tăng quá nhanh, có thể điều chỉnh.
- **RSI < 30**: *quá bán* — giảm quá mạnh, có thể hồi phục.
- **Trên 50**: động lượng tăng chiếm ưu thế; **dưới 50**: động lượng giảm.
- Trong xu hướng tăng mạnh, RSI có thể ở trên 70 rất lâu — đừng bán chỉ vì RSI cao.
- **Phân kỳ**: giá tạo đỉnh mới nhưng RSI không → động lượng suy yếu.""",
         f"{sym}: RSI = **{last['RSI']:.1f}**."),

        (T, "MACD",
         "Hiệu số giữa EMA12 và EMA26, đo động lượng và điểm đảo chiều xu hướng.",
         """- **Đường MACD** = EMA12 − EMA26. **Đường Signal** = EMA9 của MACD. **Histogram** = MACD − Signal.
- MACD **cắt lên** Signal → tín hiệu mua; **cắt xuống** → tín hiệu bán.
- Histogram dương và tăng dần → động lượng tăng mạnh lên.
- MACD trên 0 → xu hướng trung hạn tăng.
- MACD là chỉ báo *trễ*, tín hiệu thường đến sau khi giá đã chạy một đoạn.""",
         f"{sym}: MACD = {last['MACD']:.2f}, Signal = {last['MACD_signal']:.2f}, Histogram = {last['MACD_hist']:+.2f}."),

        (T, "Bollinger Bands — Dải Bollinger",
         "Dải bao quanh SMA20, rộng ±2 độ lệch chuẩn — đo mức biến động.",
         """- Khoảng 95% thời gian giá nằm trong dải.
- Giá chạm **dải trên** → tương đối cao (quá mua); chạm **dải dưới** → tương đối thấp (quá bán).
- **Dải co hẹp** (squeeze) → thị trường tích lũy, thường sắp có biến động mạnh.
- Trong xu hướng mạnh, giá có thể "bám" dải trên/dưới nhiều phiên.""",
         f"{sym}: dải dưới {last['BB_low']:,.2f} – giữa {last['BB_mid']:,.2f} – trên {last['BB_up']:,.2f}."),

        (T, "Stochastic (%K, %D)",
         "Vị trí giá đóng cửa trong biên độ cao–thấp 14 phiên, thang 0–100.",
         """- **> 80**: quá mua; **< 20**: quá bán.
- %K cắt lên %D trong vùng quá bán → tín hiệu mua; cắt xuống trong vùng quá mua → tín hiệu bán.
- Nhạy hơn RSI, nhiều tín hiệu nhiễu hơn — hợp cho giao dịch ngắn hạn.""",
         f"{sym}: %K = {last['STOCH_K']:.1f}, %D = {last['STOCH_D']:.1f}."),

        (T, "ADX, +DI, −DI — Sức mạnh xu hướng",
         "ADX cho biết xu hướng mạnh hay yếu; +DI/−DI cho biết hướng.",
         """- **ADX < 20**: thị trường đi ngang, không có xu hướng rõ.
- **ADX > 25**: có xu hướng mạnh. **ADX > 40**: rất mạnh.
- **+DI > −DI**: xu hướng tăng; **−DI > +DI**: xu hướng giảm.
- ADX chỉ đo *độ mạnh*, không đo *hướng*.""",
         f"{sym}: ADX = {last['ADX']:.1f}, +DI = {last['+DI']:.1f}, −DI = {last['-DI']:.1f}."),

        (T, "MFI — Chỉ số dòng tiền",
         "Giống RSI nhưng có tính cả khối lượng — đo áp lực mua/bán của dòng tiền.",
         """- **MFI > 80**: dòng tiền vào quá mạnh, có thể quá mua.
- **MFI < 20**: dòng tiền rút ra mạnh, có thể quá bán.
- Giá tăng nhưng MFI giảm → dòng tiền không xác nhận đà tăng.""",
         f"{sym}: MFI = {last['MFI']:.1f}."),

        (T, "OBV — Khối lượng cân bằng",
         "Cộng dồn khối lượng phiên tăng, trừ khối lượng phiên giảm.",
         """- OBV **tăng** → tiền đang tích lũy vào cổ phiếu (bên mua chủ động).
- OBV **giảm** → tiền đang rút ra (phân phối).
- OBV tăng trước khi giá tăng có thể là dấu hiệu "cá mập" gom hàng.""",
         None),

        (T, "ATR — Biên độ dao động trung bình",
         "Mức dao động giá trung bình mỗi phiên (14 phiên).",
         """- Dùng để **đặt điểm cắt lỗ** hợp lý: thường cách giá mua 1,5–2 lần ATR để tránh bị "quét".
- ATR tăng → thị trường biến động mạnh hơn, rủi ro cao hơn.""",
         f"{sym}: ATR = {last['ATR']:,.2f} nghìn đ (~{last['ATR'] / price:.1%} giá mỗi phiên)."),

        (T, "Khối lượng giao dịch & KL trung bình 20 phiên",
         "Số cổ phiếu được mua bán — xác nhận sức mạnh của biến động giá.",
         """- Giá tăng **kèm khối lượng lớn** → xu hướng tăng đáng tin hơn.
- Giá tăng nhưng khối lượng thấp → thiếu lực mua, dễ đảo chiều.
- Khối lượng **đột biến** (> 1,5 lần TB20) thường báo hiệu sự kiện hoặc thay đổi xu hướng.
- Lưu ý: trong phiên, khối lượng hôm nay chưa hoàn tất nên thường thấp hơn trung bình.""",
         f"{sym}: KL phiên gần nhất = {last['volume']:,.0f}, TB20 = {last['VOL20']:,.0f}."),

        (T, "Hỗ trợ / Kháng cự",
         "Các vùng giá mà trước đây giá thường bật lên (hỗ trợ) hoặc bị chặn lại (kháng cự).",
         """- **Hỗ trợ**: vùng giá dưới, nơi lực mua thường xuất hiện.
- **Kháng cự**: vùng giá trên, nơi lực bán thường xuất hiện.
- Khi giá **phá vỡ** kháng cự với khối lượng lớn, kháng cự cũ thường trở thành hỗ trợ mới (và ngược lại).
- Ứng dụng tự tìm các đỉnh/đáy cục bộ trong 120 phiên gần nhất.""",
         None),

        (T, "Điểm tổng hợp tín hiệu",
         "Trung bình điểm của 12 chỉ báo: +1 tích cực, −1 tiêu cực, 0 trung lập.",
         """- **≥ +0,5**: Tích cực mạnh · **+0,2 → +0,5**: Tích cực · **−0,2 → +0,2**: Trung lập · **−0,5 → −0,2**: Tiêu cực · **≤ −0,5**: Tiêu cực mạnh.
- Đây là bức tranh **kỹ thuật ngắn–trung hạn**, không phản ánh giá trị doanh nghiệp.
- Các chỉ báo kỹ thuật có thể cho tín hiệu sai, nhất là khi thị trường đi ngang.""",
         None),

        # ------------------------------------------------------------ Dự báo & định giá
        (F, "Mô phỏng Monte Carlo",
         "Tạo 5.000 kịch bản giá tương lai bằng cách lấy ngẫu nhiên các mức tăng/giảm trong 1 năm qua.",
         """- **Trung vị**: kịch bản ở giữa (một nửa kịch bản cao hơn, một nửa thấp hơn).
- **Vùng 50%**: một nửa số kịch bản rơi vào vùng này. **Vùng 90%**: 9/10 kịch bản rơi vào đây.
- **Xác suất tăng**: tỷ lệ kịch bản có giá cuối cao hơn giá hiện tại.
- Giả định quan trọng: **tương lai giống 1 năm qua**. Nếu năm qua giảm mạnh, mô phỏng sẽ nghiêng về giảm.
- Dùng tốt nhất để **ước lượng rủi ro** (giá có thể xuống đến đâu), không phải để đoán hướng.""",
         None),

        (F, "Ngoại suy xu hướng",
         "Kéo dài đường xu hướng (hồi quy) của 60 phiên gần nhất ra tương lai.",
         """- Cho biết: *nếu xu hướng gần đây tiếp diễn y hệt*, giá sẽ ở đâu.
- Xu hướng hiếm khi kéo dài mãi — chỉ nên xem như một kịch bản tham khảo.""",
         None),

        (F, "Mô hình học máy & độ chính xác kiểm định",
         "Hồi quy logistic học từ 19 đặc trưng kỹ thuật để ước tính xác suất giá tăng sau N phiên.",
         """- **Độ chính xác kiểm định**: mô hình được huấn luyện trên quá khứ rồi thử đoán giai đoạn sau đó (chưa từng thấy) — tỷ lệ đoán đúng.
- **Mức đoán ngây thơ**: độ chính xác nếu luôn đoán theo chiều xảy ra nhiều hơn (luôn đoán "tăng" hoặc luôn đoán "giảm").
- **Lợi thế mô hình** = Độ chính xác − Mức đoán ngây thơ. **Chỉ khi lợi thế dương rõ ràng** thì xác suất của mô hình mới đáng tham khảo.
- Với đa số cổ phiếu, lợi thế này gần 0 hoặc âm — điều bình thường vì giá cổ phiếu rất khó dự đoán từ dữ liệu quá khứ.""",
         None),

        (F, "Giá trị hợp lý theo P/E, P/B lịch sử",
         "Giả định cổ phiếu sẽ quay về mức định giá trung vị của chính nó trong ~3 năm.",
         """- **Theo P/E**: EPS hiện tại × P/E trung vị lịch sử.
- **Theo P/B**: BVPS hiện tại × P/B trung vị lịch sử.
- Hợp lý khi doanh nghiệp **không thay đổi bản chất**. Nếu triển vọng đã xấu đi (hoặc tốt lên), thị trường có thể đã định giá lại và mức cũ không còn phù hợp.""",
         None),

        (F, "Graham Number",
         "Công thức của Benjamin Graham — cha đẻ đầu tư giá trị.",
         """**Công thức:** √(22,5 × EPS × BVPS)

- Số 22,5 = P/E tối đa 15 × P/B tối đa 1,5 mà Graham chấp nhận.
- Là mức giá **thận trọng**, phù hợp doanh nghiệp ổn định. Thường thấp hơn giá thị trường với doanh nghiệp tăng trưởng cao.""",
         (f"{sym}: √(22,5 × {eps:,.0f} × {bvps:,.0f}) ≈ **{(22.5 * eps * bvps) ** 0.5 / 1000:,.2f} nghìn đ**."
          if eps and bvps and eps > 0 and bvps > 0 else None)),

        (F, "Chiết khấu EPS (DCF đơn giản) & biên an toàn",
         "Giá trị hiện tại của lợi nhuận tương lai, quy về hôm nay theo lãi suất chiết khấu.",
         """- Dự phóng EPS tăng **g%/năm** trong 5 năm, cộng giá trị cuối kỳ (EPS năm 5 × P/E), rồi chiết khấu về hiện tại với lãi suất **r**.
- **Lãi suất chiết khấu** = mức lợi nhuận bạn đòi hỏi (thường 12–15% ở Việt Nam, cao hơn lãi tiết kiệm để bù rủi ro).
- Kết quả **rất nhạy** với giả định — thử thay đổi thanh trượt ở bên trái để thấy.
- **Biên an toàn**: chênh lệch giữa giá trị hợp lý và giá thị trường. Nhà đầu tư giá trị thường chờ biên an toàn ≥ 20–30% mới mua.""",
         None),

        # ------------------------------------------------------------ BCTC
        (B, "Doanh thu thuần",
         "Tổng tiền bán hàng/dịch vụ sau khi trừ chiết khấu, hàng bán bị trả lại.",
         """- Tăng trưởng doanh thu cho biết doanh nghiệp có **mở rộng được thị phần, thị trường** hay không.
- Với ngân hàng, tương đương là **Thu nhập lãi thuần** và **Tổng thu nhập hoạt động**.""",
         None),

        (B, "LNST cổ đông công ty mẹ",
         "Lợi nhuận cuối cùng thuộc về cổ đông của công ty niêm yết (đã trừ thuế và phần của cổ đông thiểu số).",
         """- Đây là con số dùng để tính EPS và P/E.
- So sánh **cùng kỳ năm trước** (YoY) để loại bỏ yếu tố mùa vụ — ví dụ quý 4/2026 so với quý 4/2025.""",
         None),

        (B, "Biên lợi nhuận ròng",
         "LNST ÷ Doanh thu — mỗi 100 đồng doanh thu giữ lại được bao nhiêu đồng lãi.",
         """- Biên **ổn định hoặc mở rộng** → doanh nghiệp kiểm soát chi phí tốt, có lợi thế cạnh tranh.
- Biên **thu hẹp** → chi phí đầu vào tăng hoặc cạnh tranh gay gắt.
- Chỉ so sánh trong cùng ngành (bán lẻ ~2–5%, phần mềm 10–20%, ngân hàng tính khác).""",
         None),

        (B, "Bảng cân đối kế toán",
         "Ảnh chụp tài sản, nợ và vốn chủ sở hữu tại một thời điểm.",
         """- **Tài sản = Nợ phải trả + Vốn chủ sở hữu.**
- Chú ý: **nợ vay** so với vốn chủ (đòn bẩy), **tiền mặt** (khả năng chống chịu), **hàng tồn kho** và **khoản phải thu** tăng nhanh hơn doanh thu (dấu hiệu khó bán hàng hoặc khó thu tiền).""",
         None),
    ]


def render(sym: str, price: float, r: dict, last: pd.Series) -> None:
    st.subheader("📖 Giải thích các chỉ số")
    st.caption(f"Mỗi mục có ví dụ bằng số liệu **thật** của {sym} hiện tại (dòng 👉). Gõ để tìm nhanh, có thể gõ không dấu.")
    q = st.text_input("Tìm chỉ số", placeholder="VD: P/E, ROE, RSI, quá mua, co tuc…", label_visibility="collapsed")

    entries = _entries(sym, price, r, last)
    if q:
        qs = _strip(q)
        entries = [e for e in entries if qs in _strip(" ".join(x for x in e[:4] if x))]
        if not entries:
            st.info("Không tìm thấy chỉ số phù hợp.")

    # Bảng đọc nhanh
    if not q:
        with st.container(border=True):
            st.markdown("**⚡ Đọc nhanh các chỉ số định giá**")
            st.dataframe(pd.DataFrame([
                ("P/E", "Giá ÷ Lợi nhuận/cp", "Rẻ hơn (hoặc bị lo ngại)", "Đắt hơn (hoặc kỳ vọng tăng trưởng)", "So với cùng ngành & lịch sử"),
                ("P/B", "Giá ÷ Giá trị sổ sách/cp", "Rẻ so với tài sản", "Thị trường trả thêm cho khả năng sinh lời", "Ngân hàng, BĐS, chứng khoán"),
                ("ROE", "LN ÷ Vốn chủ", "Dùng vốn kém hiệu quả", "Dùng vốn hiệu quả (tốt)", "> 15% là tốt"),
                ("ROA", "LN ÷ Tổng tài sản", "Tài sản sinh lời kém", "Tài sản sinh lời tốt", "Ngân hàng ~1–2% là bình thường"),
                ("Cổ tức", "Cổ tức ÷ Giá", "Ít tiền mặt trả về", "Nhiều tiền mặt trả về", "So với lãi tiết kiệm"),
                ("Beta", "Độ nhạy với VN-Index", "Phòng thủ, ít biến động", "Biến động mạnh", "1 = như thị trường"),
                ("RSI", "Động lượng 14 phiên", "< 30: quá bán", "> 70: quá mua", "Ngưỡng 30 / 70"),
            ], columns=["Chỉ số", "Là gì", "Thấp nghĩa là", "Cao nghĩa là", "Ngưỡng / so sánh"]),
                hide_index=True, use_container_width=True)

    group = None
    for g, name, short, body, example in entries:
        if g != group:
            st.markdown(f"### {g}")
            group = g
        with st.expander(f"**{name}** — {short}", expanded=bool(q)):
            st.markdown(body)
            if example:
                st.success("👉 " + example)

    st.divider()
    st.caption("Không có chỉ số nào đủ để ra quyết định một mình. Hãy kết hợp định giá (rẻ/đắt), chất lượng doanh nghiệp "
               "(ROE, tăng trưởng, nợ) và kỹ thuật (thời điểm), đồng thời quản lý rủi ro. Nội dung chỉ mang tính giáo dục, "
               "không phải khuyến nghị đầu tư.")
