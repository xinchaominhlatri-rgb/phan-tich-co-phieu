# Công cụ phân tích cổ phiếu Việt Nam

🌐 **Dùng trực tuyến:** https://phan-tich-co-phieu-vn.streamlit.app

Nhập mã chứng khoán (FPT, HPG, ACB, VCB, MWG…) → ứng dụng hiển thị:

| Tab | Nội dung |
|---|---|
| 📊 Biểu đồ | Nến, SMA20/50/200, Bollinger, hỗ trợ/kháng cự tự động, khối lượng, RSI, MACD, hiệu suất so với VN-Index |
| ⛰️ Đỉnh đáy & cấu trúc | Tự đánh dấu Swing High/Low chính theo bộ tiêu chí cố định (số nến trái/phải, chỉ nến đã xác nhận, biên độ tối thiểu theo ATR), gắn nhãn HH/HL/LH/LL, kết luận cấu trúc *Tăng / Giảm / Chưa rõ* kèm lý do và điểm vô hiệu |
| 🚦 Tín hiệu kỹ thuật | 12 chỉ báo (MA, RSI, MACD, Stochastic, Bollinger, ADX, MFI, OBV, khối lượng) được chấm điểm và tổng hợp thành *Tích cực / Trung lập / Tiêu cực* |
| 🔮 Dự báo | Mô phỏng Monte Carlo (vùng giá 50% / 90%), ngoại suy xu hướng, mô hình học máy (hồi quy logistic) dự đoán xác suất tăng **kèm độ chính xác kiểm định thật** |
| 💰 Định giá & chỉ số | P/E, P/B, P/S, EPS, BVPS, ROE, ROA, cổ tức, beta…; giá trị hợp lý theo P/E & P/B lịch sử, Graham, chiết khấu EPS; biểu đồ P/E, P/B 3 năm |
| 📑 Báo cáo tài chính | Doanh thu, LNST, biên lợi nhuận 8 quý/năm; bảng KQKD và cân đối kế toán (hỗ trợ cả ngân hàng, chứng khoán, bảo hiểm) |
| 📰 Tin tức | Tin mới nhất về mã cổ phiếu từ Google News |
| 📖 Giải thích chỉ số | Ý nghĩa của P/E, P/B, ROE, RSI, MACD… kèm ví dụ bằng số liệu thật của mã đang xem; tìm kiếm được (gõ không dấu cũng được) |

## ☀️ Bản tin sáng

Chọn **Bản tin sáng** ở đầu thanh bên trái. Ứng dụng quét danh sách mã (mặc định gần rổ VN30, sửa được), chấm điểm theo:
cấu trúc đỉnh đáy, vị trí so với SMA50/200, 12 chỉ báo kỹ thuật, khoảng cách tới điểm vô hiệu và thanh khoản,
rồi chia thành 🟢 *Đáng chú ý* / 🟡 *Theo dõi* / 🔴 *Thận trọng*, kèm lý do và rủi ro cho từng mã, cùng bối cảnh VN-Index.

- Bản tin được lập một lần mỗi ngày (người mở đầu tiên trong ngày sẽ kích hoạt); trong giờ giao dịch làm mới mỗi giờ.
- Đây là **bộ lọc theo quy tắc**, không phải khuyến nghị mua bán.

## Dữ liệu luôn mới như thế nào?

Ứng dụng **không lưu dữ liệu cố định** — mỗi lần mở hoặc làm mới, nó lấy trực tiếp từ nguồn. Để tránh gọi quá nhiều, dữ liệu được giữ tạm:

| Dữ liệu | Trong giờ giao dịch (T2–T6, 9:00–11:30, 13:00–15:00) | Ngoài giờ |
|---|---|---|
| Giá, khối lượng, VN-Index | theo chu kỳ bạn chọn (1–15 phút, mặc định 5) | 60 phút |
| P/E, P/B, ROE, vốn hóa… | 15 phút | 4 giờ |
| Tin tức | 10 phút | 30 phút |
| Báo cáo tài chính, P/E lịch sử | 6 giờ (BCTC chỉ ra mỗi quý) | 6 giờ |

- **Tự động làm mới** (bật sẵn ở thanh bên trái): cứ để trang mở, nó tự tải lại theo chu kỳ — không cần bấm gì.
- **🔄 Làm mới ngay**: xóa toàn bộ dữ liệu tạm và lấy lại tức thì.
- Dòng dưới tên công ty luôn ghi **"Dữ liệu lấy lúc …"** và trạng thái phiên để bạn biết số liệu mới đến đâu.

## Cách chạy (Windows)

1. Cài **Python 3.10+** từ https://www.python.org (tích chọn *Add Python to PATH*).
2. Đặt thư mục này ở đường dẫn **ngắn**, ví dụ `C:\StockApp` (Windows lỗi khi đường dẫn quá dài).
3. Nhấp đúp **`run.bat`**. Lần đầu sẽ tự cài thư viện (~1–2 phút), sau đó trình duyệt mở `http://localhost:8501`.

Hoặc chạy thủ công:

```
pip install -r requirements.txt
streamlit run app.py
```

## Nguồn dữ liệu

- Giá: Vietcap (dự phòng: VNDirect) — cập nhật trong phiên, bộ nhớ đệm 5 phút
- Chỉ số tài chính, BCTC: VNDirect
- Tin tức: Google News RSS

Đây là các API công khai, không chính thức — nếu nhà cung cấp thay đổi, một số phần có thể ngừng hoạt động.
Nhấn **🔄 Làm mới dữ liệu** để xóa bộ nhớ đệm.

## Lưu ý quan trọng

- Các dự báo chỉ dựa trên dữ liệu giá quá khứ. Hãy xem chỉ số **"Lợi thế mô hình"** — nếu ≤ 0, mô hình không tốt hơn đoán ngẫu nhiên.
- Định giá phụ thuộc mạnh vào giả định (tăng trưởng, lãi suất chiết khấu — chỉnh ở thanh bên trái).
- Công cụ chỉ mang tính tham khảo, **không phải khuyến nghị đầu tư**.

## Cấu trúc

- `app.py` — giao diện Streamlit
- `data.py` — lấy dữ liệu từ các API
- `analysis.py` — chỉ báo kỹ thuật, chấm điểm, dự báo, định giá
- `glossary.py` — nội dung trang giải thích chỉ số
- `briefing.py` — trang Bản tin sáng (quét nhiều mã)
