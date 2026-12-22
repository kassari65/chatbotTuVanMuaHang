---
title: ShopMind VN
emoji: 🛍️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Vietnamese E-Commerce Storefront + AI Shopping Chatbot & RecSys
---

# ShopMind VN — Trợ lý AI Tư vấn Mua sắm Thông minh

**ShopMind VN** là hệ thống Chatbot AI tư vấn mua sắm TMĐT tiếng Việt hoàn chỉnh, sử dụng dữ liệu sản phẩm và đánh giá thực tế đa ngành hàng từ Tiki, tập trung giải quyết các bài toán thực chiến của sàn TMĐT:

- **Giao diện Storefront hiện đại (Shopio-inspired) + AI Copilot**: Trải nghiệm cửa hàng TMĐT đa ngành (Hero Bento, danh mục pastel, lọc màu sắc/giá trực tiếp, chấm chọn màu đổi ảnh ngay trên thẻ) tích hợp **Trợ lý AI Copilot** trượt nổi hoặc ghim song song 2 cột.
- **Quy mô dữ liệu thật**: ~850 sản phẩm đa ngành hàng (100+ món/ngành × 8 ngành), hàng nghìn biến thể màu/size và hơn 3.700 đánh giá người mua thật (1–5★).
- **Quản lý biến thể sản phẩm (Product Variants)**: Chuẩn hóa màu sắc tiếng Việt, size/dung lượng, giá riêng từng biến thể, tình trạng tồn kho và ảnh riêng theo từng màu.
- **CV Attribute Extraction (Trích xuất màu từ ảnh sản phẩm)**: Với các sản phẩm thuộc ngành hàng có màu sắc nhưng thiếu nhãn màu trong metadata, pipeline ETL tự động chạy thuật toán **Foreground-Masked CIE Lab K-Means** trên `image_url` (loại bỏ nền trắng studio & nhãn khuyến mãi ở viền, gắn trọng số Gaussian trung tâm) để suy luận màu chủ đạo kèm độ tin cậy — đồng thời gắn cờ minh bạch `color_source = "vision_extracted"`.
- **Xử lý chuẩn 3 tình huống hỏi màu sắc & chống bịa thông tin (Zero Hallucination)**:
  1. *Lọc màu ngay khi tìm kiếm* (`"Tìm tai nghe bluetooth màu trắng dưới 1 triệu"`) → Hybrid Search + lọc biến thể chính xác và hiển thị đúng ảnh/giá của màu tương ứng.
  2. *Hỏi tiếp biến thể theo ngữ cảnh* (`"Mẫu số 1 có màu hồng không?"`) → gọi `get_product_details` kiểm tra tồn kho màu đó; nếu không có, liệt kê các màu hiện có và chủ động gợi ý sản phẩm tương đương có màu khách cần.
  3. *Sản phẩm không có phân loại màu* (VD: Sách — `color_source = "none"`) → tuyệt đối không bịa màu, trả lời trung thực và gợi ý xem ảnh trực tiếp.
- **Hybrid Search (SQLite FTS5 BM25 + Semantic Vector + RRF)**: Hỗ trợ tiếng Việt có dấu & không dấu, kết hợp embedding nhẹ (ONNX `fastembed` / Gemini Embedding / TF-IDF SVD) để deploy gọn trên Free Tier.
- **Phân tích đánh giá thực tế 1–5★**: Thu thập cân bằng cả review khen (4–5★) và chê (1–3★) để tóm tắt khách quan ưu/nhược điểm.
- **Phối combo theo ngân sách & Giỏ hàng đồng bộ 2 chiều**: Tối ưu tổ hợp nhiều sản phẩm trong đúng ngân sách VNĐ và đồng bộ giỏ hàng theo đúng biến thể giữa Chat Agent và Product Card.

## Kiến trúc dự án

```text
chatbotTuVanMuaHang/
├── scripts/
│   ├── crawl_tiki.py         # Thu thập dữ liệu công khai đa ngành hàng + review 1–5★ từ Tiki
│   ├── run_etl.py            # Chuẩn hóa biến thể, CV trích xuất màu ảnh, tạo SQLite + FTS5 + Embeddings
│   └── evaluate.py           # Bộ benchmark đánh giá Hybrid Search, lọc màu/giá, 3 tình huống màu & CV
├── src/shopmind/
│   ├── config.py             # Cấu hình qua biến môi trường (.env)
│   ├── db.py                 # Schema SQLite (products, variants, reviews, products_fts, cart_items)
│   ├── text_utils.py         # Chuẩn hóa tiếng Việt không dấu, bộ từ điển 15 màu chuẩn VN
│   ├── cv_color.py           # Foreground-masked CIE Lab K-Means trích xuất màu từ ảnh sản phẩm
│   ├── embeddings.py         # Pluggable embeddings (fastembed ONNX / Gemini / TF-IDF SVD)
│   ├── search.py             # Hybrid Search (FTS5 BM25 + Cosine Vector + RRF + Hard SQL Filters)
│   ├── tools.py              # Bộ tools cho Agent (search, details, reviews, compare, combo, cart)
│   ├── agent.py              # Gemini Tool-Calling Agent + bộ nhớ ngữ cảnh + Demo Rule Fallback
│   └── app.py                # FastAPI Backend + Static Web Demo
├── static/                   # Giao diện Web Chat + Product Cards tương tác + Cart Drawer
└── tests/test_core.py        # Automated unit & integration tests (pytest)
```

## Hướng dẫn chạy nhanh

### 1. Cài đặt môi trường
```bash
uv sync --python 3.12 --extra dev
cp .env.example .env
# (Tùy chọn) Điền GEMINI_API_KEY vào .env để bật Gemini 2.5 Flash Tool-Calling Agent
# Nếu chưa có key, hệ thống vẫn chạy đầy đủ ở chế độ Demo Rule Mode.
```

### 2. Thu thập dữ liệu & Chạy ETL + CV Color Extraction
```bash
.venv/bin/python scripts/crawl_tiki.py
.venv/bin/python scripts/run_etl.py
```

### 3. Khởi chạy Web Demo
```bash
.venv/bin/uvicorn shopmind.app:app --reload --port 8000
```
Mở trình duyệt tại: http://127.0.0.1:8000

### 4. Chạy Kiểm thử & Đánh giá tự động
```bash
.venv/bin/pytest -v
.venv/bin/python scripts/evaluate.py
```
