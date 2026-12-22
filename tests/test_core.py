"""Unit and integration tests for ShopMind core modules."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from shopmind.app import app
from shopmind.cv_color import extract_dominant_color_from_bytes
from shopmind.recommender import compute_gentle_quality_adjustment
from shopmind.text_utils import (
    build_fts_query,
    extract_colors_from_text,
    format_vnd,
    normalize_color,
    strip_accents,
)


def _synth_img(obj_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    img = Image.new("RGB", (160, 160), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([36, 36, 124, 124], radius=16, fill=obj_rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_vietnamese_text_and_color_normalization() -> None:
    assert strip_accents("Tai Nghe Chống Ồn Màu Trắng Đẹp") == "tai nghe chong on mau trang dep"
    assert normalize_color("Trắng Kem") == "Be / Kem"
    assert normalize_color("Midnight Black") == "Đen"
    assert normalize_color("Xanh dương") == "Xanh dương"
    assert normalize_color("Xanh Navy") == "Xanh navy"
    assert normalize_color("Hồng Phấn") == "Hồng"
    assert format_vnd(1890000) == "1.890.000đ"
    assert "tai" in build_fts_query("Tìm tai nghe chống ồn dưới 2 triệu")
    assert "Đen" in extract_colors_from_text("Tai nghe Bluetooth Sony (Đen) chính hãng")
    # Must NOT confuse 'tìm' (search) with 'Tím' (purple) or 'đến' with 'Đen'
    assert extract_colors_from_text("tìm điện thoại từ 5 triệu trở lên") == []
    assert extract_colors_from_text("tìm tai nghe từ 300k đến 500k") == []


def test_cv_dominant_color_extraction_ignores_white_background() -> None:
    red = extract_dominant_color_from_bytes(_synth_img((205, 34, 42)))
    assert red is not None and red.color == "Đỏ"

    blue = extract_dominant_color_from_bytes(_synth_img((36, 116, 224)))
    assert blue is not None and blue.color == "Xanh dương"

    black = extract_dominant_color_from_bytes(_synth_img((24, 26, 30)))
    assert black is not None and black.color == "Đen"

    white = extract_dominant_color_from_bytes(_synth_img((246, 246, 248)))
    assert white is not None and white.color == "Trắng"


def test_gentle_quality_adjustment_calibration() -> None:
    # Rating <= 4.0★ gets a gentle penalty; > 4.0★ gets a gentle bonus; bounded strictly in [-0.075, +0.060]
    low_star = compute_gentle_quality_adjustment(rating=2.5, review_count=20, sold_count=100)
    four_star = compute_gentle_quality_adjustment(rating=4.0, review_count=20, sold_count=100)
    high_star = compute_gentle_quality_adjustment(rating=4.9, review_count=50, sold_count=100)
    assert low_star < four_star < high_star
    assert compute_gentle_quality_adjustment(rating=4.0, review_count=10, sold_count=25) < 0.0
    assert -0.075 <= compute_gentle_quality_adjustment(rating=1.0, review_count=10, sold_count=0) < 0.0
    assert 0.0 < compute_gentle_quality_adjustment(rating=5.0, review_count=500, sold_count=50000) <= 0.060

    # Low sales gets gentle penalty; high sales gets gentle bonus
    s0 = compute_gentle_quality_adjustment(rating=4.5, review_count=10, sold_count=0)
    s5 = compute_gentle_quality_adjustment(rating=4.5, review_count=10, sold_count=5)
    s25 = compute_gentle_quality_adjustment(rating=4.5, review_count=10, sold_count=25)
    s500 = compute_gentle_quality_adjustment(rating=4.5, review_count=10, sold_count=500)
    assert s0 < s5 < s25 < s500


def test_fastapi_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["catalog"]["total_products"] > 0

        # Test storefront hero & popular categories endpoint
        sf = client.get("/api/storefront")
        assert sf.status_code == 200
        sf_data = sf.json()
        assert len(sf_data["hero_slides"]) == 3
        assert len(sf_data["popular_categories"]) == 4

        # Test catalog hybrid search with price filter & pagination
        s = client.get("/api/catalog", params={"q": "tai nghe", "max_price": 2000000, "limit": 4, "offset": 0})
        assert s.status_code == 200
        s_data = s.json()
        assert len(s_data["items"]) > 0
        assert all(it["price"] <= 2000000 for it in s_data["items"])

        # Test product detail + reviews endpoint
        pid = s_data["items"][0]["product_id"]
        d = client.get(f"/api/products/{pid}")
        assert d.status_code == 200
        assert d.json()["product_id"] == pid

        # Test chat endpoint & cart sync
        sess = "pytest_session_01"
        c_resp = client.post("/api/chat", json={"session_id": sess, "message": "Tìm tai nghe bluetooth dưới 1 triệu"})
        assert c_resp.status_code == 200
        c_data = c_resp.json()
        assert c_data["reply"]
        assert len(c_data["products"]) > 0

        # Follow-up question on item #1 color
        c2 = client.post("/api/chat", json={"session_id": sess, "message": "Mẫu số 1 có màu hồng không?"})
        assert c2.status_code == 200
        assert c2.json()["reply"]

        # Case 3: Books must never fabricate colors
        book_search = client.get("/api/catalog", params={"category": "Sách", "limit": 1}).json()
        assert len(book_search["items"]) == 1
        book_pid = book_search["items"][0]["product_id"]
        book_detail = client.get(f"/api/products/{book_pid}", params={"requested_color": "Đỏ"}).json()
        assert book_detail["color_source"] == "none"
        assert book_detail["colors"] == []
        assert book_detail["color_check"]["status"] == "no_color_info"

        # Strict color filter check: every item returned for color=Đen must contain Đen
        black_items = client.get("/api/catalog", params={"q": "ao thun nam", "color": "Đen", "limit": 5}).json()["items"]
        assert len(black_items) > 0
        assert all("Đen" in it["colors"] for it in black_items)

        # Combo chat scenario
        combo_resp = client.post(
            "/api/chat",
            json={"session_id": sess, "message": "Phối combo tai nghe, balo và bình giữ nhiệt dưới 2 triệu"},
        )
        assert combo_resp.status_code == 200
        combo_data = combo_resp.json()
        assert combo_data["combo"] is not None
        assert combo_data["combo"]["found_within_budget"] is True
        assert combo_data["combo"]["total_price"] <= 2_000_000

        # Regression: 'từ 500k đổ xuống' must parse as max_price=500000, not min_price,
        # and out-of-catalog 'áo phao' must NEVER return kettles/backpacks or prices > 500k!
        puffer_resp = client.post(
            "/api/chat",
            json={"session_id": sess, "message": "tôi muốn tìm áo phao màu đen, giá từ 500k đổ xuống"},
        ).json()
        assert puffer_resp["tool_trace"][0]["args"]["max_price"] == 500000
        assert puffer_resp["tool_trace"][0]["args"]["min_price"] is None
        assert puffer_resp["tool_trace"][0]["args"]["color"] == "Đen"
        assert all(p["price"] <= 500000 for p in puffer_resp["products"])
        assert all("Đen" in p["colors"] for p in puffer_resp["products"])
        assert all(p["category"] == "Thời trang" for p in puffer_resp["products"])

        # Regression: non-existent appliance 'tủ lạnh side by side' must return 0 garbage items
        fridge_resp = client.post(
            "/api/chat",
            json={"session_id": sess, "message": "tìm tủ lạnh side by side màu đen dưới 500k"},
        ).json()
        assert fridge_resp["products"] == []

        # Regression: 'từ 5 triệu trở lên' must NOT extract 'Tím' from 'tìm' and all prices >= 5M
        phone_resp = client.post(
            "/api/chat",
            json={"session_id": sess, "message": "tìm điện thoại từ 5 triệu trở lên"},
        ).json()
        assert phone_resp["tool_trace"][0]["args"]["color"] is None
        assert phone_resp["tool_trace"][0]["args"]["min_price"] == 5000000
        assert len(phone_resp["products"]) > 0
        assert all(p["price"] >= 5000000 for p in phone_resp["products"])

        # Recommendation System end-to-end: Cold-start -> Event -> Personalized -> Similar -> Cross-sell
        import uuid

        rec_sess = f"pytest_recsys_{uuid.uuid4().hex[:8]}"
        cold = client.get(f"/api/recommendations/for-you/{rec_sess}", params={"limit": 8}).json()
        assert cold["is_cold_start"] is True
        assert len(cold["items"]) == 8
        assert len({it["category"] for it in cold["items"]}) >= 6  # balanced across categories

        # Log a view + wishlist on a headphone item -> should transition to personalized_session
        ev = client.post("/api/events", json={"session_id": rec_sess, "product_id": pid, "event_type": "view"})
        assert ev.status_code == 200 and ev.json()["recorded"] is True
        pers = client.get(f"/api/recommendations/for-you/{rec_sess}", params={"limit": 6}).json()
        assert pers["is_cold_start"] is False
        assert len(pers["items"]) == 6
        assert all(it["product_id"] != pid for it in pers["items"])

        sim = client.get(f"/api/recommendations/similar/{pid}", params={"limit": 4}).json()
        assert len(sim["items"]) == 4
        assert all(it["product_id"] != pid for it in sim["items"])

        cs = client.get(f"/api/recommendations/cross-sell/{rec_sess}", params={"limit": 4}).json()
        assert len(cs["items"]) > 0

        # Chat recommendation trigger
        chat_rec = client.post("/api/chat", json={"session_id": rec_sess, "message": "Gợi ý cho tôi vài sản phẩm phù hợp"}).json()
        assert chat_rec["tool_trace"][0]["tool"] == "recommend_products"
        assert len(chat_rec["products"]) > 0

        # Regression: 'giày thể thao, màu trắng' must ONLY return shoes (never socks or shorts matching 'thể thao'!)
        shoe_resp = client.post(
            "/api/chat",
            json={"session_id": sess, "message": "tôi muốn mua giày thể thao, màu trắng"},
        ).json()
        assert len(shoe_resp["products"]) >= 2
        assert all(
            any(kw in (p["name"] + " " + p["sub_category"]).lower() for kw in ("giày", "sneaker"))
            for p in shoe_resp["products"]
        )
        assert all("Trắng" in p["colors"] for p in shoe_resp["products"])

        # Regression: Vietnamese quantity classifiers ('1 đôi giày da', '1 cuốn sách', '1 con chuột')
        leather_shoe = client.post(
            "/api/chat",
            json={"session_id": sess, "message": "tôi muốn tìm 1 đôi giày da, giá dưới 700k"},
        ).json()
        assert leather_shoe["tool_trace"][0]["args"]["query"] == "giày da"
        assert leather_shoe["tool_trace"][0]["args"]["max_price"] == 700000
        assert len(leather_shoe["products"]) > 0
        assert all(p["price"] <= 700000 for p in leather_shoe["products"])
        assert all(
            any(kw in (p["name"] + " " + p["sub_category"]).lower() for kw in ("giày", "sneaker"))
            and not p["name"].lower().startswith("keo dán")
            for p in leather_shoe["products"]
        )

        # Regression: skincare query 'làm sáng da' must NEVER leak finance books ('Làm giàu...') via 'làm'!
        skin_items = client.get("/api/catalog", params={"q": "làm sáng da", "limit": 5}).json()["items"]
        assert len(skin_items) > 0
        assert all(it["category"] == "Làm đẹp & Chăm sóc cá nhân" for it in skin_items)

        # Regression: 'kem chống nắng' must NOT return UV jackets ('áo khoác chống nắng')
        sun_items = client.get("/api/catalog", params={"q": "kem chống nắng", "limit": 5}).json()["items"]
        assert len(sun_items) > 0
        assert all(it["category"] == "Làm đẹp & Chăm sóc cá nhân" for it in sun_items)

        # Direct cart add & cleanup
        cart_clear = client.delete(f"/api/cart/{sess}")
        assert cart_clear.status_code == 200
        assert cart_clear.json()["cart"]["total_quantity"] == 0
