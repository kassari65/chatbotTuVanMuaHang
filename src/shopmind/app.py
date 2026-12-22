"""FastAPI server exposing ShopMind AI Shopping Assistant API and Web Demo UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shopmind.agent import ShopMindAgent
from shopmind.config import STATIC_DIR, settings
from shopmind.db import (
    clear_cart,
    get_cart,
    get_catalog_stats,
    get_connection,
    init_db,
    log_user_event,
    remove_cart_item_by_match,
    update_cart_item_qty,
)
from shopmind.recommender import RecommenderEngine
from shopmind.search import HybridSearchEngine
from shopmind.text_utils import COLOR_TAXONOMY, format_vnd
from shopmind.tools import ShoppingToolkit


search_engine: HybridSearchEngine | None = None
recommender: RecommenderEngine | None = None
toolkit: ShoppingToolkit | None = None
agent: ShopMindAgent | None = None


def initialize_services() -> None:
    global search_engine, recommender, toolkit, agent
    init_db(settings.db_path, reset_catalog=False)
    search_engine = HybridSearchEngine(db_path=settings.db_path, embeddings_path=settings.embeddings_path)
    recommender = RecommenderEngine(search_engine=search_engine, db_path=settings.db_path)
    toolkit = ShoppingToolkit(db_path=settings.db_path, search_engine=search_engine, recommender=recommender)
    agent = ShopMindAgent(toolkit=toolkit)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_services()
    yield


app = FastAPI(
    title="ShopMind VN — AI Shopping Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _ensure_ready() -> tuple[HybridSearchEngine, ShoppingToolkit, ShopMindAgent]:
    if search_engine is None or toolkit is None or agent is None:
        initialize_services()
    assert search_engine is not None and toolkit is not None and agent is not None
    return search_engine, toolkit, agent


# ---------- Request Models ----------

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class AddCartItemRequest(BaseModel):
    product_id: str
    color: str | None = None
    size: str | None = None
    variant_id: str | None = None
    quantity: int = Field(default=1, ge=1, le=50)


class UpdateCartQtyRequest(BaseModel):
    quantity: int = Field(..., ge=0, le=50)


class UserEventRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    product_id: str = Field(..., min_length=1, max_length=64)
    event_type: str = Field(..., pattern="^(view|wishlist|add_to_cart|chat_focus)$")


# ---------- Routes ----------

@app.get("/")
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI files not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    eng, _tk, ag = _ensure_ready()
    conn = get_connection(settings.db_path)
    try:
        stats = get_catalog_stats(conn)
    finally:
        conn.close()
    return {
        "status": "ok",
        "llm_configured": ag.is_llm_configured,
        "llm_model": settings.gemini_model if ag.is_llm_configured else "demo_rule_mode",
        "embedding_provider": eng.embedding_provider,
        "catalog": stats,
        "palette": [{"name": name, "hex": hex_code} for name, hex_code, _ in COLOR_TAXONOMY],
    }


@app.get("/api/storefront")
async def storefront_data() -> dict[str, Any]:
    """Curated hero banners and popular category cards built dynamically from real DB records."""
    _eng, _tk, _ag = _ensure_ready()
    conn = get_connection(settings.db_path)
    try:
        stats = get_catalog_stats(conn)

        def pick_featured(category_like: str, min_discount: int = 0, exclude_ids: set[str] | None = None) -> dict[str, Any] | None:
            ex = exclude_ids or set()
            rows = conn.execute(
                """
                SELECT product_id, name, category, brand, price, original_price, discount_rate,
                       rating, review_count, sold_count, image_url, color_source
                FROM products
                WHERE category LIKE ? AND in_stock = 1 AND image_url != '' AND discount_rate >= ?
                ORDER BY (rating * 2.0 + MIN(discount_rate, 50) * 0.08) DESC, sold_count DESC
                LIMIT 10
                """,
                (f"%{category_like}%", min_discount),
            ).fetchall()
            for r in rows:
                if r["product_id"] not in ex:
                    return dict(r)
            # Fallback without min_discount constraint
            rows2 = conn.execute(
                """
                SELECT product_id, name, category, brand, price, original_price, discount_rate,
                       rating, review_count, sold_count, image_url, color_source
                FROM products
                WHERE category LIKE ? AND in_stock = 1 AND image_url != ''
                ORDER BY rating DESC, sold_count DESC
                LIMIT 6
                """,
                (f"%{category_like}%",),
            ).fetchall()
            for r in rows2:
                if r["product_id"] not in ex:
                    return dict(r)
            return None

        used: set[str] = set()
        hero_slides = []
        slide_specs = [
            ("Tai nghe", "BIG SALE · ÂM THANH", "SIÊU SALE TAI NGHE!", "Tai nghe chống ồn, đủ màu sắc chuẩn xác & đánh giá thật 1–5★", "Khám phá Tai nghe", "Tai nghe & Thiết bị âm thanh"),
            ("Điện thoại", "DEAL CÔNG NGHỆ", "SMARTPHONE CHÍNH HÃNG!", "So sánh cấu hình, lọc màu & dung lượng trực tiếp cùng AI", "Xem Điện thoại", "Điện thoại & Máy tính bảng"),
            ("Thời trang", "BỘ SƯU TẬP MỚI", "THỜI TRANG ĐA BIẾN THỂ!", "Chọn nhanh màu sắc & size chuẩn, kiểm tra tồn kho tức thì", "Xem Thời trang", "Thời trang"),
        ]
        for cat_kw, badge, title, subtitle, cta, target_cat in slide_specs:
            feat = pick_featured(cat_kw, min_discount=10, exclude_ids=used)
            if feat:
                used.add(feat["product_id"])
            hero_slides.append(
                {
                    "badge": badge,
                    "title": title,
                    "subtitle": subtitle,
                    "cta_label": cta,
                    "target_category": target_cat,
                    "product": feat,
                }
            )

        promo_top = pick_featured("Tai nghe", min_discount=5, exclude_ids=used) or pick_featured("Laptop", 0, used)
        if promo_top:
            used.add(promo_top["product_id"])
        promo_bottom = pick_featured("Làm đẹp", min_discount=5, exclude_ids=used) or pick_featured("Điện gia dụng", 0, used)
        if promo_bottom:
            used.add(promo_bottom["product_id"])

        cat_counts = {c["category"]: c["count"] for c in stats["categories"]}
        popular_specs = [
            ("Điện gia dụng & Nhà cửa", "Gia dụng & Nhà cửa", "peach", "-30%"),
            ("Tai nghe & Thiết bị âm thanh", "Tai nghe & Âm thanh", "lavender", "Hot"),
            ("Giày dép & Balo", "Giày dép & Balo", "ice", "Mới"),
            ("Thời trang", "Thời trang Nam/Nữ", "cream", "Đủ màu"),
        ]
        popular_cards = []
        for full_cat, short_title, tone, badge in popular_specs:
            sample = pick_featured(full_cat.split("&")[0].strip(), min_discount=0, exclude_ids=used)
            if sample:
                used.add(sample["product_id"])
            popular_cards.append(
                {
                    "category": full_cat,
                    "title": short_title,
                    "count": cat_counts.get(full_cat, 0),
                    "tone": tone,
                    "badge": badge,
                    "image_url": sample["image_url"] if sample else "",
                    "sample_product_id": sample["product_id"] if sample else "",
                }
            )

        return {
            "hero_slides": hero_slides,
            "promo_top": {
                "title": "Giảm đến 40%",
                "subtitle": "Tai nghe & Phụ kiện số",
                "target_category": "Tai nghe & Thiết bị âm thanh",
                "product": promo_top,
            },
            "promo_bottom": {
                "badge": "MỚI VỀ",
                "title": "Làm đẹp & Chăm sóc",
                "subtitle": "Đủ màu sắc · Review thật",
                "target_category": "Làm đẹp & Chăm sóc cá nhân",
                "product": promo_bottom,
            },
            "popular_categories": popular_cards,
            "stats": stats,
        }
    finally:
        conn.close()


@app.get("/api/catalog")
async def catalog_search(
    q: str = Query(default="", max_length=300),
    category: str | None = Query(default=None),
    color: str | None = Query(default=None),
    size: str | None = Query(default=None),
    brand: str | None = Query(default=None),
    min_price: int | None = Query(default=None, ge=0),
    max_price: int | None = Query(default=None, ge=0),
    sort_by: str = Query(default="relevance"),
    limit: int = Query(default=16, ge=1, le=48),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    eng, _tk, ag = _ensure_ready()
    eff_min = min_price
    eff_max = max_price
    eff_color = color
    if q.strip():
        if eff_min is None and eff_max is None:
            parsed_min, parsed_max = ag._extract_price_bounds(q)
            eff_min = parsed_min
            eff_max = parsed_max
        if eff_color is None:
            from shopmind.text_utils import extract_colors_from_text

            c_list = extract_colors_from_text(q, max_colors=1)
            if c_list:
                eff_color = c_list[0]

    res = await asyncio.to_thread(
        eng.search,
        query=q,
        category=category,
        color=eff_color,
        size=size,
        brand=brand,
        min_price=eff_min,
        max_price=eff_max,
        in_stock_only=True,
        sort_by=sort_by,
        limit=min(offset + limit, 160),
    )
    res["items"] = res["items"][offset : offset + limit]
    res["offset"] = offset
    res["limit"] = limit
    return res


@app.get("/api/products/{product_id}")
async def product_detail(
    product_id: str,
    requested_color: str | None = Query(default=None),
) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    detail = await asyncio.to_thread(tk.get_product_details, product_id, requested_color)
    if "error" in detail:
        raise HTTPException(status_code=404, detail=detail["error"])
    reviews = await asyncio.to_thread(tk.get_product_reviews, product_id, 6, 6)
    detail["reviews_summary"] = reviews
    return detail


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
    _eng, _tk, ag = _ensure_ready()
    return await asyncio.to_thread(ag.chat, req.session_id, req.message)


@app.post("/api/chat/reset")
async def reset_chat(req: ResetRequest) -> dict[str, Any]:
    _eng, _tk, ag = _ensure_ready()
    ag.reset_session(req.session_id)
    return {"status": "reset", "session_id": req.session_id}


@app.get("/api/cart/{session_id}")
async def read_cart(session_id: str) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    return await asyncio.to_thread(tk.view_cart, session_id)


@app.post("/api/cart/{session_id}/items")
async def add_cart_item(session_id: str, req: AddCartItemRequest) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    return await asyncio.to_thread(
        tk.add_to_cart,
        session_id=session_id,
        product_id=req.product_id,
        color=req.color,
        size=req.size,
        quantity=req.quantity,
        variant_id=req.variant_id,
    )


@app.patch("/api/cart/{session_id}/items/{cart_item_id}")
async def patch_cart_item(
    session_id: str,
    cart_item_id: int,
    req: UpdateCartQtyRequest,
) -> dict[str, Any]:
    conn = get_connection(settings.db_path)
    try:
        cart = update_cart_item_qty(conn, session_id, cart_item_id, req.quantity)
        cart["total_amount_formatted"] = format_vnd(cart["total_amount"])
        return {"success": True, "cart": cart}
    finally:
        conn.close()


@app.delete("/api/cart/{session_id}/items/{cart_item_id}")
async def delete_cart_item(session_id: str, cart_item_id: int) -> dict[str, Any]:
    conn = get_connection(settings.db_path)
    try:
        cart = remove_cart_item_by_match(conn, session_id, cart_item_id=cart_item_id)
        cart["total_amount_formatted"] = format_vnd(cart["total_amount"])
        return {"success": True, "cart": cart}
    finally:
        conn.close()


@app.delete("/api/cart/{session_id}")
async def clear_session_cart(session_id: str) -> dict[str, Any]:
    conn = get_connection(settings.db_path)
    try:
        cart = clear_cart(conn, session_id)
        cart["total_amount_formatted"] = format_vnd(cart["total_amount"])
        return {"success": True, "cart": cart}
    finally:
        conn.close()


# ---------- Recommendation & Behavioral Tracking Endpoints ----------

@app.post("/api/events")
async def record_user_event(req: UserEventRequest) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    ok = await asyncio.to_thread(tk.record_event, req.session_id, req.product_id, req.event_type)
    return {"recorded": ok}


@app.get("/api/recommendations/for-you/{session_id}")
async def recs_for_you(
    session_id: str,
    limit: int = Query(default=8, ge=1, le=16),
) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    return await asyncio.to_thread(tk.recommender.recommend_for_session, session_id, limit)


@app.get("/api/recommendations/similar/{product_id}")
async def recs_similar(
    product_id: str,
    limit: int = Query(default=4, ge=1, le=10),
) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    return await asyncio.to_thread(tk.recommender.recommend_similar, product_id, limit)


@app.get("/api/recommendations/cross-sell/{session_id}")
async def recs_cross_sell(
    session_id: str,
    limit: int = Query(default=4, ge=1, le=8),
) -> dict[str, Any]:
    _eng, tk, _ag = _ensure_ready()
    return await asyncio.to_thread(tk.recommender.recommend_cross_sell, session_id, None, limit)


def run() -> None:
    import uvicorn

    uvicorn.run("shopmind.app:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    run()
