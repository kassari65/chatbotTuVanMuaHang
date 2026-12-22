"""Shopping Agent tool implementations backed by SQLite & Hybrid Search."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from shopmind.config import settings
from shopmind.db import (
    clear_cart,
    fetch_product_by_id,
    get_cart,
    get_connection,
    log_user_event,
    remove_cart_item_by_match,
    upsert_cart_item,
)
from shopmind.recommender import RecommenderEngine
from shopmind.search import HybridSearchEngine
from shopmind.text_utils import (
    COLOR_HEX_MAP,
    format_vnd,
    normalize_color,
    normalize_token_text,
)


class ShoppingToolkit:
    """Grounded e-commerce tool suite called by both Gemini Agent and REST endpoints."""

    def __init__(
        self,
        db_path: Path | None = None,
        search_engine: HybridSearchEngine | None = None,
        recommender: RecommenderEngine | None = None,
    ) -> None:
        self.db_path = db_path or settings.db_path
        self.search_engine = search_engine or HybridSearchEngine(db_path=self.db_path)
        self.recommender = recommender or RecommenderEngine(
            search_engine=self.search_engine, db_path=self.db_path
        )

    def _conn(self):
        return get_connection(self.db_path)

    # 1. Search products with hybrid retrieval + color/size/price/brand filters
    def search_products(
        self,
        query: str = "",
        category: str | None = None,
        color: str | None = None,
        size: str | None = None,
        brand: str | None = None,
        min_price: int | None = None,
        max_price: int | None = None,
        min_rating: float | None = None,
        sort_by: str = "relevance",
        limit: int = 5,
    ) -> dict[str, Any]:
        return self.search_engine.search(
            query=query,
            category=category,
            color=color,
            size=size,
            brand=brand,
            min_price=min_price,
            max_price=max_price,
            min_rating=min_rating,
            in_stock_only=True,
            sort_by=sort_by,
            limit=max(1, min(limit, 12)),
        )

    # 2. Detailed product lookup + exact 3-case color variant verification
    def get_product_details(
        self,
        product_id: str,
        requested_color: str | None = None,
    ) -> dict[str, Any]:
        conn = self._conn()
        try:
            prod = fetch_product_by_id(conn, str(product_id))
            if not prod:
                return {"error": f"Không tìm thấy sản phẩm với mã {product_id}."}
        finally:
            conn.close()

        variants = prod.get("variants") or []
        colors = prod.get("colors") or []
        color_source = prod.get("color_source", "none")

        # Group variants by color for clean agent & UI consumption
        color_summary: list[dict[str, Any]] = []
        seen_c: set[str] = set()
        for c in colors:
            if c in seen_c:
                continue
            seen_c.add(c)
            c_vars = [v for v in variants if v["color"] == c]
            in_stock_vars = [v for v in c_vars if v["in_stock"]]
            rep = in_stock_vars[0] if in_stock_vars else (c_vars[0] if c_vars else None)
            sizes_for_color = sorted({v["size"] for v in c_vars if v["size"]})
            hex_code = COLOR_HEX_MAP.get(c)
            if not hex_code and color_source == "vision_extracted":
                hex_code = prod.get("vision_color_meta", {}).get("hex_code", "#94A3B8")
            color_summary.append(
                {
                    "color": c,
                    "hex": hex_code or "#94A3B8",
                    "in_stock": bool(in_stock_vars) if c_vars else prod["in_stock"],
                    "min_price": min((v["price"] for v in c_vars), default=prod["price"]),
                    "max_price": max((v["price"] for v in c_vars), default=prod["price"]),
                    "sizes": sizes_for_color,
                    "image_url": (rep["image_url"] if rep and rep.get("image_url") else prod["image_url"]),
                    "variant_id": rep["variant_id"] if rep else "",
                }
            )

        # Evaluate the 3 real-world color scenarios explicitly
        color_check: dict[str, Any] = {
            "color_source": color_source,
            "has_selectable_color_variants": color_source == "catalog" and len(color_summary) > 0,
            "available_colors": [cs["color"] for cs in color_summary if cs["in_stock"]],
            "out_of_stock_colors": [cs["color"] for cs in color_summary if not cs["in_stock"]],
        }

        if color_source == "none" or not colors:
            color_check["status"] = "no_color_info"
            color_check["guidance"] = (
                "Sản phẩm này không có dữ liệu phân loại màu sắc trong hệ thống. "
                "Tuyệt đối không tự suy đoán hay bịa màu; hãy báo trung thực cho khách và gợi ý xem ảnh trực tiếp trên thẻ sản phẩm."
            )
        elif color_source == "vision_extracted":
            meta = prod.get("vision_color_meta") or {}
            color_check["status"] = "vision_only"
            color_check["vision_meta"] = meta
            color_check["guidance"] = (
                f"Shop không tách phân loại màu riêng cho sản phẩm này, nhưng hệ thống phân tích ảnh (CV) nhận diện tông màu chủ đạo là "
                f"{', '.join(colors)} (độ tin cậy {int(round(float(meta.get('confidence', 0.7)) * 100))}%). "
                "Hãy nói rõ đây là màu nhận diện từ ảnh sản phẩm, không phải phân loại màu chọn riêng."
            )

        if requested_color:
            req_canon = normalize_color(requested_color) or requested_color.strip()
            req_norm = normalize_token_text(requested_color)
            color_check["requested_color"] = req_canon

            if color_source == "none" or not colors:
                color_check["matched"] = False
                color_check["alternatives_with_requested_color"] = self.search_engine.find_similar_with_color(
                    str(product_id), req_canon, limit=3
                )
            else:
                match = next(
                    (
                        cs
                        for cs in color_summary
                        if cs["color"] == req_canon or (req_norm and req_norm in normalize_token_text(cs["color"]))
                    ),
                    None,
                )
                if match and match["in_stock"]:
                    color_check["status"] = (
                        "available_vision_only" if color_source == "vision_extracted" else "available"
                    )
                    color_check["matched"] = True
                    color_check["matched_variant_summary"] = match
                elif match and not match["in_stock"]:
                    color_check["status"] = "out_of_stock"
                    color_check["matched"] = False
                    color_check["alternatives_with_requested_color"] = self.search_engine.find_similar_with_color(
                        str(product_id), req_canon, limit=3
                    )
                else:
                    color_check["status"] = "not_available"
                    color_check["matched"] = False
                    color_check["alternatives_with_requested_color"] = self.search_engine.find_similar_with_color(
                        str(product_id), req_canon, limit=3
                    )

        return {
            "product_id": prod["product_id"],
            "name": prod["name"],
            "category": prod["category"],
            "sub_category": prod["sub_category"],
            "brand": prod["brand"],
            "price": prod["price"],
            "price_formatted": format_vnd(prod["price"]),
            "original_price": prod["original_price"],
            "discount_rate": prod["discount_rate"],
            "rating": prod["rating"],
            "review_count": prod["review_count"],
            "sold_count": prod["sold_count"],
            "shop_name": prod["shop_name"],
            "shop_location": prod["shop_location"],
            "in_stock": prod["in_stock"],
            "colors": colors,
            "sizes": prod["sizes"],
            "color_source": color_source,
            "vision_color_meta": prod.get("vision_color_meta") or {},
            "color_summary": color_summary,
            "color_check": color_check,
            "variants": variants[:30],
            "specs": prod["specs"],
            "short_description": prod["short_description"],
            "description": prod["description"][:1100],
            "image_url": prod["image_url"],
            "product_url": prod["product_url"],
        }

    # 3. Balanced customer reviews (pros 4-5★ and real cons 1-3★)
    def get_product_reviews(
        self,
        product_id: str,
        max_positive: int = 5,
        max_negative: int = 5,
    ) -> dict[str, Any]:
        conn = self._conn()
        try:
            prod = fetch_product_by_id(conn, str(product_id))
            if not prod:
                return {"error": f"Không tìm thấy sản phẩm {product_id}."}

            dist_rows = conn.execute(
                "SELECT rating, COUNT(*) as cnt FROM reviews WHERE product_id = ? GROUP BY rating",
                (str(product_id),),
            ).fetchall()
            star_dist = {str(s): 0 for s in range(1, 6)}
            for r in dist_rows:
                star_dist[str(r["rating"])] = int(r["cnt"])

            pos_rows = conn.execute(
                """
                SELECT rating, title, content, variant_text, thank_count
                FROM reviews
                WHERE product_id = ? AND rating >= 4
                ORDER BY thank_count DESC, LENGTH(content) DESC
                LIMIT ?
                """,
                (str(product_id), max_positive),
            ).fetchall()

            neg_rows = conn.execute(
                """
                SELECT rating, title, content, variant_text, thank_count
                FROM reviews
                WHERE product_id = ? AND rating <= 3
                ORDER BY rating ASC, thank_count DESC, LENGTH(content) DESC
                LIMIT ?
                """,
                (str(product_id), max_negative),
            ).fetchall()
        finally:
            conn.close()

        return {
            "product_id": prod["product_id"],
            "product_name": prod["name"],
            "rating_average": prod["rating"],
            "total_tiki_reviews": prod["review_count"],
            "stored_reviews_breakdown": star_dist,
            "positive_reviews": [dict(r) for r in pos_rows],
            "critical_reviews": [dict(r) for r in neg_rows],
            "note": (
                "Chưa có đánh giá thấp (1-3 sao) trong dữ liệu mẫu."
                if not neg_rows
                else "Có đủ đánh giá khen (4-5 sao) và chê (1-3 sao) để tóm tắt khách quan ưu/nhược điểm."
            ),
        }

    # 4. Side-by-side product comparison
    def compare_products(self, product_ids: list[str]) -> dict[str, Any]:
        clean_ids = [str(pid).strip() for pid in product_ids if str(pid).strip()][:4]
        if len(clean_ids) < 2:
            return {"error": "Cần ít nhất 2 mã sản phẩm để so sánh."}

        conn = self._conn()
        products: list[dict[str, Any]] = []
        try:
            for pid in clean_ids:
                p = fetch_product_by_id(conn, pid)
                if not p:
                    continue
                neg_cnt = conn.execute(
                    "SELECT COUNT(*) FROM reviews WHERE product_id = ? AND rating <= 3", (pid,)
                ).fetchone()[0]
                p["critical_reviews_stored"] = int(neg_cnt)
                products.append(p)
        finally:
            conn.close()

        if len(products) < 2:
            return {"error": "Không tìm thấy đủ sản phẩm hợp lệ để so sánh."}

        # Collect shared or frequent spec keys
        spec_freq: dict[str, int] = {}
        for p in products:
            for k in p["specs"]:
                spec_freq[k] = spec_freq.get(k, 0) + 1
        top_spec_keys = [k for k, _ in sorted(spec_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]

        compared = []
        for p in products:
            compared.append(
                {
                    "product_id": p["product_id"],
                    "name": p["name"],
                    "brand": p["brand"],
                    "category": p["category"],
                    "price": p["price"],
                    "price_formatted": format_vnd(p["price"]),
                    "original_price": p["original_price"],
                    "discount_rate": p["discount_rate"],
                    "rating": p["rating"],
                    "review_count": p["review_count"],
                    "sold_count": p["sold_count"],
                    "colors": p["colors"],
                    "color_source": p["color_source"],
                    "sizes": p["sizes"],
                    "image_url": p["image_url"],
                    "product_url": p["product_url"],
                    "specs": {k: p["specs"].get(k, "—") for k in top_spec_keys},
                }
            )

        cheapest = min(compared, key=lambda x: x["price"])
        highest_rated = max(compared, key=lambda x: (x["rating"], x["review_count"]))

        return {
            "products": compared,
            "spec_keys": top_spec_keys,
            "highlights": {
                "cheapest_id": cheapest["product_id"],
                "cheapest_name": cheapest["name"],
                "highest_rated_id": highest_rated["product_id"],
                "highest_rated_name": highest_rated["name"],
            },
        }

    # 5. Budget-constrained combo builder
    def build_combo(
        self,
        budget: int,
        item_queries: list[str],
        color_preference: str | None = None,
    ) -> dict[str, Any]:
        queries = [q.strip() for q in item_queries if q and q.strip()][:5]
        if not queries:
            return {"error": "Vui lòng nêu các món cần phối combo."}
        if budget <= 0:
            return {"error": "Ngân sách phải lớn hơn 0."}

        per_slot_candidates: list[list[dict[str, Any]]] = []
        for q in queries:
            # First try with optional color preference, fall back to unconstrained if none found
            res = self.search_engine.search(
                query=q,
                color=color_preference,
                max_price=budget,
                in_stock_only=True,
                limit=6,
                use_llm_rerank=False,
            )
            items = res["items"]
            if not items and color_preference:
                res = self.search_engine.search(
                    query=q,
                    max_price=budget,
                    in_stock_only=True,
                    limit=6,
                    use_llm_rerank=False,
                )
                items = res["items"]
            if not items:
                return {
                    "error": f"Không tìm thấy sản phẩm phù hợp cho '{q}' trong ngân sách {format_vnd(budget)}.",
                    "budget": budget,
                    "requested_items": queries,
                }
            per_slot_candidates.append(items[:5])

        # Find highest quality combination with distinct product_ids and total price <= budget
        best_combo: tuple[dict[str, Any], ...] | None = None
        best_score = -1.0

        for combo in itertools.product(*per_slot_candidates):
            pids = {it["product_id"] for it in combo}
            if len(pids) != len(combo):
                continue
            total = sum(int(it["price"]) for it in combo)
            if total > budget:
                continue
            # Score balances relevance, rating, and healthy utilization of budget
            rel_sum = sum(float(it.get("relevance_score", 0.0)) for it in combo)
            rating_avg = sum(float(it["rating"]) for it in combo) / len(combo)
            util = total / float(budget)
            score = rel_sum * 15.0 + rating_avg * 1.2 + (util * 0.6)
            if score > best_score:
                best_score = score
                best_combo = combo

        if best_combo is None:
            # Suggest the cheapest possible combo so user knows how much extra budget is needed
            cheapest_combo = [min(cands, key=lambda x: x["price"]) for cands in per_slot_candidates]
            min_total = sum(int(it["price"]) for it in cheapest_combo)
            return {
                "found_within_budget": False,
                "budget": budget,
                "budget_formatted": format_vnd(budget),
                "min_possible_total": min_total,
                "min_possible_formatted": format_vnd(min_total),
                "shortfall": min_total - budget,
                "items": cheapest_combo,
                "message": (
                    f"Ngân sách {format_vnd(budget)} chưa đủ cho combo này; "
                    f"phương án tiết kiệm nhất là {format_vnd(min_total)} (chênh {format_vnd(min_total - budget)})."
                ),
            }

        total_price = sum(int(it["price"]) for it in best_combo)
        return {
            "found_within_budget": True,
            "budget": budget,
            "budget_formatted": format_vnd(budget),
            "total_price": total_price,
            "total_price_formatted": format_vnd(total_price),
            "remaining_budget": budget - total_price,
            "remaining_formatted": format_vnd(budget - total_price),
            "color_preference": normalize_color(color_preference) if color_preference else None,
            "items": list(best_combo),
        }

    # 6. Variant-aware Cart Operations
    def add_to_cart(
        self,
        session_id: str,
        product_id: str,
        color: str | None = None,
        size: str | None = None,
        quantity: int = 1,
        variant_id: str | None = None,
    ) -> dict[str, Any]:
        conn = self._conn()
        try:
            prod = fetch_product_by_id(conn, str(product_id))
            if not prod:
                return {"success": False, "error": f"Không tìm thấy sản phẩm {product_id}."}

            variants = prod.get("variants") or []
            chosen_var: dict[str, Any] | None = None
            chosen_color = ""
            chosen_size = ""

            if variant_id:
                chosen_var = next((v for v in variants if v["variant_id"] == str(variant_id)), None)
                if not chosen_var:
                    return {"success": False, "error": f"Không tìm thấy biến thể {variant_id}."}
                if not chosen_var["in_stock"]:
                    return {"success": False, "error": "Biến thể bạn chọn hiện đã hết hàng."}
                chosen_color = chosen_var["color"]
                chosen_size = chosen_var["size"]
            elif variants:
                req_c = normalize_color(color) if color else None
                req_c_norm = normalize_token_text(color) if color else ""
                req_s_norm = normalize_token_text(size) if size else ""

                in_stock_vars = [v for v in variants if v["in_stock"]]
                if not in_stock_vars:
                    return {"success": False, "error": f"Sản phẩm '{prod['name']}' hiện tạm hết hàng."}

                available_colors = sorted({v["color"] for v in in_stock_vars if v["color"]})
                available_sizes = sorted({v["size"] for v in in_stock_vars if v["size"]})

                # Filter by requested color if provided
                candidates = list(in_stock_vars)
                if color:
                    color_matches = [
                        v
                        for v in candidates
                        if (req_c and v["color"] == req_c)
                        or (req_c_norm and req_c_norm in normalize_token_text(v.get("color_raw") or v.get("color") or ""))
                    ]
                    if not color_matches:
                        return {
                            "success": False,
                            "needs_variant_selection": True,
                            "error": f"Sản phẩm '{prod['name']}' không còn màu '{color}'.",
                            "available_colors": available_colors,
                            "available_sizes": available_sizes,
                        }
                    candidates = color_matches
                elif len(available_colors) > 1:
                    # Ask user to clarify color rather than silently guessing when multiple colors exist
                    return {
                        "success": False,
                        "needs_variant_selection": True,
                        "error": f"Sản phẩm '{prod['name']}' có nhiều màu ({', '.join(available_colors)}). Bạn muốn chọn màu nào?",
                        "available_colors": available_colors,
                        "available_sizes": available_sizes,
                    }

                # Filter by requested size if provided
                if size:
                    size_matches = [
                        v
                        for v in candidates
                        if req_s_norm in normalize_token_text(v.get("size_raw") or v.get("size") or "")
                    ]
                    if not size_matches:
                        valid_sizes = sorted({v["size"] for v in candidates if v["size"]})
                        return {
                            "success": False,
                            "needs_variant_selection": True,
                            "error": f"Không có phân loại/size '{size}' cho lựa chọn này.",
                            "available_colors": available_colors,
                            "available_sizes": valid_sizes,
                        }
                    candidates = size_matches
                else:
                    valid_sizes = sorted({v["size"] for v in candidates if v["size"]})
                    if len(valid_sizes) > 1:
                        return {
                            "success": False,
                            "needs_variant_selection": True,
                            "error": f"Sản phẩm có nhiều phân loại/size ({', '.join(valid_sizes)}). Bạn muốn chọn size nào?",
                            "available_colors": available_colors,
                            "available_sizes": valid_sizes,
                        }

                chosen_var = candidates[0]
                chosen_color = chosen_var["color"]
                chosen_size = chosen_var["size"]
            else:
                # Single-SKU product without configurable variants
                if not prod["in_stock"]:
                    return {"success": False, "error": f"Sản phẩm '{prod['name']}' hiện tạm hết hàng."}
                if color and prod.get("color_source") == "none":
                    # Do not pretend a non-color item has a chosen color
                    chosen_color = ""
                elif color and prod.get("colors"):
                    req_c = normalize_color(color) or color.strip()
                    if req_c not in prod["colors"]:
                        return {
                            "success": False,
                            "error": f"Sản phẩm này không có màu '{color}'. Màu hiện có: {', '.join(prod['colors'])}.",
                            "available_colors": prod["colors"],
                        }
                    chosen_color = req_c
                elif prod.get("color_source") == "text" and len(prod.get("colors") or []) == 1:
                    chosen_color = prod["colors"][0]

            unit_price = int(chosen_var["price"]) if chosen_var else int(prod["price"])
            img = (chosen_var["image_url"] if chosen_var and chosen_var.get("image_url") else prod["image_url"])
            vid = chosen_var["variant_id"] if chosen_var else ""

            cart = upsert_cart_item(
                conn=conn,
                session_id=session_id,
                product_id=prod["product_id"],
                variant_id=vid,
                color=chosen_color,
                size=chosen_size,
                unit_price=unit_price,
                quantity=max(1, int(quantity)),
                image_url=img,
            )
            log_user_event(conn, session_id, prod["product_id"], "add_to_cart")
            return {
                "success": True,
                "added": {
                    "product_id": prod["product_id"],
                    "product_name": prod["name"],
                    "color": chosen_color,
                    "size": chosen_size,
                    "unit_price": unit_price,
                    "unit_price_formatted": format_vnd(unit_price),
                    "quantity": max(1, int(quantity)),
                },
                "cart": cart,
            }
        finally:
            conn.close()

    def view_cart(self, session_id: str) -> dict[str, Any]:
        conn = self._conn()
        try:
            cart = get_cart(conn, session_id)
            cart["total_amount_formatted"] = format_vnd(cart["total_amount"])
            return cart
        finally:
            conn.close()

    def remove_from_cart(
        self,
        session_id: str,
        product_id: str | None = None,
        color: str | None = None,
        cart_item_id: int | None = None,
    ) -> dict[str, Any]:
        conn = self._conn()
        try:
            cart = remove_cart_item_by_match(
                conn,
                session_id=session_id,
                product_id=product_id,
                color=color,
                cart_item_id=cart_item_id,
            )
            cart["total_amount_formatted"] = format_vnd(cart["total_amount"])
            return {"success": True, "cart": cart}
        finally:
            conn.close()

    def clear_cart(self, session_id: str) -> dict[str, Any]:
        conn = self._conn()
        try:
            cart = clear_cart(conn, session_id)
            cart["total_amount_formatted"] = format_vnd(cart["total_amount"])
            return {"success": True, "cart": cart}
        finally:
            conn.close()

    # 7. Cold-Start Friendly Hybrid Recommender Tool
    def recommend_products(
        self,
        session_id: str,
        mode: str = "personalized",
        product_id: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        clean_limit = max(1, min(int(limit or 5), 10))
        m = (mode or "personalized").strip().lower()
        if m == "similar" and product_id:
            return self.recommender.recommend_similar(str(product_id), limit=clean_limit)
        if m == "cross_sell":
            pids = [str(product_id)] if product_id else None
            return self.recommender.recommend_cross_sell(session_id=session_id, product_ids=pids, limit=clean_limit)
        return self.recommender.recommend_for_session(session_id=session_id, limit=clean_limit)

    def record_event(self, session_id: str, product_id: str, event_type: str) -> bool:
        conn = self._conn()
        try:
            return log_user_event(conn, session_id, str(product_id), event_type)
        finally:
            conn.close()
