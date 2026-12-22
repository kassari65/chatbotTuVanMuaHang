"""Content-First + Session-Based Hybrid Recommender Engine for ShopMind VN.

Designed specifically for sparse-review e-commerce catalogs (like Tiki):
- Core ranking relies on signals available for 100% of products:
  384-dim semantic embeddings, log-price band proximity, category/brand/color affinity,
  and live session behavioral vectors with exponential time decay.
- Rating & sales volume apply a gentle, bounded quality adjustment in [-0.075, +0.060]:
  * rating <= 4.0★ -> gentle penalty (-0.015 down to -0.050)
  * rating == 0 (unreviewed) -> very mild penalty (-0.015) so cold-start items stay discoverable
  * rating > 4.0★ -> gentle confidence-weighted bonus (up to +0.035)
  * low sold_count (< 10) -> gentle penalty (-0.012 to -0.025); high sold_count -> gentle bonus (up to +0.025)
- Applies Maximal Marginal Relevance (MMR) diversity reranking to prevent repetitive feeds.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from shopmind.config import settings
from shopmind.db import (
    deserialize_product,
    fetch_product_variants,
    fetch_session_events,
    get_cart,
    get_connection,
)
from shopmind.search import HybridSearchEngine
from shopmind.text_utils import COLOR_HEX_MAP, normalize_token_text


# Behavioral action weights for building the session interest profile vector
EVENT_WEIGHTS: dict[str, float] = {
    "add_to_cart": 3.0,
    "wishlist": 2.4,
    "chat_focus": 1.6,
    "view": 1.0,
}

# Complementary cross-sell graph: anchor keyword/category -> target complementary queries + categories
CROSS_SELL_RULES: list[tuple[tuple[str, ...], list[tuple[str, str, str]]]] = [
    # Anchor keywords (accent-folded) -> [(target_category, boost_keyword, reason_label), ...]
    (
        ("laptop", "may tinh", "man hinh"),
        [
            ("Laptop & Thiết bị tin học", "chuot", "Phụ kiện thường mua kèm Laptop"),
            ("Laptop & Thiết bị tin học", "ban phim", "Phụ kiện làm việc cùng Laptop"),
            ("Giày dép & Balo", "balo", "Balo bảo vệ Laptop khi di chuyển"),
            ("Tai nghe & Thiết bị âm thanh", "tai nghe", "Tai nghe học tập & họp online"),
        ],
    ),
    (
        ("dien thoai", "smartphone", "iphone", "samsung", "xiaomi", "may tinh bang"),
        [
            ("Tai nghe & Thiết bị âm thanh", "tai nghe bluetooth", "Tai nghe không dây ghép đôi hoàn hảo"),
            ("Điện thoại & Máy tính bảng", "sac du phong", "Sạc dự phòng tiện lợi cho điện thoại"),
            ("Điện thoại & Máy tính bảng", "dong ho", "Đồng hồ thông minh đồng bộ điện thoại"),
            ("Tai nghe & Thiết bị âm thanh", "loa bluetooth", "Loa Bluetooth giải trí cùng điện thoại"),
        ],
    ),
    (
        ("tai nghe", "loa", "am thanh"),
        [
            ("Giày dép & Balo", "balo", "Balo gọn nhẹ mang theo phụ kiện"),
            ("Điện gia dụng & Nhà cửa", "binh giu nhiet", "Bình giữ nhiệt đồng hành đi làm / tập"),
            ("Điện thoại & Máy tính bảng", "sac du phong", "Sạc dự phòng cho thiết bị không dây"),
            ("Laptop & Thiết bị tin học", "chuot", "Phụ kiện góc làm việc đồng bộ"),
        ],
    ),
    (
        ("ao", "quan", "vay", "dam", "thoi trang", "hoodie"),
        [
            ("Giày dép & Balo", "giay", "Giày dễ phối cùng trang phục"),
            ("Giày dép & Balo", "tui", "Túi xách / đeo chéo phối đồ nổi bật"),
            ("Giày dép & Balo", "balo", "Balo thời trang đi học & đi làm"),
            ("Làm đẹp & Chăm sóc cá nhân", "chong nang", "Chống nắng bảo vệ da khi ra ngoài"),
        ],
    ),
    (
        ("giay", "sneaker", "balo", "tui", "vali"),
        [
            ("Thời trang", "ao", "Trang phục dễ phối cùng giày / balo"),
            ("Điện gia dụng & Nhà cửa", "binh giu nhiet", "Bình giữ nhiệt bỏ gọn balo"),
            ("Tai nghe & Thiết bị âm thanh", "tai nghe", "Tai nghe đồng hành trên mọi hành trình"),
        ],
    ),
    (
        ("noi", "binh giu nhiet", "am sieu toc", "loc khong khi", "xay", "quat", "hut bui"),
        [
            ("Điện gia dụng & Nhà cửa", "binh giu nhiet", "Đồ gia dụng tiện ích dùng hàng ngày"),
            ("Điện gia dụng & Nhà cửa", "am sieu toc", "Bộ đôi tiện nghi cho gian bếp"),
            ("Điện gia dụng & Nhà cửa", "noi", "Thiết bị bếp đồng bộ gia đình"),
            ("Sách", "sach", "Sách hay thư giãn tại nhà"),
        ],
    ),
    (
        ("son", "chong nang", "sua rua mat", "tay trang", "serum", "may say", "ban chai"),
        [
            ("Làm đẹp & Chăm sóc cá nhân", "sua rua mat", "Bước làm sạch da kết hợp hiệu quả"),
            ("Làm đẹp & Chăm sóc cá nhân", "chong nang", "Chống nắng bảo vệ da mỗi ngày"),
            ("Làm đẹp & Chăm sóc cá nhân", "tay trang", "Làm sạch sâu cuối ngày"),
            ("Làm đẹp & Chăm sóc cá nhân", "may say", "Chăm sóc tóc & cá nhân toàn diện"),
        ],
    ),
    (
        ("sach", "tieu thuyet", "kinh te", "tam ly"),
        [
            ("Điện gia dụng & Nhà cửa", "binh giu nhiet", "Bình giữ nhiệt thưởng trà khi đọc sách"),
            ("Tai nghe & Thiết bị âm thanh", "tai nghe", "Tai nghe nghe nhạc tập trung đọc sách"),
            ("Giày dép & Balo", "tui", "Túi / balo mang sách gọn gàng"),
        ],
    ),
]


def compute_gentle_quality_adjustment(
    rating: float,
    review_count: int,
    sold_count: int,
) -> float:
    """Gentle, bounded quality nudge in [-0.075, +0.060].

    Rules:
    - rating <= 4.0★ -> gentle penalty (-0.015 at 4.0★ down to -0.050 at 1.0★)
    - rating == 0 / no reviews -> mild cold-start penalty (-0.015), keeping new items discoverable
    - rating > 4.0★ -> gentle confidence-scaled bonus (up to +0.035 at 5.0★ with >=10 reviews)
    - low sold_count (< 10) -> gentle penalty (-0.025 at 0 sold, -0.012 at 1..9 sold)
    - high sold_count (>= 50) -> gentle logarithmic bonus (up to +0.025)
    """
    r = float(rating or 0.0)
    rc = max(0, int(review_count or 0))
    sc = max(0, int(sold_count or 0))

    # 1) Rating nudge: [-0.050, +0.035]
    if rc == 0 or r <= 0.0:
        rating_adj = -0.015
    elif r <= 4.0:
        # 4.0★ -> -0.015, 3.0★ -> -0.027, 1.0★ -> -0.050
        rating_adj = -0.015 - 0.035 * min(1.0, max(0.0, (4.0 - r) / 3.0))
    else:
        # 4.0★..5.0★ -> gentle bonus scaled by review volume confidence
        conf = min(1.0, rc / 10.0)
        rating_adj = 0.035 * min(1.0, (r - 4.0) / 1.0) * conf

    # 2) Sales volume nudge: [-0.025, +0.025]
    if sc == 0:
        sold_adj = -0.025
    elif sc < 10:
        sold_adj = -0.012
    elif sc < 50:
        sold_adj = 0.0
    else:
        sold_adj = 0.025 * min(1.0, math.log10(sc / 40.0) / 2.2)

    return round(rating_adj + sold_adj, 5)


def _log_price_proximity(price_a: int, price_b: int) -> float:
    """Return [0..1] similarity between two prices in log space (scale-invariant across 50k..20M VND)."""
    pa = max(1_000.0, float(price_a or 1_000))
    pb = max(1_000.0, float(price_b or 1_000))
    diff = abs(math.log(pa) - math.log(pb))
    return float(math.exp(-diff * 0.85))


class RecommenderEngine:
    """Provides Personalized Session, Item-to-Item Similar, and Complementary Cross-Sell recommendations."""

    def __init__(
        self,
        search_engine: HybridSearchEngine,
        db_path: Path | None = None,
    ) -> None:
        self.search_engine = search_engine
        self.db_path = db_path or settings.db_path

    def _conn(self) -> sqlite3.Connection:
        return get_connection(self.db_path)

    def _load_catalog_snapshot(self, conn: sqlite3.Connection) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        rows = conn.execute("SELECT * FROM products WHERE in_stock = 1").fetchall()
        prods: dict[str, dict[str, Any]] = {}
        for r in rows:
            p = deserialize_product(r)
            prods[p["product_id"]] = p

        v_rows = conn.execute(
            """
            SELECT variant_id, product_id, sku, name, color, color_raw, size, size_raw,
                   price, in_stock, image_url
            FROM variants
            ORDER BY in_stock DESC, price ASC
            """
        ).fetchall()
        vmap: dict[str, list[dict[str, Any]]] = {}
        for vr in v_rows:
            vd = dict(vr)
            vd["in_stock"] = bool(vd["in_stock"])
            vmap.setdefault(vd["product_id"], []).append(vd)
        return prods, vmap

    def _format_card(
        self,
        prod: dict[str, Any],
        variants: list[dict[str, Any]],
        score: float,
        reason: str,
    ) -> dict[str, Any]:
        color_swatches = []
        seen_c: set[str] = set()
        for c in prod.get("colors") or []:
            if c in seen_c:
                continue
            seen_c.add(c)
            c_var = next((v for v in variants if v["color"] == c and v["in_stock"]), None)
            if not c_var:
                c_var = next((v for v in variants if v["color"] == c), None)
            hex_code = COLOR_HEX_MAP.get(c)
            if not hex_code and prod.get("color_source") == "vision_extracted":
                hex_code = prod.get("vision_color_meta", {}).get("hex_code", "#94A3B8")
            color_swatches.append(
                {
                    "color": c,
                    "hex": hex_code or "#94A3B8",
                    "in_stock": c_var["in_stock"] if c_var else prod["in_stock"],
                    "price": c_var["price"] if c_var else prod["price"],
                    "image_url": (c_var["image_url"] if c_var and c_var.get("image_url") else prod["image_url"]),
                    "variant_id": c_var["variant_id"] if c_var else "",
                }
            )
        return {
            "product_id": prod["product_id"],
            "name": prod["name"],
            "category": prod["category"],
            "sub_category": prod["sub_category"],
            "brand": prod["brand"],
            "price": prod["price"],
            "original_price": prod["original_price"],
            "discount_rate": prod["discount_rate"],
            "rating": prod["rating"],
            "review_count": prod["review_count"],
            "sold_count": prod["sold_count"],
            "shop_name": prod["shop_name"],
            "in_stock": prod["in_stock"],
            "colors": prod["colors"],
            "sizes": prod["sizes"],
            "color_source": prod["color_source"],
            "vision_color_meta": prod["vision_color_meta"],
            "color_swatches": color_swatches,
            "image_url": prod["image_url"],
            "product_url": prod["product_url"],
            "rec_score": round(score, 4),
            "rec_reason": reason,
            "quality_adj": compute_gentle_quality_adjustment(
                prod["rating"], prod["review_count"], prod["sold_count"]
            ),
        }

    def _mmr_select(
        self,
        ranked_candidates: list[tuple[str, float, str]],
        limit: int,
        lambda_div: float = 0.74,
        max_per_category: int | None = None,
        prods: dict[str, dict[str, Any]] | None = None,
    ) -> list[tuple[str, float, str]]:
        """Maximal Marginal Relevance reranking using 384-dim embeddings to balance relevance & diversity."""
        if len(ranked_candidates) <= 1:
            return ranked_candidates[:limit]

        # Build a diverse candidate pool so max_per_category never starves remaining slots
        if max_per_category is not None and prods is not None:
            pool: list[tuple[str, float, str]] = []
            per_cat_pool: dict[str, int] = {}
            cap = max(max_per_category * 3, 8)
            for item in ranked_candidates:
                c = prods[item[0]]["category"]
                if per_cat_pool.get(c, 0) < cap:
                    pool.append(item)
                    per_cat_pool[c] = per_cat_pool.get(c, 0) + 1
                if len(pool) >= max(limit * 8, 64):
                    break
        else:
            pool = ranked_candidates[: max(limit * 6, 40)]
        vecs = self.search_engine.vectors
        p2i = self.search_engine.pid_to_idx

        selected: list[tuple[str, float, str]] = []
        selected_vecs: list[np.ndarray] = []
        cat_counts: dict[str, int] = {}

        remaining = list(pool)
        while remaining and len(selected) < limit:
            best_idx = -1
            best_mmr = -1e9
            for idx, (pid, rel, _reason) in enumerate(remaining):
                if max_per_category is not None and prods is not None:
                    c = prods[pid]["category"]
                    if cat_counts.get(c, 0) >= max_per_category:
                        continue
                if not selected_vecs or vecs is None or pid not in p2i:
                    mmr = rel
                else:
                    v = vecs[p2i[pid]]
                    max_sim = max(float(np.dot(v, sv)) for sv in selected_vecs)
                    mmr = lambda_div * rel - (1.0 - lambda_div) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx

            if best_idx < 0:
                break
            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            if vecs is not None and chosen[0] in p2i:
                selected_vecs.append(vecs[p2i[chosen[0]]])
            if prods is not None:
                c = prods[chosen[0]]["category"]
                cat_counts[c] = cat_counts.get(c, 0) + 1

        return selected

    # 1. Item-to-Item Similar Products ("Có thể bạn cũng thích")
    def recommend_similar(self, product_id: str, limit: int = 6) -> dict[str, Any]:
        conn = self._conn()
        try:
            prods, vmap = self._load_catalog_snapshot(conn)
        finally:
            conn.close()

        anchor = prods.get(str(product_id))
        if not anchor:
            return {"mode": "similar", "anchor_product_id": str(product_id), "items": []}

        vecs = self.search_engine.vectors
        p2i = self.search_engine.pid_to_idx
        anchor_vec = vecs[p2i[anchor["product_id"]]] if (vecs is not None and anchor["product_id"] in p2i) else None
        anchor_colors = set(anchor.get("colors") or [])

        candidates: list[tuple[str, float, str]] = []
        for pid, p in prods.items():
            if pid == anchor["product_id"]:
                continue
            # Prefer same category strongly so similar items stay coherent
            same_cat = p["category"] == anchor["category"]
            same_sub = bool(p["sub_category"] and p["sub_category"] == anchor["sub_category"])
            same_brand = bool(p["brand"] and anchor["brand"] and p["brand"].lower() == anchor["brand"].lower() and p["brand"] != "OEM")
            shared_colors = bool(anchor_colors and (anchor_colors & set(p.get("colors") or [])))

            cos_sim = float(np.dot(anchor_vec, vecs[p2i[pid]])) if (anchor_vec is not None and pid in p2i) else 0.0
            if not same_cat and cos_sim < 0.72:
                continue

            price_sim = _log_price_proximity(anchor["price"], p["price"])
            attr_score = (
                (0.45 if same_cat else 0.0)
                + (0.25 if same_sub else 0.0)
                + (0.18 if same_brand else 0.0)
                + (0.12 if shared_colors else 0.0)
            )
            q_adj = compute_gentle_quality_adjustment(p["rating"], p["review_count"], p["sold_count"])
            total = (0.56 * cos_sim) + (0.22 * price_sim) + (0.22 * attr_score) + q_adj

            if same_brand and same_sub:
                reason = f"Cùng hãng {p['brand']} & cùng phân khúc"
            elif same_sub and price_sim >= 0.72:
                reason = "Cùng dòng sản phẩm & tầm giá"
            elif same_brand:
                reason = f"Cùng thương hiệu {p['brand']}"
            elif shared_colors and same_cat:
                reason = "Cùng ngành & có tông màu tương đồng"
            else:
                reason = f"Tương tự trong {p['category']}"

            candidates.append((pid, total, reason))

        candidates.sort(key=lambda x: x[1], reverse=True)
        chosen = self._mmr_select(candidates, limit=limit, lambda_div=0.76, prods=prods)
        items = [self._format_card(prods[pid], vmap.get(pid, []), sc, rsn) for pid, sc, rsn in chosen]
        return {
            "mode": "similar",
            "anchor_product_id": anchor["product_id"],
            "anchor_name": anchor["name"],
            "items": items,
        }

    # 2. Personalized Session Recommender ("Gợi ý dành riêng cho bạn")
    def recommend_for_session(self, session_id: str, limit: int = 8) -> dict[str, Any]:
        conn = self._conn()
        try:
            prods, vmap = self._load_catalog_snapshot(conn)
            events = fetch_session_events(conn, session_id, limit=25)
            cart = get_cart(conn, session_id)
        finally:
            conn.close()

        # Merge cart items as high-intent signals
        signal_list: list[tuple[str, str]] = [(e["product_id"], e["event_type"]) for e in events]
        for cit in cart.get("items") or []:
            signal_list.insert(0, (cit["product_id"], "add_to_cart"))

        # Keep valid signals belonging to products in catalog
        valid_signals = [(pid, et) for pid, et in signal_list if pid in prods]
        interacted_pids = {pid for pid, _ in valid_signals}

        # Cold-Start: no session history yet -> balanced multi-category discovery (not rating-starved!)
        if not valid_signals:
            return self._cold_start_discovery(prods, vmap, limit=limit)

        vecs = self.search_engine.vectors
        p2i = self.search_engine.pid_to_idx

        # Build time-decayed weighted Session User Interest Vector
        user_vec: np.ndarray | None = None
        total_w = 0.0
        cat_weights: dict[str, float] = {}
        sub_weights: dict[str, float] = {}
        brand_weights: dict[str, float] = {}
        weighted_log_price = 0.0
        top_anchor_pid = valid_signals[0][0]
        top_anchor_event = valid_signals[0][1]

        for age_idx, (pid, etype) in enumerate(valid_signals[:20]):
            decay = 0.86**age_idx
            w = EVENT_WEIGHTS.get(etype, 1.0) * decay
            p = prods[pid]
            total_w += w
            cat_weights[p["category"]] = cat_weights.get(p["category"], 0.0) + w
            if p["sub_category"]:
                sub_weights[p["sub_category"]] = sub_weights.get(p["sub_category"], 0.0) + w
            if p["brand"] and p["brand"] != "OEM":
                brand_weights[p["brand"].lower()] = brand_weights.get(p["brand"].lower(), 0.0) + w
            weighted_log_price += math.log(max(1_000.0, float(p["price"]))) * w
            if vecs is not None and pid in p2i:
                v = vecs[p2i[pid]]
                user_vec = (v * w) if user_vec is None else (user_vec + v * w)

        if user_vec is not None:
            norm = float(np.linalg.norm(user_vec))
            if norm > 0:
                user_vec = (user_vec / norm).astype(np.float32)

        pref_price = int(round(math.exp(weighted_log_price / max(1e-6, total_w))))
        max_cat_w = max(cat_weights.values()) if cat_weights else 1.0
        anchor_short = prods[top_anchor_pid]["name"][:36]

        candidates: list[tuple[str, float, str]] = []
        for pid, p in prods.items():
            if pid in interacted_pids:
                continue
            cos_sim = float(np.dot(user_vec, vecs[p2i[pid]])) if (user_vec is not None and pid in p2i) else 0.0
            cat_aff = cat_weights.get(p["category"], 0.0) / max_cat_w
            sub_aff = min(1.0, sub_weights.get(p["sub_category"], 0.0) / max_cat_w) if p["sub_category"] else 0.0
            brand_aff = 1.0 if (p["brand"] and p["brand"].lower() in brand_weights) else 0.0
            price_sim = _log_price_proximity(pref_price, p["price"])
            q_adj = compute_gentle_quality_adjustment(p["rating"], p["review_count"], p["sold_count"])

            score = (
                (0.50 * cos_sim)
                + (0.20 * cat_aff)
                + (0.12 * sub_aff)
                + (0.10 * price_sim)
                + (0.08 * brand_aff)
                + q_adj
            )

            if top_anchor_event == "add_to_cart" and p["category"] == prods[top_anchor_pid]["category"]:
                reason = "Cùng gu với giỏ hàng của bạn"
            elif top_anchor_event == "wishlist" and cat_aff > 0.5:
                reason = "Tương tự sản phẩm bạn đã thả tim ♥"
            elif brand_aff > 0:
                reason = f"Cùng hãng {p['brand']} bạn quan tâm"
            elif cat_aff > 0.4:
                reason = f"Vì bạn vừa xem {anchor_short}..."
            else:
                reason = f"Gợi ý khám phá trong {p['category']}"

            candidates.append((pid, score, reason))

        candidates.sort(key=lambda x: x[1], reverse=True)
        # Keep diversity: max 3 items from the same category across an 8-item feed
        chosen = self._mmr_select(
            candidates,
            limit=limit,
            lambda_div=0.72,
            max_per_category=max(2, limit // 2),
            prods=prods,
        )
        items = [self._format_card(prods[pid], vmap.get(pid, []), sc, rsn) for pid, sc, rsn in chosen]
        return {
            "mode": "personalized_session",
            "is_cold_start": False,
            "signals_used": len(valid_signals),
            "preferred_price_band": pref_price,
            "items": items,
        }

    def _cold_start_discovery(
        self,
        prods: dict[str, dict[str, Any]],
        vmap: dict[str, list[dict[str, Any]]],
        limit: int = 8,
    ) -> dict[str, Any]:
        """Balanced multi-category discovery for brand-new visitors (avoids popularity/review starvation)."""
        by_cat: dict[str, list[tuple[str, float, str]]] = {}
        for pid, p in prods.items():
            # Richness score rewards complete catalog items (variants + discount + specs) + gentle quality nudge
            has_variants = 0.25 if len(vmap.get(pid, [])) >= 2 else (0.12 if p.get("colors") else 0.0)
            discount_score = min(0.25, (p["discount_rate"] / 100.0) * 0.65)
            specs_score = min(0.20, len(p.get("specs") or {}) * 0.025)
            q_adj = compute_gentle_quality_adjustment(p["rating"], p["review_count"], p["sold_count"])
            score = 0.30 + has_variants + discount_score + specs_score + q_adj

            if p["discount_rate"] >= 20:
                reason = f"Ưu đãi nổi bật -{p['discount_rate']}% trong {p['category']}"
            elif len(vmap.get(pid, [])) >= 2:
                reason = f"Đa dạng màu/size · {p['category']}"
            else:
                reason = f"Gợi ý tiêu biểu · {p['category']}"
            by_cat.setdefault(p["category"], []).append((pid, score, reason))

        for lst in by_cat.values():
            lst.sort(key=lambda x: x[1], reverse=True)

        # Round-robin across all 8 categories for guaranteed cross-category discovery
        cat_order = sorted(by_cat.keys())
        picked: list[tuple[str, float, str]] = []
        idx = 0
        while len(picked) < limit:
            added = False
            for cat in cat_order:
                if idx < len(by_cat[cat]) and len(picked) < limit:
                    picked.append(by_cat[cat][idx])
                    added = True
            if not added:
                break
            idx += 1

        items = [self._format_card(prods[pid], vmap.get(pid, []), sc, rsn) for pid, sc, rsn in picked]
        return {
            "mode": "cold_start_balanced",
            "is_cold_start": True,
            "signals_used": 0,
            "items": items,
        }

    # 3. Complementary Cross-Sell Recommender ("Thường mua kèm")
    def recommend_cross_sell(
        self,
        session_id: str,
        product_ids: list[str] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        conn = self._conn()
        try:
            prods, vmap = self._load_catalog_snapshot(conn)
            cart = get_cart(conn, session_id)
            events = fetch_session_events(conn, session_id, limit=10)
        finally:
            conn.close()

        anchor_ids: list[str] = []
        if product_ids:
            anchor_ids = [str(x) for x in product_ids if str(x) in prods]
        if not anchor_ids:
            anchor_ids = [it["product_id"] for it in (cart.get("items") or []) if it["product_id"] in prods]
        if not anchor_ids:
            anchor_ids = [e["product_id"] for e in events[:3] if e["product_id"] in prods]

        if not anchor_ids:
            return {
                "mode": "cross_sell",
                "anchor_product_ids": [],
                "items": self._cold_start_discovery(prods, vmap, limit=limit)["items"],
            }

        exclude_ids = set(anchor_ids) | {it["product_id"] for it in (cart.get("items") or [])}
        # Match complementary target rules from anchor products
        matched_targets: list[tuple[str, str, str, int]] = []  # (target_cat, kw, reason, anchor_price)
        for aid in anchor_ids[:3]:
            ap = prods[aid]
            hay = normalize_token_text(f"{ap['name']} {ap['sub_category']} {ap['category']}")
            for trigger_kws, targets in CROSS_SELL_RULES:
                if any(tk in hay for tk in trigger_kws):
                    for t_cat, t_kw, t_reason in targets:
                        matched_targets.append((t_cat, t_kw, t_reason, ap["price"]))
                    break

        if not matched_targets:
            return self.recommend_for_session(session_id, limit=limit)

        candidates: list[tuple[str, float, str]] = []
        seen_cand: set[str] = set()
        for pid, p in prods.items():
            if pid in exclude_ids:
                continue
            p_hay = normalize_token_text(f"{p['name']} {p['sub_category']}")
            best_local = -1.0
            best_reason = ""
            for t_cat, t_kw, t_reason, anchor_price in matched_targets:
                if p["category"] != t_cat:
                    continue
                if t_kw not in p_hay:
                    continue
                # Accessories / complementary items ideally sit at 8%..85% of anchor price (or reasonable range)
                ratio = p["price"] / max(50_000.0, float(anchor_price))
                price_fit = 1.0 if 0.08 <= ratio <= 0.85 else (0.72 if ratio <= 1.5 else 0.45)
                q_adj = compute_gentle_quality_adjustment(p["rating"], p["review_count"], p["sold_count"])
                sc = 0.65 + 0.25 * price_fit + min(0.10, p["discount_rate"] / 400.0) + q_adj
                if sc > best_local:
                    best_local = sc
                    best_reason = t_reason
            if best_local > 0 and pid not in seen_cand:
                seen_cand.add(pid)
                candidates.append((pid, best_local, best_reason))

        candidates.sort(key=lambda x: x[1], reverse=True)
        chosen = self._mmr_select(candidates, limit=limit, lambda_div=0.70, max_per_category=2, prods=prods)
        items = [self._format_card(prods[pid], vmap.get(pid, []), sc, rsn) for pid, sc, rsn in chosen]
        return {
            "mode": "cross_sell",
            "anchor_product_ids": anchor_ids,
            "items": items,
        }
