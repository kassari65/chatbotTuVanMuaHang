"""Automated Evaluation Benchmark for ShopMind VN.

Measures:
1. Hybrid Search quality (category hit rate & filter precision across Vietnamese queries)
2. Hard-filter precision (color + price constraint compliance)
3. All 3 Product-Variant Color Scenarios + Zero-Hallucination on non-color items (Books)
4. CV Dominant Color Extractor accuracy on controlled studio-background synthetic benchmarks
5. Budget Combo constraint satisfaction & Variant-aware Cart integrity
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopmind.config import PROCESSED_DIR, settings
from shopmind.cv_color import extract_dominant_color_from_bytes
from shopmind.db import get_catalog_stats, get_connection
from shopmind.search import HybridSearchEngine
from shopmind.tools import ShoppingToolkit


def make_studio_product_image(object_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    """Create a 160x160 e-commerce-like product photo (centered object on studio background + corner badge)."""
    img = Image.new("RGB", (160, 160), bg_rgb)
    draw = ImageDraw.Draw(img)
    # Draw centered product silhouette (~45% area)
    draw.rounded_rectangle([38, 34, 122, 126], radius=18, fill=object_rgb)
    # Add a small Tiki-like red promotional corner badge to test spatial robustness
    draw.rectangle([0, 0, 28, 14], fill=(220, 38, 38))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def eval_cv_color_extractor() -> dict[str, Any]:
    cases = [
        ("Đỏ", (205, 34, 42), (255, 255, 255)),
        ("Xanh dương", (38, 118, 224), (255, 255, 255)),
        ("Xanh lá", (40, 152, 72), (255, 255, 255)),
        ("Đen", (26, 28, 32), (255, 255, 255)),
        ("Hồng", (238, 122, 168), (255, 255, 255)),
        ("Vàng", (236, 198, 34), (255, 255, 255)),
        ("Tím", (128, 72, 194), (255, 255, 255)),
        ("Trắng", (245, 245, 247), (255, 255, 255)),
        ("Nâu", (122, 76, 44), (250, 250, 250)),
    ]
    passed = 0
    details = []
    for expected, obj_rgb, bg_rgb in cases:
        res = extract_dominant_color_from_bytes(make_studio_product_image(obj_rgb, bg_rgb))
        got = res.color if res else None
        ok = got == expected
        if ok:
            passed += 1
        details.append({"expected": expected, "predicted": got, "confidence": res.confidence if res else 0.0, "ok": ok})
    return {
        "passed": passed,
        "total": len(cases),
        "accuracy": round(passed / len(cases), 4),
        "details": details,
    }


def eval_search_and_filters(engine: HybridSearchEngine) -> dict[str, Any]:
    test_queries = [
        {"q": "tai nghe bluetooth chong on", "expected_cat": "Tai nghe", "color": None, "max_price": 2_000_000},
        {"q": "tai nghe mau trang", "expected_cat": "Tai nghe", "color": "Trắng", "max_price": 2_000_000},
        {"q": "ao thun nam cotton", "expected_cat": "Thời trang", "color": "Đen", "max_price": 600_000},
        {"q": "ban phim co khong day", "expected_cat": "Laptop", "color": None, "max_price": 3_000_000},
        {"q": "binh giu nhiet", "expected_cat": "Điện gia dụng", "color": None, "max_price": 800_000},
        {"q": "balo laptop chong nuoc", "expected_cat": "Giày dép & Balo", "color": "Đen", "max_price": 1_500_000},
        {"q": "kem chong nang", "expected_cat": "Làm đẹp", "color": None, "max_price": 600_000},
        {"q": "dien thoai samsung", "expected_cat": "Điện thoại", "color": None, "max_price": 15_000_000},
        {"q": "sach ky nang song", "expected_cat": "Sách", "color": None, "max_price": 300_000},
    ]

    cat_hits = 0
    filter_checks = 0
    filter_passes = 0
    per_query = []

    for tc in test_queries:
        res = engine.search(
            query=tc["q"],
            color=tc["color"],
            max_price=tc["max_price"],
            limit=5,
        )
        items = res["items"]
        hit = any(tc["expected_cat"].lower() in it["category"].lower() for it in items[:3])
        if hit:
            cat_hits += 1

        all_price_ok = all(it["price"] <= tc["max_price"] for it in items)
        all_color_ok = True
        if tc["color"]:
            all_color_ok = all(tc["color"] in (it["colors"] or []) for it in items)

        filter_checks += 1
        if all_price_ok and all_color_ok:
            filter_passes += 1

        per_query.append(
            {
                "query": tc["q"],
                "color": tc["color"],
                "max_price": tc["max_price"],
                "returned": len(items),
                "top3_category_hit": hit,
                "price_filter_ok": all_price_ok,
                "color_filter_ok": all_color_ok,
            }
        )

    return {
        "top3_category_hit_rate": round(cat_hits / len(test_queries), 4),
        "hard_filter_compliance_rate": round(filter_passes / filter_checks, 4),
        "per_query": per_query,
    }


def eval_three_color_scenarios(tk: ShoppingToolkit) -> dict[str, Any]:
    conn = get_connection(settings.db_path)
    try:
        # Scenario 2a & 2b: pick a product with catalog color variants
        multi_row = conn.execute(
            """
            SELECT product_id, colors_json FROM products
            WHERE color_source = 'catalog' AND LENGTH(colors_json) > 6
            LIMIT 1
            """
        ).fetchone()
        # Scenario 3: pick a book / no-color product
        book_row = conn.execute(
            "SELECT product_id FROM products WHERE color_source = 'none' LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    out: dict[str, Any] = {}
    if multi_row:
        pid = multi_row["product_id"]
        colors = json.loads(multi_row["colors_json"])
        existing_c = colors[0]
        # Pick a color guaranteed not in colors
        missing_c = next((c for c in ["Tím", "Vàng", "Hồng", "Cam", "Xanh lá", "Đỏ"] if c not in colors), "Tím")

        d_yes = tk.get_product_details(pid, requested_color=existing_c)
        d_no = tk.get_product_details(pid, requested_color=missing_c)
        out["case2_existing_color"] = {
            "product_id": pid,
            "requested_color": existing_c,
            "status": d_yes["color_check"].get("status"),
            "passed": d_yes["color_check"].get("matched") is True,
        }
        out["case2_missing_color_with_alternatives"] = {
            "product_id": pid,
            "requested_color": missing_c,
            "status": d_no["color_check"].get("status"),
            "alternatives_found": len(d_no["color_check"].get("alternatives_with_requested_color") or []),
            "passed": d_no["color_check"].get("matched") is False and d_no["color_check"].get("status") == "not_available",
        }

    if book_row:
        bpid = book_row["product_id"]
        d_none = tk.get_product_details(bpid, requested_color="Đỏ")
        out["case3_no_color_hallucination_guard"] = {
            "product_id": bpid,
            "color_source": d_none["color_source"],
            "colors": d_none["colors"],
            "status": d_none["color_check"].get("status"),
            "passed": d_none["color_source"] == "none" and d_none["colors"] == [] and d_none["color_check"].get("status") == "no_color_info",
        }

    return out


def eval_combo_and_cart(tk: ShoppingToolkit) -> dict[str, Any]:
    combo = tk.build_combo(budget=2_000_000, item_queries=["tai nghe", "balo", "bình giữ nhiệt"])
    combo_ok = bool(combo.get("found_within_budget")) and int(combo.get("total_price", 0)) <= 2_000_000

    # Variant-aware cart test
    sess = "__eval_session__"
    tk.clear_cart(sess)
    cart_ok = False
    if combo.get("items"):
        first = combo["items"][0]
        c = first["colors"][0] if first.get("colors") else None
        s = first["sizes"][0] if first.get("sizes") else None
        add_res = tk.add_to_cart(sess, first["product_id"], color=c, size=s, quantity=1)
        cart_ok = bool(add_res.get("success")) and add_res["cart"]["total_quantity"] == 1
    tk.clear_cart(sess)

    return {
        "combo_within_budget": combo_ok,
        "combo_total": combo.get("total_price"),
        "cart_variant_sync_ok": cart_ok,
    }


def eval_recommender_system(tk: ShoppingToolkit) -> dict[str, Any]:
    import numpy as np

    rec = tk.recommender
    vecs = tk.search_engine.vectors
    p2i = tk.search_engine.pid_to_idx

    # 1) Cold-start multi-category diversity (8-item feed should cover all 8 categories)
    cold = rec.recommend_for_session("__eval_cold_start__", limit=8)
    cold_cats = len({it["category"] for it in cold["items"]})

    # 2) Item-to-Item coherence & Intra-List Diversity (ILD) across 4 sample anchors
    conn = get_connection(settings.db_path)
    try:
        anchors = conn.execute(
            """
            SELECT product_id, category FROM products
            WHERE category IN ('Tai nghe & Thiết bị âm thanh', 'Thời trang', 'Laptop & Thiết bị tin học', 'Điện gia dụng & Nhà cửa')
            GROUP BY category
            """
        ).fetchall()
    finally:
        conn.close()

    coherence_hits = 0
    coherence_total = 0
    ild_values: list[float] = []
    for a in anchors:
        sim = rec.recommend_similar(a["product_id"], limit=4)
        items = sim["items"]
        for it in items:
            coherence_total += 1
            if it["category"] == a["category"]:
                coherence_hits += 1
        # Intra-list diversity = 1 - mean pairwise cosine similarity
        item_vecs = [vecs[p2i[it["product_id"]]] for it in items if vecs is not None and it["product_id"] in p2i]
        if len(item_vecs) >= 2:
            pair_sims = []
            for i in range(len(item_vecs)):
                for j in range(i + 1, len(item_vecs)):
                    pair_sims.append(float(np.dot(item_vecs[i], item_vecs[j])))
            ild_values.append(1.0 - (sum(pair_sims) / len(pair_sims)))

    # 3) Cross-sell complementary check for a Laptop/Phone anchor
    cs_res = rec.recommend_cross_sell("__eval_cs__", product_ids=[anchors[0]["product_id"]], limit=4) if anchors else {"items": []}

    return {
        "cold_start_categories_covered": cold_cats,
        "item_to_item_same_category_coherence": round(coherence_hits / max(1, coherence_total), 4),
        "mean_intra_list_diversity": round(sum(ild_values) / max(1, len(ild_values)), 4),
        "cross_sell_items_returned": len(cs_res.get("items") or []),
    }


def main() -> None:
    conn = get_connection(settings.db_path)
    try:
        stats = get_catalog_stats(conn)
    finally:
        conn.close()

    engine = HybridSearchEngine(db_path=settings.db_path, embeddings_path=settings.embeddings_path)
    tk = ShoppingToolkit(db_path=settings.db_path, search_engine=engine)

    report = {
        "catalog_stats": stats,
        "embedding_provider": engine.embedding_provider,
        "cv_color_benchmark": eval_cv_color_extractor(),
        "hybrid_search_eval": eval_search_and_filters(engine),
        "color_scenarios_eval": eval_three_color_scenarios(tk),
        "combo_and_cart_eval": eval_combo_and_cart(tk),
        "recsys_eval": eval_recommender_system(tk),
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "eval_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved evaluation report to: {out_path}")


if __name__ == "__main__":
    main()
