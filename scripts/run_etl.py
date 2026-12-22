"""ETL pipeline: normalize raw Tiki data, extract product variants/colors/specs,
run CV dominant-color extraction on missing-color items, populate SQLite + FTS5 + Embeddings.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopmind.config import DATA_DIR, PROCESSED_DIR, RAW_DIR, settings
from shopmind.cv_color import batch_extract_colors_from_urls
from shopmind.db import db_session, get_catalog_stats, init_db
from shopmind.embeddings import EmbeddingEngine, save_embedding_index
from shopmind.text_utils import (
    NON_COLOR_CATEGORIES,
    clean_whitespace,
    deduplicate_preserve_order,
    extract_colors_from_text,
    is_color_option_name,
    is_size_option_name,
    normalize_color,
    strip_accents,
)


def strip_html(html_text: str | None, max_len: int = 2400) -> str:
    if not html_text:
        return ""
    soup = BeautifulSoup(html_text, "html.parser")
    text = clean_whitespace(soup.get_text(" ", strip=True))
    return text[:max_len]


def parse_specs(raw_specs: list[dict[str, Any]] | None) -> dict[str, str]:
    specs: dict[str, str] = {}
    for group in raw_specs or []:
        for attr in group.get("attributes") or []:
            k = clean_whitespace(str(attr.get("name") or ""))
            v = strip_html(str(attr.get("value") or ""), max_len=240)
            if k and v and k not in specs:
                specs[k] = v
    return specs


def parse_tiki_variants(
    raw: dict[str, Any],
    category: str,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Extract normalized variants, canonical colors, and sizes from Tiki configurable fields."""
    pid = str(raw["id"])
    base_price = int(raw.get("price") or 0)
    base_img = raw.get("thumbnail_url") or ""

    # Determine which option slot (option1 / option2 / option3) represents color vs size
    color_slots: set[str] = set()
    size_slots: set[str] = set()
    option_values_by_code: dict[str, list[str]] = {}

    for opt in raw.get("configurable_options") or []:
        code = str(opt.get("code") or "")
        opt_name = str(opt.get("name") or "")
        vals = [clean_whitespace(str(v.get("label") or "")) for v in (opt.get("values") or []) if v.get("label")]
        option_values_by_code[code] = vals

        if category not in NON_COLOR_CATEGORIES:
            if is_color_option_name(opt_name):
                color_slots.add(code)
            elif is_size_option_name(opt_name):
                size_slots.add(code)
            else:
                # Infer color slot if >=50% of its labels normalize cleanly to canonical colors
                color_hits = sum(1 for v in vals if normalize_color(v) is not None)
                if vals and color_hits >= max(1, int(len(vals) * 0.5)):
                    color_slots.add(code)
                elif vals:
                    size_slots.add(code)

    variants: list[dict[str, Any]] = []
    colors: list[str] = []
    sizes: list[str] = []

    for cp in raw.get("configurable_products") or []:
        vid = str(cp.get("id") or "")
        if not vid:
            continue
        c_raw = ""
        s_raw = ""
        for code in ("option1", "option2", "option3"):
            val = clean_whitespace(str(cp.get(code) or ""))
            if not val:
                continue
            if code in color_slots and not c_raw:
                c_raw = val
            elif code in size_slots and not s_raw:
                s_raw = val
            elif category not in NON_COLOR_CATEGORIES and not c_raw and normalize_color(val):
                c_raw = val
            elif not s_raw:
                s_raw = val

        c_norm = normalize_color(c_raw) or ""
        if c_norm:
            colors.append(c_norm)
        elif c_raw and category not in NON_COLOR_CATEGORIES:
            # Keep original clean shade label (e.g. lipstick shade "01 Đỏ Cherry" -> normalized above, else keep raw)
            colors.append(c_raw)

        if s_raw:
            sizes.append(s_raw)

        img = cp.get("thumbnail_url") or ""
        if not img and cp.get("images"):
            first_img = cp["images"][0]
            img = first_img.get("medium_url") or first_img.get("large_url") or first_img.get("base_url") or ""
        img = img or base_img

        inv = str(cp.get("inventory_status") or "available").lower()
        in_stock = 1 if inv == "available" else 0
        v_price = int(cp.get("price") or base_price)

        variants.append(
            {
                "variant_id": vid,
                "product_id": pid,
                "sku": str(cp.get("sku") or ""),
                "name": clean_whitespace(str(cp.get("name") or raw.get("name") or "")),
                "color": c_norm or (c_raw if category not in NON_COLOR_CATEGORIES else ""),
                "color_raw": c_raw,
                "size": s_raw,
                "size_raw": s_raw,
                "price": v_price,
                "in_stock": in_stock,
                "image_url": img,
            }
        )

    # Also check option labels if configurable_products was empty
    if not variants and category not in NON_COLOR_CATEGORIES:
        for code in color_slots:
            for val in option_values_by_code.get(code, []):
                c_norm = normalize_color(val)
                if c_norm:
                    colors.append(c_norm)
        for code in size_slots:
            sizes.extend(option_values_by_code.get(code, []))

    return variants, deduplicate_preserve_order(colors), deduplicate_preserve_order(sizes)


def normalize_product_record(raw: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid = str(raw["id"])
    name = clean_whitespace(str(raw.get("name") or ""))
    category = str(raw.get("_assigned_category") or "")
    breadcrumbs = [clean_whitespace(str(b.get("name") or "")) for b in (raw.get("breadcrumbs") or []) if b.get("name")]
    b0 = breadcrumbs[0] if breadcrumbs else ""
    if b0 == "Nhà Sách Tiki":
        category = "Sách"
    elif b0 in ("Balo và Vali", "Giày - Dép nam", "Giày - Dép nữ", "Túi thời trang nam", "Túi thời trang nữ"):
        category = "Giày dép & Balo"
    elif b0 in ("Thời trang nam", "Thời trang nữ"):
        category = "Thời trang"
    elif not category:
        category = b0 or "Khác"
    sub_category = breadcrumbs[-2] if len(breadcrumbs) >= 2 else (b0 or category)

    brand = clean_whitespace(str((raw.get("brand") or {}).get("name") or ""))
    if brand.lower() in {"oem", "no brand", "không có thương hiệu"}:
        brand = "OEM"

    price = int(raw.get("price") or 0)
    original_price = int(raw.get("original_price") or price)
    if original_price < price:
        original_price = price
    discount_rate = int(raw.get("discount_rate") or (round((1 - price / original_price) * 100) if original_price > 0 else 0))

    rating = round(float(raw.get("rating_average") or 0.0), 2)
    review_count = int(raw.get("review_count") or 0)
    sold_count = int((raw.get("quantity_sold") or {}).get("value") or (raw.get("all_time_quantity_sold") or 0))

    seller = raw.get("current_seller") or {}
    shop_name = clean_whitespace(str(seller.get("name") or "Tiki Trading"))
    shop_location = clean_whitespace(str(seller.get("store_location") or "Việt Nam"))

    inv_status = str(raw.get("inventory_status") or "available").lower()
    in_stock = 1 if inv_status == "available" else 0

    short_desc = strip_html(raw.get("short_description"), max_len=500)
    description = strip_html(raw.get("description"), max_len=2400)
    specs = parse_specs(raw.get("specifications"))

    variants, colors, sizes = parse_tiki_variants(raw, category)
    color_source = "none"

    if category not in NON_COLOR_CATEGORIES:
        if colors:
            color_source = "catalog"
        else:
            # Try explicit color spec first (e.g., "Màu sắc": "Đen")
            spec_colors: list[str] = []
            for sk, sv in specs.items():
                if is_color_option_name(sk):
                    for part in sv.replace("/", ",").split(","):
                        c = normalize_color(part)
                        if c:
                            spec_colors.append(c)
            if spec_colors:
                colors = deduplicate_preserve_order(spec_colors)
                color_source = "text"
            else:
                title_colors = extract_colors_from_text(name)
                if title_colors:
                    colors = title_colors
                    color_source = "text"

    image_url = raw.get("thumbnail_url") or ""
    if not image_url and raw.get("images"):
        image_url = raw["images"][0].get("medium_url") or raw["images"][0].get("base_url") or ""
    url_path = raw.get("url_path") or ""
    product_url = raw.get("short_url") or (f"https://tiki.vn/{url_path}" if url_path else f"https://tiki.vn/product-p{pid}.html")

    record = {
        "product_id": pid,
        "name": name,
        "category": category,
        "sub_category": sub_category,
        "brand": brand,
        "price": price,
        "original_price": original_price,
        "discount_rate": discount_rate,
        "rating": rating,
        "review_count": review_count,
        "sold_count": sold_count,
        "shop_name": shop_name,
        "shop_location": shop_location,
        "in_stock": in_stock,
        "short_description": short_desc,
        "description": description,
        "specs": specs,
        "colors": colors,
        "sizes": sizes,
        "color_source": color_source,
        "vision_color_meta": {},
        "image_url": image_url,
        "product_url": product_url,
    }
    return record, variants


def build_embedding_document(prod: dict[str, Any]) -> str:
    specs_str = " | ".join(f"{k}: {v}" for k, v in list(prod["specs"].items())[:8])
    colors_str = ", ".join(prod["colors"])
    sizes_str = ", ".join(prod["sizes"][:8])
    parts = [
        prod["name"],
        f"Danh mục: {prod['category']} - {prod['sub_category']}",
        f"Thương hiệu: {prod['brand']}" if prod["brand"] else "",
        f"Màu sắc: {colors_str}" if colors_str else "",
        f"Phân loại: {sizes_str}" if sizes_str else "",
        f"Thông số: {specs_str}" if specs_str else "",
        prod["short_description"][:280],
    ]
    return clean_whitespace(" . ".join(p for p in parts if p))


def build_fts_fields(prod: dict[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    """Store both diacritic and accent-folded tokens in FTS5 so accentless queries match seamlessly."""
    def dual(text: str) -> str:
        c = clean_whitespace(text)
        f = strip_accents(c)
        return f"{c} {f}" if f and f != c.lower() else c

    colors_joined = " ".join(prod["colors"])
    specs_joined = " ".join(f"{k} {v}" for k, v in prod["specs"].items())
    desc_joined = f"{prod['short_description']} {prod['description'][:800]}"
    return (
        dual(prod["name"]),
        dual(prod["brand"]),
        dual(prod["category"]),
        dual(prod["sub_category"]),
        dual(colors_joined),
        dual(specs_joined),
        dual(desc_joined),
    )


async def run_etl(skip_cv: bool = False) -> None:
    t0 = time.time()
    products_raw_path = RAW_DIR / "products_raw.jsonl"
    reviews_raw_path = RAW_DIR / "reviews_raw.jsonl"

    if not products_raw_path.exists():
        raise FileNotFoundError(f"Raw products file not found: {products_raw_path}. Run scripts/crawl_tiki.py first.")

    # 1. Parse raw products (deduplicated by product_id)
    products_by_id: dict[str, dict[str, Any]] = {}
    variants_by_pid: dict[str, list[dict[str, Any]]] = {}

    with products_raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            if not raw.get("id") or not raw.get("name") or not (raw.get("price") or 0):
                continue
            prod, vars_list = normalize_product_record(raw)
            products_by_id[prod["product_id"]] = prod
            variants_by_pid[prod["product_id"]] = vars_list

    print(f"[ETL] Parsed {len(products_by_id)} unique products.")

    # 2. CV Attribute Extraction for colorable products missing color tags
    missing_color_targets = [
        (pid, prod["image_url"])
        for pid, prod in products_by_id.items()
        if prod["color_source"] == "none"
        and prod["category"] not in NON_COLOR_CATEGORIES
        and prod["image_url"]
    ]
    print(f"[ETL] Colorable products missing color labels (eligible for CV extraction): {len(missing_color_targets)}")

    cv_applied = 0
    if not skip_cv and missing_color_targets:
        cv_results = await batch_extract_colors_from_urls(missing_color_targets, concurrency=10)
        for pid, res in cv_results.items():
            if res.confidence >= 0.45:
                prod = products_by_id[pid]
                extracted_colors = [res.color]
                if res.secondary_color and res.dominant_ratio < 0.65:
                    extracted_colors.append(res.secondary_color)
                prod["colors"] = extracted_colors
                prod["color_source"] = "vision_extracted"
                prod["vision_color_meta"] = res.to_dict()
                cv_applied += 1
        print(f"[ETL] CV Color Extraction succeeded for {cv_applied}/{len(missing_color_targets)} products.")

    # 3. Parse reviews (only for existing products, deduplicated)
    reviews_by_id: dict[str, dict[str, Any]] = {}
    if reviews_raw_path.exists():
        with reviews_raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rev = json.loads(line)
                pid = str(rev.get("product_id") or "")
                rid = str(rev.get("review_id") or "")
                content = clean_whitespace(str(rev.get("content") or ""))
                if not pid or pid not in products_by_id or not rid or len(content) < 6:
                    continue
                v_attrs = rev.get("variant_attributes") or []
                v_text = ", ".join(str(x) for x in v_attrs) if isinstance(v_attrs, list) else str(v_attrs)
                reviews_by_id[rid] = {
                    "review_id": rid,
                    "product_id": pid,
                    "rating": max(1, min(5, int(rev.get("rating") or 5))),
                    "title": clean_whitespace(str(rev.get("title") or "")),
                    "content": content,
                    "variant_text": v_text,
                    "created_at": rev.get("created_at"),
                    "thank_count": int(rev.get("thank_count") or 0),
                    "is_verified": 1 if rev.get("is_verified", True) else 0,
                }
    print(f"[ETL] Parsed {len(reviews_by_id)} cleaned reviews.")

    # 4. Save processed JSONL snapshots for transparency & inspection
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with (PROCESSED_DIR / "products.jsonl").open("w", encoding="utf-8") as pf:
        for prod in products_by_id.values():
            out = dict(prod)
            out["variants"] = variants_by_pid.get(prod["product_id"], [])
            pf.write(json.dumps(out, ensure_ascii=False) + "\n")
    with (PROCESSED_DIR / "reviews.jsonl").open("w", encoding="utf-8") as rf:
        for rev in reviews_by_id.values():
            rf.write(json.dumps(rev, ensure_ascii=False) + "\n")

    # 5. Populate SQLite + FTS5
    init_db(settings.db_path, reset_catalog=True)
    ordered_pids = list(products_by_id.keys())

    with db_session(settings.db_path) as conn:
        for pid in ordered_pids:
            prod = products_by_id[pid]
            fts_tuple = build_fts_fields(prod)
            search_text = " ".join(fts_tuple)
            conn.execute(
                """
                INSERT INTO products (
                    product_id, name, category, sub_category, brand,
                    price, original_price, discount_rate, rating, review_count, sold_count,
                    shop_name, shop_location, in_stock, short_description, description,
                    specs_json, colors_json, sizes_json, color_source, vision_color_meta_json,
                    image_url, product_url, search_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prod["product_id"],
                    prod["name"],
                    prod["category"],
                    prod["sub_category"],
                    prod["brand"],
                    prod["price"],
                    prod["original_price"],
                    prod["discount_rate"],
                    prod["rating"],
                    prod["review_count"],
                    prod["sold_count"],
                    prod["shop_name"],
                    prod["shop_location"],
                    prod["in_stock"],
                    prod["short_description"],
                    prod["description"],
                    json.dumps(prod["specs"], ensure_ascii=False),
                    json.dumps(prod["colors"], ensure_ascii=False),
                    json.dumps(prod["sizes"], ensure_ascii=False),
                    prod["color_source"],
                    json.dumps(prod["vision_color_meta"], ensure_ascii=False),
                    prod["image_url"],
                    prod["product_url"],
                    search_text,
                ),
            )
            conn.execute(
                """
                INSERT INTO products_fts (
                    product_id, name, brand, category, sub_category, colors_text, specs_text, description_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, *fts_tuple),
            )
            for v in variants_by_pid.get(pid, []):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO variants (
                        variant_id, product_id, sku, name, color, color_raw, size, size_raw,
                        price, in_stock, image_url
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        v["variant_id"],
                        v["product_id"],
                        v["sku"],
                        v["name"],
                        v["color"],
                        v["color_raw"],
                        v["size"],
                        v["size_raw"],
                        v["price"],
                        v["in_stock"],
                        v["image_url"],
                    ),
                )

        for rev in reviews_by_id.values():
            conn.execute(
                """
                INSERT OR REPLACE INTO reviews (
                    review_id, product_id, rating, title, content, variant_text,
                    created_at, thank_count, is_verified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev["review_id"],
                    rev["product_id"],
                    rev["rating"],
                    rev["title"],
                    rev["content"],
                    rev["variant_text"],
                    rev["created_at"],
                    rev["thank_count"],
                    rev["is_verified"],
                ),
            )

        stats = get_catalog_stats(conn)

    # 6. Build Semantic Embeddings for Hybrid Search
    print(f"[ETL] Building semantic embeddings with provider={settings.embedding_provider}...")
    emb_engine = EmbeddingEngine(settings.embedding_provider)
    docs = [build_embedding_document(products_by_id[pid]) for pid in ordered_pids]
    tfidf_path = DATA_DIR / "tfidf_fallback.pkl"
    vectors, actual_provider = emb_engine.fit_and_embed_documents(docs, tfidf_artifact_path=tfidf_path)
    save_embedding_index(settings.embeddings_path, ordered_pids, vectors, actual_provider)

    stats["embedding_provider"] = actual_provider
    stats["embedding_dim"] = int(vectors.shape[1])
    with (PROCESSED_DIR / "etl_stats.json").open("w", encoding="utf-8") as sf:
        json.dump(stats, sf, ensure_ascii=False, indent=2)

    print(f"\n[ETL] Completed in {time.time() - t0:.1f}s!")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    skip_cv_flag = "--skip-cv" in sys.argv
    asyncio.run(run_etl(skip_cv=skip_cv_flag))
