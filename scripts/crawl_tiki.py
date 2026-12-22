"""Respectful multi-category Tiki public catalog & review collector (scaled to 100-120 items/category).

Fetches ~880-960 real Vietnamese products across 8 diverse e-commerce categories
(including configurable color/size variants, specifications, images, and
balanced 1-5 star reviews) and saves resumable JSONL files into data/raw/.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopmind.config import RAW_DIR


LISTING_URL = "https://tiki.vn/api/v2/products"
DETAIL_URL = "https://tiki.vn/api/v2/products/{product_id}"
REVIEWS_URL = "https://tiki.vn/api/v2/reviews"

HEADERS = {
    "User-Agent": "ShopMind-Research-Demo/0.2 (Educational AI Shopping Assistant)",
    "Accept": "application/json",
}

# Target 110-115 products per category across 8 categories (~880-920 products total)
CATEGORY_PLAN: list[dict[str, Any]] = [
    {
        "category": "Điện thoại & Máy tính bảng",
        "target": 106,
        "queries": [
            ("điện thoại samsung", 40),
            ("điện thoại xiaomi", 40),
            ("điện thoại iphone", 30),
            ("điện thoại oppo", 35),
            ("máy tính bảng", 35),
            ("đồng hồ thông minh", 40),
            ("sạc dự phòng", 35),
        ],
    },
    {
        "category": "Laptop & Thiết bị tin học",
        "target": 106,
        "queries": [
            ("laptop chính hãng", 40),
            ("laptop gaming", 30),
            ("bàn phím cơ", 40),
            ("chuột không dây", 40),
            ("màn hình máy tính", 35),
            ("ổ cứng ssd", 35),
            ("webcam mic máy tính", 30),
        ],
    },
    {
        "category": "Tai nghe & Thiết bị âm thanh",
        "target": 106,
        "queries": [
            ("tai nghe bluetooth", 40),
            ("tai nghe chống ồn", 40),
            ("tai nghe chụp tai", 40),
            ("tai nghe nhét tai sony", 35),
            ("loa bluetooth mini", 40),
            ("loa máy tính", 35),
            ("micro thu âm", 30),
        ],
    },
    {
        "category": "Thời trang",
        "target": 106,
        "queries": [
            ("áo thun nam cotton", 40),
            ("áo polo nam", 40),
            ("áo sơ mi nam", 35),
            ("áo khoác chống nắng", 40),
            ("váy đầm nữ", 40),
            ("quần jean nam", 35),
            ("áo hoodie nỉ", 35),
        ],
    },
    {
        "category": "Giày dép & Balo",
        "target": 106,
        "queries": [
            ("giày thể thao chạy bộ", 40),
            ("giày sneaker nam nữ", 40),
            ("dép sandal", 35),
            ("balo laptop chống nước", 40),
            ("túi đeo chéo", 40),
            ("vali kéo du lịch", 35),
        ],
    },
    {
        "category": "Điện gia dụng & Nhà cửa",
        "target": 106,
        "queries": [
            ("nồi chiên không dầu", 35),
            ("bình giữ nhiệt", 40),
            ("máy lọc không khí", 35),
            ("nồi cơm điện", 35),
            ("ấm siêu tốc", 35),
            ("máy xay sinh tố", 35),
            ("quạt đứng quạt tích điện", 35),
            ("máy hút bụi cầm tay", 35),
        ],
    },
    {
        "category": "Làm đẹp & Chăm sóc cá nhân",
        "target": 106,
        "queries": [
            ("son môi chính hãng", 40),
            ("son kem lì", 40),
            ("kem chống nắng", 40),
            ("sữa rửa mặt", 40),
            ("nước tẩy trang", 35),
            ("serum dưỡng da", 35),
            ("máy sấy tóc", 35),
            ("bàn chải điện", 35),
        ],
    },
    {
        "category": "Sách",
        "target": 105,
        "queries": [
            ("sách kỹ năng sống", 40),
            ("sách kinh tế tài chính", 40),
            ("tiểu thuyết văn học", 40),
            ("sách tâm lý học", 40),
            ("sách lập trình công nghệ", 35),
            ("sách lịch sử khoa học", 35),
        ],
    },
]


async def fetch_json(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any] | None = None,
    retries: int = 5,
) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            resp = await client.get(url, params=params, timeout=16.0)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait_s = 5.0 * (attempt + 1)
                await asyncio.sleep(wait_s)
                continue
            if resp.status_code in (500, 502, 503, 504):
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            return None
        except (httpx.HTTPError, json.JSONDecodeError):
            await asyncio.sleep(1.2 * (attempt + 1))
    return None


async def discover_category_candidates(
    client: httpx.AsyncClient,
    category_cfg: dict[str, Any],
    seen_global: set[int],
    needed: int,
) -> list[dict[str, Any]]:
    """Search Tiki public listings across queries + pages, ensuring diverse subcategory coverage."""
    if needed <= 0:
        return []

    per_query_buckets: list[list[dict[str, Any]]] = []
    seen_local: set[int] = set()

    for query, limit in category_cfg["queries"]:
        bucket: list[dict[str, Any]] = []
        # Pull up to 2 pages per query to guarantee plenty of unique items
        for page in (1, 2):
            data = await fetch_json(
                client,
                LISTING_URL,
                params={"limit": min(40, limit), "page": page, "q": query, "sort": "top_seller"},
            )
            if not data:
                await asyncio.sleep(0.5)
                break
            items = data.get("data", [])
            if not items:
                break
            for item in items:
                pid = item.get("id")
                if not pid or pid in seen_global or pid in seen_local:
                    continue
                price = item.get("price") or 0
                if price <= 0:
                    continue
                seen_local.add(pid)
                bucket.append(
                    {
                        "id": pid,
                        "assigned_category": category_cfg["category"],
                        "source_query": query,
                        "review_count": item.get("review_count") or 0,
                        "sold": (item.get("quantity_sold") or {}).get("value") or 0,
                        "thumbnail_url": item.get("thumbnail_url") or "",
                    }
                )
            await asyncio.sleep(0.32)
            if len(bucket) >= limit:
                break

        bucket.sort(key=lambda x: (x["review_count"] >= 3, x["review_count"], x["sold"]), reverse=True)
        if bucket:
            per_query_buckets.append(bucket)

    # Round-robin across query buckets so every subcategory (e.g., lipsticks, laptops, backpacks) gets fair representation
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < needed:
        added_any = False
        for b in per_query_buckets:
            if idx < len(b) and len(selected) < needed:
                selected.append(b[idx])
                seen_global.add(b[idx]["id"])
                added_any = True
        if not added_any:
            break
        idx += 1

    return selected


async def fetch_product_and_reviews(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    cand: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    pid = cand["id"]
    async with sem:
        detail = await fetch_json(client, DETAIL_URL.format(product_id=pid))
        if not detail or not detail.get("name"):
            await asyncio.sleep(0.35)
            return None, []
        detail["_assigned_category"] = cand["assigned_category"]
        detail["_source_query"] = cand["source_query"]

        reviews_collected: list[dict[str, Any]] = []
        seen_rids: set[int] = set()

        review_count = detail.get("review_count") or cand.get("review_count") or 0
        if review_count > 0:
            rev_top = await fetch_json(
                client,
                REVIEWS_URL,
                params={"product_id": pid, "limit": 12, "sort": "score|desc"},
            )
            if rev_top:
                for rev in rev_top.get("data", []):
                    rid = rev.get("id")
                    content = (rev.get("content") or "").strip()
                    if rid and rid not in seen_rids and len(content) >= 6:
                        seen_rids.add(rid)
                        reviews_collected.append(
                            {
                                "review_id": str(rid),
                                "product_id": str(pid),
                                "rating": int(rev.get("rating") or 5),
                                "title": (rev.get("title") or "").strip(),
                                "content": content,
                                "variant_attributes": rev.get("product_attributes") or [],
                                "created_at": rev.get("created_at"),
                                "thank_count": int(rev.get("thank_count") or 0),
                                "is_verified": bool((rev.get("created_by") or {}).get("purchased")),
                            }
                        )

            low_count = sum(1 for r in reviews_collected if r["rating"] <= 3)
            stars_info = (rev_top or {}).get("stars") or {}
            has_low_stars = any(
                int((stars_info.get(str(s)) or {}).get("count") or 0) > 0 for s in (1, 2, 3)
            )
            if low_count < 4 and has_low_stars:
                rev_low = await fetch_json(
                    client,
                    REVIEWS_URL,
                    params={"product_id": pid, "limit": 8, "sort": "stars|asc"},
                )
                if rev_low:
                    for rev in rev_low.get("data", []):
                        rid = rev.get("id")
                        content = (rev.get("content") or "").strip()
                        rating = int(rev.get("rating") or 5)
                        if rid and rid not in seen_rids and rating <= 3 and len(content) >= 6:
                            seen_rids.add(rid)
                            reviews_collected.append(
                                {
                                    "review_id": str(rid),
                                    "product_id": str(pid),
                                    "rating": rating,
                                    "title": (rev.get("title") or "").strip(),
                                    "content": content,
                                    "variant_attributes": rev.get("product_attributes") or [],
                                    "created_at": rev.get("created_at"),
                                    "thank_count": int(rev.get("thank_count") or 0),
                                    "is_verified": bool((rev.get("created_by") or {}).get("purchased")),
                                }
                            )
                            if sum(1 for r in reviews_collected if r["rating"] <= 3) >= 4:
                                break

        await asyncio.sleep(0.35)
        return detail, reviews_collected[:14]


def _canonical_cat_from_raw(obj: dict[str, Any]) -> str:
    breadcrumbs = [str(b.get("name") or "").strip() for b in (obj.get("breadcrumbs") or []) if b.get("name")]
    b0 = breadcrumbs[0] if breadcrumbs else ""
    if b0 == "Nhà Sách Tiki":
        return "Sách"
    if b0 in ("Balo và Vali", "Giày - Dép nam", "Giày - Dép nữ", "Túi thời trang nam", "Túi thời trang nữ"):
        return "Giày dép & Balo"
    if b0 in ("Thời trang nam", "Thời trang nữ"):
        return "Thời trang"
    return str(obj.get("_assigned_category") or b0 or "Khác")


async def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    products_path = RAW_DIR / "products_raw.jsonl"
    reviews_path = RAW_DIR / "reviews_raw.jsonl"

    existing_ids: set[int] = set()
    existing_per_cat: dict[str, int] = {}
    if products_path.exists():
        with products_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        pid = obj.get("id")
                        if pid and int(pid) not in existing_ids:
                            existing_ids.add(int(pid))
                            cat = _canonical_cat_from_raw(obj)
                            existing_per_cat[cat] = existing_per_cat.get(cat, 0) + 1
                    except json.JSONDecodeError:
                        pass

    t0 = time.time()
    print(f"[Tiki Collector] Existing unique products: {len(existing_ids)} | per category: {existing_per_cat}")

    async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True) as client:
        all_candidates: list[dict[str, Any]] = []
        seen_global = set(existing_ids)

        # Fetch least-populated categories first
        sorted_plan = sorted(
            CATEGORY_PLAN,
            key=lambda cfg: existing_per_cat.get(cfg["category"], 0),
        )
        for cfg in sorted_plan:
            have = existing_per_cat.get(cfg["category"], 0)
            needed = max(0, cfg["target"] - have)
            cat_cands = await discover_category_candidates(client, cfg, seen_global, needed=needed)
            print(f"  - {cfg['category']} (have {have}/{cfg['target']}): discovered {len(cat_cands)} new candidates")
            all_candidates.extend(cat_cands)

        print(f"[Tiki Collector] Total new products to fetch: {len(all_candidates)}")
        sem = asyncio.Semaphore(3)
        tasks = [fetch_product_and_reviews(client, sem, cand) for cand in all_candidates]

        fetched_products = 0
        fetched_reviews = 0
        with (
            products_path.open("a", encoding="utf-8") as pf,
            reviews_path.open("a", encoding="utf-8") as rf,
        ):
            for idx, coro in enumerate(asyncio.as_completed(tasks), start=1):
                detail, revs = await coro
                if detail:
                    pf.write(json.dumps(detail, ensure_ascii=False) + "\n")
                    pf.flush()
                    fetched_products += 1
                    for rev in revs:
                        rf.write(json.dumps(rev, ensure_ascii=False) + "\n")
                        fetched_reviews += 1
                    rf.flush()
                if idx % 40 == 0 or idx == len(tasks):
                    print(
                        f"  Progress: {idx}/{len(tasks)} | "
                        f"saved {fetched_products} products, {fetched_reviews} reviews "
                        f"({time.time() - t0:.1f}s)"
                    )

    print(
        f"[Tiki Collector] Done in {time.time() - t0:.1f}s! "
        f"New products: {fetched_products}, new reviews: {fetched_reviews}. "
        f"Total raw products: {len(existing_ids) + fetched_products}."
    )


if __name__ == "__main__":
    asyncio.run(main())
