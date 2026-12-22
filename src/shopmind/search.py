"""AI-Native Hybrid Search Engine: SQLite FTS5 (BM25) + Dense Vector + RRF + Gemini Reranking.

No hardcoded domain synonym lists, accessory blocklists, or Vietnamese classifier tables:
- Hard SQL/variant filters handle exact price, color, size, brand, category, and stock.
- SQLite FTS5 BM25 + Vector Cosine Similarity retrieve top candidates in ~2ms.
- Gemini Flash Lite (llm_query.py) handles natural Vietnamese query understanding and
  semantic candidate filtering/reranking cleanly.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from shopmind.config import DATA_DIR, settings
from shopmind.db import deserialize_product, get_connection
from shopmind.embeddings import EmbeddingEngine, load_embedding_index
from shopmind.llm_query import search_brain
from shopmind.text_utils import (
    COLOR_HEX_MAP,
    build_fts_queries,
    normalize_color,
    normalize_token_text,
    strip_accents,
)


class HybridSearchEngine:
    """Combines SQL hard filters, FTS5 BM25, dense semantic vectors, and Gemini reranking."""

    def __init__(
        self,
        db_path: Path | None = None,
        embeddings_path: Path | None = None,
    ) -> None:
        self.db_path = db_path or settings.db_path
        self.embeddings_path = embeddings_path or settings.embeddings_path
        self.product_ids: list[str] = []
        self.pid_to_idx: dict[str, int] = {}
        self.vectors: np.ndarray | None = None
        self.embedding_provider: str = "none"
        self.embedder: EmbeddingEngine | None = None
        self.reload_index()

    def reload_index(self) -> None:
        loaded = load_embedding_index(self.embeddings_path)
        if loaded is None:
            self.product_ids = []
            self.pid_to_idx = {}
            self.vectors = None
            self.embedding_provider = "none"
            self.embedder = None
            return
        pids, vecs, provider = loaded
        self.product_ids = pids
        self.pid_to_idx = {pid: i for i, pid in enumerate(pids)}
        self.vectors = vecs
        self.embedding_provider = provider
        self.embedder = EmbeddingEngine(provider=provider)
        if provider == "tfidf":
            self.embedder.load_tfidf_artifact(DATA_DIR / "tfidf_fallback.pkl")

    def _connect(self) -> sqlite3.Connection:
        return get_connection(self.db_path)

    def _match_category_filter(self, product_cat: str, product_sub: str, requested_cat: str) -> bool:
        req_raw = (requested_cat or "").strip().lower()
        if not req_raw:
            return True
        cat_raw = (product_cat or "").strip().lower()
        sub_raw = (product_sub or "").strip().lower()
        if req_raw != strip_accents(req_raw):
            return req_raw in cat_raw or req_raw in sub_raw
        req = normalize_token_text(requested_cat)
        cat_norm = normalize_token_text(product_cat)
        if req == cat_norm or req in cat_norm:
            return True
        hay = normalize_token_text(f"{product_cat} {product_sub}")
        req_tokens = [t for t in req.split() if len(t) >= 3]
        return bool(req_tokens) and all(t in hay for t in req_tokens)

    def _match_color(
        self,
        prod: dict[str, Any],
        variants: list[dict[str, Any]],
        canonical_color: str | None,
        raw_color_norm: str,
        min_price: int | None = None,
        max_price: int | None = None,
    ) -> tuple[bool, dict[str, Any] | None, bool]:
        matching_vars = []
        for v in variants:
            v_color = v.get("color") or ""
            v_raw = normalize_token_text(v.get("color_raw") or "")
            if canonical_color:
                if v_color == canonical_color:
                    matching_vars.append(v)
            elif raw_color_norm and raw_color_norm in v_raw:
                matching_vars.append(v)

        if matching_vars:
            if min_price is not None or max_price is not None:
                price_vars = [
                    v
                    for v in matching_vars
                    if (min_price is None or v["price"] >= int(min_price))
                    and (max_price is None or v["price"] <= int(max_price))
                ]
                if price_vars:
                    matching_vars = price_vars
            matching_vars.sort(key=lambda x: (not x["in_stock"], x["price"]))
            return True, matching_vars[0], True

        prod_colors = prod.get("colors") or []
        if canonical_color:
            if canonical_color in prod_colors:
                return True, None, prod.get("color_source") in ("catalog", "text")
            return False, None, False

        for c in prod_colors:
            if raw_color_norm and raw_color_norm in normalize_token_text(c):
                return True, None, prod.get("color_source") in ("catalog", "text")
        return False, None, False

    def _match_size(self, prod: dict[str, Any], variants: list[dict[str, Any]], requested_size: str) -> bool:
        req = normalize_token_text(requested_size)
        if not req:
            return True
        for v in variants:
            if req in normalize_token_text(v.get("size") or "") or req in normalize_token_text(v.get("size_raw") or ""):
                return True
        return any(req in normalize_token_text(s) for s in (prod.get("sizes") or []))

    def _format_item(
        self,
        prod: dict[str, Any],
        matched_var: dict[str, Any] | None,
        color_filter: str | None,
        score: float,
    ) -> dict[str, Any]:
        display_price = matched_var["price"] if matched_var else prod["price"]
        display_img = matched_var["image_url"] if (matched_var and matched_var.get("image_url")) else prod["image_url"]

        color_swatches = []
        seen_c: set[str] = set()
        for c in prod["colors"]:
            if c in seen_c:
                continue
            seen_c.add(c)
            c_var = next((v for v in prod["variants"] if v["color"] == c and v["in_stock"]), None)
            if not c_var:
                c_var = next((v for v in prod["variants"] if v["color"] == c), None)
            hex_code = COLOR_HEX_MAP.get(c)
            if not hex_code and prod.get("color_source") == "vision_extracted":
                hex_code = prod.get("vision_color_meta", {}).get("hex_code", "#94A3B8")
            color_swatches.append(
                {
                    "color": c,
                    "hex": hex_code or "#94A3B8",
                    "in_stock": c_var["in_stock"] if c_var else prod["in_stock"],
                    "price": c_var["price"] if c_var else prod["price"],
                    "image_url": c_var["image_url"] if (c_var and c_var.get("image_url")) else prod["image_url"],
                    "variant_id": c_var["variant_id"] if c_var else "",
                }
            )

        return {
            "product_id": prod["product_id"],
            "name": prod["name"],
            "category": prod["category"],
            "sub_category": prod["sub_category"],
            "brand": prod["brand"],
            "price": display_price,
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
            "matched_color": color_filter,
            "image_url": display_img,
            "product_url": prod["product_url"],
            "short_description": prod["short_description"][:180],
            "specs_preview": dict(list(prod["specs"].items())[:4]),
            "variants_count": len(prod["variants"]),
            "relevance_score": round(score, 5),
        }

    def search(
        self,
        query: str = "",
        category: str | None = None,
        color: str | None = None,
        size: str | None = None,
        brand: str | None = None,
        min_price: int | None = None,
        max_price: int | None = None,
        min_rating: float | None = None,
        in_stock_only: bool = True,
        sort_by: str = "relevance",
        limit: int = 6,
        use_llm_parse: bool = False,
        use_llm_rerank: bool = True,
    ) -> dict[str, Any]:
        """Execute Hybrid Search (SQL Hard Filters + FTS5 BM25 + Vector RRF + Gemini Rerank)."""
        raw_query = (query or "").strip()
        effective_query = raw_query
        eff_category = category
        eff_color = color
        eff_min = min_price
        eff_max = max_price

        # Optional Gemini Query Understanding (for natural queries typed directly in storefront search bar)
        if use_llm_parse and raw_query and search_brain.enabled:
            parsed = search_brain.parse_shopping_query(raw_query)
            if parsed:
                effective_query = parsed["clean_query"] or raw_query
                if not eff_category and parsed.get("category"):
                    eff_category = parsed["category"]
                if not eff_color and parsed.get("color"):
                    eff_color = parsed["color"]
                if eff_min is None and parsed.get("min_price") is not None:
                    eff_min = parsed["min_price"]
                if eff_max is None and parsed.get("max_price") is not None:
                    eff_max = parsed["max_price"]

        conn = self._connect()
        try:
            clauses = ["1=1"]
            params: list[Any] = []
            if in_stock_only:
                clauses.append("in_stock = 1")
            if min_rating is not None:
                clauses.append("rating >= ?")
                params.append(float(min_rating))
            if brand:
                clauses.append("LOWER(brand) LIKE ?")
                params.append(f"%{brand.strip().lower()}%")

            rows = conn.execute(f"SELECT * FROM products WHERE {' AND '.join(clauses)}", params).fetchall()
            all_pids = [r["product_id"] for r in rows]
            variants_map: dict[str, list[dict[str, Any]]] = {pid: [] for pid in all_pids}
            if all_pids:
                placeholders = ",".join("?" for _ in all_pids)
                v_rows = conn.execute(
                    f"""
                    SELECT variant_id, product_id, sku, name, color, color_raw, size, size_raw,
                           price, in_stock, image_url
                    FROM variants
                    WHERE product_id IN ({placeholders})
                    ORDER BY in_stock DESC, price ASC
                    """,
                    all_pids,
                ).fetchall()
                for vr in v_rows:
                    vd = dict(vr)
                    vd["in_stock"] = bool(vd["in_stock"])
                    variants_map[vd["product_id"]].append(vd)

            # Safety net: if a caller/LLM passes an unrecognized category name (e.g. "Đồ dùng nhà bếp")
            # that matches zero products in the entire catalog, drop it instead of returning false empty results.
            if eff_category and not any(
                self._match_category_filter(r["category"], r["sub_category"], eff_category) for r in rows
            ):
                eff_category = None

            canonical_color = normalize_color(eff_color) if eff_color else None
            raw_color_norm = normalize_token_text(eff_color) if eff_color else ""

            filtered: dict[str, dict[str, Any]] = {}
            matched_variant_map: dict[str, dict[str, Any] | None] = {}
            verified_color_map: dict[str, bool] = {}

            for r in rows:
                prod = deserialize_product(r)
                pid = prod["product_id"]
                pvars = variants_map.get(pid, [])

                if eff_category and not self._match_category_filter(prod["category"], prod["sub_category"], eff_category):
                    continue

                matched_var = None
                is_verified_color = True
                if eff_color:
                    ok, matched_var, is_verified_color = self._match_color(
                        prod, pvars, canonical_color, raw_color_norm, min_price=eff_min, max_price=eff_max
                    )
                    if not ok:
                        continue

                if size and not self._match_size(prod, pvars, size):
                    continue

                effective_price = matched_var["price"] if matched_var else prod["price"]
                if eff_min is not None or eff_max is not None:
                    def _in_bounds(p: int) -> bool:
                        return (eff_min is None or p >= int(eff_min)) and (eff_max is None or p <= int(eff_max))

                    if not _in_bounds(effective_price):
                        if not matched_var and pvars:
                            in_bound_vars = [v for v in pvars if v["in_stock"] and _in_bounds(v["price"])]
                            if not in_bound_vars:
                                continue
                            in_bound_vars.sort(key=lambda v: v["price"])
                            matched_var = in_bound_vars[0]
                        else:
                            continue

                prod["variants"] = pvars
                filtered[pid] = prod
                matched_variant_map[pid] = matched_var
                verified_color_map[pid] = is_verified_color

            filters_meta = {
                "category": eff_category,
                "color": canonical_color or eff_color,
                "size": size,
                "brand": brand,
                "min_price": eff_min,
                "max_price": eff_max,
                "min_rating": min_rating,
            }

            if not filtered:
                return {
                    "query": raw_query,
                    "cleaned_query": effective_query,
                    "filters_applied": filters_meta,
                    "match_quality": "none",
                    "notice": "",
                    "total_matched": 0,
                    "items": [],
                    "search_mode": f"hybrid(fts5+{self.embedding_provider})",
                }

            # 2) FTS5 BM25 retrieval (AND-first so multi-word exact matches outrank single-word OR collisions)
            bm25_ranks: dict[str, int] = {}
            fts_and_q, fts_or_q = build_fts_queries(effective_query) if effective_query else ("", "")
            rank = 1
            for fts_q in (fts_and_q, fts_or_q):
                if not fts_q:
                    continue
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT product_id,
                               bm25(products_fts, 10.0, 5.0, 3.0, 3.0, 4.0, 2.0, 1.0) AS score
                        FROM products_fts
                        WHERE products_fts MATCH ?
                        ORDER BY score ASC
                        LIMIT 250
                        """,
                        (fts_q,),
                    ).fetchall()
                    for fr in fts_rows:
                        pid = fr["product_id"]
                        if pid in filtered and pid not in bm25_ranks:
                            bm25_ranks[pid] = rank
                            rank += 1
                except sqlite3.OperationalError:
                    pass

            # 3) Dense Vector Semantic retrieval
            vec_ranks: dict[str, int] = {}
            vec_scores: dict[str, float] = {}
            if effective_query and self.vectors is not None and self.embedder is not None:
                q_vec = self.embedder.embed_query(effective_query)
                if q_vec is not None and q_vec.shape[0] == self.vectors.shape[1]:
                    sims = self.vectors @ q_vec
                    cand_sims = [
                        (pid, float(sims[self.pid_to_idx[pid]]))
                        for pid in filtered
                        if pid in self.pid_to_idx
                    ]
                    cand_sims.sort(key=lambda x: x[1], reverse=True)
                    for v_rank, (pid, sim) in enumerate(cand_sims, start=1):
                        vec_ranks[pid] = v_rank
                        vec_scores[pid] = sim

            # 4) Reciprocal Rank Fusion (RRF) + Diacritic-Exact Title Signal + Gentle Quality Adjustment
            from shopmind.recommender import compute_gentle_quality_adjustment

            # Pure Unicode diacritic check (no hardcoded word lists): distinguishes "nồi chiên" from "nói/chiến"
            raw_q_lower = effective_query.lower()
            query_has_diacritics = raw_q_lower != strip_accents(raw_q_lower)
            accented_q_tokens = (
                [w for w in re.findall(r"[a-zà-ỹ0-9]+", raw_q_lower) if len(w) >= 2 and w != strip_accents(w)]
                if query_has_diacritics
                else []
            )

            rrf_k = 20.0
            scored: list[tuple[str, float]] = []
            max_bm25 = len(bm25_ranks) + 50
            max_vec = len(vec_ranks) + 50

            for pid, prod in filtered.items():
                q_nudge = compute_gentle_quality_adjustment(
                    prod["rating"], prod["review_count"], prod["sold_count"]
                )
                if effective_query:
                    in_bm25 = pid in bm25_ranks
                    v_sim = vec_scores.get(pid, 0.0)
                    if not in_bm25 and v_sim < 0.35:
                        continue
                    r_bm25 = bm25_ranks.get(pid, max_bm25)
                    r_vec = vec_ranks.get(pid, max_vec)
                    lexical_part = (0.62 / (rrf_k + r_bm25)) if in_bm25 else 0.0
                    semantic_part = (0.38 / (rrf_k + r_vec)) if pid in vec_ranks else 0.0
                    accent_bonus = 0.0
                    if accented_q_tokens:
                        title_words = set(re.findall(r"[a-zà-ỹ0-9]+", f"{prod['name']} {prod['sub_category']}".lower()))
                        hits = sum(1 for w in accented_q_tokens if w in title_words)
                        accent_bonus = (hits / len(accented_q_tokens)) * 0.025
                    cos_bonus = max(0.0, v_sim) * 0.008
                    color_bonus = 0.003 if (eff_color and verified_color_map.get(pid)) else 0.0
                    total_score = (
                        lexical_part
                        + semantic_part
                        + accent_bonus
                        + cos_bonus
                        + (q_nudge * 0.045)
                        + color_bonus
                    )
                else:
                    richness = (0.15 if prod.get("colors") else 0.0) + min(0.15, prod["discount_rate"] / 250.0)
                    total_score = 1.0 + richness + (q_nudge * 3.5)
                    if eff_color and verified_color_map.get(pid):
                        total_score += 0.35
                scored.append((pid, total_score))

            # Sort according to user preference
            if sort_by == "price_asc":
                scored.sort(key=lambda x: ((matched_variant_map[x[0]] or filtered[x[0]])["price"], -x[1]))
            elif sort_by == "price_desc":
                scored.sort(key=lambda x: (-(matched_variant_map[x[0]] or filtered[x[0]])["price"], -x[1]))
            elif sort_by == "rating_desc":
                scored.sort(key=lambda x: (-filtered[x[0]]["rating"], -filtered[x[0]]["review_count"], -x[1]))
            elif sort_by == "best_seller":
                scored.sort(key=lambda x: (-filtered[x[0]]["sold_count"], -x[1]))
            else:
                scored.sort(key=lambda x: x[1], reverse=True)

            # Build candidate pool (top 12 for Gemini semantic rerank when searching by relevance)
            capped_limit = max(1, min(limit, 200))
            rerank_pool_size = 12
            pool_size = (
                max(capped_limit, rerank_pool_size)
                if (use_llm_rerank and effective_query and sort_by == "relevance")
                else capped_limit
            )
            pool_items = [
                self._format_item(filtered[pid], matched_variant_map.get(pid), canonical_color or eff_color, sc)
                for pid, sc in scored[:pool_size]
            ]

            match_quality = "browse" if not effective_query else ("exact" if pool_items else "none")
            notice = ""
            total_matched = len(scored)
            final_items = pool_items[:capped_limit]

            # 5) Gemini Semantic Filter & Reranker (replaces all hardcoded accessory/head-noun/synonym lists!)
            if use_llm_rerank and effective_query and pool_items and sort_by == "relevance" and search_brain.enabled:
                rerank_slice = pool_items[:rerank_pool_size]
                reranked = search_brain.rerank_and_filter_candidates(
                    user_query=raw_query or effective_query,
                    candidates=rerank_slice,
                    limit=min(capped_limit, rerank_pool_size),
                )
                if reranked is not None:
                    by_id = {it["product_id"]: it for it in rerank_slice}
                    selected = [by_id[pid] for pid in reranked["selected_ids"] if pid in by_id]
                    match_quality = reranked["match_quality"]
                    notice = reranked["notice"]
                    if match_quality == "none" or not selected:
                        match_quality = "none"
                        final_items = []
                        total_matched = 0
                    else:
                        final_items = selected[:capped_limit]
                        # Never re-add items from rerank_slice that Gemini explicitly rejected.
                        # Only paginate past rerank_slice when Gemini accepted a broad set and caller asked > rerank_pool_size.
                        if (
                            capped_limit > rerank_pool_size
                            and match_quality == "exact"
                            and len(selected) >= rerank_pool_size - 2
                        ):
                            reviewed_ids = {it["product_id"] for it in rerank_slice}
                            sel_cats = {it["category"] for it in final_items}
                            for pid, sc in scored[rerank_pool_size:]:
                                if len(final_items) >= capped_limit:
                                    break
                                if pid not in reviewed_ids and filtered[pid]["category"] in sel_cats:
                                    final_items.append(
                                        self._format_item(
                                            filtered[pid],
                                            matched_variant_map.get(pid),
                                            canonical_color or eff_color,
                                            sc,
                                        )
                                    )
                            total_matched = len(selected) + sum(
                                1 for pid, _ in scored[rerank_pool_size:] if filtered[pid]["category"] in sel_cats
                            )
                        else:
                            total_matched = len(selected)

            return {
                "query": raw_query,
                "cleaned_query": effective_query,
                "filters_applied": filters_meta,
                "match_quality": match_quality,
                "notice": notice,
                "total_matched": total_matched,
                "items": final_items,
                "search_mode": f"hybrid(fts5+{self.embedding_provider}+gemini)" if search_brain.enabled else f"hybrid(fts5+{self.embedding_provider})",
            }
        finally:
            conn.close()

    def find_similar_with_color(
        self,
        product_id: str,
        target_color: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM products WHERE product_id = ?", (str(product_id),)).fetchone()
            if not row:
                return []
            base = deserialize_product(row)
        finally:
            conn.close()

        res = self.search(
            query=f"{base['sub_category']} {base['name']}",
            category=base["category"],
            color=target_color,
            min_price=int(base["price"] * 0.35),
            max_price=int(base["price"] * 2.2) + 200_000,
            in_stock_only=True,
            limit=limit + 2,
            use_llm_rerank=False,
        )
        alts = [it for it in res["items"] if it["product_id"] != str(product_id)]
        if not alts:
            res = self.search(
                query=f"{base['sub_category']} {base['name']}",
                category=base["category"],
                color=target_color,
                in_stock_only=True,
                limit=limit + 2,
                use_llm_rerank=False,
            )
            alts = [it for it in res["items"] if it["product_id"] != str(product_id)]
        return alts[:limit]
