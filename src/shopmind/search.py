"""Hybrid Search Engine: SQLite FTS5 (BM25) + Vector Semantic Search + RRF + Hard SQL Filters."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from shopmind.config import DATA_DIR, settings
from shopmind.db import deserialize_product, fetch_product_variants, get_connection
from shopmind.embeddings import EmbeddingEngine, load_embedding_index
from shopmind.text_utils import (
    COLOR_HEX_MAP,
    RELATED_QUERY_EXPANSIONS,
    build_fts_query,
    extract_core_query_tokens,
    normalize_color,
    normalize_token_text,
    resolve_head_noun_patterns,
    strip_accents,
    strip_constraints_from_query,
)


class HybridSearchEngine:
    """Combines SQL hard filtering, SQLite FTS5 BM25, and dense cosine semantic search via RRF."""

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

        # If requested_cat contains Vietnamese diacritics (e.g. "Sách"), match with diacritics first
        # so "Sách" (Books) never falsely matches "Làm sạch" (Cleansing) after accent folding.
        has_diacritics = req_raw != strip_accents(req_raw)
        if has_diacritics:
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
        """Return (matched, best_matching_variant, is_verified_catalog_color).

        When canonical_color is known (e.g. 'Đen'), matches strictly on normalized color
        to avoid false substring hits such as 'den' inside 'xanh den' or 'denim'.
        """
        # 1) Check exact variants first (prefer in-stock variant within requested price bounds)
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

        # 2) Check normalized product-level colors list
        prod_colors = prod.get("colors") or []
        if canonical_color:
            if canonical_color in prod_colors:
                is_verified = prod.get("color_source") in ("catalog", "text")
                return True, None, is_verified
            return False, None, False

        for c in prod_colors:
            if raw_color_norm and raw_color_norm in normalize_token_text(c):
                is_verified = prod.get("color_source") in ("catalog", "text")
                return True, None, is_verified

        return False, None, False

    def _match_size(
        self,
        prod: dict[str, Any],
        variants: list[dict[str, Any]],
        requested_size: str,
    ) -> bool:
        req = normalize_token_text(requested_size)
        if not req:
            return True
        for v in variants:
            if req in normalize_token_text(v.get("size") or "") or req in normalize_token_text(v.get("size_raw") or ""):
                return True
        for s in prod.get("sizes") or []:
            if req in normalize_token_text(s):
                return True
        return False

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
    ) -> dict[str, Any]:
        """Execute Hybrid Search (BM25 + Semantic Vector + RRF) with exact SQL/variant filters."""
        conn = self._connect()
        try:
            # 1) Coarse SQL filter on products table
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

            sql = f"SELECT * FROM products WHERE {' AND '.join(clauses)}"
            rows = conn.execute(sql, params).fetchall()

            # Load variants in one fast batch query for all candidate products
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

            canonical_color = normalize_color(color) if color else None
            raw_color_norm = normalize_token_text(color) if color else ""

            filtered: dict[str, dict[str, Any]] = {}
            matched_variant_map: dict[str, dict[str, Any] | None] = {}
            verified_color_map: dict[str, bool] = {}

            for r in rows:
                prod = deserialize_product(r)
                pid = prod["product_id"]
                pvars = variants_map.get(pid, [])

                if category and not self._match_category_filter(prod["category"], prod["sub_category"], category):
                    continue

                matched_var = None
                is_verified_color = True
                if color:
                    ok, matched_var, is_verified_color = self._match_color(
                        prod, pvars, canonical_color, raw_color_norm, min_price=min_price, max_price=max_price
                    )
                    if not ok:
                        continue

                if size and not self._match_size(prod, pvars, size):
                    continue

                # Price filter: ensure displayed price ALWAYS satisfies [min_price, max_price]
                effective_price = matched_var["price"] if matched_var else prod["price"]
                if min_price is not None or max_price is not None:
                    def _in_bounds(p: int) -> bool:
                        return (min_price is None or p >= int(min_price)) and (max_price is None or p <= int(max_price))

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

            if not filtered:
                return {
                    "query": query,
                    "filters_applied": {
                        "category": category,
                        "color": canonical_color or color,
                        "size": size,
                        "brand": brand,
                        "min_price": min_price,
                        "max_price": max_price,
                        "min_rating": min_rating,
                    },
                    "total_matched": 0,
                    "items": [],
                    "search_mode": "hybrid",
                }

            # 2) Clean product query & lexical token grounding
            raw_query = (query or "").strip()
            cleaned_query = strip_constraints_from_query(raw_query, color=canonical_color or color) if raw_query else ""
            core_tokens = extract_core_query_tokens(cleaned_query or raw_query, strip_color=canonical_color or color) if raw_query else []
            cleaned_norm = normalize_token_text(cleaned_query)

            # Compute exact word-level lexical overlap against product name/sub_category/description
            title_token_hits: dict[str, int] = {}
            full_token_hits: dict[str, int] = {}
            head_noun_hits: dict[str, bool] = {}
            phrase_hits: dict[str, bool] = {}
            matched_tokens_global: set[str] = set()

            if core_tokens:
                import re as _re

                token_patterns = {t: _re.compile(rf"(?<![a-z0-9]){_re.escape(t)}(?![a-z0-9])") for t in core_tokens}
                head_phrases, is_compound_head = resolve_head_noun_patterns(cleaned_query, core_tokens)
                head_phrase_pats = [
                    _re.compile(rf"(?<![a-z0-9]){_re.escape(hp)}(?![a-z0-9])") for hp in head_phrases
                ]

                # Preserve Vietnamese diacritics on single-word head noun when user typed diacritics
                # (prevents 'tủ' in 'tủ lạnh' from matching 'từ' in 'từ tính'!)
                raw_lower = (cleaned_query or "").lower()
                query_has_diacritics = raw_lower != strip_accents(raw_lower)
                raw_head_pat = None
                if query_has_diacritics and not is_compound_head and len(head_phrases) == 1:
                    raw_words = _re.findall(r"[a-zà-ỹ0-9]+", raw_lower)
                    for rw in raw_words:
                        if normalize_token_text(rw) == core_tokens[0]:
                            raw_head_pat = _re.compile(rf"(?<![a-zà-ỹ0-9]){_re.escape(rw)}(?![a-zà-ỹ0-9])")
                            break

                phrase_pat = (
                    _re.compile(rf"(?<![a-z0-9]){_re.escape(' '.join(core_tokens[:2]))}(?![a-z0-9])")
                    if len(core_tokens) >= 2
                    else None
                )
                for pid, prod in filtered.items():
                    title_raw_low = f"{prod['name']} {prod['sub_category']} {prod['brand']} {prod['category']}".lower()
                    title_hay = normalize_token_text(title_raw_low)
                    name_sub_hay = normalize_token_text(f"{prod['name']} {prod['sub_category']}")
                    full_hay = f"{title_hay} {normalize_token_text(prod['short_description'][:300])}"
                    th = 0
                    fh = 0
                    for t, pat in token_patterns.items():
                        if pat.search(title_hay):
                            th += 1
                            fh += 1
                            matched_tokens_global.add(t)
                        elif pat.search(full_hay):
                            fh += 1
                            matched_tokens_global.add(t)
                    title_token_hits[pid] = th
                    full_token_hits[pid] = fh
                    if raw_head_pat is not None:
                        head_noun_hits[pid] = bool(raw_head_pat.search(f"{prod['name']} {prod['sub_category']}".lower()))
                    else:
                        head_noun_hits[pid] = any(hp.search(name_sub_hay) for hp in head_phrase_pats)
                    phrase_hits[pid] = bool(phrase_pat and phrase_pat.search(name_sub_hay))

            # Determine exact vs partial_related match quality & missing terms
            # IMPORTANT: An exact match MUST satisfy the head noun (product type) so modifiers like
            # 'thể thao' in 'giày thể thao' never match socks ('tất thể thao') or shorts ('quần thể thao')!
            missing_terms = [t for t in core_tokens if t not in matched_tokens_global]
            any_head_hit = any(head_noun_hits.get(pid, False) for pid in filtered)

            # Accessory-prefix guard: demote/exclude accessories (e.g. 'keo dán giày', 'bao da máy tính bảng',
            # 'ốp lưng điện thoại', 'balo laptop') when the user did NOT ask for that accessory!
            accessory_prefixes = (
                "keo dan", "lot giay", "day giay", "xịt khu mui", "xit khu mui", "dung cu",
                "bao da", "op lung", "kinh cuong luc", "mieng dan", "cap sac", "day sac",
                "cu sac", "tui chong soc", "de tan nhiet", "gia do", "balo laptop", "tui dung",
                "that lung", "day nit", "vo the thao", "tat vo",
            )
            accessory_pids: set[str] = set()
            lead_head_pids: set[str] = set()
            if core_tokens:
                for pid, prod in filtered.items():
                    name_norm = normalize_token_text(prod["name"])
                    # Check if product starts with an accessory prefix NOT present in user's query
                    for ap in accessory_prefixes:
                        ap_norm = normalize_token_text(ap)
                        if name_norm.startswith(ap_norm) and ap_norm not in cleaned_norm and ap_norm.split()[0] not in core_tokens:
                            accessory_pids.add(pid)
                            break
                    # Check if head noun appears near the very start of product title (first 4 words)
                    first_words = " ".join(name_norm.split()[:5])
                    if head_noun_hits.get(pid) and any(hp.search(first_words) for hp in head_phrase_pats):
                        lead_head_pids.add(pid)

            exact_candidates = {
                pid
                for pid in filtered
                if core_tokens
                and pid not in accessory_pids
                and (head_noun_hits.get(pid, False) or not any_head_hit)
                and (
                    (len(core_tokens) <= 2 and full_token_hits.get(pid, 0) == len(core_tokens))
                    or (len(core_tokens) >= 3 and title_token_hits.get(pid, 0) >= max(2, len(core_tokens) - 1))
                )
            }

            # Optional related-family boost ONLY when exact product (e.g. 'áo phao') has 0 exact hits
            related_boost_pids: set[str] = set()
            if core_tokens and not exact_candidates:
                expansion_phrases: list[str] = []
                for k_phrase, exps in RELATED_QUERY_EXPANSIONS.items():
                    if k_phrase in cleaned_norm or k_phrase == " ".join(core_tokens):
                        expansion_phrases.extend(exps)
                if expansion_phrases:
                    for pid, prod in filtered.items():
                        title_hay = normalize_token_text(f"{prod['name']} {prod['sub_category']}")
                        if any(ep in title_hay for ep in expansion_phrases):
                            related_boost_pids.add(pid)

            # Lexical BM25 scores via SQLite FTS5
            bm25_ranks: dict[str, int] = {}
            fts_q = build_fts_query(cleaned_query or raw_query, strip_color=canonical_color or color) if raw_query else ""

            if fts_q:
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
                    rank = 1
                    for fr in fts_rows:
                        pid = fr["product_id"]
                        if pid in filtered:
                            bm25_ranks[pid] = rank
                            rank += 1
                except sqlite3.OperationalError:
                    pass

            # 3) Dense Vector Semantic Similarity
            vec_ranks: dict[str, int] = {}
            vec_scores: dict[str, float] = {}
            if cleaned_query and self.vectors is not None and self.embedder is not None:
                q_vec = self.embedder.embed_query(cleaned_query)
                if q_vec is not None and q_vec.shape[0] == self.vectors.shape[1]:
                    sims = self.vectors @ q_vec
                    cand_sims: list[tuple[str, float]] = []
                    for pid in filtered:
                        idx = self.pid_to_idx.get(pid)
                        if idx is not None:
                            cand_sims.append((pid, float(sims[idx])))
                    cand_sims.sort(key=lambda x: x[1], reverse=True)
                    for rank, (pid, sim) in enumerate(cand_sims, start=1):
                        vec_ranks[pid] = rank
                        vec_scores[pid] = sim

            # 4) Strict Relevance Gate + Reciprocal Rank Fusion (RRF)
            rrf_k = 40.0
            scored: list[tuple[str, float]] = []
            max_bm25_rank = len(bm25_ranks) + 50
            max_vec_rank = len(vec_ranks) + 50

            match_quality = "browse"
            search_notice = ""

            if core_tokens:
                if exact_candidates:
                    match_quality = "exact"
                elif related_boost_pids or any(head_noun_hits.get(pid, False) for pid in filtered):
                    match_quality = "partial_related"
                    if missing_terms:
                        search_notice = (
                            f"Hiện cửa hàng chưa có đúng sản phẩm khớp đủ '{cleaned_query}' "
                            f"(không có từ khóa: {', '.join(missing_terms)}); dưới đây là các mẫu gần nhất cùng nhóm."
                        )
                else:
                    match_quality = "none"

            for pid, prod in filtered.items():
                if core_tokens:
                    th = title_token_hits.get(pid, 0)
                    fh = full_token_hits.get(pid, 0)
                    v_sim = vec_scores.get(pid, 0.0)
                    is_rel_exp = pid in related_boost_pids
                    has_head = head_noun_hits.get(pid, False)

                    # Relevance gate: NEVER leak modifier-only unrelated products or unintended accessories!
                    # (e.g., 'giày da' must NOT return 'keo dán giày'; 'giày thể thao' must NOT return 'tất thể thao')
                    if match_quality == "exact":
                        if pid in accessory_pids:
                            continue
                        if any_head_hit and not has_head:
                            continue
                        if fh == 0 and v_sim < 0.72:
                            continue
                    elif match_quality == "partial_related":
                        if pid in accessory_pids:
                            continue
                        if related_boost_pids:
                            if not is_rel_exp:
                                continue
                        elif not has_head:
                            continue
                    else:
                        if v_sim < 0.78:
                            continue

                    r_bm25 = bm25_ranks.get(pid, max_bm25_rank)
                    r_vec = vec_ranks.get(pid, max_vec_rank)
                    lexical_part = (0.50 / (rrf_k + r_bm25)) if pid in bm25_ranks else 0.0
                    semantic_part = (0.40 / (rrf_k + r_vec)) if pid in vec_ranks else 0.0
                    coverage_bonus = (th / len(core_tokens)) * 0.032 + (fh / len(core_tokens)) * 0.012
                    phrase_bonus = 0.025 if phrase_hits.get(pid) else 0.0
                    lead_bonus = 0.028 if pid in lead_head_pids else 0.0
                    related_bonus = 0.038 if is_rel_exp else 0.0
                    cos_bonus = max(0.0, v_sim) * 0.008
                    # Gentle calibrated quality nudge (rating <= 4.0★ & low sales gently penalized; high gently lifted)
                    from shopmind.recommender import compute_gentle_quality_adjustment

                    q_nudge = compute_gentle_quality_adjustment(
                        prod["rating"], prod["review_count"], prod["sold_count"]
                    )
                    quality_bonus = q_nudge * 0.045
                    color_bonus = 0.0025 if (color and verified_color_map.get(pid)) else 0.0
                    total_score = (
                        lexical_part
                        + semantic_part
                        + coverage_bonus
                        + phrase_bonus
                        + lead_bonus
                        + related_bonus
                        + cos_bonus
                        + quality_bonus
                        + color_bonus
                    )
                else:
                    # Pure filter browsing (e.g. category/color/price filter without search text)
                    from shopmind.recommender import compute_gentle_quality_adjustment

                    q_nudge = compute_gentle_quality_adjustment(
                        prod["rating"], prod["review_count"], prod["sold_count"]
                    )
                    richness = (0.15 if prod.get("colors") else 0.0) + min(0.15, prod["discount_rate"] / 250.0)
                    total_score = 1.0 + richness + (q_nudge * 3.5)
                    if color and verified_color_map.get(pid):
                        total_score += 0.35
                scored.append((pid, total_score))

            if not scored:
                return {
                    "query": query,
                    "cleaned_query": cleaned_query,
                    "filters_applied": {
                        "category": category,
                        "color": canonical_color or color,
                        "size": size,
                        "brand": brand,
                        "min_price": min_price,
                        "max_price": max_price,
                        "min_rating": min_rating,
                    },
                    "match_quality": "none",
                    "exact_match_count": 0,
                    "missing_terms": missing_terms,
                    "notice": f"Không tìm thấy sản phẩm phù hợp với '{cleaned_query or query}' theo các bộ lọc hiện tại.",
                    "total_matched": 0,
                    "items": [],
                    "search_mode": f"hybrid(fts5+{self.embedding_provider})",
                }

            # Sort according to user request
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

            # Build rich output items
            items: list[dict[str, Any]] = []
            for pid, score in scored[: max(1, min(limit, 200))]:
                prod = filtered[pid]
                mvar = matched_variant_map.get(pid)
                display_price = mvar["price"] if mvar else prod["price"]
                display_img = (mvar["image_url"] if mvar and mvar.get("image_url") else prod["image_url"])

                # Build color swatches metadata for UI cards
                color_swatches = []
                seen_c = set()
                for c in prod["colors"]:
                    if c in seen_c:
                        continue
                    seen_c.add(c)
                    # Find representative variant image & price for this color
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
                            "image_url": (c_var["image_url"] if c_var and c_var.get("image_url") else prod["image_url"]),
                            "variant_id": c_var["variant_id"] if c_var else "",
                        }
                    )

                items.append(
                    {
                        "product_id": pid,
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
                        "matched_color": (canonical_color or color) if color else None,
                        "image_url": display_img,
                        "product_url": prod["product_url"],
                        "short_description": prod["short_description"][:180],
                        "specs_preview": dict(list(prod["specs"].items())[:4]),
                        "variants_count": len(prod["variants"]),
                        "relevance_score": round(score, 5),
                    }
                )

            return {
                "query": query,
                "cleaned_query": cleaned_query,
                "filters_applied": {
                    "category": category,
                    "color": canonical_color or color,
                    "size": size,
                    "brand": brand,
                    "min_price": min_price,
                    "max_price": max_price,
                    "min_rating": min_rating,
                },
                "match_quality": match_quality,
                "exact_match_count": len(exact_candidates),
                "missing_terms": missing_terms,
                "notice": search_notice,
                "total_matched": len(scored),
                "items": items,
                "search_mode": f"hybrid(fts5+{self.embedding_provider})",
            }
        finally:
            conn.close()

    def find_similar_with_color(
        self,
        product_id: str,
        target_color: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Find semantically similar products in the same category that carry target_color."""
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM products WHERE product_id = ?", (str(product_id),)).fetchone()
            if not row:
                return []
            base = deserialize_product(row)
        finally:
            conn.close()

        # Search within the same category using the product name as query + color filter
        res = self.search(
            query=f"{base['sub_category']} {base['name']}",
            category=base["category"],
            color=target_color,
            min_price=int(base["price"] * 0.35),
            max_price=int(base["price"] * 2.2) + 200_000,
            in_stock_only=True,
            limit=limit + 2,
        )
        alts = [it for it in res["items"] if it["product_id"] != str(product_id)]
        # Broaden price window if tight range returned nothing
        if not alts:
            res = self.search(
                query=f"{base['sub_category']} {base['name']}",
                category=base["category"],
                color=target_color,
                in_stock_only=True,
                limit=limit + 2,
            )
            alts = [it for it in res["items"] if it["product_id"] != str(product_id)]
        return alts[:limit]
