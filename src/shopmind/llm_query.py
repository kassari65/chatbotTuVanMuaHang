"""Gemini-powered Query Understanding and Candidate Reranking (zero manual synonym lists).

Uses gemini-3.1-flash-lite with strict JSON Schema output and an in-memory LRU cache:
1. parse_shopping_query(): turns any natural Vietnamese query (e.g. "da t bị sạm da nên dùng gì",
   "1 đôi giày da dưới 700k", "áo phao đen từ 500k đổ xuống") into structured search filters
   (category, clean_query, color, min_price, max_price).
2. rerank_and_filter_candidates(): filters out off-topic items / unintended accessories
   (e.g. shoe glue for leather shoes, finance books for skincare, socks for sneakers) using
   real language understanding instead of hardcoded blocklists.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any

from shopmind.config import settings
from shopmind.text_utils import CANONICAL_COLORS, normalize_color


CATALOG_CATEGORIES: list[str] = [
    "Điện thoại & Máy tính bảng",
    "Laptop & Thiết bị tin học",
    "Tai nghe & Thiết bị âm thanh",
    "Thời trang",
    "Giày dép & Balo",
    "Điện gia dụng & Nhà cửa",
    "Làm đẹp & Chăm sóc cá nhân",
    "Sách",
]


class _LRUCache:
    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._data: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str) -> Any | None:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)


class GeminiSearchBrain:
    """AI-native query parser & semantic candidate reranker backed by Gemini Flash Lite."""

    def __init__(self) -> None:
        self._client = None
        self._parse_cache = _LRUCache(maxsize=256)
        self._rerank_cache = _LRUCache(maxsize=256)

    @property
    def enabled(self) -> bool:
        return bool((settings.gemini_api_key or "").strip())

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=settings.gemini_api_key.strip(),
                http_options=types.HttpOptions(timeout=8000),
            )
        return self._client

    def parse_shopping_query(self, raw_query: str) -> dict[str, Any] | None:
        """Use Gemini JSON Schema to extract structured search intent from natural Vietnamese."""
        q = (raw_query or "").strip()
        if not q or not self.enabled:
            return None

        cache_key = q.lower()
        cached = self._parse_cache.get(cache_key)
        if cached is not None:
            return dict(cached)

        try:
            from google.genai import types

            client = self._get_client()
            prompt = f"""Phân tích câu tìm kiếm mua sắm tiếng Việt sau thành JSON có cấu trúc:
Câu của khách: "{q}"

Danh sách 8 ngành hàng hợp lệ (CHỈ chọn 1 trong danh sách này nếu chắc chắn, không thì để null):
{json.dumps(CATALOG_CATEGORIES, ensure_ascii=False)}

Danh sách màu hợp lệ (CHỈ chọn nếu khách thực sự nêu màu, không thì để null):
{json.dumps(CANONICAL_COLORS, ensure_ascii=False)}

Quy tắc:
- `clean_query`: Từ khóa tìm kiếm sản phẩm sạch, ngắn gọn, bỏ từ thừa ("tôi muốn tìm", "1 đôi", "1 cuốn", giá tiền, màu sắc). Nếu khách nêu vấn đề/nhu cầu (VD: "da bị sạm nên dùng gì"), viết thành từ khóa sản phẩm phù hợp (VD: "serum sáng da kem chống nắng sữa rửa mặt").
- `min_price` / `max_price`: số nguyên VNĐ. Lưu ý: "từ 500k đổ xuống" / "500k quay đầu" / "dưới 500k" => max_price=500000, min_price=null. "từ 5 triệu trở lên" => min_price=5000000, max_price=null.
- `color`: chỉ điền nếu khách có nhắc màu sắc thực sự (chú ý KHÔNG nhầm "tìm" với màu "Tím", "đến" với "Đen", "kem chống nắng" với màu "Be / Kem").
- `category`: chọn ngành hàng phù hợp nhất từ danh sách trên hoặc null nếu câu quá chung chung."""

            schema = {
                "type": "object",
                "properties": {
                    "clean_query": {"type": "string"},
                    "category": {"type": "string", "nullable": True},
                    "color": {"type": "string", "nullable": True},
                    "min_price": {"type": "integer", "nullable": True},
                    "max_price": {"type": "integer", "nullable": True},
                },
                "required": ["clean_query"],
            }

            resp = None
            for _attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=settings.gemini_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_json_schema=schema,
                            temperature=0.0,
                            thinking_config=types.ThinkingConfig(thinking_budget=0),
                        ),
                    )
                    break
                except Exception:
                    if _attempt == 1:
                        return None
            if resp is None:
                return None
            parsed = json.loads(resp.text or "{}")
            cat = parsed.get("category")
            if cat not in CATALOG_CATEGORIES:
                cat = None
            col = normalize_color(parsed.get("color")) if parsed.get("color") else None
            result = {
                "clean_query": (parsed.get("clean_query") or q).strip(),
                "category": cat,
                "color": col,
                "min_price": int(parsed["min_price"]) if parsed.get("min_price") else None,
                "max_price": int(parsed["max_price"]) if parsed.get("max_price") else None,
            }
            self._parse_cache.set(cache_key, result)
            return dict(result)
        except Exception:
            return None

    def rerank_and_filter_candidates(
        self,
        user_query: str,
        candidates: list[dict[str, Any]],
        limit: int = 8,
    ) -> dict[str, Any] | None:
        """Let Gemini semantically filter out irrelevant items/accessories and rank best matches first."""
        q = (user_query or "").strip()
        if not q or not candidates or not self.enabled:
            return None

        top_pool = candidates[:12]
        sig = f"{q.lower()}|{limit}|" + ",".join(c["product_id"] for c in top_pool)
        cached = self._rerank_cache.get(sig)
        if cached is not None:
            return dict(cached)

        try:
            from google.genai import types

            client = self._get_client()
            compact_list = [
                {
                    "id": c["product_id"],
                    "name": c["name"][:110],
                    "category": c["category"],
                    "price": c["price"],
                    "colors": (c.get("colors") or [])[:5],
                }
                for c in top_pool
            ]
            prompt = f"""Bạn là bộ lọc & xếp hạng kết quả tìm kiếm TMĐT thông minh.
Khách đang tìm: "{q}"

Danh sách sản phẩm ứng viên (đã lọc sơ bộ theo màu/giá nếu khách có yêu cầu):
{json.dumps(compact_list, ensure_ascii=False)}

Nhiệm vụ:
1. Chỉ chọn các `id` THỰC SỰ đúng loại sản phẩm hoặc trực tiếp giải quyết nhu cầu của khách, xếp từ phù hợp nhất đến ít hơn (tối đa {limit} id). Lưu ý: kiểm tra cả trường `colors` của sản phẩm, không chỉ dựa vào tên.
2. LOẠI BỎ hoàn toàn sản phẩm sai loại hoặc phụ kiện ăn theo (VD: khách tìm "giày da" -> loại "keo dán giày", "tất vớ"; khách tìm "giày thể thao" -> loại "tất thể thao", "quần thể thao"; khách tìm "sạm da / làm sáng da" -> loại sách tài chính "Làm giàu"; khách tìm "tủ lạnh" -> loại áo vải lạnh / bao da từ tính).
3. Nếu tìm được sản phẩm đúng nhu cầu, đặt `match_quality="exact"` và để `notice=""` (rỗng).
4. Nếu KHÔNG có sản phẩm nào đúng chính xác mặt hàng khách hỏi, nhưng có vài sản phẩm thay thế rất gần cùng nhóm (VD: khách tìm "áo phao" -> chưa có áo phao nhưng có "áo khoác / hoodie"), chọn các mẫu gần nhất đó, đặt `match_quality="partial_related"` và viết `notice` ngắn gọn trung thực bằng tiếng Việt.
5. Nếu KHÔNG có sản phẩm nào liên quan thực sự, trả `selected_ids=[]`, `match_quality="none"`, và viết `notice` ngắn gọn."""

            schema = {
                "type": "object",
                "properties": {
                    "selected_ids": {"type": "array", "items": {"type": "string"}},
                    "match_quality": {"type": "string", "enum": ["exact", "partial_related", "none"]},
                    "notice": {"type": "string"},
                },
                "required": ["selected_ids", "match_quality"],
            }

            resp = None
            for _attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=settings.gemini_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_json_schema=schema,
                            temperature=0.0,
                            thinking_config=types.ThinkingConfig(thinking_budget=0),
                        ),
                    )
                    break
                except Exception:
                    if _attempt == 1:
                        return None
            if resp is None:
                return None
            parsed = json.loads(resp.text or "{}")
            valid_ids = {c["product_id"] for c in top_pool}
            ordered = [str(pid) for pid in (parsed.get("selected_ids") or []) if str(pid) in valid_ids]
            result = {
                "selected_ids": ordered[:limit],
                "match_quality": parsed.get("match_quality") or ("exact" if ordered else "none"),
                "notice": (parsed.get("notice") or "").strip(),
            }
            self._rerank_cache.set(sig, result)
            return dict(result)
        except Exception:
            return None


# Shared singleton so caches persist across Search, Tools, and Agent
search_brain = GeminiSearchBrain()
