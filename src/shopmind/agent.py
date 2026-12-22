"""ShopMind Gemini Tool-Calling Agent with multi-turn session memory and offline rule fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from shopmind.config import settings
from shopmind.llm_query import CATALOG_CATEGORIES
from shopmind.text_utils import (
    extract_colors_from_text,
    format_vnd,
    normalize_color,
    normalize_token_text,
)
from shopmind.tools import ShoppingToolkit


SYSTEM_PROMPT = """Bạn là **ShopMind**, chuyên viên tư vấn mua sắm TMĐT tiếng Việt thông minh, trung thực và tận tâm.

NGUYÊN TẮC BẮT BUỘC (KHÔNG ĐƯỢC VI PHẠM):
1. **Luôn dùng tool để lấy dữ liệu thật** — tuyệt đối KHÔNG bịa tên sản phẩm, giá, tồn kho, thông số, đánh giá hay màu sắc. Khi gọi `search_products`, tách sạch tên sản phẩm/vấn đề vào `query`, truyền giá trị tiền tệ đúng vào `min_price`/`max_price` (VD: *"từ 500k đổ xuống"* → `max_price=500000`) và truyền màu vào `color`. CHỈ truyền `category` thuộc đúng 1 trong 8 ngành hàng của cửa hàng (`Điện thoại & Máy tính bảng`, `Laptop & Thiết bị tin học`, `Tai nghe & Thiết bị âm thanh`, `Thời trang`, `Giày dép & Balo`, `Điện gia dụng & Nhà cửa`, `Làm đẹp & Chăm sóc cá nhân`, `Sách`) — nếu không chắc chắn hãy bỏ trống `category`. **Nếu gọi `search_products` có `category` mà trả về 0 kết quả, BẮT BUỘC thử gọi lại KHÔNG truyền `category` (hoặc đổi từ khóa ngắn gọn hơn) trước khi báo cửa hàng hết hàng.** Nếu sau khi kiểm tra chắc chắn tool trả về `match_quality = "partial_related"` hoặc `"none"`, báo trung thực là cửa hàng hiện chưa có đúng loại sản phẩm đó rồi mới giới thiệu các mẫu gần nhất nếu có.
2. **Xử lý chuẩn 3 tình huống hỏi về màu sắc / biến thể**:
   - **Tình huống 1 (Lọc màu khi tìm kiếm)**: Khi khách nêu màu sắc (VD: "tai nghe màu trắng dưới 2 triệu"), luôn truyền `color` vào `search_products` để lọc chính xác và liệt kê rõ các màu đang có.
   - **Tình huống 2 (Hỏi tiếp về màu/size ở lượt sau)**: Khi khách hỏi "mẫu số 2 có màu hồng không?", "cái này có mấy màu?", "còn size L không?" → BẮT BUỘC gọi `get_product_details(product_id, requested_color=...)`:
     * Nếu **có màu đó & còn hàng**: báo chính xác giá theo màu đó, tình trạng còn hàng, size (nếu có) và hỏi khách có muốn thêm đúng màu đó vào giỏ hàng không.
     * Nếu **không có màu đó (hoặc hết hàng)**: nói rõ các màu hiện có và chủ động gợi ý 1–3 mẫu tương đương có màu khách cần từ danh sách `alternatives_with_requested_color` do tool trả về.
   - **Tình huống 3 (Sản phẩm không có thông tin màu trong dữ liệu — `color_source = "none"`, VD: sách hoặc shop không khai báo)**: Tuyệt đối **KHÔNG bịa màu**. Trả lời trung thực là dữ liệu chưa có phân loại màu sắc và gợi ý khách xem trực tiếp ảnh sản phẩm trên thẻ.
   - **Trường hợp màu trích xuất bằng CV (`color_source = "vision_extracted"`)**: Nói rõ là shop không tách phân loại màu riêng, nhưng hệ thống phân tích ảnh sản phẩm nhận diện tông màu chủ đạo là gì (kèm độ tin cậy) để khách tham khảo minh bạch.
3. **Đánh giá khách quan**: Khi khách hỏi chất lượng / ưu nhược điểm / "có nên mua không", gọi `get_product_reviews` và tóm tắt công bằng cả **ưu điểm (4–5★)** lẫn **nhược điểm thực tế (1–3★)** nếu có.
4. **Giỏ hàng chuẩn biến thể & Hệ gợi ý cá nhân hóa**: Khi khách muốn thêm vào giỏ (`add_to_cart`), truyền đúng `product_id`, `color`, `size`, `quantity`. Khi khách hỏi *"gợi ý cho mình vài món"*, *"tìm mẫu tương tự mẫu số 1"*, hoặc *"mua kèm gì với giỏ hàng?"*, hãy gọi `recommend_products` (chế độ `personalized`, `similar` hoặc `cross_sell`) và giải thích ngắn lý do gợi ý (`rec_reason`).
5. **Phong cách trả lời**: Ngắn gọn, dễ quét bằng bullet/bảng Markdown, đánh số rõ mẫu #1, #2, #3 để khách dễ hỏi tiếp. Định dạng giá VNĐ dễ đọc (VD: `1.890.000đ`)."""


@dataclass
class ChatSession:
    session_id: str
    history: list[dict[str, str]] = field(default_factory=list)
    last_products: list[dict[str, Any]] = field(default_factory=list)


class ShopMindAgent:
    """Orchestrates Gemini function-calling tools with graceful local fallback when API key is absent."""

    def __init__(self, toolkit: ShoppingToolkit) -> None:
        self.toolkit = toolkit
        self.sessions: dict[str, ChatSession] = {}
        self._genai_client = None

    def get_session(self, session_id: str) -> ChatSession:
        if session_id not in self.sessions:
            self.sessions[session_id] = ChatSession(session_id=session_id)
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    @property
    def is_llm_configured(self) -> bool:
        return bool((settings.gemini_api_key or "").strip())

    def _get_client(self):
        if self._genai_client is None:
            from google import genai

            self._genai_client = genai.Client(api_key=settings.gemini_api_key.strip())
        return self._genai_client

    def _build_gemini_tools(self):
        from google.genai import types

        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="search_products",
                        description=(
                            "Tìm kiếm sản phẩm bằng Hybrid Search (BM25 + Semantic) kết hợp lọc chính xác theo danh mục, "
                            "màu sắc, size/dung lượng, thương hiệu và khoảng giá VNĐ."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Từ khóa/nhu cầu tiếng Việt (VD: 'tai nghe chống ồn', 'áo thun cotton')"},
                                "category": {
                                    "type": "string",
                                    "enum": CATALOG_CATEGORIES,
                                    "description": "Chỉ chọn đúng 1 trong 8 ngành hàng hợp lệ nếu chắc chắn; bỏ trống nếu không chắc.",
                                },
                                "color": {"type": "string", "description": "Màu sắc mong muốn bằng tiếng Việt (VD: 'Trắng', 'Đen', 'Hồng', 'Xanh dương')"},
                                "size": {"type": "string", "description": "Size hoặc dung lượng (VD: 'L', 'XL', '42', '256GB')"},
                                "brand": {"type": "string", "description": "Thương hiệu (VD: 'Sony', 'Apple', 'Samsung', 'Lock&Lock')"},
                                "min_price": {"type": "integer", "description": "Giá tối thiểu (VNĐ)"},
                                "max_price": {"type": "integer", "description": "Giá tối đa (VNĐ)"},
                                "min_rating": {"type": "number", "description": "Điểm đánh giá tối thiểu (0-5)"},
                                "sort_by": {
                                    "type": "string",
                                    "enum": ["relevance", "price_asc", "price_desc", "rating_desc", "best_seller"],
                                },
                                "limit": {"type": "integer", "description": "Số sản phẩm trả về (mặc định 5, tối đa 10)"},
                            },
                        },
                    ),
                    types.FunctionDeclaration(
                        name="get_product_details",
                        description=(
                            "Đọc chi tiết đầy đủ của 1 sản phẩm gồm thông số kỹ thuật, toàn bộ biến thể màu sắc/size, "
                            "giá từng màu, tình trạng tồn kho và gợi ý thay thế nếu màu khách hỏi không có."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "string", "description": "Mã sản phẩm (product_id)"},
                                "requested_color": {"type": "string", "description": "Màu khách đang hỏi kiểm tra (nếu có, VD: 'Hồng', 'Đen')"},
                            },
                            "required": ["product_id"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="get_product_reviews",
                        description="Lấy phân bố sao (1-5★) và các đánh giá thực tế khen (4-5★) + chê (1-3★) của người mua để phân tích ưu/nhược điểm.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "string", "description": "Mã sản phẩm"},
                            },
                            "required": ["product_id"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="compare_products",
                        description="So sánh chi tiết 2 đến 4 sản phẩm về giá, giảm giá, đánh giá, màu sắc và thông số kỹ thuật.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "product_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Danh sách 2-4 product_id cần so sánh",
                                },
                            },
                            "required": ["product_ids"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="build_combo",
                        description="Phối combo nhiều món hàng tối ưu chất lượng trong đúng ngân sách VNĐ cho trước.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "budget": {"type": "integer", "description": "Tổng ngân sách tối đa (VNĐ), VD: 2000000"},
                                "item_queries": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Danh sách các món cần mua (VD: ['tai nghe bluetooth', 'balo laptop', 'bình giữ nhiệt'])",
                                },
                                "color_preference": {"type": "string", "description": "Màu yêu thích chung cho combo (nếu có)"},
                            },
                            "required": ["budget", "item_queries"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="add_to_cart",
                        description="Thêm sản phẩm theo đúng biến thể màu sắc/size vào giỏ hàng của khách.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "string", "description": "Mã sản phẩm"},
                                "color": {"type": "string", "description": "Màu sắc muốn mua (VD: 'Đen', 'Trắng')"},
                                "size": {"type": "string", "description": "Size / dung lượng muốn mua (nếu có)"},
                                "quantity": {"type": "integer", "description": "Số lượng (mặc định 1)"},
                            },
                            "required": ["product_id"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="view_cart",
                        description="Xem danh sách sản phẩm hiện có trong giỏ hàng và tổng tiền.",
                        parameters_json_schema={"type": "object", "properties": {}},
                    ),
                    types.FunctionDeclaration(
                        name="remove_from_cart",
                        description="Xóa một sản phẩm (có thể theo đúng màu) khỏi giỏ hàng.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "string", "description": "Mã sản phẩm cần xóa"},
                                "color": {"type": "string", "description": "Màu cụ thể cần xóa (nếu có)"},
                            },
                            "required": ["product_id"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="recommend_products",
                        description=(
                            "Hệ gợi ý sản phẩm thông minh: 'personalized' (gợi ý cá nhân hóa dựa trên lịch sử xem/tim/giỏ hàng), "
                            "'similar' (sản phẩm tương tự 1 mẫu cụ thể), hoặc 'cross_sell' (gợi ý mua kèm chéo ngành bổ trợ)."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "mode": {
                                    "type": "string",
                                    "enum": ["personalized", "similar", "cross_sell"],
                                    "description": "Chế độ gợi ý",
                                },
                                "product_id": {
                                    "type": "string",
                                    "description": "Mã sản phẩm gốc (bắt buộc khi mode='similar', tùy chọn khi mode='cross_sell')",
                                },
                                "limit": {"type": "integer", "description": "Số lượng gợi ý (mặc định 5)"},
                            },
                        },
                    ),
                ]
            )
        ]

    def _execute_tool(
        self,
        session: ChatSession,
        tool_name: str,
        args: dict[str, Any],
        ui_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatch a tool call and collect structured UI cards/comparison/combo/cart updates."""
        if tool_name == "search_products":
            result = self.toolkit.search_products(
                query=str(args.get("query") or ""),
                category=args.get("category"),
                color=args.get("color"),
                size=args.get("size"),
                brand=args.get("brand"),
                min_price=int(args["min_price"]) if args.get("min_price") is not None else None,
                max_price=int(args["max_price"]) if args.get("max_price") is not None else None,
                min_rating=float(args["min_rating"]) if args.get("min_rating") is not None else None,
                sort_by=str(args.get("sort_by") or "relevance"),
                limit=int(args.get("limit") or 5),
            )
            if result.get("items"):
                ui_state["products"] = result["items"]
                session.last_products = result["items"]
            return result

        if tool_name == "get_product_details":
            pid = str(args.get("product_id") or "")
            result = self.toolkit.get_product_details(
                product_id=pid,
                requested_color=args.get("requested_color"),
            )
            if "error" not in result:
                self.toolkit.record_event(session.session_id, pid, "chat_focus")
                ui_state["detail_product"] = result
                alts = (result.get("color_check") or {}).get("alternatives_with_requested_color") or []
                if alts:
                    ui_state["products"] = alts
                    session.last_products = alts
            return result

        if tool_name == "get_product_reviews":
            return self.toolkit.get_product_reviews(product_id=str(args.get("product_id") or ""))

        if tool_name == "compare_products":
            result = self.toolkit.compare_products(product_ids=list(args.get("product_ids") or []))
            if "products" in result:
                ui_state["comparison"] = result
            return result

        if tool_name == "build_combo":
            result = self.toolkit.build_combo(
                budget=int(args.get("budget") or 0),
                item_queries=list(args.get("item_queries") or []),
                color_preference=args.get("color_preference"),
            )
            if result.get("items"):
                ui_state["combo"] = result
                ui_state["products"] = result["items"]
                session.last_products = result["items"]
            return result

        if tool_name == "add_to_cart":
            result = self.toolkit.add_to_cart(
                session_id=session.session_id,
                product_id=str(args.get("product_id") or ""),
                color=args.get("color"),
                size=args.get("size"),
                quantity=int(args.get("quantity") or 1),
            )
            if result.get("cart"):
                ui_state["cart"] = result["cart"]
            return result

        if tool_name == "view_cart":
            result = self.toolkit.view_cart(session.session_id)
            ui_state["cart"] = result
            return result

        if tool_name == "remove_from_cart":
            result = self.toolkit.remove_from_cart(
                session_id=session.session_id,
                product_id=args.get("product_id"),
                color=args.get("color"),
            )
            if result.get("cart"):
                ui_state["cart"] = result["cart"]
            return result

        if tool_name == "recommend_products":
            result = self.toolkit.recommend_products(
                session_id=session.session_id,
                mode=str(args.get("mode") or "personalized"),
                product_id=args.get("product_id"),
                limit=int(args.get("limit") or 5),
            )
            if result.get("items"):
                ui_state["products"] = result["items"]
                session.last_products = result["items"]
            return result

        return {"error": f"Unknown tool: {tool_name}"}

    def chat(self, session_id: str, message: str) -> dict[str, Any]:
        session = self.get_session(session_id)
        ui_state: dict[str, Any] = {
            "products": [],
            "detail_product": None,
            "comparison": None,
            "combo": None,
            "cart": self.toolkit.view_cart(session_id),
            "tool_trace": [],
        }

        if self.is_llm_configured:
            try:
                reply, mode = self._chat_with_gemini(session, message, ui_state)
            except Exception as exc:
                import sys

                print(f"[ShopMindAgent] Gemini fallback triggered ({type(exc).__name__}: {exc})", file=sys.stderr)
                # Graceful silent degradation so shopper UX never shows technical error banners
                reply = self._chat_fallback(session, message, ui_state)
                mode = "fallback_after_error"
        else:
            reply = self._chat_fallback(session, message, ui_state)
            mode = "demo_rule_mode"

        session.history.append({"role": "user", "text": message})
        session.history.append({"role": "assistant", "text": reply})
        # Keep conversation memory compact
        if len(session.history) > 16:
            session.history = session.history[-16:]

        return {
            "session_id": session_id,
            "reply": reply,
            "mode": mode,
            "products": ui_state["products"],
            "detail_product": ui_state["detail_product"],
            "comparison": ui_state["comparison"],
            "combo": ui_state["combo"],
            "cart": ui_state["cart"],
            "tool_trace": ui_state["tool_trace"],
        }

    def _chat_with_gemini(
        self,
        session: ChatSession,
        message: str,
        ui_state: dict[str, Any],
    ) -> tuple[str, str]:
        from google.genai import types

        client = self._get_client()
        tools = self._build_gemini_tools()

        # Inject active product references into system instruction so "mẫu số 2" resolves deterministically
        ctx_lines = [SYSTEM_PROMPT]
        if session.last_products:
            ctx_lines.append("\nDANH SÁCH SẢN PHẨM VỪA HIỂN THỊ CHO KHÁCH (dùng khi khách nhắc 'mẫu số 1/2/3' hoặc 'cái này'):")
            for idx, p in enumerate(session.last_products[:8], start=1):
                c_txt = ", ".join(p.get("colors") or []) or "chưa có phân loại màu"
                ctx_lines.append(
                    f"- Mẫu #{idx}: product_id=\"{p['product_id']}\" | {p['name']} | "
                    f"{format_vnd(p['price'])} | màu: {c_txt} (source={p.get('color_source', 'none')})"
                )

        contents: list[types.Content] = []
        for turn in session.history[-10:]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=turn["text"])]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))

        config = types.GenerateContentConfig(
            system_instruction="\n".join(ctx_lines),
            tools=tools,
            temperature=0.35,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        final_text = ""
        for _ in range(6):
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=config,
            )
            cand = response.candidates[0] if response.candidates else None
            if not cand or not cand.content:
                break

            fn_calls = [p.function_call for p in (cand.content.parts or []) if p.function_call]
            if not fn_calls:
                final_text = response.text or ""
                break

            contents.append(cand.content)
            response_parts: list[types.Part] = []
            for fc in fn_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}
                tool_res = self._execute_tool(session, fn_name, fn_args, ui_state)
                ui_state["tool_trace"].append({"tool": fn_name, "args": fn_args})
                response_parts.append(
                    types.Part.from_function_response(name=fn_name, response={"result": tool_res})
                )
            contents.append(types.Content(role="user", parts=response_parts))

        if not final_text.strip():
            final_text = "Mình đã cập nhật thông tin sản phẩm bên dưới, bạn xem và cho mình biết nếu muốn kiểm tra thêm màu sắc, đánh giá hay thêm vào giỏ nhé!"

        # Keep rendered product cards coherent with what Gemini actually recommended:
        # if Gemini only endorsed a subset (skipping off-category noise), drop unmentioned off-category items.
        if ui_state["products"] and not ui_state.get("combo"):
            reply_norm = normalize_token_text(final_text)
            mentioned = []
            for p in ui_state["products"]:
                brand_norm = normalize_token_text(p.get("brand") or "")
                # Check distinctive tokens from the product name
                name_tokens = [t for t in normalize_token_text(p["name"]).split() if len(t) >= 4][:6]
                token_hits = sum(1 for t in name_tokens if t in reply_norm)
                if (brand_norm and len(brand_norm) >= 3 and brand_norm in reply_norm) or token_hits >= 2:
                    mentioned.append(p)
            if mentioned:
                mentioned_cats = {p["category"] for p in mentioned}
                filtered_cards = [p for p in ui_state["products"] if p in mentioned or p["category"] in mentioned_cats]
                if filtered_cards:
                    ui_state["products"] = filtered_cards
                    session.last_products = filtered_cards

        return final_text.strip(), f"gemini:{settings.gemini_model}"

    # ---------- Smart Deterministic Fallback (works without GEMINI_API_KEY) ----------

    @staticmethod
    def _parse_vnd_amount(num_str: str, unit: str) -> int:
        val = float(num_str.replace(",", "."))
        u = unit.lower().strip()
        if u in ("tr", "trieu", "triệu", "m"):
            return int(val * 1_000_000)
        if u in ("k", "nghin", "nghìn", "ngan", "ngàn"):
            return int(val * 1_000)
        return int(val)

    def _extract_price_bounds(self, text: str) -> tuple[int | None, int | None]:
        """Parse Vietnamese price bounds accurately including suffix idioms like 'từ 500k đổ xuống'."""
        norm = normalize_token_text(text)
        min_p, max_p = None, None
        unit_re = r"(tr|trieu|k|nghin|ngan|vnd|d)"

        # 1) Explicit range: "từ 300k đến 500k", "300k - 500k", "1tr tới 2tr"
        m_range = re.search(
            rf"(?:tu|khoang|gia)?\s*(\d+(?:[.,]\d+)?)\s*{unit_re}?\s*(?:den|-|toi)\s*(\d+(?:[.,]\d+)?)\s*{unit_re}\b",
            norm,
        )
        if m_range:
            u2 = m_range.group(4)
            u1 = m_range.group(2) or u2
            min_p = self._parse_vnd_amount(m_range.group(1), u1)
            max_p = self._parse_vnd_amount(m_range.group(3), u2)
            return min_p, max_p

        # 2) Suffix upper bound FIRST (handles "từ 500k đổ xuống", "500k trở xuống", "500k đổ lại", "500k quay đầu")
        m_max_suffix = re.search(
            rf"(?:tu\s+)?(\d+(?:[.,]\d+)?)\s*{unit_re}\s*(?:do xuong|tro xuong|do lai|quay dau|tro lai)\b",
            norm,
        )
        if m_max_suffix:
            max_p = self._parse_vnd_amount(m_max_suffix.group(1), m_max_suffix.group(2))
            return None, max_p

        # 3) Suffix lower bound ("từ 500k trở lên", "500k đổ lên")
        m_min_suffix = re.search(
            rf"(?:tu\s+)?(\d+(?:[.,]\d+)?)\s*{unit_re}\s*(?:tro len|do len)\b",
            norm,
        )
        if m_min_suffix:
            min_p = self._parse_vnd_amount(m_min_suffix.group(1), m_min_suffix.group(2))
            return min_p, None

        # 4) Prefix upper bound ("dưới 500k", "tối đa 1tr", "không quá 2 triệu", "tầm 500k")
        m_max = re.search(
            rf"(?:duoi|toi da|khong qua|khong vuot qua|nho hon|be hon|tam|khoang|ngan sach|<=|<)\s*(\d+(?:[.,]\d+)?)\s*{unit_re}\b",
            norm,
        )
        if m_max:
            max_p = self._parse_vnd_amount(m_max.group(1), m_max.group(2))

        # 5) Prefix lower bound ("trên 500k", "từ 1tr" — only if no upper bound matched)
        if max_p is None:
            m_min = re.search(
                rf"(?:tren|tu|lon hon|>=|>)\s*(\d+(?:[.,]\d+)?)\s*{unit_re}\b",
                norm,
            )
            if m_min:
                min_p = self._parse_vnd_amount(m_min.group(1), m_min.group(2))

        return min_p, max_p

    def _resolve_ordinal_product(self, session: ChatSession, text: str) -> dict[str, Any] | None:
        if not session.last_products:
            return None
        norm = normalize_token_text(text)
        m = re.search(r"(?:mau|san pham|sp|cai|so|#)\s*(?:so\s*)?(\d+)", norm)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(session.last_products):
                return session.last_products[idx]
        if any(kw in norm for kw in ("dau tien", "thu nhat")):
            return session.last_products[0]
        if any(kw in norm for kw in ("thu hai", "thu 2")) and len(session.last_products) >= 2:
            return session.last_products[1]
        if any(kw in norm for kw in ("thu ba", "thu 3")) and len(session.last_products) >= 3:
            return session.last_products[2]
        if any(kw in norm for kw in ("cai nay", "mau nay", "san pham nay", "em nay")):
            return session.last_products[0]
        return None

    def _resolve_product_id_in_text(self, text: str) -> str | None:
        m = re.search(r"(?:ma|mã|id|product_id)\s*[:=#]?\s*(\d{5,12})", text, flags=re.IGNORECASE)
        return m.group(1) if m else None

    def _chat_fallback(
        self,
        session: ChatSession,
        message: str,
        ui_state: dict[str, Any],
    ) -> str:
        norm = normalize_token_text(message)
        min_p, max_p = self._extract_price_bounds(message)

        # Direct product inspection triggered from a storefront card ("... mã 126697")
        direct_pid = self._resolve_product_id_in_text(message)
        if direct_pid:
            det = self._execute_tool(session, "get_product_details", {"product_id": direct_pid}, ui_state)
            ui_state["tool_trace"].append({"tool": "get_product_details", "args": {"product_id": direct_pid}})
            if "error" not in det:
                rev = self._execute_tool(session, "get_product_reviews", {"product_id": direct_pid}, ui_state)
                ui_state["tool_trace"].append({"tool": "get_product_reviews", "args": {"product_id": direct_pid}})
                # Keep this product as #1 in session memory for follow-ups
                session.last_products = [det]
                lines = [f"**{det['name']}** — **{det['price_formatted']}** · {det['rating']}★ ({det['review_count']} đánh giá)"]
                cc = det.get("color_check") or {}
                if det.get("color_source") == "none" or not det.get("colors"):
                    lines.append("- **Màu sắc:** Dữ liệu chưa có phân loại màu sắc — bạn vui lòng xem trực tiếp ảnh sản phẩm.")
                elif det.get("color_source") == "vision_extracted":
                    lines.append(
                        f"- **Màu sắc:** Theo ảnh sản phẩm là tông **{', '.join(det['colors'])}** (shop không tách phân loại màu riêng)."
                    )
                else:
                    avail = ", ".join(cc.get("available_colors") or det.get("colors") or [])
                    lines.append(f"- **Màu sắc hiện có:** **{avail}**.")
                if det.get("sizes"):
                    lines.append(f"- **Size / Phân loại:** {', '.join(det['sizes'][:8])}.")
                if rev.get("positive_reviews"):
                    lines.append("\n**Ưu điểm người mua khen (4–5★):**")
                    for r in rev["positive_reviews"][:2]:
                        lines.append(f"- ({r['rating']}★) {r['content'][:140]}")
                if rev.get("critical_reviews"):
                    lines.append("\n**Nhược điểm cần lưu ý (1–3★):**")
                    for r in rev["critical_reviews"][:2]:
                        lines.append(f"- ({r['rating']}★) {r['content'][:140]}")
                lines.append("\nBạn muốn mình thêm mẫu này vào giỏ hàng hay kiểm tra màu nào khác không?")
                return "\n".join(lines)

        # Extract explicitly mentioned color
        req_color: str | None = None
        m_color = re.search(r"mau\s+([a-z]+(?:\s+[a-z]+)?)", norm)
        if m_color:
            cand = m_color.group(1)
            # Trim trailing question/stop words like "khong", "nao", "vao", "duoi"
            cand_words = [w for w in cand.split() if w not in {"khong", "ko", "k", "nao", "gi", "vao", "duoi", "tren", "nha", "nhe", "a"}]
            if cand_words:
                req_color = normalize_color(" ".join(cand_words)) or normalize_color(cand_words[0])
        if not req_color:
            extracted = extract_colors_from_text(message, max_colors=1)
            if extracted:
                req_color = extracted[0]

        # 1) View cart
        if any(kw in norm for kw in ("xem gio", "gio hang", "trong gio")) and "them" not in norm:
            cart = self._execute_tool(session, "view_cart", {}, ui_state)
            ui_state["tool_trace"].append({"tool": "view_cart", "args": {}})
            if not cart["items"]:
                return "Giỏ hàng của bạn hiện đang trống. Bạn có thể tìm sản phẩm và bảo mình *\"thêm mẫu số 1 màu đen vào giỏ\"* nhé!"
            lines = ["**Giỏ hàng hiện tại của bạn:**"]
            for it in cart["items"]:
                v_info = " / ".join(x for x in (it["color"], it["size"]) if x)
                v_str = f" ({v_info})" if v_info else ""
                lines.append(f"- **{it['product_name']}**{v_str} × {it['quantity']} = **{format_vnd(it['subtotal'])}**")
            lines.append(f"\n**Tổng cộng:** {format_vnd(cart['total_amount'])}")
            return "\n".join(lines)

        # 2) Add to cart
        if any(kw in norm for kw in ("them vao gio", "bo vao gio", "cho vao gio", "mua mau", "them ban", "them mau")):
            target = self._resolve_ordinal_product(session, message) or (session.last_products[0] if session.last_products else None)
            if not target:
                return "Bạn hãy tìm sản phẩm trước để mình biết chính xác mẫu nào cần thêm vào giỏ nhé!"
            args = {"product_id": target["product_id"], "color": req_color, "quantity": 1}
            res = self._execute_tool(session, "add_to_cart", args, ui_state)
            ui_state["tool_trace"].append({"tool": "add_to_cart", "args": args})
            if res.get("success"):
                added = res["added"]
                v_txt = f" — màu **{added['color']}**" if added.get("color") else ""
                return (
                    f"Đã thêm **{added['product_name']}**{v_txt} ({added['unit_price_formatted']}) vào giỏ hàng!\n"
                    f"Tổng giỏ hàng hiện tại: **{format_vnd(res['cart']['total_amount'])}** ({res['cart']['total_quantity']} sản phẩm)."
                )
            err = res.get("error", "Không thể thêm vào giỏ.")
            if res.get("available_colors"):
                err += f"\nMàu hiện còn hàng: **{', '.join(res['available_colors'])}**."
            return err

        # 3) Compare products ("so sánh mẫu 1 và 2")
        if "so sanh" in norm and len(session.last_products) >= 2:
            nums = [int(x) - 1 for x in re.findall(r"\b([1-6])\b", norm)]
            idxs = [i for i in nums if 0 <= i < len(session.last_products)]
            if len(idxs) < 2:
                idxs = [0, 1]
            pids = [session.last_products[i]["product_id"] for i in idxs[:3]]
            res = self._execute_tool(session, "compare_products", {"product_ids": pids}, ui_state)
            ui_state["tool_trace"].append({"tool": "compare_products", "args": {"product_ids": pids}})
            if "error" in res:
                return res["error"]
            lines = ["**So sánh nhanh các mẫu bạn chọn:**\n"]
            lines.append("| Tiêu chí | " + " | ".join(p["name"][:32] for p in res["products"]) + " |")
            lines.append("|---" * (len(res["products"]) + 1) + "|")
            lines.append("| **Giá** | " + " | ".join(p["price_formatted"] for p in res["products"]) + " |")
            lines.append("| **Đánh giá** | " + " | ".join(f"{p['rating']}★ ({p['review_count']})" for p in res["products"]) + " |")
            lines.append("| **Màu sắc** | " + " | ".join(", ".join(p["colors"]) or "Chưa có" for p in res["products"]) + " |")
            return "\n".join(lines)

        # 4) Combo builder
        if "combo" in norm or "phoi" in norm:
            budget = max_p or 2_000_000
            # Split items after combo/gồm
            cleaned = re.sub(r"(duoi|khoang|tam|ngan sach)?\s*\d+(?:[.,]\d+)?\s*(tr|trieu|k|nghin|ngan)", "", norm)
            cleaned = re.sub(r"\b(combo|phoi|giup|toi|minh|gom|mua|tim|cho|ngan|sach)\b", "", cleaned)
            parts = [p.strip() for p in re.split(r"[,+]| va ", cleaned) if len(p.strip()) >= 2]
            if len(parts) < 2:
                parts = ["tai nghe bluetooth", "balo laptop", "bình giữ nhiệt"]
            args = {"budget": budget, "item_queries": parts[:4], "color_preference": req_color}
            res = self._execute_tool(session, "build_combo", args, ui_state)
            ui_state["tool_trace"].append({"tool": "build_combo", "args": args})
            if res.get("found_within_budget"):
                lines = [f"**Gợi ý combo trong ngân sách {res['budget_formatted']}:**"]
                for i, it in enumerate(res["items"], start=1):
                    lines.append(f"{i}. **{it['name']}** — {format_vnd(it['price'])} ({it['rating']}★)")
                lines.append(f"\n**Tổng cộng:** {res['total_price_formatted']} (còn dư {res['remaining_formatted']}).")
                return "\n".join(lines)
            return res.get("message") or res.get("error") or "Không phối được combo phù hợp."

        # 4b) Recommendations: Cross-sell / Similar / Personalized
        if any(kw in norm for kw in ("mua kem", "di kem", "phu kien kem", "ket hop voi gio")):
            target = self._resolve_ordinal_product(session, message)
            args = {"mode": "cross_sell", "product_id": target["product_id"] if target else None, "limit": 5}
            res = self._execute_tool(session, "recommend_products", args, ui_state)
            ui_state["tool_trace"].append({"tool": "recommend_products", "args": args})
            items = res.get("items") or []
            if items:
                lines = ["**Gợi ý sản phẩm thường mua kèm phù hợp:**"]
                for i, it in enumerate(items, start=1):
                    lines.append(f"{i}. **{it['name']}** — **{format_vnd(it['price'])}** · *{it.get('rec_reason', '')}*")
                return "\n".join(lines)

        if any(kw in norm for kw in ("tuong tu", "giong mau", "thay the mau")):
            target = self._resolve_ordinal_product(session, message) or (session.last_products[0] if session.last_products else None)
            if target:
                args = {"mode": "similar", "product_id": target["product_id"], "limit": 5}
                res = self._execute_tool(session, "recommend_products", args, ui_state)
                ui_state["tool_trace"].append({"tool": "recommend_products", "args": args})
                items = res.get("items") or []
                if items:
                    lines = [f"**Các mẫu tương tự với {target['name'][:55]}:**"]
                    for i, it in enumerate(items, start=1):
                        lines.append(f"{i}. **{it['name']}** — **{format_vnd(it['price'])}** · *{it.get('rec_reason', '')}*")
                    return "\n".join(lines)

        if any(kw in norm for kw in ("goi y cho toi", "goi y cho minh", "de xuat cho", "co gi hay", "danh rieng cho", "nen mua gi")):
            args = {"mode": "personalized", "limit": 5}
            res = self._execute_tool(session, "recommend_products", args, ui_state)
            ui_state["tool_trace"].append({"tool": "recommend_products", "args": args})
            items = res.get("items") or []
            if items:
                subtitle = (
                    "dựa trên sản phẩm bạn vừa xem & quan tâm"
                    if not res.get("is_cold_start")
                    else "tuyển chọn cân bằng đa ngành hàng"
                )
                lines = [f"**Gợi ý dành riêng cho bạn** ({subtitle}):"]
                for i, it in enumerate(items, start=1):
                    lines.append(f"{i}. **{it['name']}** — **{format_vnd(it['price'])}** · *{it.get('rec_reason', '')}*")
                return "\n".join(lines)

        # 5) Follow-up reviews inquiry
        if any(kw in norm for kw in ("nhuoc diem", "uu diem", "review", "danh gia", "co tot khong", "co nen mua")):
            target = self._resolve_ordinal_product(session, message)
            if target:
                res = self._execute_tool(session, "get_product_reviews", {"product_id": target["product_id"]}, ui_state)
                ui_state["tool_trace"].append({"tool": "get_product_reviews", "args": {"product_id": target["product_id"]}})
                lines = [
                    f"**Tổng hợp đánh giá thật của {res['product_name']}** ({res['rating_average']}★ / {res['total_tiki_reviews']} đánh giá):"
                ]
                if res.get("positive_reviews"):
                    lines.append("\n**Ưu điểm người mua khen (4–5★):**")
                    for r in res["positive_reviews"][:3]:
                        lines.append(f"- ({r['rating']}★) {r['content'][:160]}")
                if res.get("critical_reviews"):
                    lines.append("\n**Nhược điểm cần lưu ý (1–3★):**")
                    for r in res["critical_reviews"][:3]:
                        lines.append(f"- ({r['rating']}★) {r['content'][:160]}")
                else:
                    lines.append("\n*Chưa ghi nhận phản hồi tiêu cực 1–3★ trong dữ liệu thu thập.*")
                return "\n".join(lines)

        # 6) Follow-up color / details inquiry ("Mẫu số 2 có màu hồng không?", "Cái này có mấy màu?")
        target = self._resolve_ordinal_product(session, message)
        if target and any(kw in norm for kw in ("mau", "size", "chi tiet", "thong so", "con hang", "may mau")):
            args = {"product_id": target["product_id"], "requested_color": req_color}
            res = self._execute_tool(session, "get_product_details", args, ui_state)
            ui_state["tool_trace"].append({"tool": "get_product_details", "args": args})
            cc = res.get("color_check") or {}
            status = cc.get("status")

            if status == "no_color_info":
                msg = (
                    f"**{res['name']}** hiện **không có thông tin phân loại màu sắc** trong dữ liệu "
                    f"(ngành hàng *{res['category']}*). Bạn vui lòng xem trực tiếp ảnh sản phẩm trên thẻ để quan sát màu thực tế nhé."
                )
                return msg
            if status == "available":
                mv = cc["matched_variant_summary"]
                return (
                    f"**Có bạn nhé!** Mẫu **{res['name']}** có màu **{mv['color']}** đang còn hàng, giá **{format_vnd(mv['min_price'])}**.\n"
                    f"Bạn muốn mình thêm đúng bản màu **{mv['color']}** vào giỏ hàng luôn không?"
                )
            if status in ("not_available", "out_of_stock"):
                avail = ", ".join(cc.get("available_colors") or []) or "không có màu khác"
                alts = cc.get("alternatives_with_requested_color") or []
                lines = [
                    f"Rất tiếc, **{res['name']}** hiện **không có màu {cc.get('requested_color')}**.",
                    f"- Các màu hiện có: **{avail}**.",
                ]
                if alts:
                    lines.append(f"\nMình gợi ý các mẫu tương đương có màu **{cc.get('requested_color')}** bên dưới:")
                    for i, a in enumerate(alts, start=1):
                        lines.append(f"{i}. **{a['name']}** — {format_vnd(a['price'])} ({a['rating']}★)")
                return "\n".join(lines)
            if status in ("vision_only", "available_vision_only"):
                return (
                    f"**{res['name']}** không tách phân loại màu riêng từ shop; theo ảnh sản phẩm có tông màu **{', '.join(res['colors'])}**. "
                    f"Giá hiện tại: **{res['price_formatted']}**."
                )
            avail = ", ".join(res.get("colors") or []) or "Chưa có phân loại màu"
            return f"**{res['name']}** ({res['price_formatted']}) hiện có các màu: **{avail}**."

        # 7) Default: Hybrid Search (in offline fallback mode)
        args = {
            "query": message,
            "color": req_color,
            "min_price": min_p,
            "max_price": max_p,
            "limit": 5,
        }
        res = self._execute_tool(session, "search_products", args, ui_state)
        ui_state["tool_trace"].append({"tool": "search_products", "args": args})
        items = res.get("items") or []
        clean_q = res.get("cleaned_query") or message

        filter_bits = []
        if req_color:
            filter_bits.append(f"màu **{req_color}**")
        if min_p and max_p:
            filter_bits.append(f"từ **{format_vnd(min_p)}** đến **{format_vnd(max_p)}**")
        elif max_p:
            filter_bits.append(f"từ **{format_vnd(max_p)}** đổ xuống")
        elif min_p:
            filter_bits.append(f"từ **{format_vnd(min_p)}** trở lên")
        filter_str = f" ({', '.join(filter_bits)})" if filter_bits else ""

        if not items or res.get("match_quality") == "none":
            return (
                f"Hiện cửa hàng chưa tìm thấy sản phẩm khớp với **\"{clean_q or message}\"**{filter_str}. "
                "Bạn thử đổi từ khóa gần hơn (VD: *áo khoác*, *hoodie*, *tai nghe*...) hoặc nới rộng mức giá/màu sắc nhé!"
            )

        if res.get("match_quality") == "partial_related":
            header = (
                f"Hiện cửa hàng chưa có đúng **\"{clean_q}\"**{filter_str}. "
                f"Tuy nhiên mình tìm thấy **{res['total_matched']}** mẫu **gần nhất cùng nhóm** đúng tiêu chí màu & giá để bạn tham khảo:"
            )
        else:
            header = f"Mình tìm thấy **{res['total_matched']}** sản phẩm phù hợp{filter_str}, gợi ý top đầu:"

        lines = [header]
        for idx, it in enumerate(items, start=1):
            c_txt = ", ".join(it["colors"]) if it["colors"] else "Chưa có phân loại màu"
            lines.append(
                f"{idx}. **{it['name']}** — **{format_vnd(it['price'])}** · {it['rating']}★ ({it['review_count']} đánh giá) · Màu: {c_txt}"
            )
        lines.append("\nBạn muốn kiểm tra màu sắc chi tiết, xem ưu/nhược điểm hay thêm mẫu nào vào giỏ hàng?")
        return "\n".join(lines)
