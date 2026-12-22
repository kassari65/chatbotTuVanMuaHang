"""Lightweight Vietnamese text formatting and UI color palette utilities.

All semantic query understanding, synonym expansion, product-type disambiguation,
and accessory filtering are handled dynamically by Gemini API (see llm_query.py).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable


# 15 canonical Vietnamese colors for UI swatches & catalog variant normalization
COLOR_TAXONOMY: list[tuple[str, str, list[str]]] = [
    ("Đen", "#1F2937", ["den", "black", "midnight", "obsidian", "graphite", "charcoal", "xam den", "den nham", "den bong"]),
    ("Trắng", "#F9FAFB", ["trang", "white", "starlight", "pearl", "ivory", "snow", "trang sua", "trang ngoc"]),
    ("Xám", "#6B7280", ["xam", "ghi", "grey", "gray", "space gray", "space grey", "titan", "titanium", "ash", "slate"]),
    ("Bạc", "#CBD5E1", ["bac", "silver", "chrome", "inox", "metallic", "platinum"]),
    ("Xanh dương", "#2563EB", ["xanh duong", "xanh bien", "xanh lam", "blue", "sky blue", "cobalt", "cyan", "xanh ngoc", "aqua", "teal"]),
    ("Xanh navy", "#1E3A8A", ["xanh navy", "navy", "xanh than", "xanh den", "xanh dam", "dark blue", "midnight blue"]),
    ("Xanh lá", "#16A34A", ["xanh la", "xanh luc", "green", "mint", "xanh mint", "xanh reu", "olive", "xanh bo", "emerald", "matcha"]),
    ("Đỏ", "#DC2626", ["do", "red", "do do", "do ruou", "burgundy", "crimson", "maroon", "do cam", "do dat", "ruby", "wine"]),
    ("Hồng", "#EC4899", ["hong", "pink", "rose", "rose gold", "hong phan", "hong dat", "hong dao", "hong pastel", "magenta", "coral"]),
    ("Vàng", "#EAB308", ["vang", "yellow", "gold", "vang gold", "vang chanh", "mustard", "champagne"]),
    ("Cam", "#EA580C", ["cam", "orange", "cam dat", "cam dao", "cam chay", "amber"]),
    ("Tím", "#7C3AED", ["tim", "purple", "violet", "lavender", "lilac", "plum"]),
    ("Nâu", "#92400E", ["nau", "brown", "cafe", "ca phe", "chocolate", "coffee", "mocha", "camel", "tan", "khaki", "kaki"]),
    ("Be / Kem", "#E7D8C9", ["be", "kem", "beige", "cream", "trang kem", "off white", "off-white", "nude", "sand", "oat"]),
    ("Vàng đồng", "#B45309", ["vang dong", "bronze", "copper", "nau dong"]),
]

COLOR_HEX_MAP: dict[str, str] = {name: hex_code for name, hex_code, _ in COLOR_TAXONOMY}
CANONICAL_COLORS: list[str] = [name for name, _, _ in COLOR_TAXONOMY]

_ALIAS_PAIRS: list[tuple[str, str]] = sorted(
    [(alias, canon) for canon, _, aliases in COLOR_TAXONOMY for alias in aliases],
    key=lambda pair: len(pair[0]),
    reverse=True,
)

NON_COLOR_CATEGORIES = {"Sách"}
COLOR_OPTION_KEYWORDS = ("mau", "color", "colour", "tone", "tong", "phan loai mau", "sac")
SIZE_OPTION_KEYWORDS = ("size", "kich co", "kich thuoc", "dung luong", "bo nho", "ram", "rom", "ssd", "phien ban", "dung tich", "trong luong", "co")


def strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics to plain ASCII lowercase."""
    if not text:
        return ""
    s = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn").lower()


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_token_text(text: str) -> str:
    s = strip_accents(text)
    s = re.sub(r"[^a-z0-9\s/+.-]", " ", s)
    return clean_whitespace(s)


def format_vnd(amount: int | float | None) -> str:
    if amount is None:
        return "Liên hệ"
    return f"{int(round(amount)):,}".replace(",", ".") + "đ"


def normalize_color(raw: str | None) -> str | None:
    """Map raw catalog variant color label to one of the 15 canonical Vietnamese colors."""
    if not raw:
        return None
    norm = normalize_token_text(raw)
    if not norm:
        return None
    for alias, canon in _ALIAS_PAIRS:
        if norm == alias:
            return canon
    padded = f" {norm} "
    for alias, canon in _ALIAS_PAIRS:
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", padded):
            if alias in {"do", "be", "bo", "cat", "go", "sua", "dong"} and len(norm.split()) > 3:
                continue
            return canon
    return "Xanh dương" if norm == "xanh" else None


def extract_colors_from_text(text: str, max_colors: int = 2) -> list[str]:
    """Minimal diacritic-safe color extractor used by ETL and offline fallback."""
    if not text:
        return []
    low = text.lower()
    has_diacritics = low != strip_accents(low)
    found: list[str] = []
    if has_diacritics:
        for canon in CANONICAL_COLORS:
            w = canon.lower()
            if "/" in w:
                continue
            if w in {"bạc", "cam"}:
                pat = rf"(?:màu\s+{re.escape(w)}|\(\s*{re.escape(w)}\s*\))"
            else:
                pat = rf"(?<![a-zà-ỹ0-9]){re.escape(w)}(?![a-zà-ỹ0-9])"
            if re.search(pat, low):
                found.append(canon)
                if len(found) >= max_colors:
                    return found
        return found

    norm = normalize_token_text(text)
    for alias, canon in _ALIAS_PAIRS:
        if canon in found:
            continue
        if re.search(rf"\bmau\s+{re.escape(alias)}(?![a-z0-9])", norm):
            found.append(canon)
            if len(found) >= max_colors:
                break
    return found


def is_color_option_name(option_name: str) -> bool:
    norm = normalize_token_text(option_name)
    return any(kw in norm for kw in COLOR_OPTION_KEYWORDS)


def is_size_option_name(option_name: str) -> bool:
    norm = normalize_token_text(option_name)
    return any(kw in norm for kw in SIZE_OPTION_KEYWORDS)


def deduplicate_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_fts_queries(user_query: str) -> tuple[str, str]:
    """Minimal, safe SQLite FTS5 query builder returning (and_query, or_query)."""
    tokens = re.findall(r"[a-z0-9]+", normalize_token_text(user_query))
    tiny_fillers = {"toi", "minh", "cho", "muon", "tim", "mua", "can", "gia", "mau", "duoi", "tren", "tu", "den"}
    terms = [t for t in deduplicate_preserve_order(tokens) if len(t) >= 2 and t not in tiny_fillers and not t.isdigit()]
    if not terms:
        terms = [t for t in deduplicate_preserve_order(tokens) if len(t) >= 2]
    if not terms:
        return "", ""
    clauses = [f'"{t}"*' if len(t) >= 6 else f'"{t}"' for t in terms[:10]]
    and_q = " AND ".join(clauses[:5]) if 2 <= len(clauses) <= 5 else ""
    or_q = " OR ".join(clauses)
    return and_q, or_q


def build_fts_query(user_query: str) -> str:
    """Backward-compatible OR FTS5 query string."""
    return build_fts_queries(user_query)[1]
