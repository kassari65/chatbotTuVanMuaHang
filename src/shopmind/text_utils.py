"""Vietnamese text normalization, color/size taxonomy, and formatting helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable


# Canonical Vietnamese colors -> (display_name, hex_swatch, aliases_normalized)
COLOR_TAXONOMY: list[tuple[str, str, list[str]]] = [
    ("Đen", "#1F2937", ["den", "black", "midnight", "obsidian", "graphite", "jet black", "matte black", "charcoal", "than", "xam den", "den nham", "den bong", "space black"]),
    ("Trắng", "#F9FAFB", ["trang", "white", "starlight", "pearl", "ivory", "snow", "trang sua", "trang ngoc", "trang tinh", "glacier white", "pure white"]),
    ("Xám", "#6B7280", ["xam", "ghi", "grey", "gray", "space gray", "space grey", "titan tu nhien", "natural titanium", "titanium", "titan", "ash", "slate", "xam bac", "xam dam", "xam nhat", "xam khoi"]),
    ("Bạc", "#CBD5E1", ["bac", "silver", "chrome", "inox", "metallic", "platinum", "nhom bac"]),
    ("Xanh dương", "#2563EB", ["xanh duong", "xanh bien", "xanh lam", "blue", "sky blue", "sierra blue", "pacific blue", "xanh da troi", "xanh coban", "cobalt", "cyan", "xanh ngoc", "aqua", "turquoise", "teal", "xanh pastel"]),
    ("Xanh navy", "#1E3A8A", ["xanh navy", "navy", "xanh than", "xanh den", "xanh dam", "dark blue", "midnight blue", "deep blue"]),
    ("Xanh lá", "#16A34A", ["xanh la", "xanh luc", "green", "mint", "xanh mint", "xanh reu", "olive", "xanh bo", "emerald", "sage", "xanh chuoi", "matcha", "xanh bac ha", "forest green", "alpine green"]),
    ("Đỏ", "#DC2626", ["do", "red", "do do", "do ruou", "burgundy", "crimson", "maroon", "do cam", "do dat", "do tham", "do tuoi", "ruby", "scarlet", "wine", "do gach", "do nau"]),
    ("Hồng", "#EC4899", ["hong", "pink", "rose", "rose gold", "hong phan", "hong dat", "hong dao", "hong pastel", "magenta", "coral", "san ho", "peach", "hong canh sen", "blush", "hong nhat", "hong dam"]),
    ("Vàng", "#EAB308", ["vang", "yellow", "gold", "vang gold", "vang chanh", "vang nhat", "mustard", "vang bo", "champagne", "vang kim"]),
    ("Cam", "#EA580C", ["cam", "orange", "cam dat", "cam dao", "cam chay", "tangerine", "apricot", "amber"]),
    ("Tím", "#7C3AED", ["tim", "purple", "violet", "lavender", "lilac", "tim khoai mon", "tim pastel", "deep purple", "plum", "tim than"]),
    ("Nâu", "#92400E", ["nau", "brown", "cafe", "ca phe", "chocolate", "socola", "coffee", "mocha", "camel", "bo", "nau dat", "nau tay", "nau tram", "tan", "khaki", "kaki", "go", "wood"]),
    ("Be / Kem", "#E7D8C9", ["be", "kem", "beige", "cream", "trang kem", "off white", "off-white", "nude", "sand", "cat", "sua", "vanilla", "oat", "ecru"]),
    ("Vàng đồng", "#B45309", ["vang dong", "dong", "bronze", "copper", "rose bronze", "nau dong"]),
]

COLOR_HEX_MAP: dict[str, str] = {name: hex_code for name, hex_code, _ in COLOR_TAXONOMY}

# Build sorted alias lookup (longest phrases first to match "xanh navy" before "xanh")
_ALIAS_PAIRS: list[tuple[str, str]] = []
for _canon, _hex, _aliases in COLOR_TAXONOMY:
    for _alias in _aliases:
        _ALIAS_PAIRS.append((_alias, _canon))
_ALIAS_PAIRS.sort(key=lambda pair: len(pair[0]), reverse=True)

# Categories where color is NOT a meaningful shopping variant (prevents color hallucination)
NON_COLOR_CATEGORIES = {"Sách"}

COLOR_OPTION_KEYWORDS = ("mau", "color", "colour", "tone", "tong", "phan loai mau", "sac")
SIZE_OPTION_KEYWORDS = (
    "size",
    "kich co",
    "kich thuoc",
    "dung luong",
    "bo nho",
    "ram",
    "rom",
    "ssd",
    "phien ban",
    "dung tich",
    "trong luong",
    "co",
)


def strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics to plain ASCII lowercase for robust matching."""
    if not text:
        return ""
    s = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", s)
    no_marks = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return no_marks.lower()


def clean_whitespace(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def normalize_token_text(text: str) -> str:
    """Lowercase, accent-stripped, punctuation-cleaned string."""
    s = strip_accents(text)
    s = re.sub(r"[^a-z0-9\s/+.-]", " ", s)
    return clean_whitespace(s)


def format_vnd(amount: int | float | None) -> str:
    """Format integer VND currency cleanly, e.g., 1890000 -> '1.890.000đ'."""
    if amount is None:
        return "Liên hệ"
    return f"{int(round(amount)):,}".replace(",", ".") + "đ"


def normalize_color(raw: str | None) -> str | None:
    """Map raw color text (e.g. 'Trắng Kem', 'Midnight Black', 'Xanh Dương') to canonical Vietnamese color."""
    if not raw:
        return None
    norm = normalize_token_text(raw)
    if not norm:
        return None

    # Exact alias match first
    for alias, canon in _ALIAS_PAIRS:
        if norm == alias:
            return canon

    # Word-boundary substring match (longest alias first)
    padded = f" {norm} "
    for alias, canon in _ALIAS_PAIRS:
        # Avoid matching short words like "bo" or "do" inside unrelated words
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        if re.search(pattern, padded):
            # Guard ambiguous short Vietnamese words in full sentences
            if alias in {"do", "be", "bo", "cat", "go", "sua", "dong"} and len(norm.split()) > 3:
                continue
            return canon

    # Generic fallback for "xanh" without modifier -> "Xanh dương" only when standalone
    if norm == "xanh":
        return "Xanh dương"
    return None


# Diacritic-preserving canonical color regex cues for accurate Vietnamese extraction
_DIACRITIC_COLOR_WORDS: list[tuple[str, str]] = [
    ("xanh dương", "Xanh dương"),
    ("xanh biển", "Xanh dương"),
    ("xanh ngọc", "Xanh dương"),
    ("xanh navy", "Xanh navy"),
    ("xanh than", "Xanh navy"),
    ("xanh đen", "Xanh navy"),
    ("xanh đậm", "Xanh navy"),
    ("xanh lá", "Xanh lá"),
    ("xanh lục", "Xanh lá"),
    ("xanh rêu", "Xanh lá"),
    ("xanh mint", "Xanh lá"),
    ("xanh bơ", "Xanh lá"),
    ("trắng kem", "Be / Kem"),
    ("vàng đồng", "Vàng đồng"),
    ("hồng phấn", "Hồng"),
    ("hồng đất", "Hồng"),
    ("hồng đào", "Hồng"),
    ("đỏ đô", "Đỏ"),
    ("đỏ rượu", "Đỏ"),
    ("đỏ đất", "Đỏ"),
    ("đen", "Đen"),
    ("trắng", "Trắng"),
    ("xám", "Xám"),
    ("bạc", "Bạc"),
    ("đỏ", "Đỏ"),
    ("hồng", "Hồng"),
    ("vàng", "Vàng"),
    ("tím", "Tím"),
    ("nâu", "Nâu"),
    ("kem", "Be / Kem"),
]


def extract_colors_from_text(text: str, max_colors: int = 3) -> list[str]:
    """Conservatively extract canonical colors from Vietnamese text without diacritic collisions.

    Prevents false positives such as 'tìm' (search) -> 'Tím' (purple), 'đến' (to) -> 'Đen' (black),
    'đổ' (down) -> 'Đỏ' (red), or 'hỏng' -> 'Hồng'.
    """
    if not text:
        return []
    lower_raw = text.lower()
    has_diacritics = lower_raw != strip_accents(lower_raw)
    found: list[str] = []

    if has_diacritics:
        # Match diacritic-exact Vietnamese color words first
        for word, canon in _DIACRITIC_COLOR_WORDS:
            if canon in found:
                continue
            # Require explicit "màu ..." for words that can still be non-color nouns (e.g. "kem chống nắng", "bạc hà")
            if word in {"kem", "bạc", "cam"}:
                pat = rf"(?:màu\s+{re.escape(word)}|\(\s*{re.escape(word)}\s*\)|-\s*{re.escape(word)}\b)"
            else:
                pat = rf"(?<![a-zà-ỹ0-9]){re.escape(word)}(?![a-zà-ỹ0-9])"
            if re.search(pat, lower_raw):
                found.append(canon)
                if len(found) >= max_colors:
                    return found
        # Also match English / explicit "màu <alias>" phrases
        norm = normalize_token_text(text)
        for alias, canon in _ALIAS_PAIRS:
            if canon in found:
                continue
            if re.search(rf"\bmau\s+{re.escape(alias)}(?![a-z0-9])", norm):
                found.append(canon)
                if len(found) >= max_colors:
                    return found
        return found

    # Accentless input (e.g. "tai nghe mau trang"): require "mau <alias>" for all ambiguous Vietnamese syllables
    norm = normalize_token_text(text)
    if not norm:
        return []
    ambiguous = {"do", "be", "bo", "cat", "go", "sua", "dong", "than", "cam", "bac", "kem", "tim", "den", "hong", "vang", "trang", "nau", "xam", "ghi"}
    for alias, canon in _ALIAS_PAIRS:
        if canon in found:
            continue
        if alias in ambiguous:
            cue_pattern = rf"(?:mau\s+{re.escape(alias)}|\(\s*{re.escape(alias)}\s*\)|-\s*{re.escape(alias)}\b)"
            if not re.search(cue_pattern, norm):
                continue
        else:
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if not re.search(pattern, norm):
                continue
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


# Vietnamese compound head-noun definitions & safe head-noun synonyms for strict product-type matching.
# Prevents modifier-only leakage (e.g., "giày thể thao" matching "tất thể thao" / "quần thể thao",
# "kem chống nắng" matching "áo khoác chống nắng", or "bàn phím" matching "bàn chải").
COMPOUND_HEAD_NOUNS: dict[str, list[str]] = {
    "tai nghe": ["tai nghe", "headphone", "earphone", "earbuds", "airpods", "earpods"],
    "dien thoai": ["dien thoai", "smartphone", "iphone", "galaxy"],
    "may tinh bang": ["may tinh bang", "tablet", "ipad"],
    "may tinh": ["may tinh", "laptop", "pc"],
    "ban phim": ["ban phim", "keyboard"],
    "man hinh": ["man hinh", "monitor"],
    "dong ho": ["dong ho", "smartwatch", "watch"],
    "sac du phong": ["sac du phong", "pin du phong", "powerbank"],
    "sac du": ["sac du phong", "pin du phong"],
    "o cung": ["o cung", "ssd", "hdd"],
    "noi chien": ["noi chien"],
    "noi com": ["noi com"],
    "am sieu toc": ["am sieu toc", "am dun"],
    "am dun": ["am dun", "am sieu toc"],
    "binh giu nhiet": ["binh giu nhiet", "ly giu nhiet", "coc giu nhiet"],
    "binh giu": ["binh giu nhiet", "ly giu nhiet"],
    "may loc": ["may loc"],
    "may say": ["may say"],
    "may xay": ["may xay"],
    "may hut bui": ["may hut bui", "hut bui"],
    "ban chai": ["ban chai"],
    "kem chong nang": ["chong nang"],  # paired with non-clothing guard via head group below
    "sua rua mat": ["sua rua mat", "gel rua mat", "rua mat"],
    "nuoc tay trang": ["tay trang"],
    "tay trang": ["tay trang"],
    "kem duong": ["kem duong", "gel duong", "duong am", "phuc hoi da", "baume"],
    "sang da": ["sang da", "trang da", "vitamin", "serum", "chong nang", "duong da", "sua rua mat", "tay trang"],
    "trang da": ["trang da", "sang da", "vitamin", "serum", "chong nang", "duong da", "sua rua mat"],
    "duong da": ["duong da", "kem duong", "serum", "sua rua mat", "chong nang", "tay trang", "phuc hoi da"],
    "sam da": ["sang da", "trang da", "vitamin", "serum", "chong nang", "duong da", "sua rua mat", "tay trang"],
    "tri mun": ["mun", "rua mat", "tay trang", "serum", "kem duong", "acnes", "effaclar"],
    "tri tham": ["tham", "sang da", "vitamin", "serum", "duong da", "sua rua mat"],
    "cham soc da": ["duong da", "sua rua mat", "chong nang", "tay trang", "serum", "kem duong"],
    "son moi": ["son"],
    "son kem": ["son"],
    "tu lanh": ["tu lanh"],
    "may giat": ["may giat"],
    "dieu hoa": ["dieu hoa", "may lanh"],
}

SINGLE_HEAD_SYNONYMS: dict[str, list[str]] = {
    "giay": ["giay", "sneaker"],
    "dep": ["dep", "sandal"],
    "balo": ["balo", "ba lo", "backpack"],
    "tui": ["tui", "vi"],
    "vali": ["vali"],
    "chuot": ["chuot", "mouse"],
    "laptop": ["laptop", "macbook"],
    "loa": ["loa", "speaker"],
    "mic": ["mic", "micro"],
    "micro": ["micro", "mic"],
    "ao": ["ao", "hoodie", "polo", "so mi"],
    "quan": ["quan"],
    "vay": ["vay", "dam"],
    "dam": ["dam", "vay"],
    "sach": ["sach", "tieu thuyet", "truyen"],
    "son": ["son"],
    "quat": ["quat"],
    "noi": ["noi"],
    "kem": ["kem", "gel", "sua chong nang"],
}


def resolve_head_noun_patterns(cleaned_query: str, core_tokens: list[str]) -> tuple[list[str], bool]:
    """Return (acceptable_head_phrases_normalized, is_compound) for the main product type sought.

    Scans across all positions in core_tokens (not just index 0) so leading adjectives or
    unusual prefixes (e.g., '1 đôi giày da', 'mẫu đẹp tai nghe') still lock onto the real product type.
    """
    if not core_tokens:
        return [], False

    # 1) Check 3-word and 2-word compound product nouns at any position
    for i in range(len(core_tokens)):
        if i + 3 <= len(core_tokens):
            j3 = " ".join(core_tokens[i : i + 3])
            if j3 in COMPOUND_HEAD_NOUNS:
                if j3 == "kem chong nang":
                    return ["kem chong nang", "sua chong nang", "gel chong nang", "chong nang anessa", "chong nang cocoon"], True
                return COMPOUND_HEAD_NOUNS[j3], True
        if i + 2 <= len(core_tokens):
            j2 = " ".join(core_tokens[i : i + 2])
            if j2 in COMPOUND_HEAD_NOUNS:
                return COMPOUND_HEAD_NOUNS[j2], True

    # 2) Check known single-word product nouns at any position
    for tok in core_tokens:
        if tok in SINGLE_HEAD_SYNONYMS:
            return SINGLE_HEAD_SYNONYMS[tok], False

    # 3) Fallback to first core token
    return [core_tokens[0]], False


# Curated related shopping term expansion ONLY used as fallback when exact query has 0 matches
RELATED_QUERY_EXPANSIONS: dict[str, list[str]] = {
    "ao phao": ["ao khoac", "hoodie", "ao gio", "ao ni"],
    "ao khoac phao": ["ao khoac", "hoodie", "ao gio"],
    "ao am": ["ao khoac", "hoodie", "ao ni"],
    "ao ret": ["ao khoac", "hoodie", "ao ni"],
    "tui xach": ["tui deo cheo", "balo"],
    "cap laptop": ["balo laptop", "tui chong soc"],
    "tai nghe day": ["tai nghe co day", "tai nghe nhet tai"],
    "tai nghe khong day": ["tai nghe bluetooth"],
    "giay chay bo": ["giay the thao", "giay sneaker"],
    "son": ["son moi", "son kem", "son duong"],
    "dien thoai chup anh": ["dien thoai samsung", "dien thoai iphone", "dien thoai xiaomi"],
}


def extract_core_query_tokens(user_query: str, strip_color: str | None = None) -> list[str]:
    """Extract meaningful accent-folded Vietnamese tokens representing the actual product sought."""
    norm = normalize_token_text(user_query)
    if not norm:
        return []
    # Strip explicit price expressions so numbers/units never pollute lexical product matching
    norm = re.sub(
        r"\b(?:gia\s*)?(?:tu\s+)?\d+(?:[.,]\d+)?\s*(?:tr|trieu|k|nghin|ngan|vnd|d)\s*"
        r"(?:do xuong|tro xuong|do lai|quay dau|tro len|do len)?\b",
        " ",
        norm,
    )
    norm = re.sub(
        r"\b(?:duoi|tren|toi da|khong qua|do xuong|tro xuong|do lai|quay dau|tro len|do len|ngan sach)\b",
        " ",
        norm,
    )
    # Strip explicit color phrase when color is already filtered separately
    if strip_color:
        c_norm = normalize_token_text(strip_color)
        if c_norm:
            norm = re.sub(rf"\b(?:mau\s+)?{re.escape(c_norm)}\b", " ", norm)
        # Also remove aliases belonging to that canonical color when preceded by "mau"
        for canon, _hx, aliases in COLOR_TAXONOMY:
            if canon == strip_color:
                for al in aliases:
                    norm = re.sub(rf"\bmau\s+{re.escape(al)}\b", " ", norm)

    tokens = re.findall(r"[a-z0-9]+", norm)
    stopwords = {
        # Conversational & search verbs/fillers (never let generic verbs like 'làm' match 'Làm giàu'!)
        "tim", "kiem", "cho", "toi", "minh", "muon", "mua", "can", "san", "pham",
        "loai", "nao", "nhat", "duoi", "tren", "den", "khoang", "tam", "gia",
        "trieu", "nghin", "ngan", "vnd", "mau", "khong", "voi", "cua", "duoc",
        "nhung", "cac", "nhe", "giup", "hay", "dep", "tot", "xem", "goi", "y",
        "ban", "oi", "co", "thu", "la", "va", "hoac", "do", "xuong", "len",
        "tro", "lai", "quay", "dau", "qua", "lam", "dung", "nen", "bi", "su",
        "ho", "chua", "de", "nhu", "the", "gi", "sao", "vao", "ra",
        # Vietnamese quantity words & noun classifiers (loại từ: 1 đôi, 1 chiếc, 1 cuốn, 1 cây...)
        "mot", "hai", "ba", "vai", "nhieu", "it",
        "doi", "chiec", "cai", "bo", "quyen", "cuon", "chai", "lo", "tuyp",
        "hop", "thoi", "cay", "con", "cap", "em", "set",
    }
    meaningful = [t for t in tokens if len(t) >= 2 and t not in stopwords and not t.isdigit()]
    return deduplicate_preserve_order(meaningful)[:10]


def strip_constraints_from_query(user_query: str, color: str | None = None) -> str:
    """Clean conversational filler, price phrases, and color phrases from a natural Vietnamese query."""
    if not user_query:
        return ""
    s = user_query.strip()
    # Remove price ranges & bounds (preserving original Vietnamese diacritics for semantic embedding!)
    s = re.sub(
        r"(?i)\b(?:giá\s*)?(?:từ|khoảng|tầm)\s*\d+(?:[.,]\d+)?\s*(?:tr|triệu|k|nghìn|ngàn|vnđ|đ)?\s*"
        r"(?:đến|-|tới)\s*\d+(?:[.,]\d+)?\s*(?:tr|triệu|k|nghìn|ngàn|vnđ|đ)\b",
        " ",
        s,
    )
    s = re.sub(
        r"(?i)\b(?:giá\s*)?(?:từ\s+)?\d+(?:[.,]\d+)?\s*(?:tr|triệu|k|nghìn|ngàn|vnđ|đ)\s*"
        r"(?:đổ xuống|trở xuống|đổ lại|quay đầu|trở lên|đổ lên)\b",
        " ",
        s,
    )
    s = re.sub(
        r"(?i)\b(?:giá\s*)?(?:dưới|trên|tối đa|không quá|tầm|khoảng|ngân sách|<=|>=|<|>)\s*"
        r"\d+(?:[.,]\d+)?\s*(?:tr|triệu|k|nghìn|ngàn|vnđ|đ)\b",
        " ",
        s,
    )
    # Remove explicit color phrase "màu <color>"
    if color:
        s = re.sub(r"(?i)\bmàu\s+[^\s,.;?!]+(?:\s+(?:dương|lá|navy|kem|đậm|nhạt|phấn|đất|cam|rêu|mint|bạc|đồng))?", " ", s)
    # Remove leading polite/search filler (longest phrases first!)
    s = re.sub(
        r"(?i)^(?:chào\s+shop|shop\s+ơi|bạn\s+ơi)?\s*"
        r"(?:tôi|mình|em|anh|chị)?\s*"
        r"(?:đang\s+muốn\s+tìm|đang\s+muốn\s+mua|muốn\s+tìm|muốn\s+mua|cần\s+tìm|cần\s+mua|đang\s+tìm|đang\s+cần|"
        r"tìm\s+giúp\s+(?:mình|tôi)|gợi\s+ý(?:\s+cho\s+(?:mình|tôi))?|cho\s+(?:mình|tôi)\s+(?:xem|tìm|mua)|"
        r"tìm\s+kiếm|tìm|mua|muốn|cần)\s+",
        "",
        s.strip(),
    )
    # Remove leading Vietnamese quantity + classifier ("1 đôi ", "một chiếc ", "vài cuốn ", "1 cây ", "1 con ")
    s = re.sub(
        r"(?i)^(?:\d+|một|hai|ba|vài|ít)\s+"
        r"(?:đôi|chiếc|cái|bộ|quyển|cuốn|chai|lọ|tuýp|hộp|thỏi|cây|con|cặp|mẫu|em|set)\s+",
        "",
        s.strip(),
    )
    s = re.sub(r"(?i)\b(?:giá|nhé|nha|ạ|với|giúp\s+mình|cho\s+mình|mẫu\s+nào\s+đẹp)\b", " ", s)
    s = re.sub(r"[,.;?!]+", " ", s)
    cleaned = clean_whitespace(s)
    return cleaned if len(cleaned) >= 2 else clean_whitespace(user_query)


def build_fts_query(user_query: str, strip_color: str | None = None) -> str:
    """Convert a natural Vietnamese query into a safe SQLite FTS5 query."""
    meaningful = extract_core_query_tokens(user_query, strip_color=strip_color)
    if not meaningful:
        norm = normalize_token_text(user_query)
        meaningful = [t for t in re.findall(r"[a-z0-9]+", norm) if len(t) >= 2][:8]
    if not meaningful:
        return ""
    terms = [f'"{t}"*' if len(t) >= 6 else f'"{t}"' for t in meaningful[:12]]
    return " OR ".join(terms)
