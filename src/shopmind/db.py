"""SQLite database schema, connection helpers, and persistent cart storage."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from shopmind.config import settings


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    sub_category TEXT DEFAULT '',
    brand TEXT DEFAULT '',
    price INTEGER NOT NULL,
    original_price INTEGER NOT NULL,
    discount_rate INTEGER DEFAULT 0,
    rating REAL DEFAULT 0.0,
    review_count INTEGER DEFAULT 0,
    sold_count INTEGER DEFAULT 0,
    shop_name TEXT DEFAULT '',
    shop_location TEXT DEFAULT '',
    in_stock INTEGER DEFAULT 1,
    short_description TEXT DEFAULT '',
    description TEXT DEFAULT '',
    specs_json TEXT DEFAULT '{}',
    colors_json TEXT DEFAULT '[]',
    sizes_json TEXT DEFAULT '[]',
    color_source TEXT DEFAULT 'none',
    vision_color_meta_json TEXT DEFAULT '{}',
    image_url TEXT DEFAULT '',
    product_url TEXT DEFAULT '',
    search_text TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_products_price ON products(price);
CREATE INDEX IF NOT EXISTS idx_products_rating ON products(rating);
CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand);
CREATE INDEX IF NOT EXISTS idx_products_color_source ON products(color_source);

CREATE TABLE IF NOT EXISTS variants (
    variant_id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL,
    sku TEXT DEFAULT '',
    name TEXT DEFAULT '',
    color TEXT DEFAULT '',
    color_raw TEXT DEFAULT '',
    size TEXT DEFAULT '',
    size_raw TEXT DEFAULT '',
    price INTEGER NOT NULL,
    in_stock INTEGER DEFAULT 1,
    image_url TEXT DEFAULT '',
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_variants_product ON variants(product_id);
CREATE INDEX IF NOT EXISTS idx_variants_color ON variants(color);

CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL,
    rating INTEGER NOT NULL,
    title TEXT DEFAULT '',
    content TEXT NOT NULL,
    variant_text TEXT DEFAULT '',
    created_at INTEGER,
    thank_count INTEGER DEFAULT 0,
    is_verified INTEGER DEFAULT 1,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(product_id);
CREATE INDEX IF NOT EXISTS idx_reviews_rating ON reviews(rating);

CREATE VIRTUAL TABLE IF NOT EXISTS products_fts USING fts5(
    product_id UNINDEXED,
    name,
    brand,
    category,
    sub_category,
    colors_text,
    specs_text,
    description_text,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS cart_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    variant_id TEXT DEFAULT '',
    color TEXT DEFAULT '',
    size TEXT DEFAULT '',
    unit_price INTEGER NOT NULL,
    quantity INTEGER NOT NULL DEFAULT 1,
    image_url TEXT DEFAULT '',
    added_at TEXT NOT NULL,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cart_session ON cart_items(session_id);

CREATE TABLE IF NOT EXISTS user_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_session ON user_events(session_id, id DESC);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None, reset_catalog: bool = False) -> None:
    with db_session(db_path) as conn:
        if reset_catalog:
            conn.executescript(
                """
                DROP TABLE IF EXISTS cart_items;
                DROP TABLE IF EXISTS reviews;
                DROP TABLE IF EXISTS variants;
                DROP TABLE IF EXISTS products_fts;
                DROP TABLE IF EXISTS products;
                """
            )
        conn.executescript(SCHEMA_SQL)


def deserialize_product(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["specs"] = json.loads(d.pop("specs_json", "{}") or "{}")
    d["colors"] = json.loads(d.pop("colors_json", "[]") or "[]")
    d["sizes"] = json.loads(d.pop("sizes_json", "[]") or "[]")
    d["vision_color_meta"] = json.loads(d.pop("vision_color_meta_json", "{}") or "{}")
    d["in_stock"] = bool(d.get("in_stock", 1))
    d.pop("search_text", None)
    return d


def fetch_product_variants(conn: sqlite3.Connection, product_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT variant_id, product_id, sku, name, color, color_raw, size, size_raw,
               price, in_stock, image_url
        FROM variants
        WHERE product_id = ?
        ORDER BY in_stock DESC, price ASC, color ASC, size ASC
        """,
        (str(product_id),),
    ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["in_stock"] = bool(item["in_stock"])
        out.append(item)
    return out


def fetch_product_by_id(conn: sqlite3.Connection, product_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM products WHERE product_id = ?", (str(product_id),)).fetchone()
    if not row:
        return None
    prod = deserialize_product(row)
    prod["variants"] = fetch_product_variants(conn, str(product_id))
    return prod


def get_catalog_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    total_products = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    total_variants = conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0]
    total_reviews = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    cat_rows = conn.execute(
        "SELECT category, COUNT(*) as cnt FROM products GROUP BY category ORDER BY cnt DESC"
    ).fetchall()
    cs_rows = conn.execute(
        "SELECT color_source, COUNT(*) as cnt FROM products GROUP BY color_source ORDER BY cnt DESC"
    ).fetchall()
    low_star_reviews = conn.execute("SELECT COUNT(*) FROM reviews WHERE rating <= 3").fetchone()[0]
    return {
        "total_products": total_products,
        "total_variants": total_variants,
        "total_reviews": total_reviews,
        "low_star_reviews": low_star_reviews,
        "categories": [{"category": r["category"], "count": r["cnt"]} for r in cat_rows],
        "color_sources": {r["color_source"]: r["cnt"] for r in cs_rows},
    }


# ---------- Persistent Cart Operations ----------

def get_cart(conn: sqlite3.Connection, session_id: str) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT c.id, c.product_id, c.variant_id, c.color, c.size, c.unit_price, c.quantity,
               COALESCE(NULLIF(c.image_url, ''), p.image_url) AS image_url,
               p.name AS product_name, p.brand, p.category, p.product_url
        FROM cart_items c
        JOIN products p ON p.product_id = c.product_id
        WHERE c.session_id = ?
        ORDER BY c.id ASC
        """,
        (session_id,),
    ).fetchall()
    items = []
    total_amount = 0
    total_quantity = 0
    for r in rows:
        item = dict(r)
        subtotal = int(item["unit_price"]) * int(item["quantity"])
        item["subtotal"] = subtotal
        total_amount += subtotal
        total_quantity += int(item["quantity"])
        items.append(item)
    return {
        "session_id": session_id,
        "items": items,
        "total_quantity": total_quantity,
        "total_amount": total_amount,
    }


def upsert_cart_item(
    conn: sqlite3.Connection,
    session_id: str,
    product_id: str,
    variant_id: str,
    color: str,
    size: str,
    unit_price: int,
    quantity: int,
    image_url: str,
) -> dict[str, Any]:
    existing = conn.execute(
        """
        SELECT id, quantity FROM cart_items
        WHERE session_id = ? AND product_id = ? AND variant_id = ? AND color = ? AND size = ?
        """,
        (session_id, product_id, variant_id, color, size),
    ).fetchone()
    now = datetime.now(timezone.utc).isoformat()
    if existing:
        new_qty = max(1, int(existing["quantity"]) + int(quantity))
        conn.execute(
            "UPDATE cart_items SET quantity = ?, unit_price = ?, image_url = ?, added_at = ? WHERE id = ?",
            (new_qty, int(unit_price), image_url, now, existing["id"]),
        )
    else:
        conn.execute(
            """
            INSERT INTO cart_items
                (session_id, product_id, variant_id, color, size, unit_price, quantity, image_url, added_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, product_id, variant_id, color, size, int(unit_price), max(1, int(quantity)), image_url, now),
        )
    conn.commit()
    return get_cart(conn, session_id)


def update_cart_item_qty(
    conn: sqlite3.Connection,
    session_id: str,
    cart_item_id: int,
    quantity: int,
) -> dict[str, Any]:
    if quantity <= 0:
        conn.execute("DELETE FROM cart_items WHERE session_id = ? AND id = ?", (session_id, cart_item_id))
    else:
        conn.execute(
            "UPDATE cart_items SET quantity = ? WHERE session_id = ? AND id = ?",
            (int(quantity), session_id, cart_item_id),
        )
    conn.commit()
    return get_cart(conn, session_id)


def remove_cart_item_by_match(
    conn: sqlite3.Connection,
    session_id: str,
    product_id: str | None = None,
    color: str | None = None,
    cart_item_id: int | None = None,
) -> dict[str, Any]:
    if cart_item_id is not None:
        conn.execute("DELETE FROM cart_items WHERE session_id = ? AND id = ?", (session_id, cart_item_id))
    elif product_id and color:
        conn.execute(
            "DELETE FROM cart_items WHERE session_id = ? AND product_id = ? AND LOWER(color) = LOWER(?)",
            (session_id, str(product_id), color),
        )
    elif product_id:
        conn.execute(
            "DELETE FROM cart_items WHERE session_id = ? AND product_id = ?",
            (session_id, str(product_id)),
        )
    conn.commit()
    return get_cart(conn, session_id)


def clear_cart(conn: sqlite3.Connection, session_id: str) -> dict[str, Any]:
    conn.execute("DELETE FROM cart_items WHERE session_id = ?", (session_id,))
    conn.commit()
    return get_cart(conn, session_id)


# ---------- Session Behavioral Event Tracking (for Personalized RecSys) ----------

VALID_EVENT_TYPES = {"view", "wishlist", "add_to_cart", "chat_focus"}


def log_user_event(
    conn: sqlite3.Connection,
    session_id: str,
    product_id: str,
    event_type: str,
) -> bool:
    if event_type not in VALID_EVENT_TYPES:
        return False
    exists = conn.execute("SELECT 1 FROM products WHERE product_id = ?", (str(product_id),)).fetchone()
    if not exists:
        return False
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO user_events (session_id, product_id, event_type, created_at) VALUES (?, ?, ?, ?)",
        (session_id, str(product_id), event_type, now),
    )
    conn.commit()
    return True


def fetch_session_events(
    conn: sqlite3.Connection,
    session_id: str,
    limit: int = 30,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, product_id, event_type, created_at
        FROM user_events
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (session_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]
