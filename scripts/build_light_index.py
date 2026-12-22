"""Build lightweight 256-dim TF-IDF + SVD semantic vector index from SQLite DB.

Designed for 512 MB Free Tier hosts (e.g., Render.com): runs in ~1s at Docker build time
and keeps total runtime RAM well under 120 MB without requiring onnxruntime/fastembed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopmind.config import DATA_DIR, settings
from shopmind.db import deserialize_product, get_connection
from shopmind.embeddings import EmbeddingEngine, save_embedding_index


def build_index(output_npz: Path | None = None, output_pkl: Path | None = None) -> None:
    conn = get_connection(settings.db_path)
    try:
        rows = conn.execute("SELECT * FROM products ORDER BY product_id").fetchall()
    finally:
        conn.close()

    pids: list[str] = []
    docs: list[str] = []
    for r in rows:
        p = deserialize_product(r)
        pids.append(p["product_id"])
        specs = " | ".join(f"{k}: {v}" for k, v in list(p["specs"].items())[:8])
        doc = " . ".join(
            part
            for part in [
                p["name"],
                f"{p['category']} {p['sub_category']}",
                p["brand"],
                " ".join(p["colors"]),
                " ".join(p["sizes"][:8]),
                specs,
                p["short_description"][:260],
            ]
            if part
        )
        docs.append(doc)

    eng = EmbeddingEngine("tfidf")
    pkl_path = output_pkl or (DATA_DIR / "tfidf_fallback.pkl")
    npz_path = output_npz or settings.embeddings_path
    vecs, prov = eng.fit_and_embed_documents(docs, tfidf_artifact_path=pkl_path)
    save_embedding_index(npz_path, pids, vecs, prov)
    print(f"[Light Index] Built {len(pids)} vectors shape={vecs.shape} provider={prov}")


if __name__ == "__main__":
    build_index()
