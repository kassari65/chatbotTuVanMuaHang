"""Prefetch product images (for CV Color Extraction) and the local ONNX embedding model into data/."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopmind.config import DATA_DIR, IMAGE_CACHE_DIR, RAW_DIR, settings
from shopmind.embeddings import EmbeddingEngine
from shopmind.text_utils import NON_COLOR_CATEGORIES


async def download_images() -> None:
    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / "products_raw.jsonl"
    if not raw_path.exists():
        print("[Prefetch] products_raw.jsonl not found; skipping image prefetch.")
        return

    urls: list[str] = []
    seen: set[str] = set()
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("_assigned_category") in NON_COLOR_CATEGORIES:
                continue
            url = d.get("thumbnail_url") or ""
            if url and url not in seen:
                seen.add(url)
                urls.append(url)

    print(f"[Prefetch] Caching {len(urls)} candidate images for CV color extraction...")
    sem = asyncio.Semaphore(8)
    ok_cnt = 0

    async def fetch_one(client: httpx.AsyncClient, url: str) -> None:
        nonlocal ok_cnt
        h = hashlib.md5(url.encode("utf-8")).hexdigest()
        dest = IMAGE_CACHE_DIR / f"{h}.img"
        if dest.exists() and dest.stat().st_size > 200:
            ok_cnt += 1
            return
        async with sem:
            try:
                r = await client.get(url, timeout=12.0)
                if r.status_code == 200 and len(r.content) > 200:
                    dest.write_bytes(r.content)
                    ok_cnt += 1
            except httpx.HTTPError:
                pass

    async with httpx.AsyncClient(headers={"User-Agent": "ShopMind-Prefetch/0.1"}, follow_redirects=True) as client:
        await asyncio.gather(*(fetch_one(client, u) for u in urls))
    print(f"[Prefetch] Cached {ok_cnt}/{len(urls)} product images in {IMAGE_CACHE_DIR}")


def download_embedding_model() -> None:
    print(f"[Prefetch] Ensuring local ONNX embedding model '{settings.embedding_model_local}' in {DATA_DIR / 'model_cache'}...")
    eng = EmbeddingEngine("fastembed")
    vec = eng.embed_query("tai nghe bluetooth chống ồn màu trắng")
    if vec is not None:
        print(f"[Prefetch] Embedding model ready! dim={vec.shape[0]}")
    else:
        print("[Prefetch] Warning: fastembed model could not be loaded.")


if __name__ == "__main__":
    asyncio.run(download_images())
    download_embedding_model()
