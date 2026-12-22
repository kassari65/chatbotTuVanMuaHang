"""Foreground-aware CIE Lab K-Means dominant color extraction from product images.

Designed specifically for e-commerce catalog images:
1. Detects & masks out studio white/gray/solid backgrounds via border-pixel CIE Lab distance.
2. Suppresses promotional badge strips along outer margins using a center-biased spatial prior.
3. Clusters foreground pixels in perceptually uniform CIE Lab color space (K-Means).
4. Maps dominant cluster centroid to canonical Vietnamese shopping colors with confidence score.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from shopmind.config import IMAGE_CACHE_DIR


@dataclass
class VisionColorResult:
    color: str
    hex_code: str
    confidence: float
    dominant_ratio: float
    secondary_color: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0..255] -> CIE L*a*b* conversion (D65 illuminant)."""
    arr = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    # Inverse sRGB companding
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)

    # Linear RGB -> XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ m.T
    # Normalize by D65 reference white
    xyz[..., 0] /= 0.95047
    xyz[..., 1] /= 1.00000
    xyz[..., 2] /= 1.08883

    eps = 0.008856
    kappa = 903.3
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(np.clip(round(v), 0, 255)) for v in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


# Reference chromatic anchors (in sRGB -> precomputed CIE Lab) for canonical Vietnamese colors
_CHROMATIC_ANCHORS_RGB: list[tuple[str, tuple[int, int, int]]] = [
    ("Đỏ", (200, 32, 38)),
    ("Đỏ", (145, 22, 35)),
    ("Hồng", (236, 118, 166)),
    ("Hồng", (245, 178, 196)),
    ("Cam", (234, 108, 28)),
    ("Vàng", (234, 195, 32)),
    ("Vàng", (240, 215, 110)),
    ("Vàng đồng", (176, 118, 52)),
    ("Xanh lá", (42, 148, 72)),
    ("Xanh lá", (118, 184, 134)),
    ("Xanh lá", (88, 110, 62)),
    ("Xanh dương", (42, 116, 218)),
    ("Xanh dương", (112, 176, 230)),
    ("Xanh dương", (36, 148, 160)),
    ("Xanh navy", (28, 48, 108)),
    ("Tím", (126, 74, 190)),
    ("Tím", (175, 148, 212)),
    ("Nâu", (120, 74, 42)),
    ("Nâu", (88, 54, 34)),
    ("Be / Kem", (222, 204, 180)),
    ("Be / Kem", (236, 224, 206)),
]

_ANCHOR_NAMES = [name for name, _ in _CHROMATIC_ANCHORS_RGB]
_ANCHOR_LABS = _srgb_to_lab(np.array([rgb for _, rgb in _CHROMATIC_ANCHORS_RGB], dtype=np.float32))


def classify_lab_to_vietnamese_color(lab: np.ndarray) -> tuple[str, float]:
    """Classify a CIE Lab centroid into canonical Vietnamese color + match confidence."""
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    chroma = float(np.hypot(a, b))

    # 1. Achromatic / near-neutral handling (critical for black/white/gray/silver/beige accuracy)
    if chroma < 9.5:
        if L < 26.0:
            return "Đen", 0.90
        if L < 56.0:
            return "Xám", 0.82
        if L < 80.0:
            if b > 4.5 and a > 0.5:
                return "Be / Kem", 0.78
            return "Bạc", 0.78
        if b > 5.0 and L < 93.0:
            return "Be / Kem", 0.78
        return "Trắng", 0.85

    # Warm very light low-chroma tones -> Be / Kem
    if chroma < 18.0 and L >= 74.0 and b > 6.0 and -2.0 <= a <= 12.0:
        return "Be / Kem", 0.80

    # Very dark chromatic colors (e.g., matte black under cool lighting)
    if L < 17.0 and chroma < 18.0:
        return "Đen", 0.84

    # 2. Chromatic matching via perceptual CIE Lab distance
    dists = np.linalg.norm(_ANCHOR_LABS - lab[None, :], axis=1)
    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])
    # Convert Lab distance into calibrated confidence [0.35..0.95]
    conf = float(np.clip(1.0 - (best_dist / 65.0), 0.35, 0.95))
    return _ANCHOR_NAMES[best_idx], round(conf, 3)


def extract_dominant_color_from_bytes(image_bytes: bytes) -> VisionColorResult | None:
    """Extract dominant product color from raw image bytes using foreground-masked CIE Lab K-Means."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None

    size = 128
    img = img.resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32)  # (H, W, 3)
    lab = _srgb_to_lab(rgb)

    # 1. Estimate background Lab from outer border frame (6px perimeter)
    border = 6
    border_pixels = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[border:-border, :border, :].reshape(-1, 3),
            lab[border:-border, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0)

    # 2. Center ROI (crop 10% margins to ignore Tiki promotional corner badges)
    m = int(size * 0.10)
    roi_rgb = rgb[m:-m, m:-m, :]
    roi_lab = lab[m:-m, m:-m, :]
    rh, rw, _ = roi_lab.shape

    # Distance from background in CIE Lab space
    bg_dist = np.linalg.norm(roi_lab - bg_lab[None, None, :], axis=-1)

    # Exclude pure white background pixels unless almost the whole object itself is white
    roi_chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])
    pure_white_mask = (roi_lab[..., 0] > 94.5) & (roi_chroma < 4.5)

    fg_mask = (bg_dist > 13.0) & (~pure_white_mask)

    # If the product itself is white on a white background, foreground pixels will be very sparse
    fg_ratio = float(fg_mask.mean())
    if fg_ratio < 0.08:
        # Relax threshold to capture subtle shading of white/light-colored objects
        fg_mask = (bg_dist > 4.5) | ((roi_lab[..., 0] > 78.0) & (roi_lab[..., 0] < 96.0))
        if float(fg_mask.mean()) < 0.05:
            # Truly solid white product/image
            return VisionColorResult(
                color="Trắng",
                hex_code="#F3F4F6",
                confidence=0.62,
                dominant_ratio=1.0,
                secondary_color=None,
            )

    # 3. Spatial Gaussian prior favoring center of product image
    yy, xx = np.mgrid[0:rh, 0:rw]
    cy, cx = (rh - 1) / 2.0, (rw - 1) / 2.0
    sigma = rh * 0.34
    spatial_w = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma)))

    fg_lab = roi_lab[fg_mask]
    fg_rgb = roi_rgb[fg_mask]
    fg_w = spatial_w[fg_mask]

    if len(fg_lab) < 25:
        return None

    # Downsample deterministically if needed for speed
    if len(fg_lab) > 2500:
        step = max(1, len(fg_lab) // 2500)
        fg_lab = fg_lab[::step]
        fg_rgb = fg_rgb[::step]
        fg_w = fg_w[::step]

    n_clusters = min(3, max(1, len(fg_lab) // 40))
    km = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
    labels = km.fit_predict(fg_lab, sample_weight=fg_w)

    # Compute weighted cluster shares and mean RGB per cluster
    cluster_weights = np.zeros(n_clusters, dtype=np.float64)
    cluster_rgb = np.zeros((n_clusters, 3), dtype=np.float64)
    for k in range(n_clusters):
        mask_k = labels == k
        w_sum = float(fg_w[mask_k].sum())
        cluster_weights[k] = w_sum
        if w_sum > 0:
            cluster_rgb[k] = np.average(fg_rgb[mask_k], axis=0, weights=fg_w[mask_k])

    total_w = float(cluster_weights.sum())
    if total_w <= 0:
        return None

    order = np.argsort(cluster_weights)[::-1]
    top_k = int(order[0])
    top_ratio = float(cluster_weights[top_k] / total_w)
    top_color, lab_conf = classify_lab_to_vietnamese_color(km.cluster_centers_[top_k])
    top_hex = _rgb_to_hex(cluster_rgb[top_k])

    secondary_color = None
    if len(order) > 1:
        sec_k = int(order[1])
        sec_ratio = float(cluster_weights[sec_k] / total_w)
        if sec_ratio >= 0.24:
            sec_name, _ = classify_lab_to_vietnamese_color(km.cluster_centers_[sec_k])
            if sec_name != top_color:
                secondary_color = sec_name

    # Combined confidence blends cluster dominance and Lab prototype proximity
    final_conf = round(float(np.clip(0.55 * lab_conf + 0.45 * min(1.0, top_ratio * 1.45), 0.30, 0.96)), 3)
    return VisionColorResult(
        color=top_color,
        hex_code=top_hex,
        confidence=final_conf,
        dominant_ratio=round(top_ratio, 3),
        secondary_color=secondary_color,
    )


async def batch_extract_colors_from_urls(
    items: list[tuple[str, str]],
    concurrency: int = 8,
    cache_dir: Path | None = None,
) -> dict[str, VisionColorResult]:
    """Download (with disk cache) and extract dominant colors for [(product_id, image_url), ...]."""
    cdir = cache_dir or IMAGE_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, VisionColorResult] = {}
    sem = asyncio.Semaphore(concurrency)

    async def process_one(client: httpx.AsyncClient, pid: str, url: str) -> None:
        if not url:
            return
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()
        cache_file = cdir / f"{url_hash}.img"
        img_bytes: bytes | None = None

        if cache_file.exists():
            img_bytes = cache_file.read_bytes()
        else:
            async with sem:
                try:
                    resp = await client.get(url, timeout=12.0)
                    if resp.status_code == 200 and len(resp.content) > 200:
                        img_bytes = resp.content
                        cache_file.write_bytes(img_bytes)
                except httpx.HTTPError:
                    return

        if img_bytes:
            res = await asyncio.to_thread(extract_dominant_color_from_bytes, img_bytes)
            if res is not None:
                results[pid] = res

    async with httpx.AsyncClient(
        headers={"User-Agent": "ShopMind-CV-Extractor/0.1"},
        follow_redirects=True,
    ) as client:
        await asyncio.gather(*(process_one(client, pid, url) for pid, url in items))

    return results
