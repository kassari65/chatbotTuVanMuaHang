"""Deploy ShopMind VN Static Frontend to a 100% FREE Hugging Face Static Space.

Points the Static Space frontend to your Render.com FastAPI/Gemini backend URL so:
- Frontend loads instantaneously from Hugging Face CDN (https://<user>-shopmind-vn.hf.space)
- Backend runs FastAPI + SQLite + Gemini 3.1 Flash Lite securely on Render Free Tier

Usage:
    HF_TOKEN=hf_... .venv/bin/python scripts/deploy_hf_static.py --api-base https://shopmind-vn.onrender.com
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, get_token


ROOT = Path(__file__).resolve().parents[1]

STATIC_README = """---
title: ShopMind VN
emoji: 🛍️
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
short_description: ShopMind VN — AI Shopping Storefront & Chatbot
---

# ShopMind VN

Frontend static demo hosted on Hugging Face Spaces, connected to ShopMind FastAPI + Gemini Backend.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy ShopMind VN frontend to Hugging Face Static Space")
    parser.add_argument("--api-base", required=True, help="Live Render backend URL, e.g. https://shopmind-vn.onrender.com")
    parser.add_argument("--space-name", default="shopmind-vn", help="Target Space slug (default: shopmind-vn)")
    args = parser.parse_args()

    env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
    token = (os.environ.get("HF_TOKEN") or env_vals.get("HF_TOKEN") or get_token() or "").strip()
    if not token:
        print(
            "[Error] Chưa có HF_TOKEN. Chạy:\n"
            "  HF_TOKEN=hf_... .venv/bin/python scripts/deploy_hf_static.py --api-base https://...",
            file=sys.stderr,
        )
        sys.exit(1)

    api_base = args.api_base.strip().rstrip("/")
    api = HfApi(token=token)
    username = api.whoami()["name"]
    repo_id = f"{username}/{args.space_name}"

    print(f"[HF Static Deploy] Logged in as: {username}")
    print(f"[HF Static Deploy] Creating/updating FREE Static Space: https://huggingface.co/spaces/{repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "README.md").write_text(STATIC_README, encoding="utf-8")

        # Rewrite asset paths from /static/... to ./static/... for Hugging Face Static Space root
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        html = html.replace('href="/static/', 'href="./static/').replace('src="/static/', 'src="./static/')
        (stage / "index.html").write_text(html, encoding="utf-8")

        static_dst = stage / "static"
        static_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "static" / "styles.css", static_dst / "styles.css")
        shutil.copy2(ROOT / "static" / "app.js", static_dst / "app.js")
        (static_dst / "config.js").write_text(
            f'window.SHOPMIND_API_BASE = "{api_base}";\n',
            encoding="utf-8",
        )

        print(f"[HF Static Deploy] Uploading static storefront pointing to API: {api_base}")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(stage),
            commit_message=f"Deploy ShopMind VN Static Frontend -> {api_base}",
        )

    sub = f"{username}-{args.space_name}".lower().replace("_", "-")
    print("\n=== STATIC SPACE LIVE ===")
    print(f"Space Page:       https://huggingface.co/spaces/{repo_id}")
    print(f"Public Web Demo:  https://{sub}.hf.space")


if __name__ == "__main__":
    main()
