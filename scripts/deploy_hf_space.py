"""One-command deployer for ShopMind VN to Hugging Face Spaces (Docker SDK, Free 16GB RAM).

Usage:
    # 1) Log in once (needs a Write token from https://huggingface.co/settings/tokens):
    .venv/bin/hf auth login

    # 2) Deploy (auto-creates public Docker Space <username>/shopmind-vn):
    .venv/bin/python scripts/deploy_hf_space.py

    # Optional custom Space name or pass token via env:
    HF_TOKEN=hf_xxx .venv/bin/python scripts/deploy_hf_space.py --space-name shopmind-vn
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, get_token


ROOT = Path(__file__).resolve().parents[1]

ALLOW_PATTERNS = [
    "README.md",
    "Dockerfile",
    ".dockerignore",
    "requirements.txt",
    "pyproject.toml",
    "src/**/*.py",
    "static/**/*",
    "data/shopmind.db",
    "data/product_embeddings.npz",
]

IGNORE_PATTERNS = [
    "**/__pycache__/**",
    "**/*.pyc",
    ".venv/**",
    ".git/**",
    ".env",
    "data/raw/**",
    "data/processed/**",
    "data/image_cache/**",
    "data/model_cache/**",
    "data/*.db-wal",
    "data/*.db-shm",
    "tests/**",
    ".DS_Store",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy ShopMind VN to Hugging Face Spaces")
    parser.add_argument("--space-name", default="shopmind-vn", help="Target Space slug (default: shopmind-vn)")
    parser.add_argument("--private", action="store_true", help="Create a private Space instead of public")
    args = parser.parse_args()

    env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
    token = (os.environ.get("HF_TOKEN") or env_vals.get("HF_TOKEN") or get_token() or "").strip()
    if not token:
        print(
            "[Error] Chưa có Hugging Face token.\n"
            "Hãy tạo Write Token tại https://huggingface.co/settings/tokens rồi chạy:\n"
            "  .venv/bin/hf auth login --token hf_...\n"
            "hoặc thêm dòng HF_TOKEN=hf_... vào file .env rồi chạy lại script này.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Verify required prebuilt data artifacts exist & flush SQLite WAL cleanly
    db_file = ROOT / "data" / "shopmind.db"
    emb_file = ROOT / "data" / "product_embeddings.npz"
    if not db_file.exists() or not emb_file.exists():
        print("[Error] Thiếu data/shopmind.db hoặc data/product_embeddings.npz. Hãy chạy scripts/run_etl.py trước.", file=sys.stderr)
        sys.exit(1)

    import sqlite3

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("DELETE FROM cart_items WHERE session_id LIKE 'pytest_%' OR session_id LIKE '__eval_%'")
        conn.execute("DELETE FROM user_events WHERE session_id LIKE 'pytest_%' OR session_id LIKE '__eval_%'")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()

    api = HfApi(token=token)
    me = api.whoami()
    username = me["name"]
    repo_id = f"{username}/{args.space_name}"

    print(f"[HF Deploy] Logged in as: {username}")
    print(f"[HF Deploy] Ensuring Docker Space: https://huggingface.co/spaces/{repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    # Sync GEMINI_API_KEY secret if configured in local .env
    gemini_key = (os.environ.get("GEMINI_API_KEY") or env_vals.get("GEMINI_API_KEY") or "").strip()
    if gemini_key:
        print("[HF Deploy] Setting Space secret GEMINI_API_KEY...")
        api.add_space_secret(repo_id=repo_id, key="GEMINI_API_KEY", value=gemini_key)
        gemini_model = (env_vals.get("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip()
        api.add_space_variable(repo_id=repo_id, key="GEMINI_MODEL", value=gemini_model)

    print("[HF Deploy] Uploading ShopMind VN production bundle (~14.5 MB)...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(ROOT),
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Deploy ShopMind VN (Storefront + Chatbot + RecSys + 848 Tiki products)",
    )

    slug_subdomain = f"{username}-{args.space_name}".lower().replace("_", "-")
    print("\n=== DEPLOY UPLOAD COMPLETE ===")
    print(f"Space Dashboard (xem tiến độ build Docker ~2 phút): https://huggingface.co/spaces/{repo_id}")
    print(f"Link Web Public trực tiếp:                          https://{slug_subdomain}.hf.space")


if __name__ == "__main__":
    main()
