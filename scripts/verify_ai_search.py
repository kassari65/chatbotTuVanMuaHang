"""Live verification of AI-Native Gemini Query Understanding + Semantic Reranking."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopmind.agent import ShopMindAgent
from shopmind.search import HybridSearchEngine
from shopmind.tools import ShoppingToolkit


TEST_QUERIES = [
    "toi muốn chiên đồ ăn nên dùng nồi gì",
    "da t bị sạm da, nên dùng gì",
    "tôi muốn tìm 1 đôi giày da, giá dưới 700k",
    "tôi muốn mua giày thể thao, màu trắng",
    "tôi muốn tìm áo phao màu đen, giá từ 500k đổ xuống",
    "tìm tủ lạnh side by side màu đen dưới 500k",
    "mua quà sinh nhật tặng mẹ dưới 500k",
]


def main() -> None:
    eng = HybridSearchEngine()
    for q in TEST_QUERIES:
        t0 = time.time()
        res = eng.search(query=q, limit=5, use_llm_parse=True, use_llm_rerank=True)
        dt = time.time() - t0
        print("=" * 72)
        print(f"QUERY ({dt:.2f}s): {q}")
        print(f"  parsed={res['cleaned_query']!r} | filters={res['filters_applied']}")
        print(f"  quality={res['match_quality']} | matched={res['total_matched']} | notice={res['notice']!r}")
        for it in res["items"]:
            print(f"    - [{it['category']}] {it['price']:>9,d}đ | colors={it['colors'][:3]} | {it['name'][:60]}")

    print("=" * 72)
    print("LIVE AGENT TEST: 'toi muốn chiên đồ ăn nên dùng nồi gì'")
    t0 = time.time()
    ag = ShopMindAgent(ShoppingToolkit(search_engine=eng))
    resp = ag.chat("verify-fryer-session", "toi muốn chiên đồ ăn nên dùng nồi gì")
    print(f"AGENT ({time.time() - t0:.2f}s) mode={resp['mode']} | tools={resp['tool_trace']}")
    print(f"  cards ({len(resp['products'])}):", [p["name"][:55] for p in resp["products"]])
    print(f"  reply preview: {resp['reply'][:260]}...")


if __name__ == "__main__":
    main()
