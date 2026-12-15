"""Blind evaluation on untouched official Amazon MASSIVE (ACL 2023) zh-CN test split.

Fetches official test rows directly from the HuggingFace Datasets Server API
(zero external dependencies) and evaluates unmodified `llm-tool-router` vs.
a Pure BM25 baseline on unseen real-world utterances — no cherry-picking.

Usage:
    python benchmarks/eval_public_massive.py --rows 1000
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from typing import Any

from llm_tool_router import RouterBuilder, ToolBM25Index, build_bilingual_assistant_router

# Official MASSIVE intent labels mapped to our reference preset's supported tools
TOOL_INTENTS = frozenset(
    {
        "weather_query",
        "play_music",
        "audio_volume_up",
        "audio_volume_down",
        "audio_volume_mute",
        "news_query",
    }
)

# Official MASSIVE non-tool conversational & general knowledge intents
NON_TOOL_INTENTS = frozenset(
    {
        "general_greet",
        "general_joke",
        "general_quirky",
        "general_praise",
        "qa_factoid",
        "qa_definition",
        "qa_maths",
    }
)

REFERENCE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "天气 气温 下雨 带伞 空气质量 温度 预报 weather temperature rain",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_music",
            "description": "播放 放歌 听歌 歌单 音乐 歌曲 play music song",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_volume",
            "description": "音量 声音 调大 调小 静音 volume mute",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "新闻 头条 最新消息 搜一下 搜索 news headline search",
        },
    },
]


def fetch_massive_zh_test(max_rows: int = 1000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while offset < max_rows:
        length = min(page_size, max_rows - offset)
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=SetFit/amazon_massive_intent_zh-CN&config=default"
            f"&split=test&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "llm-tool-router-massive-eval"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [item["row"] for item in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def evaluate_slice(rows: list[dict[str, Any]]) -> None:
    rules_router = build_bilingual_assistant_router()
    bm25 = ToolBM25Index(REFERENCE_TOOLS, threshold=1.0)
    hybrid_router = RouterBuilder.from_tools(REFERENCE_TOOLS, bm25_threshold=1.0).build()

    filtered = [
        r
        for r in rows
        if r.get("label_text") in TOOL_INTENTS or r.get("label_text") in NON_TOOL_INTENTS
    ]
    tool_rows = [r for r in filtered if r["label_text"] in TOOL_INTENTS]
    chat_rows = [r for r in filtered if r["label_text"] in NON_TOOL_INTENTS]

    def run_eval(predict_fn):
        t_ok = sum(1 for r in tool_rows if predict_fn(r["text"]) == "planner")
        c_ok = sum(1 for r in chat_rows if predict_fn(r["text"]) == "fast")
        lat = []
        for r in filtered:
            t0 = time.perf_counter()
            predict_fn(r["text"])
            lat.append((time.perf_counter() - t0) * 1000.0)
        lat.sort()
        return t_ok, c_ok, lat[len(lat) // 2]

    b_tok, b_cok, b_p50 = run_eval(lambda t: "planner" if bm25.match_categories(t) else "fast")
    r_tok, r_cok, r_p50 = run_eval(lambda t: rules_router.route(t).target_lane)
    h_tok, h_cok, h_p50 = run_eval(lambda t: hybrid_router.route(t).target_lane)

    print(
        f"Dataset: SetFit/amazon_massive_intent_zh-CN (test split, scanned={len(rows)}, "
        f"evaluated={len(filtered)}: {len(tool_rows)} tool + {len(chat_rows)} non-tool)\n"
    )
    print("| System | Blind Tool Recall | Blind Non-Tool Kept Fast | Overall Acc | Latency p50 |")
    print("|---|---|---|---|---|")
    for label, tok, cok, p50 in (
        ("Pure BM25 Baseline (No Gates)", b_tok, b_cok, b_p50),
        ("Rules-Only Demo Preset (Unpatched)", r_tok, r_cok, r_p50),
        ("llm-tool-router (from_tools BM25 + GateChain)", h_tok, h_cok, h_p50),
    ):
        overall = (tok + cok) / max(1, len(filtered))
        print(
            f"| {label} | {tok}/{len(tool_rows)} ({tok / max(1, len(tool_rows)):.1%}) "
            f"| {cok}/{len(chat_rows)} ({cok / max(1, len(chat_rows)):.1%}) "
            f"| {overall:.1%} | {p50:.3f}ms |"
        )

    missed_tools = [r for r in tool_rows if hybrid_router.route(r["text"]).target_lane != "planner"]
    print(f"\nSample blind misses for hybrid from_tools ({len(missed_tools)} total, first 5):")
    for m in missed_tools[:5]:
        print(f"  - [{m['label_text']}] {m['text']!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Blind evaluation on official Amazon MASSIVE zh-CN."
    )
    parser.add_argument("--rows", type=int, default=2974, help="Number of test rows to scan")
    args = parser.parse_args()
    rows = fetch_massive_zh_test(args.rows)
    evaluate_slice(rows)


if __name__ == "__main__":
    main()
