"""Head-to-head baseline comparison on the 100-case core bilingual benchmark suite.

Compares:
  1. Always-On Cloud Planner (no router)
  2. Pure Lexical BM25 Retriever (no negation/suppression gates, no execution frames)
  3. llm-tool-router (Zero-Regex `from_tools()` BM25 + GateChain)
  4. llm-tool-router (Declarative Rules + GateChain + Execution Frames)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from llm_tool_router import (
    RouterBuilder,
    ToolBM25Index,
    build_bilingual_assistant_router,
)
from llm_tool_router.eval import _build_context

DEMO_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Check weather, temperature, rain, air quality, forecast, "
                "天气 气温 下雨 带伞 空气质量 洗车 穿外套"
            ),
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_music",
            "description": (
                "Play music, song, playlist, jazz, 播放 放歌 听歌 歌单 轻音乐 再放一遍 换一首"
            ),
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_volume",
            "description": (
                "Adjust speaker volume up down mute, 音量 声音 调大 调小 静音 大一点 小一点"
            ),
            "parameters": {"type": "object", "properties": {"level": {"type": "integer"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_photo",
            "description": "Take a photo, capture picture with camera, 拍照 拍一张 摄像头",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web, latest news, exchange rate, "
                "网上搜 百度 搜索 新闻 头条 汇率 最新消息"
            ),
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    },
]

TOOL_TO_CAT = {
    "get_weather": "weather",
    "play_music": "media",
    "set_volume": "device_control",
    "take_photo": "camera",
    "search_web": "web_search",
}


def _score_system(name: str, rows: list[dict[str, Any]], predict_lane) -> dict[str, Any]:
    tool_total = tool_ok = 0
    non_tool_total = non_tool_ok = 0
    neg_total = neg_ok = 0
    clause_total = clause_ok = 0
    frame_total = frame_ok = 0
    latencies: list[float] = []

    for row in rows:
        t0 = time.perf_counter()
        lane = predict_lane(row)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        exp = row["expected_lane"]
        bucket = row.get("bucket", "")
        ok = lane == exp

        if exp == "planner":
            tool_total += 1
            if ok:
                tool_ok += 1
        else:
            non_tool_total += 1
            if ok:
                non_tool_ok += 1

        if bucket in {"negation", "hypothetical", "knowledge_question", "veto"}:
            neg_total += 1
            if ok:
                neg_ok += 1
        elif bucket == "clause_recovery":
            clause_total += 1
            if ok:
                clause_ok += 1
        elif bucket == "frame_rescue":
            frame_total += 1
            if ok:
                frame_ok += 1

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    fast_pct = non_tool_ok / max(1, non_tool_total)
    return {
        "name": name,
        "tool_recall": f"{tool_ok}/{tool_total} ({tool_ok / max(1, tool_total):.1%})",
        "fast_savings": f"{non_tool_ok}/{non_tool_total} ({fast_pct:.1%})",
        "neg_acc": f"{neg_ok}/{neg_total} ({neg_ok / max(1, neg_total):.1%})",
        "clause_acc": f"{clause_ok}/{clause_total} ({clause_ok / max(1, clause_total):.1%})",
        "frame_acc": f"{frame_ok}/{frame_total} ({frame_ok / max(1, frame_total):.1%})",
        "p50_ms": f"{p50:.3f}ms",
    }


def main() -> None:
    dataset = Path(__file__).parent / "bilingual_suite.jsonl"
    all_rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    core_rows = [r for r in all_rows if not r.get("known_limitation")]

    pure_bm25 = ToolBM25Index(DEMO_TOOLS, tool_to_category=TOOL_TO_CAT, threshold=1.0)
    cold_start_router = RouterBuilder.from_tools(
        DEMO_TOOLS, tool_to_category=TOOL_TO_CAT, bm25_threshold=1.0
    ).build()
    full_router = build_bilingual_assistant_router()

    results = [
        _score_system("Always-On Cloud Planner", core_rows, lambda _r: "planner"),
        _score_system(
            "Pure BM25 Baseline (No Gates)",
            core_rows,
            lambda r: "planner" if pure_bm25.match_categories(r["text"]) else "fast",
        ),
        _score_system(
            "llm-tool-router (Zero-Regex from_tools)",
            core_rows,
            lambda r: cold_start_router.route(r["text"], _build_context(r)).target_lane,
        ),
        _score_system(
            "llm-tool-router (Rules + Gates + Frames)",
            core_rows,
            lambda r: full_router.route(r["text"], _build_context(r)).target_lane,
        ),
    ]

    lim_count = len(all_rows) - len(core_rows)
    print(f"Core benchmark cases: {len(core_rows)} (plus {lim_count} tagged known limitations)\n")
    header = (
        "| System | Tool Recall (Zero-FN) | Non-Tool Kept Fast | Negation/Knowledge Acc "
        "| Clause Recovery | Frame Rescue | Latency p50 |"
    )
    sep = "|---|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for res in results:
        print(
            f"| {res['name']} | {res['tool_recall']} | {res['fast_savings']} | "
            f"{res['neg_acc']} | {res['clause_acc']} | {res['frame_acc']} | {res['p50_ms']} |"
        )


if __name__ == "__main__":
    main()
