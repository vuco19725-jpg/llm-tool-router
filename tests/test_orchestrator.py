"""Tests for DualLaneOrchestrator, reachable abstention fallback, and schema derivation."""

from llm_tool_router import (
    DualLaneOrchestrator,
    PlannerResult,
    ToolCall,
    build_bilingual_assistant_router,
    derive_available_categories,
)


def test_derive_available_categories_supports_openai_and_mcp_schemas():
    schemas = [
        {"type": "function", "function": {"name": "get_weather"}},
        {"name": "play_music", "inputSchema": {"type": "object"}},
        {"name": "unknown_custom_tool", "inputSchema": {"type": "object"}},
    ]
    cats, has_unclassified = derive_available_categories(
        schemas,
        {"get_weather": "weather", "play_music": "media"},
    )
    assert cats == frozenset({"weather", "media"})
    assert has_unclassified is True


def test_dual_lane_orchestrator_abstention_fallback_and_frame_rescue():
    planner_calls = []

    def fast_llm(text, hint, outputs):
        if outputs:
            return f"summary:{outputs[0][1]}"
        if hint:
            return f"hinted:{text}"
        return f"direct:{text}"

    def planner_llm(text):
        planner_calls.append(text)
        if "天气" in text:
            return PlannerResult(tool_calls=(ToolCall("get_weather", {"city": "Shanghai"}),))
        return PlannerResult(tool_calls=(), abstained=True)

    orch = DualLaneOrchestrator(
        router=build_bilingual_assistant_router(),
        fast_llm=fast_llm,
        planner_llm=planner_llm,
        tool_executor=lambda call: "18C sunny",
        tool_to_category={"get_weather": "weather"},
    )

    # 1. Casual chat stays on fast lane (planner never called)
    r1 = orch.handle_turn("你好呀")
    assert r1.executed_lane == "fast"
    assert len(planner_calls) == 0

    # 2. Tool turn runs planner -> tool -> fast summary and records frame
    r2 = orch.handle_turn("查一下上海今天的天气")
    assert r2.executed_lane == "planner_then_fast_summary"
    assert r2.response == "summary:18C sunny"
    assert len(planner_calls) == 1

    # 3. Elliptical follow-up stays on fast lane with frame hint (planner NOT called!)
    r3 = orch.handle_turn("那明天呢")
    assert r3.executed_lane == "fast"
    assert r3.response == "hinted:那明天呢"
    assert len(planner_calls) == 1

    # 4. Open-set English chitchat falls back to planner -> planner abstains -> fast fallback
    r4 = orch.handle_turn("I really enjoyed walking in the park today")
    assert r4.executed_lane == "fast_fallback"
    assert r4.planner_abstained is True
    assert r4.response.startswith("direct:")
