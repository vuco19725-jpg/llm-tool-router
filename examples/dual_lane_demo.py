"""Zero-API-key runnable demo of Dual-Lane routing with Reachable Abstention & Execution Frames."""

from __future__ import annotations

from llm_tool_router import (
    DualLaneOrchestrator,
    PlannerResult,
    ToolCall,
    build_bilingual_assistant_router,
)


def mock_fast_llm(
    user_text: str,
    frame_hint: str | None,
    tool_outputs: tuple[tuple[str, str], ...],
) -> str:
    if tool_outputs:
        facts = "; ".join(f"{name} -> {out}" for name, out in tool_outputs)
        return f"[Fast LLM Summary] Based on tool results ({facts}), here is a concise answer."
    if frame_hint:
        return f"[Fast LLM + Frame Hint] Answered directly in ~200ms using context ({frame_hint})"
    return f"[Fast LLM Direct] Answered '{user_text}' directly in ~200ms (zero cloud planner cost)."


def mock_planner_llm(user_text: str) -> PlannerResult:
    if "天气" in user_text or "weather" in user_text.lower():
        call = ToolCall(name="get_weather", arguments={"city": "Shanghai", "day": "today"})
        return PlannerResult(tool_calls=(call,))
    if "音乐" in user_text or "music" in user_text.lower():
        return PlannerResult(
            tool_calls=(ToolCall(name="play_music", arguments={"genre": "ambient"}),)
        )
    # Reachable abstention: planner decides no tool is needed -> orchestrator falls back to Fast!
    return PlannerResult(tool_calls=(), abstained=True)


def mock_tool_executor(call: ToolCall) -> str:
    if call.name == "get_weather":
        return "Shanghai: 18C sunny today, 15C light rain tomorrow"
    if call.name == "play_music":
        return f"Playing {call.arguments.get('genre', 'default')} playlist"
    return "ok"


def main() -> None:
    router = build_bilingual_assistant_router()
    orchestrator = DualLaneOrchestrator(
        router=router,
        fast_llm=mock_fast_llm,
        planner_llm=mock_planner_llm,
        tool_executor=mock_tool_executor,
        tool_to_category={
            "get_weather": "weather",
            "play_music": "media",
        },
    )

    turns = [
        "你好呀，今天开心吗？",
        "别放歌了，太吵了",
        "帮我查一下上海今天的天气",
        "那明天呢？",
        "播放一首轻音乐，先别联网搜索",
        "I really enjoyed watching the sunset today",
    ]

    for turn in turns:
        result = orchestrator.handle_turn(turn)
        print(f"\nUser    : {turn}")
        print(
            f"Decision: mode={result.decision.mode.value} lane={result.executed_lane} "
            f"reasons={result.decision.reason_codes} latency={result.decision.latency_ms:.3f}ms"
        )
        print(f"Reply   : {result.response}")


if __name__ == "__main__":
    main()
