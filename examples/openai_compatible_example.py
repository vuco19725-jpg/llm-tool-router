"""Real OpenAI-compatible (OpenAI / DeepSeek / Qwen / vLLM) Dual-Lane integration example.

Run:
    export OPENAI_API_KEY="sk-..."
    export OPENAI_BASE_URL="https://api.openai.com/v1"   # or DeepSeek / DashScope / local vLLM
    export FAST_MODEL="gpt-4o-mini"                      # or local Qwen-9B
    export PLANNER_MODEL="gpt-4o"                        # or deepseek-chat
    python examples/openai_compatible_example.py
"""

from __future__ import annotations

import json
import os

from llm_tool_router import (
    DualLaneOrchestrator,
    PlannerResult,
    ToolCall,
    build_bilingual_assistant_router,
)

# Explicit reachable abstention token: if the Planner decides no tool is needed,
# it emits this token instead of hallucinating a tool call or speaking directly.
ABSTAIN_TOKEN = "NO_TOOL_NEEDED"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather and forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "day": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def execute_tool(call: ToolCall) -> str:
    if call.name == "get_weather":
        city = call.arguments.get("city", "unknown")
        return json.dumps({"city": city, "temp_c": 18, "condition": "sunny"}, ensure_ascii=False)
    return json.dumps({"error": f"unknown tool {call.name}"})


def main() -> None:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install the OpenAI SDK first: pip install openai") from exc

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    fast_model = os.environ.get("FAST_MODEL", "gpt-4o-mini")
    planner_model = os.environ.get("PLANNER_MODEL", "gpt-4o")

    def fast_llm(
        user_text: str,
        frame_hint: str | None,
        tool_outputs: tuple[tuple[str, str], ...],
    ) -> str:
        messages = [{"role": "system", "content": "You are a concise, helpful assistant."}]
        if frame_hint:
            messages.append({"role": "system", "content": frame_hint})
        if tool_outputs:
            facts = "\n".join(f"[{name}] {out}" for name, out in tool_outputs)
            messages.append({"role": "system", "content": f"Grounded tool facts:\n{facts}"})
        messages.append({"role": "user", "content": user_text})
        resp = client.chat.completions.create(model=fast_model, messages=messages)
        return resp.choices[0].message.content or ""

    def planner_llm(user_text: str) -> PlannerResult:
        resp = client.chat.completions.create(
            model=planner_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a tool planner. Call tools ONLY when strictly required. "
                        f"If no tool is needed, reply with exactly: {ABSTAIN_TOKEN}"
                    ),
                },
                {"role": "user", "content": user_text},
            ],
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        if not msg.tool_calls or (msg.content and ABSTAIN_TOKEN in msg.content):
            return PlannerResult(tool_calls=(), abstained=True)
        calls = tuple(
            ToolCall(name=tc.function.name, arguments=json.loads(tc.function.arguments or "{}"))
            for tc in msg.tool_calls
        )
        return PlannerResult(tool_calls=calls)

    orch = DualLaneOrchestrator(
        router=build_bilingual_assistant_router(),
        fast_llm=fast_llm,
        planner_llm=planner_llm,
        tool_executor=execute_tool,
        tool_to_category={"get_weather": "weather"},
    )

    for turn in ("你好呀", "查一下上海今天的天气", "那明天呢？"):
        res = orch.handle_turn(turn, tool_schemas=TOOLS)
        print(f"\nUser: {turn}")
        print(f"Lane: {res.executed_lane} | Reasons: {res.decision.reason_codes}")
        print(f"Bot : {res.response}")


if __name__ == "__main__":
    main()
