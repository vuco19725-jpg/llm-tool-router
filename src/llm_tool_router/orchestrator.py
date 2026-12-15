"""Dual-lane LLM orchestrator with reachable abstention fallback and frame recording."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from llm_tool_router.frames import ToolFrameStore
from llm_tool_router.models import CapabilityGateMode, RouteDecision, RoutingContext
from llm_tool_router.router import ToolEligibilityRouter


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PlannerResult:
    """Output of one Planner LLM turn.

    Key dual-lane invariant: Planner prose NEVER speaks directly to the user.
    If `tool_calls` is empty (or the model emits the reachable abstention token),
    the orchestrator silently falls back to the Fast lane.
    """

    tool_calls: tuple[ToolCall, ...] = ()
    abstained: bool = False


@dataclass(frozen=True, slots=True)
class TurnResult:
    response: str
    decision: RouteDecision
    executed_lane: str
    planner_abstained: bool = False
    tool_outputs: tuple[tuple[str, str], ...] = ()


def derive_available_categories(
    tool_schemas: Sequence[Mapping[str, Any]],
    tool_to_category: Mapping[str, str],
) -> tuple[frozenset[str], bool]:
    """Derive active categories from standard OpenAI / MCP tool schemas.

    Supports both OpenAI format (`{"type": "function", "function": {"name": ...}}`)
    and MCP format (`{"name": ..., "inputSchema": ...}`).
    Returns `(available_categories, has_unclassified_tools)`.
    """
    categories: set[str] = set()
    has_unclassified = False
    for schema in tool_schemas:
        if "function" in schema and isinstance(schema["function"], Mapping):
            name = str(schema["function"].get("name", ""))
        else:
            name = str(schema.get("name", ""))
        if not name:
            continue
        cat = tool_to_category.get(name)
        if cat:
            categories.add(cat)
        else:
            has_unclassified = True
    return frozenset(categories), has_unclassified


def prune_tools_by_decision(
    tool_schemas: Sequence[Mapping[str, Any]],
    decision: RouteDecision,
    tool_to_category: Mapping[str, str],
    *,
    fallback_to_all: bool = True,
) -> list[Mapping[str, Any]]:
    """Prune OpenAI / MCP tool schemas to the categories matched by ``decision``.

    Follows the asymmetric-safe invariant: if ``decision.categories`` is empty (e.g.,
    open-set fallback to PLANNER) or pruning yields nothing, safely falls back to the
    full tool list when ``fallback_to_all=True``.
    """
    if not decision.categories:
        return list(tool_schemas) if fallback_to_all else []

    pruned: list[Mapping[str, Any]] = []
    for schema in tool_schemas:
        if "function" in schema and isinstance(schema["function"], Mapping):
            name = str(schema["function"].get("name", ""))
        else:
            name = str(schema.get("name", ""))
        cat = tool_to_category.get(name)
        if cat and cat in decision.categories:
            pruned.append(schema)
    if not pruned and fallback_to_all:
        return list(tool_schemas)
    return pruned


class DualLaneOrchestrator:
    """Reference dual-lane runtime connecting ``ToolEligibilityRouter`` to Fast & Planner LLMs."""

    def __init__(
        self,
        *,
        router: ToolEligibilityRouter,
        fast_llm: Callable[[str, str | None, tuple[tuple[str, str], ...]], str],
        planner_llm: Callable[[str], PlannerResult],
        tool_executor: Callable[[ToolCall], str],
        tool_to_category: Mapping[str, str] | None = None,
        frame_store: ToolFrameStore | None = None,
        capability_gate_mode: CapabilityGateMode = CapabilityGateMode.FAIL_OPEN,
    ):
        self._router = router
        self._fast_llm = fast_llm
        self._planner_llm = planner_llm
        self._tool_executor = tool_executor
        self._tool_to_category = dict(tool_to_category or {})
        self._frames = frame_store or ToolFrameStore()
        self._cap_mode = capability_gate_mode

    @property
    def frame_store(self) -> ToolFrameStore:
        return self._frames

    def handle_turn(
        self,
        user_text: str,
        *,
        tool_schemas: Sequence[Mapping[str, Any]] = (),
    ) -> TurnResult:
        avail_cats: frozenset[str] = frozenset()
        has_unclassified = False
        if tool_schemas:
            avail_cats, has_unclassified = derive_available_categories(
                tool_schemas, self._tool_to_category
            )

        ctx = RoutingContext(
            recent_tool=self._frames.to_recent_context(),
            available_categories=avail_cats,
            has_unclassified_tools=has_unclassified,
            capability_gate_mode=self._cap_mode,
        )
        decision = self._router.route(user_text, ctx)

        if decision.target_lane == "fast":
            reply = self._fast_llm(user_text, decision.frame_hint, ())
            return TurnResult(
                response=reply,
                decision=decision,
                executed_lane="fast",
            )

        # Planner lane: only tool calls are executed; prose is never spoken directly.
        plan = self._planner_llm(user_text)
        if plan.abstained or not plan.tool_calls:
            reply = self._fast_llm(user_text, None, ())
            return TurnResult(
                response=reply,
                decision=decision,
                executed_lane="fast_fallback",
                planner_abstained=True,
            )

        outputs: list[tuple[str, str]] = []
        for call in plan.tool_calls:
            cat = self._tool_to_category.get(call.name, "external_tool")
            self._frames.record(call.name, cat, call.arguments)
            result_str = self._tool_executor(call)
            outputs.append((call.name, result_str))

        summary = self._fast_llm(user_text, None, tuple(outputs))
        return TurnResult(
            response=summary,
            decision=decision,
            executed_lane="planner_then_fast_summary",
            tool_outputs=tuple(outputs),
        )
