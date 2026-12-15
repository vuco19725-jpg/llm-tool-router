"""Immutable data contracts for asymmetric-safe tool-eligibility routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RouteMode(str, Enum):
    """Three-state routing outcome mapped onto a dual-lane LLM runtime.

    - DIRECT:  High-confidence non-tool turn -> Fast lane.
    - PLANNER: Tool-eligible turn -> Cloud / Tool-Calling Planner lane.
    - ABSTAIN: Zero-signal / uncertain turn -> Fast lane (observable denominator
               for gate-miss monitoring and optional frame-hint injection).
    """

    DIRECT = "direct"
    PLANNER = "planner"
    ABSTAIN = "abstain"


class CapabilityGateMode(str, Enum):
    """Behavior when the active session exposes tools not mapped to any category."""

    FAIL_OPEN = "fail_open"
    STRICT = "strict"


@dataclass(frozen=True, slots=True)
class ToolFrame:
    """Immutable snapshot of one dispatched tool call for ellipsis follow-up rescue."""

    tool_name: str
    category: str
    slots: tuple[tuple[str, str], ...]
    created_at: float
    expires_at: float
    active: bool = True

    def slots_dict(self) -> dict[str, str]:
        return dict(self.slots)


@dataclass(frozen=True, slots=True)
class RecentToolContext:
    """Recent tool execution facts available to resolve contextual follow-up turns."""

    tool_names: tuple[str, ...] = ()
    categories: frozenset[str] = frozenset()
    frames: tuple[ToolFrame, ...] = ()


@dataclass(frozen=True, slots=True)
class SemanticEvidence:
    """Observable output from an optional local semantic probe and linear gate."""

    domain: str = ""
    category: str = ""
    confidence: float = 0.0
    runner_up: float = 0.0
    margin: float = 0.0
    negative_density: float | None = None
    hit: bool = False
    non_request_prob: float | None = None
    linear_gate_passed: bool = False
    degraded: bool = False
    probe_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class RoutingContext:
    """Per-turn runtime context passed into ``ToolEligibilityRouter.route``."""

    recent_tool: RecentToolContext | None = None
    available_categories: frozenset[str] = frozenset()
    has_unclassified_tools: bool = False
    capability_gate_mode: CapabilityGateMode = CapabilityGateMode.FAIL_OPEN
    enable_frame_rescue: bool = True
    enable_clause_recovery: bool = True
    enable_open_set_fallback: bool = True
    shadow_semantic: bool = False


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Structured, replayable routing output with full observability."""

    mode: RouteMode
    categories: frozenset[str] = frozenset()
    reason_codes: tuple[str, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    suppressed_rule_ids: tuple[str, ...] = ()
    signals: frozenset[str] = frozenset()
    used_context: bool = False
    frame_hint: str | None = None
    semantic: SemanticEvidence | None = None
    latency_ms: float = 0.0
    rule_version: str = "v1"
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def target_lane(self) -> str:
        """Map the 3-state decision onto the 2-lane runtime (`planner` vs `fast`)."""
        return "planner" if self.mode is RouteMode.PLANNER else "fast"
