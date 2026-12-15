"""llm-tool-router: Asymmetric-safe, dual-lane tool-eligibility router for LLM & voice agents."""

from llm_tool_router.frames import ToolFrameStore, looks_like_ellipsis
from llm_tool_router.gates import GateChain, GatePolicyConfig
from llm_tool_router.models import (
    CapabilityGateMode,
    RecentToolContext,
    RouteDecision,
    RouteMode,
    RoutingContext,
    SemanticEvidence,
    ToolFrame,
)
from llm_tool_router.orchestrator import (
    DualLaneOrchestrator,
    PlannerResult,
    ToolCall,
    TurnResult,
    derive_available_categories,
)
from llm_tool_router.presets import build_bilingual_assistant_router
from llm_tool_router.router import RouterBuilder, ToolEligibilityRouter
from llm_tool_router.rules import RoutingRule, RuleEvaluator
from llm_tool_router.semantic import (
    LinearNonRequestHead,
    ONNXTextEncoder,
    SemanticLayer,
    TextEncoder,
)
from llm_tool_router.signals import SignalKind, SignalMatcher, SignalSpec

__version__ = "0.1.0"

__all__ = [
    "CapabilityGateMode",
    "DualLaneOrchestrator",
    "GateChain",
    "GatePolicyConfig",
    "LinearNonRequestHead",
    "ONNXTextEncoder",
    "PlannerResult",
    "RecentToolContext",
    "RouteDecision",
    "RouteMode",
    "RouterBuilder",
    "RoutingContext",
    "RoutingRule",
    "RuleEvaluator",
    "SemanticEvidence",
    "SemanticLayer",
    "SignalKind",
    "SignalMatcher",
    "SignalSpec",
    "TextEncoder",
    "ToolCall",
    "ToolEligibilityRouter",
    "ToolFrame",
    "ToolFrameStore",
    "TurnResult",
    "build_bilingual_assistant_router",
    "derive_available_categories",
    "looks_like_ellipsis",
]
