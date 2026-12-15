"""Public entry point and fluent builder for ``ToolEligibilityRouter``."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import replace

from llm_tool_router.gates import GateChain, GatePolicyConfig
from llm_tool_router.models import RouteDecision, RouteMode, RoutingContext
from llm_tool_router.normalize import TextNormalizer
from llm_tool_router.rules import RoutingRule, RuleEvaluator
from llm_tool_router.semantic import SemanticLayer
from llm_tool_router.signals import SignalKind, SignalMatcher, SignalSpec


class ToolEligibilityRouter:
    """Pure-local, asymmetric-safe tool-eligibility router.

    Decides whether an utterance is eligible for the Tool-Calling Planner lane or
    should stay on the Fast Direct lane — without making any network/LLM calls.
    """

    def __init__(
        self,
        *,
        signals: Iterable[SignalSpec] = (),
        rules: Iterable[RoutingRule] = (),
        policy_config: GatePolicyConfig | None = None,
        normalizer: TextNormalizer | None = None,
        open_set_lexical_filter: Callable[[str], tuple[RouteMode | None, str | None]] | None = None,
        semantic_layer: SemanticLayer | None = None,
    ):
        self._normalizer = normalizer or TextNormalizer()
        self._signal_matcher = SignalMatcher(signals)
        self._rule_evaluator = RuleEvaluator(rules)
        self._gate_chain = GateChain(
            normalizer=self._normalizer,
            signal_matcher=self._signal_matcher,
            rule_evaluator=self._rule_evaluator,
            config=policy_config,
            open_set_lexical_filter=open_set_lexical_filter,
            semantic_layer=semantic_layer,
        )

    def route(self, text: str, context: RoutingContext | None = None) -> RouteDecision:
        started = time.perf_counter()
        ctx = context or RoutingContext()
        try:
            normalized = self._normalizer.normalize(text)
            signals = self._signal_matcher.match(normalized)
            matches = self._rule_evaluator.evaluate(signals, ctx)
            decision = self._gate_chain.decide(text, signals, matches, ctx)
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            # Fail-safe: never crash the dialogue loop.
            return RouteDecision(
                mode=RouteMode.ABSTAIN,
                reason_codes=("router_error_fallback",),
                latency_ms=elapsed,
                metadata={"error": type(exc).__name__},
            )
        elapsed = (time.perf_counter() - started) * 1000.0
        return replace(decision, latency_ms=elapsed)


class RouterBuilder:
    """Fluent API for declaring custom signals, rules, vetoes, and semantic plugins."""

    def __init__(self, rule_version: str = "v1"):
        self._signals: list[SignalSpec] = []
        self._rules: list[RoutingRule] = []
        self._vetoes: list[tuple[str, frozenset[str]]] = []
        self._exemptions: set[str] = set()
        self._open_set_filter: Callable[[str], tuple[RouteMode | None, str | None]] | None = None
        self._semantic: SemanticLayer | None = None
        self._rule_version = rule_version

    def add_signal(
        self,
        name: str,
        regex: str,
        *,
        kind: SignalKind = SignalKind.ACTION,
        description: str = "",
    ) -> RouterBuilder:
        self._signals.append(SignalSpec.from_regex(name, regex, kind=kind, description=description))
        return self

    def add_rule(
        self,
        rule_id: str,
        *,
        category: str,
        require_all: Iterable[str] = (),
        require_any: Iterable[str] = (),
        exclude_any: Iterable[str] = (),
        priority: int = 50,
        requires_context: bool = False,
        context_categories: Iterable[str] = (),
    ) -> RouterBuilder:
        self._rules.append(
            RoutingRule(
                rule_id=rule_id,
                category=category,
                priority=priority,
                require_all=frozenset(require_all),
                require_any=frozenset(require_any),
                exclude_any=frozenset(exclude_any),
                requires_context=requires_context,
                context_categories=frozenset(context_categories),
            )
        )
        return self

    def add_category_veto(self, signal_name: str, categories: Iterable[str]) -> RouterBuilder:
        self._vetoes.append((signal_name, frozenset(categories)))
        return self

    def add_knowledge_exemption(self, signal_name: str) -> RouterBuilder:
        self._exemptions.add(signal_name)
        return self

    def with_open_set_lexical_filter(
        self, fn: Callable[[str], tuple[RouteMode | None, str | None]]
    ) -> RouterBuilder:
        self._open_set_filter = fn
        return self

    def with_semantic_layer(self, layer: SemanticLayer) -> RouterBuilder:
        self._semantic = layer
        return self

    def build(self) -> ToolEligibilityRouter:
        policy_cfg = GatePolicyConfig(
            category_veto_map=tuple(self._vetoes),
            knowledge_exempt_signals=frozenset(self._exemptions),
            rule_version=self._rule_version,
        )
        return ToolEligibilityRouter(
            signals=self._signals,
            rules=self._rules,
            policy_config=policy_cfg,
            open_set_lexical_filter=self._open_set_filter,
            semantic_layer=self._semantic,
        )
