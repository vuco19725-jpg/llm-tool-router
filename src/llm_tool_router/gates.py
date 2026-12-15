"""Asymmetric-safe GateChain with clause-scoped recovery and frame ellipsis rescue."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from llm_tool_router.bm25 import ToolBM25Index
from llm_tool_router.frames import looks_like_ellipsis
from llm_tool_router.models import (
    CapabilityGateMode,
    RouteDecision,
    RouteMode,
    RoutingContext,
)
from llm_tool_router.normalize import TextNormalizer
from llm_tool_router.rules import RoutingRule, RuleEvaluator
from llm_tool_router.semantic import SemanticLayer
from llm_tool_router.signals import SignalMatcher

_CLAUSE_SPLIT = re.compile(r"[，。！？；,.!?;\n]+")


@dataclass(frozen=True, slots=True)
class GatePolicyConfig:
    """Declarative configuration for the sequential gate pipeline."""

    non_exec_suppression_signals: frozenset[str] = frozenset(
        {"completed_or_reported", "conditional_or_hypothetical", "negated_action"}
    )
    knowledge_suppression_signals: frozenset[str] = frozenset(
        {"knowledge_question", "capability_question"}
    )
    # None = suppress ALL matched categories on knowledge/capability questions
    # (domain-agnostic default); set a frozenset to scope suppression explicitly.
    knowledge_suppressed_categories: frozenset[str] | None = None
    knowledge_exempt_signals: frozenset[str] = frozenset()
    category_veto_map: tuple[tuple[str, frozenset[str]], ...] = ()
    rule_version: str = "v1"


def is_open_set_latin_dominant(text: str) -> bool:
    """Detect English/Latin-dominant utterances that bypass Chinese lexical tables."""
    stripped = text.strip()
    if not stripped:
        return False
    cjk_count = sum(1 for ch in stripped if "\u4e00" <= ch <= "\u9fff")
    latin_count = sum(1 for ch in stripped if ("a" <= ch.lower() <= "z"))
    return latin_count >= 2 and cjk_count <= 6 and latin_count >= cjk_count


class GateChain:
    """Sequential asymmetric-safe routing gate chain."""

    def __init__(
        self,
        *,
        normalizer: TextNormalizer,
        signal_matcher: SignalMatcher,
        rule_evaluator: RuleEvaluator,
        config: GatePolicyConfig | None = None,
        open_set_lexical_filter: Callable[[str], tuple[RouteMode | None, str | None]] | None = None,
        semantic_layer: SemanticLayer | None = None,
        bm25_index: ToolBM25Index | None = None,
    ):
        self._normalizer = normalizer
        self._signal_matcher = signal_matcher
        self._rule_evaluator = rule_evaluator
        self._config = config or GatePolicyConfig()
        self._open_set_lexical = open_set_lexical_filter
        self._semantic = semantic_layer
        self._bm25 = bm25_index

    def _clause_scoped_recovery(
        self,
        raw_text: str,
        original_matches: tuple[RoutingRule, ...],
        context: RoutingContext,
    ) -> tuple[RoutingRule, ...]:
        """Recover valid positive clauses when a mixed sentence contains a suppression clause.

        Example: '播放一首轻音乐，别联网搜索' -> clause 1 recovers `media`, clause 2 suppressed.
        """
        clauses = [c.strip() for c in _CLAUSE_SPLIT.split(raw_text) if c.strip()]
        if len(clauses) <= 1:
            return ()

        allowed_ids = {r.rule_id for r in original_matches}
        recovered: dict[str, RoutingRule] = {}
        for clause in clauses:
            c_norm = self._normalizer.normalize(clause)
            c_signals = self._signal_matcher.match(c_norm)
            if not c_signals.isdisjoint(self._config.non_exec_suppression_signals):
                continue
            clause_rules = self._rule_evaluator.evaluate(c_signals, context)
            if not clause_rules and self._bm25 is not None:
                bm25_cats = self._bm25.match_categories(clause)
                if bm25_cats:
                    clause_rules = tuple(
                        RoutingRule(rule_id=f"bm25-{cat}", category=cat, priority=40)
                        for cat in sorted(bm25_cats)
                    )
            for rule in clause_rules:
                if rule.rule_id in allowed_ids:
                    recovered[rule.rule_id] = rule
        return tuple(
            sorted(recovered.values(), key=lambda r: (-r.priority, r.rule_id))
        )

    def decide(
        self,
        raw_text: str,
        signals: frozenset[str],
        matches: tuple[RoutingRule, ...],
        context: RoutingContext,
    ) -> RouteDecision:
        reasons: list[str] = []
        suppressed_ids: list[str] = []
        selected: list[RoutingRule] = list(matches)

        # Gate 1: Non-executable context suppression (negation / hypothetical / past-tense)
        if selected and not signals.isdisjoint(self._config.non_exec_suppression_signals):
            if context.enable_clause_recovery:
                recovered = self._clause_scoped_recovery(raw_text, tuple(selected), context)
            else:
                recovered = ()
            recovered_ids = {r.rule_id for r in recovered}
            for r in selected:
                if r.rule_id not in recovered_ids:
                    suppressed_ids.append(r.rule_id)
            selected = list(recovered)
            if selected:
                reasons.append("clause_scoped_recovery")
            else:
                reasons.append("non_executable_context_suppressed")

        # Gate 2: Explicit domain/category vetoes (e.g. `no_web` -> drop web_search)
        if selected and self._config.category_veto_map:
            for veto_signal, veto_categories in self._config.category_veto_map:
                if veto_signal in signals:
                    kept: list[RoutingRule] = []
                    for r in selected:
                        if r.category in veto_categories:
                            suppressed_ids.append(r.rule_id)
                        else:
                            kept.append(r)
                    if len(kept) < len(selected):
                        reasons.append(f"veto:{veto_signal}")
                    selected = kept

        # Gate 3: Capability Gate (filter out categories not exposed by active session)
        if selected and context.available_categories:
            bypass = (
                context.has_unclassified_tools
                and context.capability_gate_mode is CapabilityGateMode.FAIL_OPEN
            )
            if not bypass:
                kept = []
                for r in selected:
                    if r.requires_context or r.category in context.available_categories:
                        kept.append(r)
                    else:
                        suppressed_ids.append(r.rule_id)
                if len(kept) < len(selected):
                    reasons.append("capability_gate_suppressed")
                selected = kept

        # Gate 4: Knowledge / capability question suppression (with explicit exemptions)
        if selected and not signals.isdisjoint(self._config.knowledge_suppression_signals):
            has_cap_q = "capability_question" in signals
            exempt = (not has_cap_q) and (
                not signals.isdisjoint(self._config.knowledge_exempt_signals)
            )
            if not exempt:
                scoped = self._config.knowledge_suppressed_categories
                kept = []
                for r in selected:
                    if scoped is None or r.category in scoped:
                        suppressed_ids.append(r.rule_id)
                    else:
                        kept.append(r)
                if len(kept) < len(selected):
                    reasons.append("knowledge_question_suppressed")
                selected = kept

        # Gate 5: If positive eligible rules survive -> PLANNER
        if selected:
            reasons.append("planner_eligible")
            return RouteDecision(
                mode=RouteMode.PLANNER,
                categories=frozenset(r.category for r in selected),
                reason_codes=tuple(reasons),
                matched_rule_ids=tuple(r.rule_id for r in selected),
                suppressed_rule_ids=tuple(suppressed_ids),
                signals=signals,
                used_context=any(r.requires_context for r in selected),
                rule_version=self._config.rule_version,
            )

        # Gate 6: Zero-match fallback chain
        # 6a. Frame Ellipsis Rescue -> keep in Fast lane with a 1-line frame hint!
        active_frames = (
            tuple(f for f in context.recent_tool.frames if f.active)
            if context.recent_tool is not None
            else ()
        )
        if context.enable_frame_rescue and active_frames and looks_like_ellipsis(raw_text):
            latest = active_frames[-1]
            slots_str = ", ".join(f"{k}={v}" for k, v in latest.slots)
            hint = (
                f"Context hint: user may be following up on recent `{latest.category}` "
                f"tool `{latest.tool_name}` ({slots_str}). Answer directly if already "
                "covered by recent tool output; otherwise respond normally."
            )
            reasons.append("frame_ellipsis_rescue")
            return RouteDecision(
                mode=RouteMode.ABSTAIN,
                categories=frozenset({latest.category}),
                reason_codes=tuple(reasons),
                suppressed_rule_ids=tuple(suppressed_ids),
                signals=signals,
                used_context=True,
                frame_hint=hint,
                rule_version=self._config.rule_version,
            )

        # 6b. If any suppression/veto signal matched -> DIRECT (high-confidence non-tool)
        if signals:
            reasons.append("default_direct_with_signals")
            return RouteDecision(
                mode=RouteMode.DIRECT,
                reason_codes=tuple(reasons),
                suppressed_rule_ids=tuple(suppressed_ids),
                signals=signals,
                rule_version=self._config.rule_version,
            )

        # 6c. Open-set Latin/English fallback cascade (only when an open-set
        # lexical filter or semantic layer is explicitly configured on the router).
        if (
            context.enable_open_set_fallback
            and (self._open_set_lexical is not None or self._semantic is not None)
            and is_open_set_latin_dominant(raw_text)
        ):
            if self._open_set_lexical is not None:
                lex_mode, lex_reason = self._open_set_lexical(raw_text)
                if lex_mode is not None:
                    reasons.append(lex_reason or "open_set_lexical")
                    return RouteDecision(
                        mode=lex_mode,
                        reason_codes=tuple(reasons),
                        suppressed_rule_ids=tuple(suppressed_ids),
                        signals=signals,
                        rule_version=self._config.rule_version,
                    )

            if self._semantic is not None:
                ev = self._semantic.evaluate(raw_text)
                if ev.degraded:
                    reasons.append("semantic_degraded_to_planner")
                    return RouteDecision(
                        mode=RouteMode.PLANNER,
                        reason_codes=tuple(reasons),
                        semantic=ev,
                        signals=signals,
                        rule_version=self._config.rule_version,
                    )
                if ev.hit:
                    reasons.append(f"semantic_domain_hit:{ev.domain}")
                    cats = frozenset({ev.category}) if ev.category else frozenset()
                    return RouteDecision(
                        mode=RouteMode.PLANNER,
                        categories=cats,
                        reason_codes=tuple(reasons),
                        semantic=ev,
                        signals=signals,
                        rule_version=self._config.rule_version,
                    )
                if ev.linear_gate_passed and not context.shadow_semantic:
                    reasons.append("semantic_linear_non_request_direct")
                    return RouteDecision(
                        mode=RouteMode.DIRECT,
                        reason_codes=tuple(reasons),
                        semantic=ev,
                        signals=signals,
                        rule_version=self._config.rule_version,
                    )
                reasons.append("open_set_fallback_planner")
                return RouteDecision(
                    mode=RouteMode.PLANNER,
                    reason_codes=tuple(reasons),
                    semantic=ev,
                    signals=signals,
                    rule_version=self._config.rule_version,
                )

            # Asymmetric-safe default for open-set language when no semantic model is attached
            reasons.append("open_set_safe_planner")
            return RouteDecision(
                mode=RouteMode.PLANNER,
                reason_codes=tuple(reasons),
                signals=signals,
                rule_version=self._config.rule_version,
            )

        # 6d. Default zero-signal -> ABSTAIN (maps to Fast lane)
        reasons.append("default_abstain")
        return RouteDecision(
            mode=RouteMode.ABSTAIN,
            reason_codes=tuple(reasons),
            suppressed_rule_ids=tuple(suppressed_ids),
            signals=signals,
            rule_version=self._config.rule_version,
        )
