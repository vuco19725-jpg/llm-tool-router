"""Declarative routing rules combining signals into tool-eligibility candidates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from llm_tool_router.models import RoutingContext


@dataclass(frozen=True, slots=True)
class RoutingRule:
    """A single declarative rule mapping signal combinations to a tool category."""

    rule_id: str
    category: str
    priority: int = 50
    require_all: frozenset[str] = frozenset()
    require_any: frozenset[str] = frozenset()
    exclude_any: frozenset[str] = frozenset()
    requires_context: bool = False
    context_categories: frozenset[str] = frozenset()


class RuleEvaluator:
    """Evaluates all matching rules (multi-intent aware, never truncating to top-1)."""

    def __init__(self, rules: Iterable[RoutingRule] = ()):
        self._rules: tuple[RoutingRule, ...] = tuple(
            sorted(rules, key=lambda r: (-r.priority, r.rule_id))
        )

    @property
    def rules(self) -> tuple[RoutingRule, ...]:
        return self._rules

    def evaluate(
        self,
        signals: frozenset[str],
        context: RoutingContext,
    ) -> tuple[RoutingRule, ...]:
        if not signals:
            return ()

        recent = context.recent_tool
        active_evidence_cats: set[str] = set()
        has_recent_tool = False
        if recent is not None:
            has_recent_tool = bool(recent.tool_names or recent.frames)
            active_evidence_cats.update(recent.categories)
            for frame in recent.frames:
                if frame.active:
                    active_evidence_cats.add(frame.category)

        matched: list[RoutingRule] = []
        for rule in self._rules:
            if rule.require_all and not rule.require_all.issubset(signals):
                continue
            if rule.require_any and signals.isdisjoint(rule.require_any):
                continue
            if rule.exclude_any and not signals.isdisjoint(rule.exclude_any):
                continue
            if rule.requires_context:
                if not has_recent_tool:
                    continue
                if rule.context_categories and active_evidence_cats.isdisjoint(
                    rule.context_categories
                ):
                    continue
            matched.append(rule)
        return tuple(matched)
