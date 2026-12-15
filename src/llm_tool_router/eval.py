"""Offline JSONL replay & benchmark evaluator CLI."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_tool_router.models import RecentToolContext, RoutingContext, ToolFrame
from llm_tool_router.presets import build_bilingual_assistant_router
from llm_tool_router.router import ToolEligibilityRouter


@dataclass(frozen=True, slots=True)
class EvalSummary:
    total: int
    core_total: int
    core_correct: int
    tool_total: int
    tool_recalled: int
    non_tool_total: int
    non_tool_kept_fast: int
    negation_total: int
    negation_correct: int
    known_limitation_total: int
    known_limitation_missed: int
    p50_ms: float
    p95_ms: float
    mismatches: tuple[dict[str, Any], ...]

    @property
    def tool_recall(self) -> float:
        return self.tool_recalled / self.tool_total if self.tool_total else 1.0

    @property
    def non_tool_fast_rate(self) -> float:
        return self.non_tool_kept_fast / self.non_tool_total if self.non_tool_total else 1.0

    @property
    def negation_accuracy(self) -> float:
        return self.negation_correct / self.negation_total if self.negation_total else 1.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _build_context(case: dict[str, Any]) -> RoutingContext:
    recent_cfg = case.get("recent_tool")
    recent: RecentToolContext | None = None
    if isinstance(recent_cfg, dict):
        frames: list[ToolFrame] = []
        for f in recent_cfg.get("frames", []):
            slots = tuple((str(k), str(v)) for k, v in (f.get("slots") or {}).items())
            frames.append(
                ToolFrame(
                    tool_name=str(f["tool_name"]),
                    category=str(f["category"]),
                    slots=slots,
                    created_at=0.0,
                    expires_at=999999.0,
                    active=True,
                )
            )
        recent = RecentToolContext(
            tool_names=tuple(recent_cfg.get("tool_names", ())),
            categories=frozenset(recent_cfg.get("categories", ())),
            frames=tuple(frames),
        )
    return RoutingContext(
        recent_tool=recent,
        available_categories=frozenset(case.get("available_categories", ())),
    )


def evaluate_jsonl(
    dataset_path: str | Path,
    router: ToolEligibilityRouter | None = None,
) -> EvalSummary:
    active_router = router or build_bilingual_assistant_router()
    rows = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    latencies: list[float] = []
    mismatches: list[dict[str, Any]] = []

    core_total = core_correct = 0
    tool_total = tool_recalled = 0
    non_tool_total = non_tool_kept_fast = 0
    neg_total = neg_correct = 0
    lim_total = lim_missed = 0

    for row in rows:
        expected_lane = str(row["expected_lane"])
        bucket = str(row.get("bucket", "general"))
        is_known_limitation = bool(row.get("known_limitation", False))

        decision = active_router.route(str(row["text"]), _build_context(row))
        latencies.append(decision.latency_ms)
        ok = decision.target_lane == expected_lane

        if is_known_limitation:
            lim_total += 1
            if not ok:
                lim_missed += 1
            continue

        core_total += 1
        if ok:
            core_correct += 1
        else:
            mismatches.append(
                {
                    "id": row.get("id", ""),
                    "text": row["text"],
                    "bucket": bucket,
                    "expected": expected_lane,
                    "actual": decision.target_lane,
                    "reasons": list(decision.reason_codes),
                }
            )

        if expected_lane == "planner":
            tool_total += 1
            if decision.target_lane == "planner":
                tool_recalled += 1
        else:
            non_tool_total += 1
            if decision.target_lane == "fast":
                non_tool_kept_fast += 1

        if bucket in {"negation", "hypothetical", "knowledge_question", "veto"}:
            neg_total += 1
            if ok:
                neg_correct += 1

    return EvalSummary(
        total=len(rows),
        core_total=core_total,
        core_correct=core_correct,
        tool_total=tool_total,
        tool_recalled=tool_recalled,
        non_tool_total=non_tool_total,
        non_tool_kept_fast=non_tool_kept_fast,
        negation_total=neg_total,
        negation_correct=neg_correct,
        known_limitation_total=lim_total,
        known_limitation_missed=lim_missed,
        p50_ms=_percentile(latencies, 50.0),
        p95_ms=_percentile(latencies, 95.0),
        mismatches=tuple(mismatches),
    )


def format_summary(summary: EvalSummary) -> str:
    core_acc = summary.core_correct / max(1, summary.core_total)
    lines = [
        "=== llm-tool-router Offline Evaluation ===",
        (
            f"Total cases            : {summary.total} "
            f"(core={summary.core_total}, known_limitations={summary.known_limitation_total})"
        ),
        f"Core accuracy          : {summary.core_correct}/{summary.core_total} ({core_acc:.1%})",
        (
            f"Tool recall (Zero-FN)  : {summary.tool_recalled}/{summary.tool_total} "
            f"({summary.tool_recall:.1%})"
        ),
        (
            f"Non-tool kept on Fast  : {summary.non_tool_kept_fast}/{summary.non_tool_total} "
            f"({summary.non_tool_fast_rate:.1%})"
        ),
        (
            f"Negation/Suppress acc  : {summary.negation_correct}/{summary.negation_total} "
            f"({summary.negation_accuracy:.1%})"
        ),
        (
            f"Known limitations gap  : {summary.known_limitation_missed}/"
            f"{summary.known_limitation_total} explicitly reproduced"
        ),
        f"Routing latency        : p50={summary.p50_ms:.3f}ms, p95={summary.p95_ms:.3f}ms",
    ]
    if summary.mismatches:
        lines.append("\nCore mismatches:")
        for m in summary.mismatches:
            lines.append(
                f"  - [{m['id']}] {m['text']!r} expected={m['expected']} "
                f"actual={m['actual']} reasons={m['reasons']}"
            )
    return "\n".join(lines)


def _load_router_from_spec(spec: str) -> ToolEligibilityRouter:
    """Load a custom router factory from `module.path:factory_fn`."""
    import importlib
    import os
    import sys

    if ":" not in spec:
        raise ValueError(f"Expected 'module:factory' format, got {spec!r}")
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    mod_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    factory = getattr(module, attr_name)
    router = factory() if callable(factory) else factory
    if not isinstance(router, ToolEligibilityRouter):
        raise TypeError(f"{spec!r} did not return a ToolEligibilityRouter")
    return router


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and benchmark llm-tool-router on JSONL.")
    parser.add_argument("dataset", help="Path to evaluation JSONL dataset")
    parser.add_argument(
        "--router",
        default=None,
        help="Optional custom router factory in 'module.path:factory_fn' format.",
    )
    args = parser.parse_args()
    custom_router = _load_router_from_spec(args.router) if args.router else None
    summary = evaluate_jsonl(args.dataset, router=custom_router)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
