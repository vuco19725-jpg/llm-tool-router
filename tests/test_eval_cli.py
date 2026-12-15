"""Tests for the offline JSONL benchmark evaluator."""

from pathlib import Path

from llm_tool_router.eval import evaluate_jsonl, format_summary


def test_bilingual_benchmark_suite_passes_core_and_reproduces_known_limitations():
    dataset = Path(__file__).parent.parent / "benchmarks" / "bilingual_suite.jsonl"
    summary = evaluate_jsonl(dataset)

    assert summary.core_total > 20
    assert summary.tool_recall == 1.0
    assert summary.negation_accuracy == 1.0
    assert summary.core_correct == summary.core_total
    # Known limitations are transparently tracked rather than hidden!
    assert summary.known_limitation_total >= 3
    assert summary.known_limitation_missed >= 1

    report = format_summary(summary)
    assert "Tool recall (Zero-FN)" in report
    assert "Known limitations gap" in report
