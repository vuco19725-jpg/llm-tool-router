"""Run the bundled bilingual benchmark suite and print latency & accuracy metrics."""

from pathlib import Path

from llm_tool_router.eval import evaluate_jsonl, format_summary


def main() -> None:
    dataset = Path(__file__).parent / "bilingual_suite.jsonl"
    summary = evaluate_jsonl(dataset)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
