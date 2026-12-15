"""Tests verifying single-pass encoding reuse, negative-bank 3-gate, and linear non-request gate."""

from collections.abc import Sequence

from llm_tool_router import (
    LinearNonRequestHead,
    RouteMode,
    SemanticLayer,
    build_bilingual_assistant_router,
)


class CountingMockEncoder:
    """Deterministic orthogonal encoder that counts every `encode()` call."""

    def __init__(self):
        self.call_count = 0

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        self.call_count += 1
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "weather" in low or "forecast" in low:
                out.append([1.0, 0.0, 0.0])
            elif "generic_negative" in low:
                out.append([0.95, 0.31, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out


def test_single_pass_encoding_shares_vector_with_linear_head():
    encoder = CountingMockEncoder()
    # Linear head classifies [0, 0, 1] as high P(non_request) -> z = -3.0 => p_non ≈ 0.95
    linear_head = LinearNonRequestHead(weights=(3.0, 0.0, -3.0), bias=0.0, threshold=0.77)

    layer = SemanticLayer(
        encoder=encoder,
        domain_anchors={"weather_query": ["weather forecast"]},
        domain_to_category={"weather_query": "weather"},
        default_tau=0.75,
        margin_delta=0.05,
        linear_head=linear_head,
    )
    router = build_bilingual_assistant_router(semantic_layer=layer)

    calls_before = encoder.call_count
    d = router.route("I really loved watching the sunset today")
    # CRITICAL: encoder must be called ONCE, NOT twice (fixes duplicate encoding debt!)
    assert encoder.call_count - calls_before == 1
    assert d.mode is RouteMode.DIRECT
    assert "semantic_linear_non_request_direct" in d.reason_codes
    assert d.semantic is not None
    assert d.semantic.linear_gate_passed is True


def test_negative_bank_density_rejects_near_negative_query():
    encoder = CountingMockEncoder()
    layer = SemanticLayer(
        encoder=encoder,
        domain_anchors={"weather_query": ["weather forecast"]},
        domain_to_category={"weather_query": "weather"},
        default_tau=0.75,
        margin_delta=0.05,
        negative_corpus=["generic_negative"],
        negative_top_m=1,
        negative_gamma=0.10,  # 1.0 - 0.95 = 0.05 < 0.10 -> rejected!
    )
    ev = layer.evaluate("weather forecast")
    assert ev.hit is False
    assert ev.negative_density is not None
