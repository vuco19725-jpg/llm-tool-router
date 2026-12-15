"""Optional local semantic probe & single-pass linear non-request gate.

Core architectural principles:
1. Zero mandatory heavy dependencies: `onnxruntime`, `tokenizers`, and `numpy` are
   imported lazily only when instantiating `ONNXTextEncoder`.
2. Single-pass encoding: `SemanticLayer.evaluate()` encodes the utterance ONCE and
   shares the normalized embedding across both the domain anchor probe (with
   top-M negative-corpus density rejection) and the linear non-request gate —
   eliminating duplicate ONNX inference overhead (~30ms saved per open-set turn).
3. Safe degradation: Any encoder exception or deadline overrun marks `degraded=True`
   so the router falls back cleanly to the safer `PLANNER` lane.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from llm_tool_router.models import SemanticEvidence
from llm_tool_router.normalize import english_normalize


class TextEncoder(Protocol):
    """Minimal protocol for any frozen embedding backend (ONNX, FastEmbed, mock)."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return L2-normalized embedding vectors for each input text."""
        ...


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


class ONNXTextEncoder:
    """Lazy-loaded ONNX Runtime Int8/FP32 mean-pooling encoder.

    Explicitly disables ORT CPU memory arena & mem_pattern to prevent geometric
    RSS memory bloat under variable-length utterances in long-running servers.
    """

    def __init__(self, model_dir: str | Path, model_filename: str = "model_quantized.onnx"):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        model_path = Path(model_dir)
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self._session = ort.InferenceSession(
            str(model_path / model_filename),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self._tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        self._tokenizer.enable_padding(length=None)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        np = self._np
        batch = self._tokenizer.encode_batch(list(texts))
        ids = np.array([b.ids for b in batch], dtype=np.int64)
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask}
        input_names = {i.name for i in self._session.get_inputs()}
        if "token_type_ids" in input_names:
            inputs["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, inputs)[0]
        pooled = (hidden * mask[..., None]).sum(1) / np.clip(
            mask.sum(1)[..., None], 1e-9, None
        )
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = (pooled / np.clip(norms, 1e-12, None)).astype(np.float32)
        return [row.tolist() for row in normalized]


@dataclass(frozen=True, slots=True)
class LinearNonRequestHead:
    """Binary logistic head trained on top of frozen embeddings: P(non_request)."""

    weights: tuple[float, ...]
    bias: float
    threshold: float = 0.77

    def score(self, vector: Sequence[float]) -> tuple[bool, float]:
        z = _dot(self.weights, vector) + self.bias
        p_request = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        p_non_request = 1.0 - p_request
        return p_non_request >= self.threshold, p_non_request


class SemanticLayer:
    """Single-pass semantic domain probe + negative-bank 3-gate + optional linear head."""

    def __init__(
        self,
        encoder: TextEncoder,
        domain_anchors: dict[str, Sequence[str]],
        *,
        domain_to_category: dict[str, str] | None = None,
        domain_thresholds: dict[str, float] | None = None,
        default_tau: float = 0.65,
        margin_delta: float = 0.05,
        negative_corpus: Sequence[str] = (),
        negative_top_m: int = 10,
        negative_gamma: float = 0.05,
        linear_head: LinearNonRequestHead | None = None,
        deadline_ms: float = 80.0,
    ):
        self._encoder = encoder
        self._domain_to_category = dict(domain_to_category or {})
        self._tau = dict(domain_thresholds or {})
        self._default_tau = float(default_tau)
        self._delta = float(margin_delta)
        self._neg_top_m = max(1, int(negative_top_m))
        self._gamma = float(negative_gamma)
        self._linear_head = linear_head
        self._deadline_ms = float(deadline_ms)

        self._domains: list[str] = sorted(domain_anchors.keys())
        self._anchor_vecs: dict[str, list[list[float]]] = {}
        for domain in self._domains:
            norm_texts = [english_normalize(t) for t in domain_anchors[domain] if t.strip()]
            self._anchor_vecs[domain] = [
                _l2_normalize(v) for v in self._encoder.encode(norm_texts)
            ] if norm_texts else []

        neg_norm = [english_normalize(t) for t in negative_corpus if t.strip()]
        self._neg_vecs: list[list[float]] = (
            [_l2_normalize(v) for v in self._encoder.encode(neg_norm)] if neg_norm else []
        )

    def evaluate(self, text: str) -> SemanticEvidence:
        started = time.perf_counter()
        try:
            # Single-pass encoding shared across domain probe, negative bank, and linear head.
            vector = _l2_normalize(self._encoder.encode([english_normalize(text)])[0])

            scored: list[tuple[float, str]] = []
            for domain in self._domains:
                vecs = self._anchor_vecs[domain]
                best = max((_dot(v, vector) for v in vecs), default=-1.0)
                scored.append((best, domain))
            scored.sort(key=lambda item: item[0], reverse=True)

            top1_conf, top1_domain = scored[0] if scored else (0.0, "")
            top2_conf = scored[1][0] if len(scored) > 1 else 0.0
            margin = top1_conf - top2_conf

            hit = (
                bool(top1_domain)
                and top1_conf >= self._tau.get(top1_domain, self._default_tau)
                and margin >= self._delta
            )

            neg_density: float | None = None
            if self._neg_vecs:
                neg_sims = sorted((_dot(v, vector) for v in self._neg_vecs), reverse=True)
                top_slice = neg_sims[: self._neg_top_m]
                neg_density = sum(top_slice) / len(top_slice)
                if hit and (top1_conf - neg_density) < self._gamma:
                    hit = False

            linear_passed = False
            non_req_prob: float | None = None
            if not hit and self._linear_head is not None:
                linear_passed, non_req_prob = self._linear_head.score(vector)

        except Exception:
            elapsed = (time.perf_counter() - started) * 1000.0
            return SemanticEvidence(degraded=True, probe_ms=elapsed)

        elapsed = (time.perf_counter() - started) * 1000.0
        return SemanticEvidence(
            domain=top1_domain,
            category=self._domain_to_category.get(top1_domain, top1_domain),
            confidence=top1_conf,
            runner_up=top2_conf,
            margin=margin,
            negative_density=neg_density,
            hit=hit,
            non_request_prob=non_req_prob,
            linear_gate_passed=linear_passed,
            degraded=elapsed > self._deadline_ms,
            probe_ms=elapsed,
        )
