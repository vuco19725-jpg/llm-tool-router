"""Zero-dependency bilingual Okapi BM25 index for cold-start routing from tool schemas.

Used by ``RouterBuilder.from_tools()`` so developers can plug in any OpenAI / MCP
``tools`` list in 30 seconds without writing regexes first — while still keeping
all deterministic suppression gates, clause recovery, and execution frames active.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from llm_tool_router.normalize import TextNormalizer

_WORD_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")
_EN_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "at",
        "by",
        "from",
        "and",
        "or",
        "it",
        "this",
        "that",
        "my",
        "your",
        "me",
        "you",
        "i",
        "we",
        "can",
        "please",
        "could",
        "would",
    }
)


def tokenize_bilingual(text: str, normalizer: TextNormalizer | None = None) -> list[str]:
    """Tokenize English words and Chinese unigrams + bigrams (zero external deps)."""
    norm = (normalizer or TextNormalizer()).normalize(text)
    tokens: list[str] = []
    for chunk in _WORD_RE.findall(norm):
        if chunk.isascii():
            if len(chunk) >= 2 and chunk not in _EN_STOPWORDS:
                tokens.append(chunk)
        else:
            # Emit CJK bigrams + unigrams so short Chinese queries match cleanly.
            chars = list(chunk)
            tokens.extend(chars)
            for idx in range(len(chars) - 1):
                tokens.append(chars[idx] + chars[idx + 1])
    return tokens


class ToolBM25Index:
    """Lightweight Okapi BM25 scorer over OpenAI / MCP tool definitions."""

    def __init__(
        self,
        tool_schemas: Sequence[Mapping[str, Any]],
        *,
        tool_to_category: Mapping[str, str] | None = None,
        extra_keywords: Mapping[str, Sequence[str]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        threshold: float = 1.2,
    ):
        self._k1 = float(k1)
        self._b = float(b)
        self._threshold = float(threshold)
        self._normalizer = TextNormalizer()

        self._docs: list[tuple[str, str, Counter[str], int]] = []
        df: Counter[str] = Counter()

        for schema in tool_schemas:
            if "function" in schema and isinstance(schema["function"], Mapping):
                fn = schema["function"]
                name = str(fn.get("name", ""))
                desc = str(fn.get("description", ""))
                params = fn.get("parameters") or {}
            else:
                name = str(schema.get("name", ""))
                desc = str(schema.get("description", ""))
                params = schema.get("inputSchema") or {}
            if not name:
                continue

            cat = (tool_to_category or {}).get(name, name)
            prop_names = " ".join((params.get("properties") or {}).keys())
            extras = " ".join((extra_keywords or {}).get(name, ()))
            doc_text = f"{name.replace('_', ' ')} {desc} {prop_names} {extras}"
            toks = tokenize_bilingual(doc_text, self._normalizer)
            tf = Counter(toks)
            self._docs.append((name, cat, tf, len(toks)))
            for tok in tf:
                df[tok] += 1

        n_docs = max(1, len(self._docs))
        self._avgdl = sum(d[3] for d in self._docs) / n_docs if self._docs else 1.0
        self._idf: dict[str, float] = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def match_categories(self, text: str) -> frozenset[str]:
        """Return all tool categories whose BM25 score meets the threshold."""
        q_tokens = tokenize_bilingual(text, self._normalizer)
        if not q_tokens or not self._docs:
            return frozenset()

        hits: set[str] = set()
        for _name, cat, tf, dl in self._docs:
            score = 0.0
            for tok in set(q_tokens):
                freq = tf.get(tok, 0)
                if freq <= 0:
                    continue
                idf = self._idf.get(tok, 0.0)
                denom = freq + self._k1 * (1.0 - self._b + self._b * dl / max(1.0, self._avgdl))
                score += idf * (freq * (self._k1 + 1.0)) / denom
            if score >= self._threshold:
                hits.add(cat)
        return frozenset(hits)
