"""Text normalization utilities for deterministic lexical & semantic matching."""

from __future__ import annotations

import re
import unicodedata

_PUNCT_TO_SPACE = re.compile(r"[^\w\s\u4e00-\u9fff]+", re.UNICODE)
_MULTI_SPACE = re.compile(r"\s+")


class TextNormalizer:
    """NFKC + casefold + apostrophe stripping + punctuation-to-space normalization."""

    def normalize(self, text: str) -> str:
        if not text:
            return ""
        folded = unicodedata.normalize("NFKC", text).casefold()
        folded = folded.replace("'", "").replace("\u2019", "")
        cleaned = _PUNCT_TO_SPACE.sub(" ", folded)
        return _MULTI_SPACE.sub(" ", cleaned).strip()


def english_normalize(text: str) -> str:
    """Casefold + apostrophe stripping so ASR drops (`dont`/`cant`) match cleanly."""
    if not text:
        return ""
    return text.casefold().replace("'", "").replace("\u2019", "").strip()
