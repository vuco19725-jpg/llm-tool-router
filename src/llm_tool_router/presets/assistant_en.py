"""General-purpose English lexical filter (suppression + closed-class chitchat)."""

from __future__ import annotations

import re

from llm_tool_router.models import RouteMode
from llm_tool_router.normalize import english_normalize

_EN_SUPPRESSION = re.compile(
    r"\b(dont|do not|never|stop trying to|what if|if i|already|yesterday|"
    r"just kidding|just testing|pretend|hypothetically)\b",
    re.IGNORECASE,
)

_EN_KNOWLEDGE_OR_CAPABILITY = re.compile(
    r"^(how does|what is the principle|explain how|why does|can you actually|"
    r"do you know how to|are you able to)\b",
    re.IGNORECASE,
)

_EN_CHITCHAT_ATOM = (
    r"(?:hi|hello|hey|good morning|good afternoon|good evening|good night|"
    r"ok|okay|alright|sure|thanks|thank you|thx|got it|nice|cool|awesome|"
    r"haha|lol|wow|really|yes|no|nope|yep|how are you|whats up|who are you|"
    r"tell me a joke|tell me a story)"
)

# Closed-class chitchat (full-utterance match of 1-2 closed tokens; domain verbs
# are protected so "ok now play music" will NEVER falsely match chitchat).
_EN_CHITCHAT_EXACT = re.compile(
    rf"^{_EN_CHITCHAT_ATOM}(?:[,!?. ]+{_EN_CHITCHAT_ATOM})?[!?. ]*$",
    re.IGNORECASE,
)


def open_set_english_lexical_filter(text: str) -> tuple[RouteMode | None, str | None]:
    """Fast, constructive lexical filter for English-dominant utterances.

    Returns `(RouteMode.DIRECT, reason)` only when constructive evidence guarantees
    the utterance is non-executable; returns `(None, None)` to pass through to the
    optional semantic layer or asymmetric-safe `PLANNER` fallback.
    """
    norm = english_normalize(text)
    if not norm:
        return None, None
    if _EN_SUPPRESSION.search(norm):
        return RouteMode.DIRECT, "en_lexical_suppression"
    if _EN_KNOWLEDGE_OR_CAPABILITY.search(norm):
        return RouteMode.DIRECT, "en_lexical_knowledge_or_capability"
    if _EN_CHITCHAT_EXACT.match(norm):
        return RouteMode.DIRECT, "en_lexical_chitchat"
    return None, None
