"""Built-in general-purpose presets for bilingual voice & agent assistants."""

from llm_tool_router.presets.assistant_en import open_set_english_lexical_filter
from llm_tool_router.presets.assistant_zh import build_bilingual_assistant_router

__all__ = [
    "build_bilingual_assistant_router",
    "open_set_english_lexical_filter",
]
