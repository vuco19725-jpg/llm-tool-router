"""Declarative lexical signal definitions and matching."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class SignalKind(str, Enum):
    ACTION = "action"
    SUPPRESSION = "suppression"
    VETO = "veto"
    EXEMPTION = "exemption"


@dataclass(frozen=True, slots=True)
class SignalSpec:
    """One named regex signal scanned against normalized user text."""

    name: str
    pattern: re.Pattern[str]
    kind: SignalKind = SignalKind.ACTION
    description: str = ""

    @classmethod
    def from_regex(
        cls,
        name: str,
        regex: str,
        *,
        kind: SignalKind = SignalKind.ACTION,
        flags: int = re.IGNORECASE,
        description: str = "",
    ) -> SignalSpec:
        return cls(
            name=name,
            pattern=re.compile(regex, flags),
            kind=kind,
            description=description,
        )


class SignalMatcher:
    """Matches a declarative registry of compiled lexical signals in microseconds."""

    def __init__(self, signals: Iterable[SignalSpec] = ()):
        self._signals: tuple[SignalSpec, ...] = tuple(signals)
        self._by_name: dict[str, SignalSpec] = {s.name: s for s in self._signals}

    @property
    def specs(self) -> tuple[SignalSpec, ...]:
        return self._signals

    def names_of_kind(self, kind: SignalKind) -> frozenset[str]:
        return frozenset(s.name for s in self._signals if s.kind is kind)

    def match(self, normalized_text: str) -> frozenset[str]:
        if not normalized_text:
            return frozenset()
        return frozenset(
            spec.name for spec in self._signals if spec.pattern.search(normalized_text)
        )
