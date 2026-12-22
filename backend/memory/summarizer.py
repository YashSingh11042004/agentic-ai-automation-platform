"""Extractive summarizer: selects the most representative sentences from a text.

Scoring is classic term-frequency salience with two adjustments:

* a sentence's raw score is the sum of normalized document frequencies of its
  distinct terms, divided by the square root of its length so long sentences
  do not win just by containing more words;
* earlier sentences get a position boost, since leads tend to state the topic.

Sentences that contain fewer than ``min_tokens`` content words are demoted, not
removed, so very short texts still produce output. Duplicate sentences (case
and whitespace insensitive) are dropped before scoring. The selected sentences
are returned in their original order.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

from memory.store import tokenize

logger = logging.getLogger(__name__)

STYLES = ("paragraph", "bullets")
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_SHORT_SENTENCE_PENALTY = 0.1


@dataclass(frozen=True, slots=True)
class Summary:
    """Selected sentences, their positions in the de-duplicated sentence list, and scores."""

    sentences: tuple[str, ...]
    indices: tuple[int, ...]
    scores: tuple[float, ...]

    def render(self, style: str = "paragraph") -> str:
        """Join the sentences as a paragraph or as a markdown-style bullet list."""
        if style not in STYLES:
            raise ValueError(f"style must be one of {', '.join(STYLES)}")
        if style == "bullets":
            return "\n".join(f"- {sentence}" for sentence in self.sentences)
        return " ".join(self.sentences)


class ExtractiveSummarizer:
    """Pick the top-k sentences of a text by salience.

    Args:
        position_weight: Strength of the earlier-is-better boost. ``0`` disables it.
        min_tokens: Sentences with fewer content words than this are demoted.
    """

    def __init__(self, *, position_weight: float = 0.25, min_tokens: int = 3) -> None:
        if isinstance(position_weight, bool) or not isinstance(position_weight, (int, float)):
            raise ValueError("position_weight must be a number")
        if not math.isfinite(position_weight) or position_weight < 0:
            raise ValueError("position_weight must be finite and non-negative")
        if isinstance(min_tokens, bool) or not isinstance(min_tokens, int) or min_tokens < 1:
            raise ValueError("min_tokens must be a positive integer")
        self._position_weight = float(position_weight)
        self._min_tokens = min_tokens

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """Split on sentence-ending punctuation and line breaks, dropping empty pieces."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [piece.strip() for piece in _SPLIT_RE.split(text) if piece and piece.strip()]

    def score_sentences(self, sentences: list[str]) -> list[float]:
        """Score each sentence; the result aligns with the input list."""
        if not sentences:
            return []
        tokenized = [tokenize(sentence) for sentence in sentences]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(set(tokens))
        max_frequency = max(document_frequency.values(), default=1)
        last = max(1, len(sentences) - 1)

        scores: list[float] = []
        for position, tokens in enumerate(tokenized):
            if not tokens:
                scores.append(0.0)
                continue
            salience = sum(document_frequency[term] / max_frequency for term in set(tokens))
            density = salience / math.sqrt(len(tokens))
            boost = 1.0 + self._position_weight * (1.0 - position / last)
            score = density * boost
            if len(tokens) < self._min_tokens:
                score *= _SHORT_SENTENCE_PENALTY
            scores.append(score)
        return scores

    def summarize(self, text: str, *, max_sentences: int = 3) -> Summary:
        """Return up to ``max_sentences`` sentences from ``text`` in original order.

        Empty or whitespace-only text yields an empty summary. Asking for more
        sentences than exist returns all of them.
        """
        if isinstance(max_sentences, bool) or not isinstance(max_sentences, int) or max_sentences < 1:
            raise ValueError("max_sentences must be a positive integer")
        unique = self._unique_sentences(self.split_sentences(text))
        if not unique:
            return Summary(sentences=(), indices=(), scores=())
        scores = self.score_sentences(unique)
        ranked = sorted(range(len(unique)), key=lambda index: (-scores[index], index))
        chosen = sorted(ranked[:max_sentences])
        logger.debug("summarized %d sentences down to %d", len(unique), len(chosen))
        return Summary(
            sentences=tuple(unique[index] for index in chosen),
            indices=tuple(chosen),
            scores=tuple(round(scores[index], 6) for index in chosen),
        )

    @staticmethod
    def _unique_sentences(sentences: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for sentence in sentences:
            key = " ".join(sentence.lower().split())
            if key in seen:
                continue
            seen.add(key)
            unique.append(sentence)
        return unique
