"""Small, dependency-free text utilities that agents can call as tools.

Counting and readability use simple, documented heuristics rather than a
linguistic model, so results are predictable. Each function validates its
arguments and raises ``TypeError`` or ``ValueError`` with a message that names
the problem.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019-][^\W_]+)*")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_NON_LETTER_RE = re.compile(r"[^a-z]")
_SLUG_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_SLUG_SEPARATOR_RE = re.compile(r"^[-_.]{1,3}$")
_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")


def _require_text(value: object, name: str = "text") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def word_count(text: str) -> int:
    """Number of words. Hyphenated words and contractions count once."""
    return len(_WORD_RE.findall(_require_text(text)))


def sentence_count(text: str) -> int:
    """Number of sentences, split on ``.``, ``!``, ``?`` followed by whitespace, and line breaks."""
    pieces = _SENTENCE_BREAK_RE.split(_require_text(text).strip())
    return sum(1 for piece in pieces if re.search(r"[^\W_]", piece))


def count_syllables(word: str) -> int:
    """Estimate syllables by counting vowel groups, discounting a silent final ``e``.

    Words with no letters return 0; every other word has at least one syllable.
    """
    letters = _NON_LETTER_RE.sub("", _require_text(word, "word").lower())
    if not letters:
        return 0
    groups = len(_VOWEL_GROUP_RE.findall(letters))
    if letters.endswith("e") and not letters.endswith(("le", "ee")) and groups > 1:
        groups -= 1
    return max(1, groups)


def flesch_reading_ease(text: str) -> float:
    """Flesch Reading Ease score (higher is easier), rounded to two decimals.

    Raises:
        ValueError: If the text contains no words, since the score is undefined.
    """
    body = _require_text(text)
    words = _WORD_RE.findall(body)
    if not words:
        raise ValueError("cannot score readability of text with no words")
    sentences = max(1, sentence_count(body))
    syllables = sum(count_syllables(word) for word in words)
    score = 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syllables / len(words))
    return round(score, 2)


def slugify(
    text: str,
    *,
    max_length: int = 80,
    separator: str = "-",
    default: str = "item",
) -> str:
    """Convert text to a lowercase ASCII slug.

    Accents are folded (``"Café déjà vu"`` becomes ``"cafe-deja-vu"``). Runs of
    other characters collapse to one separator. When the slug is too long it
    is cut at the last separator that fits, so words are not split. If nothing
    usable remains, ``default`` is returned.
    """
    raw = _require_text(text)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if not isinstance(separator, str) or not _SLUG_SEPARATOR_RE.match(separator):
        raise ValueError("separator must be 1 to 3 characters from '-', '_' or '.'")
    folded = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii").lower()
    slug = separator.join(_SLUG_TOKEN_RE.findall(folded))
    if len(slug) > max_length:
        head = slug[:max_length]
        if not slug[max_length:].startswith(separator):
            cut = head.rfind(separator)
            if cut > 0:
                head = head[:cut]
        slug = head.rstrip(separator)
    return slug or default


def unified_diff(
    old: str,
    new: str,
    *,
    from_name: str = "a",
    to_name: str = "b",
    context: int = 3,
) -> str:
    """Unified diff of two texts, line by line. Returns ``""`` when they are identical."""
    old_lines = _require_text(old, "old").splitlines()
    new_lines = _require_text(new, "new").splitlines()
    if isinstance(context, bool) or not isinstance(context, int) or context < 0:
        raise ValueError("context must be a non-negative integer")
    diff = list(
        difflib.unified_diff(old_lines, new_lines, fromfile=from_name, tofile=to_name, n=context, lineterm="")
    )
    if not diff:
        return ""
    return "\n".join(diff) + "\n"


def redact_emails(text: str, *, replacement: str = "[REDACTED_EMAIL]") -> tuple[str, int]:
    """Replace email addresses with ``replacement``. Returns ``(redacted_text, count)``."""
    body = _require_text(text)
    if not isinstance(replacement, str):
        raise TypeError("replacement must be a string")
    redacted, count = _EMAIL_RE.subn(replacement, body)
    return redacted, count


def truncate_words(text: str, max_words: int, *, ellipsis: str = "...") -> str:
    """Keep the first ``max_words`` words, appending ``ellipsis`` only when something was cut."""
    body = _require_text(text)
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words < 1:
        raise ValueError("max_words must be a positive integer")
    words = body.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + ellipsis


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces and tabs, trim each line, and drop blank lines at the ends."""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in _require_text(text).splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)
