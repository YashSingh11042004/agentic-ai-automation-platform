"""Notification templates rendered as plain text or Slack-style block dictionaries.

Templates use ``{name}`` placeholders. Substitution is deliberately narrow:

* Placeholder names must be identifiers. Anything else between braces, such as
  ``{0}``, ``{user.name}``, ``{x!r}`` or ``{x:>10}``, is rejected when the template
  is created, so no attribute or format-spec access can happen at render time.
* ``{{`` and ``}}`` produce literal braces.
* Rendering fails when a placeholder has no value, and also when a supplied value
  is not used by the template, because that usually means a typo.
* Values are inserted in one pass and are never re-scanned, so a value containing
  ``{other}`` stays literal.
* Values are stripped of control characters and truncated to a maximum length.
* Slack section text escapes ``&``, ``<`` and ``>`` in values, so user input cannot
  inject links or mentions.
"""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

SLACK_HEADER_LIMIT = 150
SLACK_SECTION_LIMIT = 3000
DEFAULT_MAX_VALUE_LENGTH = 500
_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_TOKEN_RE = re.compile(r"\{\{|\}\}|\{(" + _IDENTIFIER + r")\}|([{}])")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ELLIPSIS = "..."


class TemplateError(ValueError):
    """Raised for malformed templates, missing values or unexpected values."""


@dataclass(frozen=True)
class _Token:
    is_field: bool
    text: str


def _tokenize(template: str) -> tuple[_Token, ...]:
    tokens: list[_Token] = []
    position = 0
    for match in _TOKEN_RE.finditer(template):
        if match.start() > position:
            tokens.append(_Token(False, template[position:match.start()]))
        literal = match.group(0)
        if literal == "{{":
            tokens.append(_Token(False, "{"))
        elif literal == "}}":
            tokens.append(_Token(False, "}"))
        elif match.group(1) is not None:
            tokens.append(_Token(True, match.group(1)))
        else:
            raise TemplateError(
                f"malformed placeholder at offset {match.start()}: stray {match.group(2)!r} "
                "(use a plain {name} placeholder, or {{ and }} for literal braces)"
            )
        position = match.end()
    if position < len(template):
        tokens.append(_Token(False, template[position:]))
    return tuple(tokens)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(_ELLIPSIS))] + _ELLIPSIS


def escape_slack(text: str) -> str:
    """Escape the three characters that Slack mrkdwn treats as control syntax."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _render_value(name: str, value: Any, max_length: int) -> str:
    if value is None:
        text = ""
    elif isinstance(value, (str, int, float, bool)):
        text = str(value)
    else:
        raise TemplateError(
            f"value for {name!r} must be a str, number, bool or None, got {type(value).__name__}"
        )
    cleaned = _CONTROL_RE.sub(" ", text)
    return _truncate(cleaned, max_length)


@dataclass(frozen=True)
class MessageTemplate:
    """A single text template with validated placeholders."""

    name: str
    body: str
    max_value_length: int = DEFAULT_MAX_VALUE_LENGTH

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TemplateError("template name must be a non-empty string")
        if not isinstance(self.body, str):
            raise TemplateError(f"template {self.name!r} body must be a string")
        if isinstance(self.max_value_length, bool) or not isinstance(self.max_value_length, int) or self.max_value_length < 4:
            raise TemplateError("max_value_length must be an integer of at least 4")
        _tokenize(self.body)

    @property
    def placeholders(self) -> tuple[str, ...]:
        """Distinct placeholder names in order of first appearance."""
        seen: dict[str, None] = {}
        for token in _tokenize(self.body):
            if token.is_field:
                seen.setdefault(token.text, None)
        return tuple(seen)

    def render(
        self,
        values: Mapping[str, Any],
        *,
        escape: Callable[[str], str] | None = None,
        allow_extra: bool = False,
    ) -> str:
        """Substitute values into the template.

        Raises :class:`TemplateError` when a placeholder is missing, when a value
        key is not used by the template (unless ``allow_extra`` is True), or when a
        value has an unsupported type.
        """
        if not isinstance(values, Mapping):
            raise TemplateError("values must be a mapping")
        for key in values:
            if not isinstance(key, str):
                raise TemplateError(f"value keys must be strings, got {type(key).__name__}")
        needed = self.placeholders
        missing = [name for name in needed if name not in values]
        if missing:
            raise TemplateError(f"template {self.name!r} is missing value(s) for: {', '.join(missing)}")
        if not allow_extra:
            unused = sorted(key for key in values if key not in needed)
            if unused:
                raise TemplateError(f"template {self.name!r} received unknown key(s): {', '.join(unused)}")
        pieces: list[str] = []
        for token in _tokenize(self.body):
            if not token.is_field:
                pieces.append(token.text)
                continue
            rendered = _render_value(token.text, values[token.text], self.max_value_length)
            pieces.append(escape(rendered) if escape is not None else rendered)
        return "".join(pieces)


class NotificationTemplate:
    """A titled message with a plain-text body and an optional fallback line.

    :meth:`render_text` produces ``title`` and ``body`` separated by a newline.
    :meth:`render_slack` produces a dictionary with a ``text`` fallback and two
    blocks: a ``header`` (plain text, limited to 150 characters) and a ``section``
    (mrkdwn, limited to 3000 characters, with values escaped).
    """

    def __init__(
        self,
        name: str,
        title: str,
        body: str,
        *,
        max_value_length: int = DEFAULT_MAX_VALUE_LENGTH,
    ) -> None:
        self.name = name
        self.title = MessageTemplate(f"{name}.title", title, max_value_length)
        self.body = MessageTemplate(f"{name}.body", body, max_value_length)

    @property
    def placeholders(self) -> tuple[str, ...]:
        """Placeholders used by the title or the body."""
        merged: dict[str, None] = {}
        for name in (*self.title.placeholders, *self.body.placeholders):
            merged.setdefault(name, None)
        return tuple(merged)

    def _render_parts(self, values: Mapping[str, Any]) -> tuple[str, str]:
        # Both parts share one value set, so validate against the union of placeholders.
        title_names = set(self.title.placeholders)
        body_names = set(self.body.placeholders)
        title_values = {key: values[key] for key in title_names if key in values}
        body_values = {key: values[key] for key in body_names if key in values}
        missing = sorted(set(self.placeholders) - set(values))
        if missing:
            raise TemplateError(f"notification {self.name!r} is missing value(s) for: {', '.join(missing)}")
        unused = sorted(set(values) - set(self.placeholders))
        if unused:
            raise TemplateError(f"notification {self.name!r} received unknown key(s): {', '.join(unused)}")
        title = self.title.render(title_values, allow_extra=True)
        body = self.body.render(body_values, allow_extra=True)
        return title, body

    def render_text(self, values: Mapping[str, Any]) -> str:
        """Plain-text message: title, newline, body."""
        title, body = self._render_parts(values)
        return f"{title}\n{body}"

    def render_slack(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Slack message payload with a fallback ``text`` and header/section blocks."""
        title, body = self._render_parts(values)
        escaped_body = self.body.render(
            {key: values[key] for key in self.body.placeholders},
            escape=escape_slack,
            allow_extra=True,
        )
        header = _truncate(title, SLACK_HEADER_LIMIT)
        section = _truncate(escaped_body, SLACK_SECTION_LIMIT)
        return {
            "text": f"{title}\n{body}",
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": header, "emoji": False}},
                {"type": "section", "text": {"type": "mrkdwn", "text": section}},
            ],
        }


class TemplateRegistry:
    """Named notification templates that can be looked up and rendered by name."""

    def __init__(self) -> None:
        self._templates: dict[str, NotificationTemplate] = {}

    def register(self, template: NotificationTemplate) -> None:
        """Add a template. Re-registering a name is an error."""
        if template.name in self._templates:
            raise TemplateError(f"template {template.name!r} is already registered")
        self._templates[template.name] = template

    def get(self, name: str) -> NotificationTemplate:
        """Return the template registered under ``name``."""
        if name not in self._templates:
            raise TemplateError(f"no template named {name!r}")
        return self._templates[name]

    def names(self) -> list[str]:
        """Registered template names, sorted."""
        return sorted(self._templates)

    def render_text(self, name: str, values: Mapping[str, Any]) -> str:
        """Render a registered template as plain text."""
        return self.get(name).render_text(values)

    def render_slack(self, name: str, values: Mapping[str, Any]) -> dict[str, Any]:
        """Render a registered template as a Slack payload."""
        return self.get(name).render_slack(values)
