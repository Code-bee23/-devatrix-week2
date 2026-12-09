"""Text normalization utilities preserving dates, fees, and university terms."""

from __future__ import annotations

import re

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Clean raw document text without altering dates, numbers, or terminology.

    Normalizes line endings, removes invisible control characters and extra
    inline whitespace, and collapses excessive blank lines.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)

    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()
