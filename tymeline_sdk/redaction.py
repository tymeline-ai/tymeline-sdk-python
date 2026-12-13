"""Secret redaction for captured content.

Redaction runs before anything leaves the process and before anything is
written to the offline spool, so secret-shaped strings are never sent to
the server and never persisted locally. The pattern set is a superset of
the Phase 1 prototype SDK patterns.
"""
from __future__ import annotations

import re

REDACTED = "[REDACTED: secret-shaped content not captured]"

SECRET_PATTERNS = [
    # PEM private key blocks (any key type).
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    # Anthropic keys (before the generic sk- pattern for clarity).
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    # OpenAI-style keys.
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    # Tymeline keys.
    re.compile(r"\btym_[A-Za-z0-9_-]{16,}\b"),
    # AWS access key ids.
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # GitHub tokens: classic PATs and fine-grained PATs.
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    # GitLab personal access tokens.
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b"),
    # Slack tokens.
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # Google API keys.
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    # JWTs.
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"),
    # Bearer tokens.
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    # password/secret/api-key style assignments.
    re.compile(r"(?i)\b(password|passwd|pwd|secret|client[_-]?secret|api[_-]?key|"
               r"access[_-]?token|auth[_-]?token|refresh[_-]?token|private[_-]?key)\s*[:=]\s*\S+"),
]


def redact_secrets(text: str) -> str:
    """Replace every secret-shaped substring in ``text`` with REDACTED."""
    if text is None:
        return text
    if not isinstance(text, str):
        text = str(text)
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def redact_value(value):
    """Redact a single section value (coerced to text, as in the prototype)."""
    return redact_secrets("" if value is None else str(value))
