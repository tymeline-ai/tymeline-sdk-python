"""Typed errors for the Tymeline SDK.

Every error raised by the client is a :class:`TymelineError` carrying the
HTTP ``status`` (or ``None`` for transport failures), the server ``code``,
a human-readable ``message`` and the server ``request_id`` when one was
returned. Server error bodies have the shape ``{code, message, request_id}``;
non-JSON bodies are tolerated and surfaced as the message.
"""
from __future__ import annotations

import json


class TymelineError(Exception):
    """Base class for all Tymeline SDK errors."""

    def __init__(self, message="Tymeline request failed", *, status=None,
                 code=None, request_id=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.request_id = request_id

    def __str__(self):
        parts = [str(self.message)]
        if self.status is not None:
            parts.append(f"status={self.status}")
        if self.code is not None:
            parts.append(f"code={self.code}")
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        return " ".join(parts)

    def to_dict(self):
        return {"status": self.status, "code": self.code,
                "message": self.message, "request_id": self.request_id,
                "error_type": type(self).__name__}


class TymelineAuthError(TymelineError):
    """401: missing or invalid API key."""


class TymelinePermissionError(TymelineError):
    """403: the key lacks the required scope or project access."""


class TymelineNotFoundError(TymelineError):
    """404: the requested record does not exist."""


class TymelineValidationError(TymelineError):
    """422 and other 4xx: the request was rejected as invalid."""


class TymelineHandoverValidationError(TymelineValidationError):
    """422 from the structured handover endpoint (the continuity contract): the handover
    payload was incomplete or referenced unknown records. Carries the
    server's ``missing_fields``, ``unknown_ids`` and ``invalid_fields``
    lists explicitly so callers can repair the payload."""

    def __init__(self, message="invalid handover", *, status=422, code=None,
                 request_id=None, missing_fields=(), unknown_ids=(),
                 invalid_fields=()):
        super().__init__(message, status=status, code=code,
                         request_id=request_id)
        self.missing_fields = list(missing_fields or ())
        self.unknown_ids = list(unknown_ids or ())
        self.invalid_fields = list(invalid_fields or ())

    def to_dict(self):
        d = super().to_dict()
        d["missing_fields"] = self.missing_fields
        d["unknown_ids"] = self.unknown_ids
        d["invalid_fields"] = self.invalid_fields
        return d


class TymelineRateLimitError(TymelineError):
    """429: rate limited. ``reset`` is the epoch-second reset time when the
    server sent a ``RateLimit-Reset`` header; ``retry_after`` mirrors a
    numeric ``Retry-After`` header when present."""

    def __init__(self, message="rate limit exceeded", *, status=429, code=None,
                 request_id=None, reset=None, retry_after=None):
        super().__init__(message, status=status, code=code, request_id=request_id)
        self.reset = reset
        self.retry_after = retry_after

    def to_dict(self):
        d = super().to_dict()
        d["reset"] = self.reset
        d["retry_after"] = self.retry_after
        return d


class TymelineServerError(TymelineError):
    """5xx: the server failed to handle the request."""


class TymelineNetworkError(TymelineError):
    """Transport failure after all retries, raised when the write could not
    be spooled (spool disabled or unavailable) or for reads while offline."""


class CaptureFiltered(TymelineError):
    """Capture-filter exclusion. Write methods return ``{"filtered": True}``
    instead of raising; this type exists for callers that prefer to detect
    filtering programmatically via the internal filter helpers."""

    def __init__(self, message="capture excluded by filter"):
        super().__init__(message, status=None, code="capture_filtered")


def _parse_reset(headers):
    reset = None
    retry_after = None
    if headers is not None:
        raw_reset = headers.get("RateLimit-Reset") or headers.get("ratelimit-reset")
        if raw_reset is not None:
            try:
                reset = int(float(raw_reset))
            except (TypeError, ValueError):
                reset = None
        raw_retry = headers.get("Retry-After") or headers.get("retry-after")
        if raw_retry is not None:
            try:
                retry_after = float(raw_retry)
            except (TypeError, ValueError):
                retry_after = None
    return reset, retry_after


def error_from_response(status, headers=None, body_text=""):
    """Build the typed error for an HTTP error response.

    Parses ``{code, message, request_id}`` JSON bodies; tolerates non-JSON
    bodies by using a trimmed excerpt as the message.
    """
    code = None
    message = None
    request_id = None
    parsed = None
    if body_text:
        try:
            parsed = json.loads(body_text)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            # Tymeline bodies use {code, message, request_id}; OAuth
            # token-endpoint failures use RFC 6749 {error,
            # error_description}. Accept both shapes.
            code = parsed.get("code") or parsed.get("error")
            message = (parsed.get("message")
                       or parsed.get("error_description")
                       or parsed.get("detail")
                       or parsed.get("error"))
            request_id = parsed.get("request_id")
        if message is None and parsed is None:
            message = body_text.strip()[:300] or None
    if request_id is None and headers is not None:
        request_id = headers.get("X-Request-Id") or headers.get("x-request-id")
    if not message:
        message = f"HTTP {status}"
    if code is None:
        code = status

    if status == 422 and isinstance(parsed, dict) and (
            "missing_fields" in parsed or "unknown_ids" in parsed
            or "invalid_fields" in parsed):
        return TymelineHandoverValidationError(
            message, status=status, code=code, request_id=request_id,
            missing_fields=parsed.get("missing_fields") or (),
            unknown_ids=parsed.get("unknown_ids") or (),
            invalid_fields=parsed.get("invalid_fields") or ())
    if status == 401:
        cls = TymelineAuthError
    elif status == 403:
        cls = TymelinePermissionError
    elif status == 404:
        cls = TymelineNotFoundError
    elif status == 429:
        reset, retry_after = _parse_reset(headers)
        return TymelineRateLimitError(message, status=status, code=code,
                                      request_id=request_id, reset=reset,
                                      retry_after=retry_after)
    elif 400 <= status < 500:
        cls = TymelineValidationError
    elif status >= 500:
        cls = TymelineServerError
    else:
        cls = TymelineError
    return cls(message, status=status, code=code, request_id=request_id)


def error_from_transport(exc):
    """Wrap an httpx transport exception as a :class:`TymelineNetworkError`."""
    return TymelineNetworkError(
        f"network error: {exc.__class__.__name__}: {exc}",
        status=None, code="network_error")
