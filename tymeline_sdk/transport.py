"""Chat transport abstraction + optional OpenRouter implementation.

Phase 0 of the OpenRouter integration plan. Product code talks to the
:class:`ChatTransport` interface — ``chat(model, messages, options)`` —
never to a provider's specifics, so OpenRouter can be swapped for a
direct-provider or local transport (or dropped) without touching callers.
The Tymeline core and memory vault do not depend on this module: it is an
optional, user-funded inference connection.

OpenRouter specifics baked in from the first request:

- **Attribution on every request** — ``HTTP-Referer`` and
  ``X-OpenRouter-Title`` identify Tymeline so usage builds the public app
  listing and rankings position.
- **Private routing profile only** (the launch default; no Balanced
  opt-in yet): ``zdr: true`` (zero-data-retention endpoints only),
  ``data_collection: "deny"``, and — when the caller supplies a provider
  allowlist — routing restricted to those providers with fallbacks
  confined to the same pool. Logging / data-use opt-ins are never sent.
  These constraints cannot be weakened through :class:`ChatOptions`.
- **Auto Router by default** — ``openrouter/auto`` unless the caller pins
  a model slug, so users never face a model picker on day one.

Key handling: the user pastes their own OpenRouter API key; it is held in
memory only, sent only to OpenRouter's API as the ``Authorization``
header, never logged, and never written to memory files or disk. The SDK
has no general secrets-at-rest mechanism yet (only the offline spool's
optional encryption), so persisting the key encrypted is a documented
gap for Phase 1 (OAuth PKCE "Connect OpenRouter"); until then callers
own key storage. ``repr`` never shows the key.

Failure behaviour: HTTP and transport failures raise the SDK's typed
errors and touch nothing else — the vault is never at risk from an
inference outage. Request/response bodies are never logged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import httpx

from .errors import TymelineError, error_from_response, error_from_transport

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/auto"
ATTRIBUTION_REFERER = "https://www.tymelineai.com"
ATTRIBUTION_TITLE = "Tymeline"
ATTRIBUTION_CATEGORIES = "personal-agent,cli-agent"


@dataclass(frozen=True)
class ChatOptions:
    """Per-request options. Deliberately carries no routing/privacy
    switches: the Private profile constraints are not caller-weakening."""

    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    #: Fallback model slugs, tried in order if the primary fails.
    #: Failed/fallback attempts are not billed by OpenRouter.
    fallback_models: Sequence[str] = ()
    #: Price caps (USD per million tokens) for cheap-tier work such as
    #: memory-maintenance jobs; sent as provider.max_price. Caps only
    #: ever tighten routing — they cannot weaken the Private profile.
    max_price_prompt: Optional[float] = None
    max_price_completion: Optional[float] = None
    #: Structured output: an OpenAI-style response_format dict (e.g.
    #: {"type": "json_schema", ...}). Pair with require_parameters so
    #: only endpoints honouring it are routed to.
    response_format: Optional[dict] = None
    require_parameters: bool = False


@dataclass(frozen=True)
class ChatResult:
    """One chat completion. ``raw`` is the provider response dict exactly
    as received, so unknown fields stay available to callers."""

    content: str
    model: str
    usage: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


class ChatTransport(Protocol):
    """The one internal inference interface. Implementations: OpenRouter
    (here), direct provider and local (later phases)."""

    def chat(self, model: Optional[str], messages: Sequence[dict],
             options: Optional[ChatOptions] = None) -> ChatResult:
        """Send ``messages`` (OpenAI-style ``{"role", "content"}`` dicts)
        to ``model`` (``None`` = the transport's default) and return the
        completion. Raises :class:`TymelineError` subclasses on failure."""
        ...


class OpenRouterTransport:
    """OpenRouter behind :class:`ChatTransport`, user-funded via the
    user's own pasted API key (Phase 0; OAuth PKCE arrives in Phase 1).

    ``provider_allowlist`` optionally restricts routing to named
    OpenRouter providers, on top of the always-on ZDR / data-collection
    constraints. Pass ``http_client`` to inject a configured
    ``httpx.Client`` (tests use ``httpx.MockTransport``); otherwise one
    is created per call against ``base_url``.
    """

    def __init__(self, api_key: str, *, http_client=None,
                 base_url: str = OPENROUTER_BASE_URL,
                 provider_allowlist: Optional[Sequence[str]] = None,
                 timeout: float = 60.0):
        if not api_key or not str(api_key).strip():
            raise ValueError("an OpenRouter API key is required")
        self._api_key = str(api_key)
        self._http_client = http_client
        self._base_url = str(base_url).rstrip("/")
        self._provider_allowlist = tuple(provider_allowlist or ())
        self._timeout = timeout

    def __repr__(self):
        return (f"OpenRouterTransport(base_url={self._base_url!r}, "
                f"provider_allowlist={self._provider_allowlist!r}, "
                f"api_key=<redacted>)")

    # -- request construction -------------------------------------------

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": ATTRIBUTION_REFERER,
            "X-OpenRouter-Title": ATTRIBUTION_TITLE,
            "X-OpenRouter-Categories": ATTRIBUTION_CATEGORIES,
        }

    def _provider_constraints(self, options=None) -> dict:
        """The Private routing profile. Always applied, never optional.
        Options may only add caps (max_price / require_parameters)."""
        provider = {"zdr": True, "data_collection": "deny"}
        if options is not None:
            max_price = {}
            if options.max_price_prompt is not None:
                max_price["prompt"] = options.max_price_prompt
            if options.max_price_completion is not None:
                max_price["completion"] = options.max_price_completion
            if max_price:
                provider["max_price"] = max_price
            if options.require_parameters:
                provider["require_parameters"] = True
        if self._provider_allowlist:
            provider["only"] = list(self._provider_allowlist)
            # Fallbacks stay inside the allowlisted ZDR pool.
            provider["allow_fallbacks"] = False
        return provider

    def _body(self, model, messages, options) -> dict:
        body = {
            "model": model or DEFAULT_MODEL,
            "messages": list(messages),
            "provider": self._provider_constraints(options),
        }
        if options is not None:
            if options.fallback_models:
                body["models"] = [body["model"],
                                  *options.fallback_models]
            if options.temperature is not None:
                body["temperature"] = options.temperature
            if options.max_tokens is not None:
                body["max_tokens"] = options.max_tokens
            if options.response_format is not None:
                body["response_format"] = options.response_format
        return body

    # -- ChatTransport ---------------------------------------------------

    def chat(self, model=None, messages=(), options=None) -> ChatResult:
        if not messages:
            raise ValueError("at least one message is required")
        body = self._body(model, messages, options)
        url = f"{self._base_url}/chat/completions"
        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    url, json=body, headers=self._headers())
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(
                        url, json=body, headers=self._headers())
        except httpx.HTTPError as exc:
            raise error_from_transport(exc) from exc
        if response.status_code >= 400:
            raise _error_from_openrouter_response(response)
        return _parse_completion(response)


def _error_from_openrouter_response(response) -> TymelineError:
    """Typed error for an OpenRouter failure. OpenRouter wraps errors as
    ``{"error": {"message": ..., "code": ...}}``; normalise that into the
    SDK's ``{code, message}`` shape. The API key is never part of it."""
    import json

    body_text = response.text or ""
    try:
        parsed = json.loads(body_text)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        err = parsed["error"]
        body_text = json.dumps({
            "code": err.get("code", response.status_code),
            "message": err.get("message") or f"HTTP {response.status_code}",
        })
    return error_from_response(response.status_code, response.headers,
                               body_text)


def _parse_completion(response) -> ChatResult:
    try:
        data = response.json()
    except ValueError as exc:
        raise TymelineError("OpenRouter returned a non-JSON response",
                            status=response.status_code,
                            code="invalid_response") from exc
    choices = data.get("choices") or []
    content = ""
    if choices:
        content = (choices[0].get("message") or {}).get("content") or ""
    return ChatResult(content=content,
                      model=data.get("model") or "",
                      usage=data.get("usage") or {},
                      raw=data)
