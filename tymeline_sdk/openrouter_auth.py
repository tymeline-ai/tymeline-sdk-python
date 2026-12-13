"""\"Connect OpenRouter\" — OAuth PKCE for user-funded inference (Phase 1).

Implements OpenRouter's documented PKCE flow
(https://openrouter.ai/docs/guides/overview/auth/oauth, checked
2026-12-10):

1. :func:`start_openrouter_connect` builds the ``https://openrouter.ai/auth``
   URL with ``code_challenge`` + ``code_challenge_method=S256`` and a
   ``callback_url`` (localhost on **any port** is supported), or omits
   ``callback_url`` for the headless copy-code flow (SSH/containers),
   where OpenRouter displays the code for the user to paste back.
   ``key_label`` prefills the created key's label; ``state`` is returned
   unchanged on the callback (not in headless mode, not on denial).
2. The user authorises in their own OpenRouter account — Tymeline never
   sees their password. OpenRouter redirects back with ``?code=``
   (single-use, expires after 10 minutes).
3. :func:`exchange_openrouter_code` POSTs ``{code, code_verifier,
   code_challenge_method}`` to ``https://openrouter.ai/api/v1/auth/keys``
   and receives a user-controlled API key (``{"key": ...}``), billed to
   the user's own credits.

Convenience flows: :func:`connect_openrouter_localhost` binds an
ephemeral localhost port and waits for the callback;
:func:`connect_openrouter_headless` prints the URL and reads the pasted
code. API-key paste remains the fallback — just construct
:class:`~tymeline_sdk.transport.OpenRouterTransport` with the pasted key.

Key handling: the obtained key is a secret that can spend the user's
credits. It is held in memory only, redacted in ``repr``, never logged
and never written to memory files. Persist it with
:mod:`tymeline_sdk.keystore` (OS keychain via the optional
``tymeline-sdk[keychain]`` extra; warned in-memory fallback otherwise).
Never persist it in browser storage.
"""
from __future__ import annotations

import secrets
import threading
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Optional
from urllib.parse import parse_qs, quote, urlencode, urlparse

import httpx

from .errors import TymelineError, error_from_transport
from .oauth import generate_pkce_pair
from .transport import (ATTRIBUTION_CATEGORIES, ATTRIBUTION_REFERER,
                        ATTRIBUTION_TITLE,
                        OPENROUTER_BASE_URL, OpenRouterTransport)

OPENROUTER_AUTH_URL = "https://openrouter.ai/auth"
DEFAULT_KEY_LABEL = "Tymeline"


@dataclass(frozen=True)
class OpenRouterConnectRequest:
    """Everything needed to start (and finish) a connect flow.

    Keep ``code_verifier`` (and ``state``) until the callback arrives;
    never put the verifier in a URL. ``callback_url`` is ``None`` in
    headless mode, where the user pastes the displayed code instead.
    """

    url: str
    code_verifier: str
    code_challenge: str
    state: Optional[str]
    callback_url: Optional[str]

    @property
    def headless(self) -> bool:
        return self.callback_url is None


@dataclass(frozen=True)
class OpenRouterConnection:
    """A connected user account: their API key, in memory only."""

    api_key: str = field(repr=False)
    raw: dict = field(default_factory=dict, repr=False)

    def __repr__(self):
        return "OpenRouterConnection(api_key=<redacted>)"

    def transport(self, **kwargs) -> OpenRouterTransport:
        """An :class:`OpenRouterTransport` on this user's key."""
        return OpenRouterTransport(self.api_key, **kwargs)


def start_openrouter_connect(callback_url: Optional[str] = None, *,
                             key_label: Optional[str] = DEFAULT_KEY_LABEL,
                             state: Optional[str] = None,
                             auth_url: str = OPENROUTER_AUTH_URL
                             ) -> OpenRouterConnectRequest:
    """Start a connect flow.

    ``callback_url``: where OpenRouter redirects with ``?code=`` —
    ``http://localhost:<any-port>/callback`` for local apps, a public
    URL in production (full app attribution). Omit it for headless
    mode: OpenRouter displays the code for the user to paste back.
    """
    pair = generate_pkce_pair()
    params = {"code_challenge": pair.code_challenge,
              "code_challenge_method": "S256"}
    if callback_url:
        params = {"callback_url": callback_url, **params}
        state = secrets.token_urlsafe(16) if state is None else state
        params["state"] = state
    else:
        state = None  # not returned in headless mode (per OpenRouter docs)
    if key_label:
        params["key_label"] = key_label
    url = f"{auth_url}?{urlencode(params, quote_via=quote)}"
    return OpenRouterConnectRequest(
        url=url, code_verifier=pair.code_verifier,
        code_challenge=pair.code_challenge, state=state,
        callback_url=callback_url)


def exchange_openrouter_code(code: str, code_verifier: str, *,
                             http_client=None,
                             base_url: str = OPENROUTER_BASE_URL,
                             timeout: float = 30.0) -> OpenRouterConnection:
    """Exchange an authorisation code for the user's API key.

    POST ``{base_url}/auth/keys``. The code is single-use and expires
    after 10 minutes. Neither code nor key is logged or included in
    error messages.
    """
    if not code or not str(code).strip():
        raise ValueError("an authorisation code is required")
    if not code_verifier or not str(code_verifier).strip():
        raise ValueError("the PKCE code_verifier is required")
    headers = {"Content-Type": "application/json",
               "HTTP-Referer": ATTRIBUTION_REFERER,
               "X-OpenRouter-Title": ATTRIBUTION_TITLE,
               "X-OpenRouter-Categories": ATTRIBUTION_CATEGORIES}
    body = {"code": str(code).strip(), "code_verifier": code_verifier,
            "code_challenge_method": "S256"}
    url = f"{str(base_url).rstrip('/')}/auth/keys"
    try:
        if http_client is not None:
            response = http_client.post(url, json=body, headers=headers)
        else:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=body, headers=headers)
    except httpx.HTTPError as exc:
        raise error_from_transport(exc) from exc
    if response.status_code >= 400:
        raise _exchange_error(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise TymelineError("OpenRouter returned a non-JSON response",
                            status=response.status_code,
                            code="invalid_response") from exc
    key = data.get("key") if isinstance(data, dict) else None
    if not key:
        raise TymelineError("OpenRouter exchange returned no API key",
                            status=response.status_code,
                            code="invalid_response")
    return OpenRouterConnection(api_key=key, raw=data)


def _exchange_error(response) -> TymelineError:
    """Typed error for a failed exchange; body text is not echoed
    verbatim (it could contain anything), only OpenRouter's structured
    error message when present."""
    message = f"OpenRouter code exchange failed (HTTP {response.status_code})"
    try:
        parsed = response.json()
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("message"):
            message = str(err["message"])
        elif isinstance(err, str):
            message = err
    return TymelineError(message, status=response.status_code,
                         code="openrouter_exchange_failed")


# -- convenience flows --------------------------------------------------------

def connect_openrouter_localhost(*, open_browser: Callable[[str], object]
                                 = webbrowser.open,
                                 http_client=None,
                                 timeout: float = 300.0,
                                 key_label: Optional[str] = DEFAULT_KEY_LABEL
                                 ) -> OpenRouterConnection:
    """Localhost flow: bind an ephemeral port (any port is supported),
    open the authorisation URL, wait for the callback, verify ``state``,
    exchange the code. ``open_browser`` is injectable for tests/UIs."""
    received: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            query = parse_qs(urlparse(self.path).query)
            received["code"] = (query.get("code") or [None])[0]
            received["state"] = (query.get("state") or [None])[0]
            body = (b"<!doctype html><title>Tymeline</title>"
                    b"<p>OpenRouter connected. You can close this tab "
                    b"and return to Tymeline.</p>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # never log callback URLs/codes
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    request = start_openrouter_connect(
        f"http://localhost:{port}/callback", key_label=key_label)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    try:
        open_browser(request.url)
        thread.join(timeout)
    finally:
        server.server_close()
    if not received.get("code"):
        raise TymelineError(
            "no authorisation code received on the localhost callback "
            "(timed out or the user did not authorise)",
            code="openrouter_connect_timeout")
    if received.get("state") != request.state:
        raise TymelineError(
            "OAuth state mismatch on callback — refusing to exchange",
            code="openrouter_state_mismatch")
    return exchange_openrouter_code(received["code"],
                                    request.code_verifier,
                                    http_client=http_client)


def connect_openrouter_headless(*, prompt: Callable[[str], str] = input,
                                show: Callable[[str], object] = print,
                                http_client=None,
                                key_label: Optional[str] = DEFAULT_KEY_LABEL
                                ) -> OpenRouterConnection:
    """Headless flow (SSH/containers): show the URL, read the pasted
    code, exchange it. ``prompt``/``show`` are injectable for tests/UIs."""
    request = start_openrouter_connect(None, key_label=key_label)
    show("Open this URL, authorise Tymeline in your OpenRouter account, "
         "then paste the code it displays (single-use, expires in "
         "10 minutes):")
    show(request.url)
    code = prompt("Authorisation code: ")
    return exchange_openrouter_code(code, request.code_verifier,
                                    http_client=http_client)
