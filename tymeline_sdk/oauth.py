"""OAuth 2.0 + PKCE helpers for human principals (Phase 2 §5).

Humans authorise through the browser flow; agents keep using scoped API
keys. The helpers here cover the client side of the authorisation-code
flow with PKCE (S256):

1. :func:`start_authorization` builds the ``/oauth/authorize`` URL plus
   the PKCE pair and ``state`` value to keep for the callback.
2. Send the human's browser to that URL; the server redirects back to
   ``redirect_uri`` with ``code`` and ``state`` (verify the state).
3. :func:`exchange_code` swaps the code for an access/refresh token pair.
4. :func:`refresh_tokens` rotates the pair when the access token expires;
   :func:`revoke_token` revokes a token at sign-out.

Token responses are returned as plain dicts exactly as received
(``access_token``, ``refresh_token``, ``token_type``, ``expires_in``,
``scope``); unknown fields are preserved. Failures raise the same typed
errors as the main client, with RFC 6749 ``{error, error_description}``
bodies mapped onto ``code``/``message``.

Refresh tokens rotate: every refresh returns a new refresh token and
invalidates the old one, so callers must persist the newest pair. The
client's ``on_token_refresh`` callback exists for exactly that.

Scopes: ``read``, ``write``, ``promote-propose`` and ``promote``.
``promote`` is human-only (confirmed behaviour); agents may at most hold
``promote-propose``.
"""
from __future__ import annotations

import base64
import hashlib
import re
import secrets
from dataclasses import dataclass
from urllib.parse import quote, urlencode

import httpx

from .errors import error_from_response, error_from_transport

OAUTH_SCOPES = ("read", "write", "promote-propose", "promote")

_VERIFIER_RE = re.compile(r"^[A-Za-z0-9\-._~]{43,128}$")


@dataclass(frozen=True)
class PKCEPair:
    """A PKCE verifier/challenge pair (RFC 7636, S256)."""

    code_verifier: str
    code_challenge: str
    code_challenge_method: str = "S256"


@dataclass(frozen=True)
class AuthorizationRequest:
    """Everything needed to start the browser authorisation flow.

    Keep ``code_verifier`` and ``state`` until the redirect callback
    arrives: verify the returned ``state`` matches, then pass
    ``code_verifier`` to :func:`exchange_code`.
    """

    url: str
    code_verifier: str
    code_challenge: str
    state: str


def code_challenge_for(code_verifier: str) -> str:
    """Return the S256 code challenge for ``code_verifier``.

    Raises :class:`ValueError` when the verifier is outside the RFC 7636
    length (43–128) or character set.
    """
    verifier = str(code_verifier)
    if not _VERIFIER_RE.match(verifier):
        raise ValueError(
            "code_verifier must be 43-128 characters from "
            "[A-Za-z0-9-._~]")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def generate_pkce_pair() -> PKCEPair:
    """Generate a fresh PKCE pair with a 64-character verifier."""
    verifier = secrets.token_urlsafe(48)
    return PKCEPair(code_verifier=verifier,
                    code_challenge=code_challenge_for(verifier))


def _scope_string(scopes) -> str | None:
    if scopes is None:
        return None
    if isinstance(scopes, str):
        return scopes
    joined = " ".join(str(s) for s in scopes)
    return joined or None


def build_authorize_url(base_url, *, client_id, redirect_uri, scopes=None,
                        state=None, code_challenge=None, code_verifier=None,
                        extra_params=None) -> str:
    """Build the ``GET /oauth/authorize`` URL for the browser flow.

    PKCE is mandatory: pass ``code_challenge`` (from
    :func:`generate_pkce_pair`) or ``code_verifier`` to derive it.
    ``scopes`` may be a space-separated string or an iterable of scope
    names; omit it to request the server's default scopes.
    """
    if code_challenge is None:
        if code_verifier is None:
            raise ValueError(
                "PKCE is required: pass code_challenge or code_verifier")
        code_challenge = code_challenge_for(code_verifier)
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
    }
    scope = _scope_string(scopes)
    if scope:
        params["scope"] = scope
    if state is not None:
        params["state"] = state
    params["code_challenge"] = code_challenge
    params["code_challenge_method"] = "S256"
    if extra_params:
        params.update(extra_params)
    base = str(base_url).rstrip("/")
    return f"{base}/oauth/authorize?{urlencode(params, quote_via=quote)}"


def start_authorization(base_url, *, client_id, redirect_uri, scopes=None,
                        state=None) -> AuthorizationRequest:
    """Start the flow: fresh PKCE pair, state (generated when omitted)
    and the authorise URL, bundled for the caller to keep."""
    pair = generate_pkce_pair()
    state = secrets.token_urlsafe(16) if state is None else state
    url = build_authorize_url(
        base_url, client_id=client_id, redirect_uri=redirect_uri,
        scopes=scopes, state=state, code_challenge=pair.code_challenge)
    return AuthorizationRequest(url=url, code_verifier=pair.code_verifier,
                                code_challenge=pair.code_challenge,
                                state=state)


# -- token endpoint plumbing ---------------------------------------------------

def _resolve_http(http_client, base_url, timeout, *, asynchronous=False):
    """Return ``(client, owned)``; ``base_url`` is required without one."""
    if http_client is not None:
        return http_client, False
    if not base_url:
        raise ValueError("base_url is required when http_client is not given")
    if asynchronous:
        return httpx.AsyncClient(base_url=str(base_url).rstrip("/"),
                                 timeout=timeout), True
    return httpx.Client(base_url=str(base_url).rstrip("/"),
                        timeout=timeout), True


def _handle_token_response(resp) -> dict:
    if 200 <= resp.status_code < 300:
        if not resp.content:
            return {}
        try:
            parsed = resp.json()
        except ValueError:
            return {"raw_text": resp.text}
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    raise error_from_response(resp.status_code, resp.headers, resp.text)


def _token_form(grant_type, **fields):
    form = {"grant_type": grant_type}
    form.update(fields)
    return form


def exchange_code(base_url=None, *, code, redirect_uri, client_id,
                  code_verifier, http_client=None, timeout=10.0) -> dict:
    """Exchange an authorisation code for a token pair (form POST)."""
    http, owned = _resolve_http(http_client, base_url, timeout)
    try:
        resp = http.post("/oauth/token", data=_token_form(
            "authorization_code", code=code, redirect_uri=redirect_uri,
            client_id=client_id, code_verifier=code_verifier))
    except httpx.TransportError as exc:
        raise error_from_transport(exc) from exc
    finally:
        if owned:
            http.close()
    return _handle_token_response(resp)


def refresh_tokens(base_url=None, *, refresh_token, client_id,
                   http_client=None, timeout=10.0) -> dict:
    """Rotate a refresh token into a fresh access/refresh pair."""
    http, owned = _resolve_http(http_client, base_url, timeout)
    try:
        resp = http.post("/oauth/token", data=_token_form(
            "refresh_token", refresh_token=refresh_token,
            client_id=client_id))
    except httpx.TransportError as exc:
        raise error_from_transport(exc) from exc
    finally:
        if owned:
            http.close()
    return _handle_token_response(resp)


def revoke_token(base_url=None, *, token, client_id=None,
                 token_type_hint=None, http_client=None,
                 timeout=10.0) -> dict:
    """Revoke an access or refresh token (POST /oauth/revoke, form body
    as in RFC 7009)."""
    form = {"token": token}
    if client_id is not None:
        form["client_id"] = client_id
    if token_type_hint is not None:
        form["token_type_hint"] = token_type_hint
    http, owned = _resolve_http(http_client, base_url, timeout)
    try:
        resp = http.post("/oauth/revoke", data=form)
    except httpx.TransportError as exc:
        raise error_from_transport(exc) from exc
    finally:
        if owned:
            http.close()
    return _handle_token_response(resp)


# -- async variants --------------------------------------------------------------

async def exchange_code_async(base_url=None, *, code, redirect_uri, client_id,
                              code_verifier, http_client=None,
                              timeout=10.0) -> dict:
    """Async :func:`exchange_code`."""
    http, owned = _resolve_http(http_client, base_url, timeout,
                                asynchronous=True)
    try:
        resp = await http.post("/oauth/token", data=_token_form(
            "authorization_code", code=code, redirect_uri=redirect_uri,
            client_id=client_id, code_verifier=code_verifier))
    except httpx.TransportError as exc:
        raise error_from_transport(exc) from exc
    finally:
        if owned:
            await http.aclose()
    return _handle_token_response(resp)


async def refresh_tokens_async(base_url=None, *, refresh_token, client_id,
                               http_client=None, timeout=10.0) -> dict:
    """Async :func:`refresh_tokens`."""
    http, owned = _resolve_http(http_client, base_url, timeout,
                                asynchronous=True)
    try:
        resp = await http.post("/oauth/token", data=_token_form(
            "refresh_token", refresh_token=refresh_token,
            client_id=client_id))
    except httpx.TransportError as exc:
        raise error_from_transport(exc) from exc
    finally:
        if owned:
            await http.aclose()
    return _handle_token_response(resp)


async def revoke_token_async(base_url=None, *, token, client_id=None,
                             token_type_hint=None, http_client=None,
                             timeout=10.0) -> dict:
    """Async :func:`revoke_token`."""
    form = {"token": token}
    if client_id is not None:
        form["client_id"] = client_id
    if token_type_hint is not None:
        form["token_type_hint"] = token_type_hint
    http, owned = _resolve_http(http_client, base_url, timeout,
                                asynchronous=True)
    try:
        resp = await http.post("/oauth/revoke", data=form)
    except httpx.TransportError as exc:
        raise error_from_transport(exc) from exc
    finally:
        if owned:
            await http.aclose()
    return _handle_token_response(resp)
