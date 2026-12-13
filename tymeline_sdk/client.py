"""Synchronous Tymeline client (API v1).

Authentication (Phase 2 §5): pass exactly one of ``api_key`` (sent as
``X-API-Key``; the usual agent credential), ``access_token`` (a static
OAuth access token, sent as ``Authorization: Bearer``) or
``token_provider`` (a callable returning the current access token,
called before every request). On a 401 the client attempts one token
refresh — via ``token_refresher`` when given, otherwise via the OAuth
helper when ``oauth_client_id`` and ``refresh_token`` are configured —
and retries the request once. Rotated token pairs are reported through
``on_token_refresh`` so the caller can persist them.

The client mirrors the Tymeline REST API with durable offline behaviour:

- Writes carry a client-generated idempotency key
  (``"{agent_id}:{uuid4hex}"``) that is reused across retries and spool
  replay, so the server deduplicates exactly-once.
- Retryable failures (429, 503, other 5xx, transport errors) are retried
  with exponential backoff plus jitter, honouring ``Retry-After`` and
  ``RateLimit-Reset``. Other 4xx responses are never retried.
- When a write still cannot be delivered because of a transport failure,
  429 or 503, the redacted write is appended to the offline spool and
  ``{"spooled": True, ...}`` is returned. Other 5xx responses raise
  :class:`TymelineServerError` without spooling; reads raise
  :class:`TymelineNetworkError` while offline.
- Capture filters run before anything leaves the process: secret-shaped
  strings are redacted from every section value, title and reason, and
  content matching a caller exclusion pattern is dropped entirely —
  every write method then returns ``{"filtered": True}``.
- Response dicts are returned exactly as received; unknown fields are
  preserved so newer servers remain compatible with this SDK.

Pass ``spool_path=False`` to disable spooling (offline writes then raise
``TymelineNetworkError``). With ``spool_path=None`` the path comes from
``TYMELINE_SPOOL_PATH`` or defaults to ``~/.tymeline/spool-{agent}.jsonl``.
Set ``TYMELINE_SPOOL_KEY`` to encrypt the spool at rest.

Session continuity (the continuity contract): sessions fetch the briefing first and
record its manifest on the server session, suppress their own boundary
events for server-issued sessions (server boundaries are canonical,
the server-boundary rule), heartbeat in the background, and record a structured handover
on clean exit. Spool replay adopts canonical boundary ids and, when a
late write lands after orphan closure (``correction_id``), supersedes
the partial handover with a full one.
"""
from __future__ import annotations

import inspect
import os
import random
import re
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote

import httpx

from .errors import (CaptureFiltered, TymelineAuthError, TymelineError,
                     TymelineHandoverValidationError, TymelineNetworkError,
                     TymelineNotFoundError, TymelineRateLimitError,
                     TymelineServerError, error_from_response,
                     error_from_transport)
from .oauth import refresh_tokens as _oauth_refresh_tokens
from .redaction import redact_secrets, redact_value
from .session import Session
from .spool import Spool, SpoolError

__version__ = "0.7.1"
API_VERSION = "v1"
USER_AGENT = f"tymeline-sdk-python/{__version__}"
MAX_DELAY = 5.0
SPOOLABLE_STATUSES = (429, 503)


def default_spool_path(agent_id: str) -> Path:
    env = os.environ.get("TYMELINE_SPOOL_PATH")
    if env:
        return Path(env)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(agent_id))
    return Path.home() / ".tymeline" / f"spool-{safe}.jsonl"


def make_idempotency_key(agent_id: str) -> str:
    return f"{agent_id}:{uuid.uuid4().hex}"


def compile_exclusions(exclude_patterns):
    compiled = []
    for pattern in exclude_patterns or []:
        compiled.append(pattern if hasattr(pattern, "search") else re.compile(pattern))
    return compiled


def _excluded(text, exclusions):
    for pattern in exclusions or []:
        if hasattr(pattern, "search"):
            if pattern.search(text):
                return True
        elif re.search(pattern, text):
            return True
    return False


def prepare_text(text, exclusions, what="content"):
    """Exclusion-check then redact a title/reason string."""
    text = "" if text is None else str(text)
    if _excluded(text, exclusions):
        raise CaptureFiltered(f"{what} excluded by capture filter")
    return redact_secrets(text)


def prepare_sections(sections, exclusions):
    """Exclusion-check then redact every section value."""
    cleaned = {}
    for name, value in (sections or {}).items():
        text = "" if value is None else str(value)
        if _excluded(text, exclusions):
            raise CaptureFiltered(f"section excluded by capture filter: {name}")
        cleaned[name] = redact_value(text)
    return cleaned


def prepare_tags(tags):
    return [redact_secrets(str(t)) for t in (tags or [])]


def build_event_body(agent_id, project_id, type_, sections, *, title, status,
                     sensitivity, relationships, tags, session_id, timestamp,
                     exclusions):
    """Build the POST /v1/events body with filtering applied.

    Raises CaptureFiltered when an exclusion pattern matches.
    """
    return {
        "project_id": project_id,
        "agent_id": agent_id,
        "title": prepare_text(title or "Timeline event", exclusions, "title"),
        "sections": prepare_sections(sections, exclusions),
        "session_id": session_id,
        "type": type_,
        "status": status,
        "sensitivity": sensitivity,
        "relationships": relationships or {},
        "tags": prepare_tags(tags),
        "timestamp": timestamp,
    }


def retry_delay(attempt, backoff_base, headers=None, now=None):
    """Backoff for retry ``attempt`` (0-based), honouring server hints."""
    delay = backoff_base * (2 ** attempt) + random.uniform(0, backoff_base)
    if headers is not None:
        now = time.time() if now is None else now
        hinted = None
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after is not None:
            try:
                hinted = float(retry_after)
            except (TypeError, ValueError):
                try:
                    when = parsedate_to_datetime(retry_after)
                    if when is not None:
                        if when.tzinfo is None:
                            when = when.replace(tzinfo=timezone.utc)
                        hinted = (when - datetime.fromtimestamp(now, timezone.utc)).total_seconds()
                except (TypeError, ValueError):
                    hinted = None
        if hinted is None:
            reset = headers.get("RateLimit-Reset") or headers.get("ratelimit-reset")
            if reset is not None:
                try:
                    hinted = float(reset) - now
                except (TypeError, ValueError):
                    hinted = None
        if hinted is not None:
            delay = max(delay, hinted)
    return max(0.0, min(MAX_DELAY, delay))


def is_spoolable(error: TymelineError) -> bool:
    if isinstance(error, TymelineNetworkError):
        return True
    if isinstance(error, TymelineRateLimitError):
        return True
    return isinstance(error, TymelineServerError) and error.status == 503


def is_retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


def make_http_client(base_url, timeout):
    """Build an httpx.Client, tolerating malformed proxy env vars."""
    try:
        return httpx.Client(base_url=base_url, timeout=timeout)
    except Exception:
        return httpx.Client(base_url=base_url, timeout=timeout, trust_env=False)


def make_async_http_client(base_url, timeout):
    try:
        return httpx.AsyncClient(base_url=base_url, timeout=timeout)
    except Exception:
        return httpx.AsyncClient(base_url=base_url, timeout=timeout,
                                 trust_env=False)


def check_auth_args(api_key, access_token, token_provider, token_refresher,
                    on_token_refresh, agent_id):
    """Validate constructor authentication arguments (shared by clients)."""
    provided = [name for name, value in (
        ("api_key", api_key), ("access_token", access_token),
        ("token_provider", token_provider)) if value is not None]
    if len(provided) != 1:
        raise ValueError(
            "exactly one of api_key, access_token or token_provider "
            f"is required (got: {', '.join(provided) or 'none'})")
    if not agent_id:
        raise ValueError("agent_id is required")
    for name, fn in (("token_provider", token_provider),
                     ("token_refresher", token_refresher),
                     ("on_token_refresh", on_token_refresh)):
        if fn is not None and not callable(fn):
            raise TypeError(f"{name} must be callable")


def interpret_refresh_result(result):
    """Extract ``(access_token, refresh_token)`` from a refresher result.

    A refresher may return the new access token as a string, a token
    dict (``access_token``/``refresh_token``, as the OAuth helpers
    return), or ``None`` when it updated the token provider's store
    itself. Missing values come back as ``None``.
    """
    if isinstance(result, str) and result:
        return result, None
    if isinstance(result, dict):
        access = result.get("access_token")
        refresh = result.get("refresh_token")
        return (access if isinstance(access, str) and access else None,
                refresh if isinstance(refresh, str) and refresh else None)
    return None, None


def reject_awaitable(value, what):
    """Raise TypeError when a sync-client callback returned an awaitable."""
    if inspect.isawaitable(value):
        close = getattr(value, "close", None)
        if callable(close):
            close()
        raise TypeError(
            f"{what} returned an awaitable; the synchronous client needs "
            "a synchronous callable (use AsyncTymelineClient for async "
            "callbacks)")
    return value


# Continuity helpers live in .continuity (shared with sessions and the
# async client without an import cycle); re-exported here for the async
# client's imports.
from .continuity import (build_handover_body, build_resume_info,  # noqa: E402
                         merge_supersede_payload, prepare_handover_body,
                         prune_unknown_ids, replay_record_info,
                         resolve_handover_refs)
from .context import ContextMixin  # noqa: E402
from .graph import GraphMixin  # noqa: E402
from .webhooks import WebhooksMixin  # noqa: E402


class TymelineClient(ContextMixin, GraphMixin, WebhooksMixin):
    """Client for the Tymeline REST API v1.

    Authentication: pass exactly one of ``api_key`` (agent keys, sent as
    ``X-API-Key``), ``access_token`` (a static OAuth access token) or
    ``token_provider`` (a callable returning the current access token);
    token authentication uses ``Authorization: Bearer``. ``agent_id`` is
    the principal id events are attributed to (the agent id for keys,
    the human principal id for OAuth tokens).

    On a 401 the client attempts one refresh and retries once:
    ``token_refresher`` (a callable returning a new access token, a token
    dict, or ``None`` after updating the provider's store) takes
    precedence; otherwise ``oauth_client_id`` plus ``refresh_token``
    enable refresh through the OAuth helper. Rotated token dicts are
    passed to ``on_token_refresh`` for persistence; if that callback
    raises, the error propagates instead of the retry.

    ``http_client`` may be an ``httpx.Client`` (or a FastAPI ``TestClient``)
    with a base URL configured; when omitted the client builds its own
    from ``base_url`` and ``timeout``. ``sleep`` is injectable for tests.
    """

    def __init__(self, api_key=None, agent_id=None,
                 base_url="http://127.0.0.1:8765", *,
                 access_token=None, token_provider=None,
                 token_refresher=None, refresh_token=None,
                 oauth_client_id=None, on_token_refresh=None,
                 http_client=None, spool_path=None, exclude_patterns=None,
                 timeout=10.0, max_retries=4, backoff_base=0.2, sleep=None,
                 heartbeat_interval=60.0, supersede_corrections=True):
        check_auth_args(api_key, access_token, token_provider,
                        token_refresher, on_token_refresh, agent_id)
        self.api_key = api_key
        self.agent_id = agent_id
        self._access_token = access_token
        self._refresh_token = refresh_token
        self._refreshed_token = None
        self._token_provider = token_provider
        self._token_refresher = token_refresher
        self._oauth_client_id = oauth_client_id
        self._on_token_refresh = on_token_refresh
        self.base_url = str(base_url).rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = float(backoff_base)
        self._sleep = sleep if sleep is not None else time.sleep
        self.exclude_patterns = compile_exclusions(exclude_patterns)
        #  continuity defaults: sessions heartbeat every
        # heartbeat_interval seconds (0 disables), and spool replay
        # supersedes partial handovers when a correction lands.
        self.heartbeat_interval = float(heartbeat_interval)
        self.supersede_corrections = bool(supersede_corrections)
        self._owns_http = http_client is None
        self.http = http_client if http_client is not None else make_http_client(
            self.base_url, timeout)
        if spool_path is False:
            self.spool = None
        else:
            path = spool_path if spool_path is not None else default_spool_path(agent_id)
            self.spool = Spool(path)

    # -- lifecycle -----------------------------------------------------------
    def close(self):
        if self._owns_http:
            self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # -- authentication ----------------------------------------------------------
    def update_tokens(self, access_token, refresh_token=None):
        """Replace the stored OAuth tokens.

        The new access token takes precedence over ``token_provider``
        until the next refresh. Use after an out-of-band re-authorisation.
        """
        self._access_token = access_token
        self._refreshed_token = access_token
        if refresh_token is not None:
            self._refresh_token = refresh_token

    def _resolve_token(self):
        if self._refreshed_token:
            return self._refreshed_token
        if self._token_provider is not None:
            return reject_awaitable(self._token_provider(), "token_provider")
        return self._access_token

    def _apply_refresh(self, result) -> bool:
        access, refresh = interpret_refresh_result(result)
        if access:
            self._access_token = access
            self._refreshed_token = access
        if refresh:
            self._refresh_token = refresh
        if isinstance(result, dict) and self._on_token_refresh is not None:
            reject_awaitable(self._on_token_refresh(result),
                             "on_token_refresh")
        # A retry is worthwhile when a new token arrived, or when a
        # provider may now return one (refresher updated its store).
        return bool(access) or self._token_provider is not None

    def _try_refresh(self) -> bool:
        """Attempt one token refresh. False when refresh is unavailable
        or fails (the original 401 then surfaces)."""
        try:
            if self._token_refresher is not None:
                result = reject_awaitable(self._token_refresher(),
                                          "token_refresher")
                return self._apply_refresh(result)
            if self._oauth_client_id and self._refresh_token:
                tokens = _oauth_refresh_tokens(
                    http_client=self.http, refresh_token=self._refresh_token,
                    client_id=self._oauth_client_id, timeout=self.timeout)
                return self._apply_refresh(tokens)
        except TypeError:
            raise
        except Exception:
            return False
        return False

    # -- transport -------------------------------------------------------------
    def _headers(self, idempotency_key=None, extra_headers=None):
        headers = {"User-Agent": USER_AGENT}
        if self.api_key is not None:
            headers["X-API-Key"] = self.api_key
        else:
            token = self._resolve_token()
            if not token:
                raise TymelineAuthError(
                    "no access token available (token_provider returned "
                    "an empty value)", status=401, code="missing_token")
            headers["Authorization"] = f"Bearer {token}"
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if extra_headers:
            # Per-call extras (e.g. the BYOK X-LLM-API-Key for briefing
            # summaries) merge over the auth headers; auth always wins.
            for name, value in extra_headers.items():
                headers.setdefault(name, value)
        return headers

    def _request(self, method, path, *, json_body=None, params=None,
                 idempotency_key=None, headers=None):
        """One logical request with retries. Raises typed errors.

        Returns the response JSON dict exactly as received (unknown fields
        preserved). This method never spools; write methods decide. A 401
        with refresh configured triggers one refresh and one retry.
        """
        try:
            return self._request_with_retries(
                method, path, json_body=json_body, params=params,
                idempotency_key=idempotency_key, headers=headers)
        except TymelineAuthError:
            if self._try_refresh():
                return self._request_with_retries(
                    method, path, json_body=json_body, params=params,
                    idempotency_key=idempotency_key, headers=headers)
            raise

    def _request_with_retries(self, method, path, *, json_body=None,
                              params=None, idempotency_key=None, headers=None):
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.http.request(
                    method, path, json=json_body, params=params,
                    headers=self._headers(idempotency_key, headers))
            except httpx.TransportError as exc:
                last_error = error_from_transport(exc)
                if attempt < self.max_retries:
                    self._sleep(retry_delay(attempt, self.backoff_base))
                    continue
                raise last_error from exc
            if 200 <= resp.status_code < 300:
                if not resp.content:
                    return {}
                try:
                    parsed = resp.json()
                except ValueError:
                    return {"raw_text": resp.text}
                return parsed if isinstance(parsed, dict) else {"result": parsed}
            error = error_from_response(resp.status_code, resp.headers, resp.text)
            last_error = error
            if is_retryable_status(resp.status_code) and attempt < self.max_retries:
                self._sleep(retry_delay(attempt, self.backoff_base, resp.headers))
                continue
            raise error
        raise last_error  # pragma: no cover - loop always raises or returns

    def _spool_write(self, kind, payload, idempotency_key, error):
        """Spool a failed write, or re-raise when spooling is unavailable."""
        if self.spool is None or not is_spoolable(error):
            raise error
        try:
            entry = self.spool.append(kind, payload, idempotency_key)
        except (SpoolError, OSError):
            raise error
        return {"spooled": True, "spool_id": entry["spool_id"],
                "idempotency_key": idempotency_key}

    def _write(self, kind, payload, idempotency_key, send):
        try:
            return send()
        except TymelineError as error:
            return self._spool_write(kind, payload, idempotency_key, error)

    # -- writes ---------------------------------------------------------------
    def remember(self, project_id, type, sections, *, title=None,
                 status="completed", sensitivity="normal", relationships=None,
                 tags=None, session_id=None, timestamp=None,
                 idempotency_key=None):
        """Record one memory event. Returns the server acknowledgement, or
        ``{"filtered": True}`` when a capture exclusion matches, or a
        spooled receipt while offline."""
        key = idempotency_key or make_idempotency_key(self.agent_id)
        try:
            body = build_event_body(
                self.agent_id, project_id, type, sections, title=title,
                status=status, sensitivity=sensitivity,
                relationships=relationships, tags=tags, session_id=session_id,
                timestamp=timestamp, exclusions=self.exclude_patterns)
        except CaptureFiltered:
            return {"filtered": True}
        return self._write(
            "event", body, key,
            lambda: self._request("POST", "/v1/events", json_body=body,
                                  idempotency_key=key))

    def append_timeline(self, project_id, sections, **kw):
        """Append a timeline event (``remember`` with type timeline_event)."""
        kw.pop("type", None)
        kw.pop("type_", None)
        return self.remember(project_id, "timeline_event", sections, **kw)

    def record_event(self, project_id, title, sections, *, type_="timeline_event",
                     status="completed", sensitivity="normal", session_id=None,
                     relationships=None, tags=None, timestamp=None,
                     idempotency_key=None):
        """Compatibility alias from the Phase 1 SDK."""
        return self.remember(
            project_id, type_, sections, title=title, status=status,
            sensitivity=sensitivity, relationships=relationships, tags=tags,
            session_id=session_id, timestamp=timestamp,
            idempotency_key=idempotency_key)

    def propose_promotion(self, source_ids, target="CROSS_PROJECT_MEMORY.md",
                          reason=""):
        """Propose promoting events to global memory (human approval decides).

        Requires the ``promote-propose`` scope; without it the server
        answers 403 and :class:`TymelinePermissionError` is raised (the
        proposal is not spooled). Local agent keys are granted
        ``promote-propose`` by default; hosted keys need an explicit
        grant.
        """
        key = make_idempotency_key(self.agent_id)
        try:
            clean_reason = prepare_text(reason or "", self.exclude_patterns, "reason")
        except CaptureFiltered:
            return {"filtered": True}
        payload = {"source_ids": list(source_ids), "target_file": target,
                   "reason": clean_reason}
        return self._write(
            "promotion", payload, key,
            lambda: self._request("POST", "/v1/promotions", json_body=payload))

    def remember_global(self, project_id, title, sections, *, reason="",
                        sensitivity="sensitive", session_id=None,
                        idempotency_key=None):
        """Capture content intended for global memory.

        The event is recorded in the project (sensitive by default) and a
        promotion is proposed; nothing reaches Global_Memory without human
        approval. The promotion step needs the ``promote-propose`` scope
        (see :meth:`propose_promotion`). Offline, the pair spools as one
        ``remember_global`` entry and replays as event-then-promotion.
        """
        key = idempotency_key or make_idempotency_key(self.agent_id)
        try:
            body = build_event_body(
                self.agent_id, project_id, "timeline_event", sections,
                title=title, status="completed", sensitivity=sensitivity,
                relationships=None, tags=None, session_id=session_id,
                timestamp=None, exclusions=self.exclude_patterns)
            clean_reason = prepare_text(reason or "", self.exclude_patterns, "reason")
        except CaptureFiltered:
            return {"filtered": True}
        payload = {"event": body,
                   "promotion": {"target_file": "CROSS_PROJECT_MEMORY.md",
                                 "reason": clean_reason},
                   "idempotency_key": key}
        try:
            ack = self._request("POST", "/v1/events", json_body=body,
                                idempotency_key=key)
        except TymelineError as error:
            result = self._spool_write("remember_global", payload, key, error)
            result["event"] = None
            result["promotion"] = None
            return result
        promotion_payload = {"source_ids": [ack["tymeline_id"]],
                             "target_file": "CROSS_PROJECT_MEMORY.md",
                             "reason": clean_reason}
        try:
            proposal = self._request("POST", "/v1/promotions",
                                     json_body=promotion_payload)
        except TymelineError as error:
            result = self._spool_write("promotion", promotion_payload, key, error)
            return {"event": ack, "promotion": None, "spooled": True,
                    "spool_id": result["spool_id"], "idempotency_key": key}
        return {"event": ack, "promotion": proposal}

    def create_handover(self, project_id, session_id, structured=None):
        """Request a handover package for a finished session.

        Without ``structured`` this is the legacy simple call (the
        server derives content from the session's records). With a
        structured payload dict the fields are validated by the 
        protocol; an incomplete payload raises
        :class:`TymelineHandoverValidationError`. Offline, the call
        spools as a ``handover`` entry (carrying the structured payload
        when given) and replays in order.
        """
        key = make_idempotency_key(self.agent_id)
        payload = {"project_id": project_id, "session_id": session_id}
        body = {"session_id": session_id}
        if structured is not None:
            body.update(prepare_handover_body(structured,
                                              self.exclude_patterns))
            payload["structured"] = body
        return self._write(
            "handover", payload, key,
            lambda: self._request(
                "POST", f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                json_body=body))

    # -- session continuity (the continuity contract) --------------------------------------
    def _post_structured_handover(self, session_id, body):
        return self._request(
            "POST",
            f"/v1/sessions/{quote(str(session_id), safe='')}/handover",
            json_body=body)

    def create_structured_handover(self, session_id, payload=None, *,
                                   project_id=None, completed=None,
                                   in_progress=None, decisions=None,
                                   blockers=None, outstanding=None,
                                   next_agent_instructions=None,
                                   failed_approaches=None):
        """Record the structured handover for a session (the continuity contract).

        Exactly one full handover exists per session: a repeat call
        returns the first with ``duplicate: true``. A handover after a
        partial (orphan) handover supersedes it. Incomplete payloads
        raise :class:`TymelineHandoverValidationError` carrying
        ``missing_fields``/``unknown_ids``/``invalid_fields`` and are
        never spooled; network/429/503 failures spool as a ``handover``
        entry and replay in order (spool references in the payload
        resolve to server ids at replay). Pass ``payload`` as a dict to
        send it verbatim, or use the keyword fields (lists default to
        ``[]``; ``next_agent_instructions`` must be supplied).
        """
        body = build_handover_body(
            payload, self.exclude_patterns, completed=completed,
            in_progress=in_progress, decisions=decisions, blockers=blockers,
            outstanding=outstanding,
            next_agent_instructions=next_agent_instructions,
            failed_approaches=failed_approaches)
        key = make_idempotency_key(self.agent_id)
        spool_payload = {"project_id": project_id, "session_id": session_id,
                         "structured": body, "session_endpoint": True}
        _resolved, unresolved = resolve_handover_refs(
            body, self.spool.acked_results() if self.spool else {})
        if unresolved:
            # Referenced writes are still spooled: queue the handover
            # behind them so replay resolves the references in order.
            if self.spool is None:
                raise TymelineNetworkError(
                    "handover references spooled writes but spooling is "
                    "disabled", code="network_error")
            entry = self.spool.append("handover", spool_payload, key)
            return {"spooled": True, "spool_id": entry["spool_id"],
                    "idempotency_key": key}
        return self._write(
            "handover", spool_payload, key,
            lambda: self._post_structured_handover(session_id, _resolved))

    def heartbeat(self, session_id):
        """Refresh a server session's ``last_seen`` (owner only)."""
        return self._request(
            "POST",
            f"/v1/sessions/{quote(str(session_id), safe='')}/heartbeat",
            json_body={})

    def get_latest_handover(self, project_id):
        """The project's latest handover (full structured record)."""
        return self._request(
            "GET",
            f"/v1/projects/{quote(str(project_id), safe='')}/handover/latest")

    def get_session_handover(self, session_id):
        """The handover recorded for one session, with corrections."""
        return self._request(
            "GET",
            f"/v1/sessions/{quote(str(session_id), safe='')}/handover")

    def list_sessions(self, project_id, state=None):
        """List a project's sessions, optionally filtered by state
        (``active``, ``orphaned``, ``ended``, ``closed-partial``)."""
        params = {"state": state} if state is not None else None
        return self._request(
            "GET",
            f"/v1/projects/{quote(str(project_id), safe='')}/sessions",
            params=params)

    def sweep_sessions(self, project_id=None):
        """Run the orphan sweep (human principals only): stale active
        sessions are closed with partial handovers."""
        body = {} if project_id is None else {"project_id": project_id}
        return self._request("POST", "/v1/sessions/sweep", json_body=body)

    def resume(self, project_id):
        """Continuity resume view for a project (the continuity contract).

        Fetches the briefing (which lazily sweeps orphaned sessions)
        and the full latest handover, and returns ``{briefing,
        latest_handover, outstanding, next_agent_instructions,
        partial_warning, orphaned_sessions, conflicts, active_sessions,
        ...}``. When the latest handover is partial, its outstanding
        work is server-derived: ``partial_warning`` and
        ``outstanding_inferred`` are true and the content must be
        treated as inferred, never as the departing agent's confirmed
        intent.
        """
        briefing = self.get_briefing(project_id)
        latest = None
        summary = (briefing.get("continuity") or {}).get("latest_handover")
        if summary:
            try:
                latest = self.get_latest_handover(project_id)
            except TymelineNotFoundError:
                latest = None
        return build_resume_info(briefing, latest)

    def resume_session(self, project_id, **session_kwargs):
        """A capture session preloaded with the project's resume view:
        entering it fetches the briefing, records its manifest on the
        new server session, and makes the inherited outstanding work
        available on the session object."""
        session_kwargs.setdefault("resume", True)
        return Session(self, project_id, **session_kwargs)

    # -- reads ------------------------------------------------------------------
    def recall(self, tymeline_id):
        """Fetch one event by id."""
        return self._request("GET", f"/v1/events/{quote(str(tymeline_id), safe='')}")

    def search_memory(self, query="", *, project_id=None, type=None, status=None,
                      agent_id=None, include_archived=False, limit=50,
                      mode=None):
        """Search memories. ``mode="hybrid"``  ranks by the
        published hybrid weights incl. vector similarity under the
        server's active embedding model; the response carries
        ``score_components`` and ``search.embedding_model``.
        Hybrid results do not cursor-paginate."""
        params = {"q": query, "limit": limit}
        if mode is not None:
            params["mode"] = mode
        if project_id is not None:
            params["project_id"] = project_id
        if type is not None:
            params["type"] = type
        if status is not None:
            params["status"] = status
        if agent_id is not None:
            params["agent_id"] = agent_id
        if include_archived:
            params["include_archived"] = "true"
        return self._request("GET", "/v1/search", params=params)

    def search(self, query="", **kw):
        """Alias for :meth:`search_memory` (Phase 1 compatibility)."""
        return self.search_memory(query, **kw)

    def get_project_state(self, project_id):
        return self._request(
            "GET", f"/v1/projects/{quote(str(project_id), safe='')}/state")

    def get_state(self, project_id):
        """Alias for :meth:`get_project_state`."""
        return self.get_project_state(project_id)

    def get_timeline(self, project_id, *, type=None, status=None, agent_id=None,
                     limit=50, cursor=None):
        params = {"limit": limit}
        if type is not None:
            params["type"] = type
        if status is not None:
            params["status"] = status
        if agent_id is not None:
            params["agent_id"] = agent_id
        if cursor is not None:
            params["cursor"] = cursor
        return self._request(
            "GET", f"/v1/projects/{quote(str(project_id), safe='')}/timeline",
            params=params)

    def get_briefing(self, project_id):
        return self._request(
            "GET", f"/v1/projects/{quote(str(project_id), safe='')}/briefing")

    def verify(self, project_id=None):
        body = {} if project_id is None else {"project_id": project_id}
        return self._request("POST", "/v1/verify", json_body=body)

    def health(self):
        return self._request("GET", "/v1/health")

    # -- agent identity and key lifecycle (Phase 2 §5) -----------------------------
    # Administrative calls: they raise typed errors and never spool.
    # Registration is human-only; the server enforces authorisation for
    # the rest. Scopes are drawn from read, write, promote-propose and
    # promote (promote is human-only). Local agent keys receive
    # promote-propose by default; hosted keys need an explicit grant
    #.

    def register_agent(self, agent_id, *, kind="agent", display_name=None,
                       owner=None, model=None, provider=None,
                       capabilities=None, scopes=None, project_scopes=None):
        """Register an agent or human principal (human principals only).

        ``project_scopes`` maps project ids to scope lists and narrows
        ``scopes`` per project. Returns the created agent entry.
        """
        body = {"agent_id": agent_id, "kind": kind}
        for field, value in (("display_name", display_name),
                             ("owner", owner), ("model", model),
                             ("provider", provider),
                             ("capabilities", capabilities),
                             ("scopes", scopes),
                             ("project_scopes", project_scopes)):
            if value is not None:
                body[field] = value
        return self._request("POST", "/v1/agents", json_body=body)

    def list_agents(self):
        """List registered principals: ``{"agents": [...]}``."""
        return self._request("GET", "/v1/agents")

    def get_agent(self, agent_id):
        """Fetch one registry entry by id."""
        return self._request(
            "GET", f"/v1/agents/{quote(str(agent_id), safe='')}")

    def update_agent(self, agent_id, *, status=None, scopes=None,
                     project_scopes=None, display_name=None,
                     capabilities=None):
        """Patch a registry entry (``status`` is active or disabled).

        Only the fields given are sent; pass ``scopes=[]`` to clear a
        scope list. Raises :class:`ValueError` when nothing is given.
        """
        body = {}
        for field, value in (("status", status), ("scopes", scopes),
                             ("project_scopes", project_scopes),
                             ("display_name", display_name),
                             ("capabilities", capabilities)):
            if value is not None:
                body[field] = value
        if not body:
            raise ValueError(
                "update_agent requires at least one field to update")
        return self._request(
            "PATCH", f"/v1/agents/{quote(str(agent_id), safe='')}",
            json_body=body)

    def issue_key(self, agent_id, scopes, *, projects=None,
                  project_scopes=None, label=None):
        """Issue an API key for an agent.

        Returns ``{key_id, api_key, scopes, projects, created_at}``; the
        ``api_key`` secret is shown only here — store it immediately.
        ``projects`` restricts the key to those projects (omit for the
        server default); ``project_scopes`` narrows scopes per project.
        """
        body = {"scopes": list(scopes)}
        if projects is not None:
            body["projects"] = list(projects)
        if project_scopes is not None:
            body["project_scopes"] = project_scopes
        if label is not None:
            body["label"] = label
        return self._request(
            "POST", f"/v1/agents/{quote(str(agent_id), safe='')}/keys",
            json_body=body)

    def list_keys(self, agent_id):
        """List key metadata for an agent (never key secrets)."""
        return self._request(
            "GET", f"/v1/agents/{quote(str(agent_id), safe='')}/keys")

    def rotate_key(self, agent_id, key_id, *, grace_seconds=None):
        """Rotate a key: returns the replacement ``{key_id, api_key, ...}``.

        ``grace_seconds`` keeps the old key valid briefly so running
        agents can pick up the new secret; omit it for the server
        default.
        """
        body = {}
        if grace_seconds is not None:
            body["grace_seconds"] = grace_seconds
        return self._request(
            "POST",
            f"/v1/agents/{quote(str(agent_id), safe='')}/keys/"
            f"{quote(str(key_id), safe='')}/rotate",
            json_body=body)

    def revoke_key(self, agent_id, key_id):
        """Revoke a key immediately. Returns the server's revocation
        receipt (``key_id``, ``principal_id``, ``revoked_at``)."""
        return self._request(
            "DELETE",
            f"/v1/agents/{quote(str(agent_id), safe='')}/keys/"
            f"{quote(str(key_id), safe='')}")

    # -- spool --------------------------------------------------------------------
    def pending_spool_count(self) -> int:
        if self.spool is None:
            return 0
        return self.spool.pending_count()

    def _replay_entry(self, entry):
        """Replay one spool entry directly (no re-spooling).

        Returns the server response dict (for remember_global, the
        promotion response with the event ack under ``event``).
        """
        kind = entry["kind"]
        payload = entry["payload"]
        key = entry.get("idempotency_key")
        if kind == "event":
            return self._request("POST", "/v1/events", json_body=payload,
                                 idempotency_key=key)
        if kind == "promotion":
            return self._request("POST", "/v1/promotions", json_body=payload)
        if kind == "handover":
            return self._replay_handover(entry)
        if kind == "remember_global":
            event_key = payload.get("idempotency_key") or key
            ack = self._request("POST", "/v1/events", json_body=payload["event"],
                                idempotency_key=event_key)
            promotion = payload.get("promotion") or {}
            proposal = self._request("POST", "/v1/promotions", json_body={
                "source_ids": [ack["tymeline_id"]],
                "target_file": promotion.get("target_file", "CROSS_PROJECT_MEMORY.md"),
                "reason": promotion.get("reason", "")})
            return {"event": ack, "promotion": proposal}
        raise TymelineError(f"unknown spool kind: {kind}", code="unknown_spool_kind")

    def _replay_handover(self, entry):
        """Replay a handover spool entry.

        Structured entries resolve spool references against acked
        results, post to the session handover endpoint (falling back to
        the legacy project endpoint when the session is unknown — the
        legacy door adopts it), and repair a 422 by pruning unknown
        ids once before giving up."""
        payload = entry["payload"]
        session_id = payload.get("session_id")
        project_id = payload.get("project_id")
        structured = payload.get("structured")
        if structured is None:
            return self._request(
                "POST", f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                json_body={"session_id": session_id})
        acked = self.spool.acked_results() if self.spool else {}
        body, _unresolved = resolve_handover_refs(structured, acked)
        body.pop("session_id", None)
        try:
            return self._post_structured_handover(session_id, body)
        except TymelineNotFoundError:
            if not project_id:
                raise
            return self._request(
                "POST", f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                json_body={"session_id": session_id, **body})
        except TymelineHandoverValidationError as error:
            if not error.unknown_ids:
                raise
            pruned = prune_unknown_ids(body, error.unknown_ids)
            try:
                return self._post_structured_handover(session_id, pruned)
            except TymelineNotFoundError:
                if not project_id:
                    raise
                return self._request(
                    "POST",
                    f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                    json_body={"session_id": session_id, **pruned})

    @staticmethod
    def _result_id(kind, response):
        if not isinstance(response, dict):
            return None
        if kind == "remember_global":
            event = response.get("event") or {}
            return event.get("tymeline_id")
        if kind == "handover":
            if response.get("handover_id"):
                return response["handover_id"]
            handover_event = response.get("handover_event") or {}
            return handover_event.get("tymeline_id")
        return response.get("tymeline_id") or response.get("id")

    def _supersede_corrections(self, summary, corrections_by_session,
                               handover_sessions):
        """After replay: for each session whose late writes produced a
        handover correction, record the full handover that supersedes
        the partial (unless a structured handover for the session
        already replayed, which supersedes server-side)."""
        for session_id, info in corrections_by_session.items():
            if session_id in handover_sessions:
                continue
            entry = {"session_id": session_id,
                     "correction_ids": info["correction_ids"]}
            try:
                current = self.get_session_handover(session_id)
            except TymelineError as error:
                entry["error"] = error.to_dict()
                summary["corrections"].append(entry)
                continue
            if not current.get("partial"):
                summary["corrections"].append(entry)
                continue
            payload = merge_supersede_payload(
                current, info["records"], info["correction_ids"])
            try:
                result = self._post_structured_handover(session_id, payload)
            except TymelineError as error:
                entry["error"] = error.to_dict()
                summary["corrections"].append(entry)
                continue
            entry["superseding_handover_id"] = result.get("handover_id")
            entry["supersedes"] = result.get("supersedes") or []
            summary["corrections"].append(entry)
            summary["superseding_handovers"].append({
                "session_id": session_id,
                "handover_id": result.get("handover_id"),
                "supersedes": result.get("supersedes") or [],
                "correction_ids": info["correction_ids"]})
            for item in summary["results"]:
                if item.get("session_id") == session_id \
                        and item.get("correction_id"):
                    item["superseding_handover_id"] = result.get("handover_id")

    def flush_spool(self, supersede_corrections=None):
        """Replay pending spool entries in order.

        Stops at the first retryable failure (leaving the rest pending);
        permanently rejected entries (4xx other than 429) are dead-lettered
        and replay continues. Returns a summary dict with per-entry results.

         reconciliation: boundary acks report ``boundary_adopted`` /
        ``boundary_deduped`` and the canonical ``tymeline_id`` (adopted
        sessions are summarised under ``adopted_sessions``); an ack
        carrying ``correction_id`` means the write landed after orphan
        closure, and after replay the SDK records a structured handover
        superseding the partial (``corrections`` /
        ``superseding_handovers`` in the summary), unless
        ``supersede_corrections`` is false.
        """
        summary = {"replayed": 0, "dead_lettered": 0, "remaining": 0,
                   "results": [], "corrections": [],
                   "superseding_handovers": [], "adopted_sessions": []}
        if self.spool is None:
            return summary
        if supersede_corrections is None:
            supersede_corrections = self.supersede_corrections
        pending = self.spool.pending()
        acked = 0
        stopped = False
        corrections_by_session = {}
        handover_sessions = set()
        for entry in pending:
            payload = entry.get("payload") or {}
            session_id = payload.get("session_id")
            if entry["kind"] == "remember_global":
                session_id = (payload.get("event") or {}).get("session_id")
            base = {"spool_id": entry["spool_id"], "kind": entry["kind"]}
            if session_id:
                base["session_id"] = session_id
            if stopped:
                summary["results"].append({**base, "status": "pending"})
                continue
            try:
                response = self._replay_entry(entry)
            except TymelineError as error:
                if isinstance(error, TymelineNetworkError) or \
                        (error.status is not None and is_retryable_status(error.status)):
                    summary["results"].append(
                        {**base, "status": "pending", "error": error.to_dict()})
                    stopped = True
                    continue
                self.spool.dead_letter(entry, error.to_dict())
                acked += 1
                summary["dead_lettered"] += 1
                summary["results"].append(
                    {**base, "status": "dead", "error": error.to_dict()})
                continue
            result_id = self._result_id(entry["kind"], response)
            self.spool.ack(entry["spool_id"], result_id=result_id)
            acked += 1
            summary["replayed"] += 1
            result = {**base, "status": "replayed"}
            if result_id:
                result["tymeline_id"] = result_id
            if isinstance(response, dict):
                if response.get("boundary_deduped"):
                    result["boundary_deduped"] = True
                    result["canonical_tymeline_id"] = response.get("tymeline_id")
                if response.get("boundary_adopted"):
                    result["boundary_adopted"] = True
                    result["canonical_tymeline_id"] = response.get("tymeline_id")
                    title = payload.get("title") or ""
                    summary["adopted_sessions"].append({
                        "session_id": session_id,
                        "boundary": "start" if title == "Session started"
                        else "end" if title == "Session ended" else None,
                        "tymeline_id": response.get("tymeline_id")})
                if response.get("correction_id") and session_id:
                    result["correction_id"] = response["correction_id"]
                    info = corrections_by_session.setdefault(
                        session_id, {"correction_ids": [], "records": []})
                    info["correction_ids"].append(response["correction_id"])
                    record = replay_record_info(entry, response)
                    if record:
                        info["records"].append(record)
                elif session_id and session_id in corrections_by_session:
                    record = replay_record_info(entry, response)
                    if record:
                        corrections_by_session[session_id]["records"].append(record)
            if entry["kind"] == "handover" and session_id:
                handover_sessions.add(session_id)
            summary["results"].append(result)
        if supersede_corrections and corrections_by_session and not stopped:
            self._supersede_corrections(summary, corrections_by_session,
                                        handover_sessions)
        summary["remaining"] = self.spool.pending_count()
        if acked > 0 and (summary["remaining"] == 0 or acked >= 20):
            self.spool.compact()
        return summary

    # -- sessions -------------------------------------------------------------------
    def create_session(self, project_id, briefing_manifest_sha256=None):
        """Open a server-issued session for a project.

        Returns the session object (``session_id``, ``principal_id``,
        ``project_id``, ``status``, ``last_seen``, boundary record ids,
        ``briefing_manifest_sha256``, ...). Pass the manifest hash of
        the briefing the session starts from so the server records it
        on the canonical start boundary. Raises typed errors (unlike
        the :class:`Session` context manager, which falls back to a
        local id).
        """
        body = {"project_id": project_id}
        if briefing_manifest_sha256 is not None:
            body["briefing_manifest_sha256"] = briefing_manifest_sha256
        return self._request("POST", "/v1/sessions", json_body=body)

    def get_session(self, session_id):
        """Fetch a server session by id."""
        return self._request(
            "GET", f"/v1/sessions/{quote(str(session_id), safe='')}")

    def end_session(self, session_id):
        """End a server session; returns it with ``ended_at`` set."""
        return self._request(
            "POST", f"/v1/sessions/{quote(str(session_id), safe='')}/end",
            json_body={})

    def session(self, project_id, **session_kwargs) -> Session:
        """A capture session. Keyword options: ``heartbeat_interval``
        (seconds; 0 disables), ``handover_on_exit``, ``fetch_briefing``,
        ``resume``, ``supersede_corrections`` and
        ``next_agent_instructions``."""
        return Session(self, project_id, **session_kwargs)
