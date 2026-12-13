"""Asynchronous Tymeline client (API v1).

Mirrors :class:`tymeline_sdk.TymelineClient` with the same retry,
redaction and spool semantics. Spool file operations are synchronous
(they are small, fsynced appends) and shared with the sync client, so a
spool written by either client replays through the other.

Authentication mirrors the sync client (``api_key``, ``access_token``
or ``token_provider``; one refresh-and-retry on 401), except that
``token_provider``, ``token_refresher`` and ``on_token_refresh`` may be
synchronous or asynchronous callables here.
"""
from __future__ import annotations

import asyncio
import inspect
import uuid
from urllib.parse import quote

import httpx

from .client import (USER_AGENT, build_event_body, check_auth_args,
                     compile_exclusions, default_spool_path,
                     interpret_refresh_result, is_retryable_status,
                     is_spoolable, make_async_http_client,
                     make_idempotency_key, prepare_text, retry_delay)
from .context import AsyncContextMixin
from .graph import AsyncGraphMixin
from .webhooks import AsyncWebhooksMixin
from .continuity import (HandoverTracker, build_handover_body,
                         build_resume_info, merge_supersede_payload,
                         prepare_handover_body, prepare_note_text,
                         prune_unknown_ids, replay_record_info,
                         resolve_handover_refs)
from .errors import (CaptureFiltered, TymelineAuthError, TymelineError,
                     TymelineHandoverValidationError, TymelineNetworkError,
                     TymelineNotFoundError, error_from_response,
                     error_from_transport)
from .oauth import refresh_tokens_async as _oauth_refresh_tokens_async
from .spool import Spool, SpoolError


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


class AsyncTymelineClient(AsyncContextMixin, AsyncGraphMixin,
                          AsyncWebhooksMixin):
    """Async client for the Tymeline REST API v1.

    ``sleep`` is an async callable used between retries (defaults to
    ``asyncio.sleep``); inject a fake in tests. Authentication arguments
    match :class:`tymeline_sdk.TymelineClient`; callbacks may be sync
    or async.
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
        self._sleep = sleep if sleep is not None else asyncio.sleep
        self.exclude_patterns = compile_exclusions(exclude_patterns)
        self.heartbeat_interval = float(heartbeat_interval)
        self.supersede_corrections = bool(supersede_corrections)
        self._owns_http = http_client is None
        self.http = http_client if http_client is not None else \
            make_async_http_client(self.base_url, timeout)
        if spool_path is False:
            self.spool = None
        else:
            path = spool_path if spool_path is not None else default_spool_path(agent_id)
            self.spool = Spool(path)

    async def aclose(self):
        if self._owns_http:
            await self.http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()
        return False

    # -- authentication ----------------------------------------------------------
    def update_tokens(self, access_token, refresh_token=None):
        """Replace the stored OAuth tokens (see the sync client)."""
        self._access_token = access_token
        self._refreshed_token = access_token
        if refresh_token is not None:
            self._refresh_token = refresh_token

    async def _resolve_token(self):
        if self._refreshed_token:
            return self._refreshed_token
        if self._token_provider is not None:
            return await _maybe_await(self._token_provider())
        return self._access_token

    async def _apply_refresh(self, result) -> bool:
        access, refresh = interpret_refresh_result(result)
        if access:
            self._access_token = access
            self._refreshed_token = access
        if refresh:
            self._refresh_token = refresh
        if isinstance(result, dict) and self._on_token_refresh is not None:
            await _maybe_await(self._on_token_refresh(result))
        return bool(access) or self._token_provider is not None

    async def _try_refresh(self) -> bool:
        try:
            if self._token_refresher is not None:
                result = await _maybe_await(self._token_refresher())
                return await self._apply_refresh(result)
            if self._oauth_client_id and self._refresh_token:
                tokens = await _oauth_refresh_tokens_async(
                    http_client=self.http,
                    refresh_token=self._refresh_token,
                    client_id=self._oauth_client_id, timeout=self.timeout)
                return await self._apply_refresh(tokens)
        except Exception:
            return False
        return False

    # -- transport -------------------------------------------------------------
    async def _headers(self, idempotency_key=None, extra_headers=None):
        headers = {"User-Agent": USER_AGENT}
        if self.api_key is not None:
            headers["X-API-Key"] = self.api_key
        else:
            token = await self._resolve_token()
            if not token:
                raise TymelineAuthError(
                    "no access token available (token_provider returned "
                    "an empty value)", status=401, code="missing_token")
            headers["Authorization"] = f"Bearer {token}"
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if extra_headers:
            for name, value in extra_headers.items():
                headers.setdefault(name, value)
        return headers

    async def _request(self, method, path, *, json_body=None, params=None,
                       idempotency_key=None, headers=None):
        try:
            return await self._request_with_retries(
                method, path, json_body=json_body, params=params,
                idempotency_key=idempotency_key, headers=headers)
        except TymelineAuthError:
            if await self._try_refresh():
                return await self._request_with_retries(
                    method, path, json_body=json_body, params=params,
                    idempotency_key=idempotency_key, headers=headers)
            raise

    async def _request_with_retries(self, method, path, *, json_body=None,
                                    params=None, idempotency_key=None,
                                    headers=None):
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self.http.request(
                    method, path, json=json_body, params=params,
                    headers=await self._headers(idempotency_key, headers))
            except httpx.TransportError as exc:
                last_error = error_from_transport(exc)
                if attempt < self.max_retries:
                    await self._sleep(retry_delay(attempt, self.backoff_base))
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
                await self._sleep(retry_delay(attempt, self.backoff_base, resp.headers))
                continue
            raise error
        raise last_error  # pragma: no cover

    def _spool_write(self, kind, payload, idempotency_key, error):
        if self.spool is None or not is_spoolable(error):
            raise error
        try:
            entry = self.spool.append(kind, payload, idempotency_key)
        except (SpoolError, OSError):
            raise error
        return {"spooled": True, "spool_id": entry["spool_id"],
                "idempotency_key": idempotency_key}

    # -- writes ------------------------------------------------------------------
    async def remember(self, project_id, type, sections, *, title=None,
                       status="completed", sensitivity="normal",
                       relationships=None, tags=None, session_id=None,
                       timestamp=None, idempotency_key=None):
        key = idempotency_key or make_idempotency_key(self.agent_id)
        try:
            body = build_event_body(
                self.agent_id, project_id, type, sections, title=title,
                status=status, sensitivity=sensitivity,
                relationships=relationships, tags=tags, session_id=session_id,
                timestamp=timestamp, exclusions=self.exclude_patterns)
        except CaptureFiltered:
            return {"filtered": True}
        try:
            return await self._request("POST", "/v1/events", json_body=body,
                                       idempotency_key=key)
        except TymelineError as error:
            return self._spool_write("event", body, key, error)

    async def append_timeline(self, project_id, sections, **kw):
        kw.pop("type", None)
        kw.pop("type_", None)
        return await self.remember(project_id, "timeline_event", sections, **kw)

    async def record_event(self, project_id, title, sections, *,
                           type_="timeline_event", status="completed",
                           sensitivity="normal", session_id=None,
                           relationships=None, tags=None, timestamp=None,
                           idempotency_key=None):
        return await self.remember(
            project_id, type_, sections, title=title, status=status,
            sensitivity=sensitivity, relationships=relationships, tags=tags,
            session_id=session_id, timestamp=timestamp,
            idempotency_key=idempotency_key)

    async def propose_promotion(self, source_ids,
                                target="CROSS_PROJECT_MEMORY.md", reason=""):
        """Propose a promotion; requires the ``promote-propose`` scope
        (403 otherwise, raised as :class:`TymelinePermissionError`)."""
        key = make_idempotency_key(self.agent_id)
        try:
            clean_reason = prepare_text(reason or "", self.exclude_patterns, "reason")
        except CaptureFiltered:
            return {"filtered": True}
        payload = {"source_ids": list(source_ids), "target_file": target,
                   "reason": clean_reason}
        try:
            return await self._request("POST", "/v1/promotions", json_body=payload)
        except TymelineError as error:
            return self._spool_write("promotion", payload, key, error)

    async def remember_global(self, project_id, title, sections, *, reason="",
                              sensitivity="sensitive", session_id=None,
                              idempotency_key=None):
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
            ack = await self._request("POST", "/v1/events", json_body=body,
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
            proposal = await self._request("POST", "/v1/promotions",
                                           json_body=promotion_payload)
        except TymelineError as error:
            result = self._spool_write("promotion", promotion_payload, key, error)
            return {"event": ack, "promotion": None, "spooled": True,
                    "spool_id": result["spool_id"], "idempotency_key": key}
        return {"event": ack, "promotion": proposal}

    async def create_handover(self, project_id, session_id, structured=None):
        """Legacy handover call; with ``structured`` the  fields
        are validated by the server (see the sync client)."""
        key = make_idempotency_key(self.agent_id)
        payload = {"project_id": project_id, "session_id": session_id}
        body = {"session_id": session_id}
        if structured is not None:
            body.update(prepare_handover_body(structured,
                                              self.exclude_patterns))
            payload["structured"] = body
        try:
            return await self._request(
                "POST", f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                json_body=body)
        except TymelineError as error:
            return self._spool_write("handover", payload, key, error)

    # -- session continuity (the continuity contract) --------------------------------------
    async def _post_structured_handover(self, session_id, body):
        return await self._request(
            "POST",
            f"/v1/sessions/{quote(str(session_id), safe='')}/handover",
            json_body=body)

    async def create_structured_handover(self, session_id, payload=None, *,
                                         project_id=None, completed=None,
                                         in_progress=None, decisions=None,
                                         blockers=None, outstanding=None,
                                         next_agent_instructions=None,
                                         failed_approaches=None):
        """Record the structured handover for a session (see the sync
        client for the full contract)."""
        body = build_handover_body(
            payload, self.exclude_patterns, completed=completed,
            in_progress=in_progress, decisions=decisions, blockers=blockers,
            outstanding=outstanding,
            next_agent_instructions=next_agent_instructions,
            failed_approaches=failed_approaches)
        key = make_idempotency_key(self.agent_id)
        spool_payload = {"project_id": project_id, "session_id": session_id,
                         "structured": body, "session_endpoint": True}
        resolved, unresolved = resolve_handover_refs(
            body, self.spool.acked_results() if self.spool else {})
        if unresolved:
            if self.spool is None:
                raise TymelineNetworkError(
                    "handover references spooled writes but spooling is "
                    "disabled", code="network_error")
            entry = self.spool.append("handover", spool_payload, key)
            return {"spooled": True, "spool_id": entry["spool_id"],
                    "idempotency_key": key}
        try:
            return await self._post_structured_handover(session_id, resolved)
        except TymelineError as error:
            return self._spool_write("handover", spool_payload, key, error)

    async def heartbeat(self, session_id):
        """Refresh a server session's ``last_seen`` (owner only)."""
        return await self._request(
            "POST",
            f"/v1/sessions/{quote(str(session_id), safe='')}/heartbeat",
            json_body={})

    async def get_latest_handover(self, project_id):
        """The project's latest handover (full structured record)."""
        return await self._request(
            "GET",
            f"/v1/projects/{quote(str(project_id), safe='')}/handover/latest")

    async def get_session_handover(self, session_id):
        """The handover recorded for one session, with corrections."""
        return await self._request(
            "GET",
            f"/v1/sessions/{quote(str(session_id), safe='')}/handover")

    async def list_sessions(self, project_id, state=None):
        """List a project's sessions, optionally filtered by state."""
        params = {"state": state} if state is not None else None
        return await self._request(
            "GET",
            f"/v1/projects/{quote(str(project_id), safe='')}/sessions",
            params=params)

    async def sweep_sessions(self, project_id=None):
        """Run the orphan sweep (human principals only)."""
        body = {} if project_id is None else {"project_id": project_id}
        return await self._request("POST", "/v1/sessions/sweep",
                                   json_body=body)

    async def resume(self, project_id):
        """Continuity resume view for a project (see the sync client)."""
        briefing = await self.get_briefing(project_id)
        latest = None
        summary = (briefing.get("continuity") or {}).get("latest_handover")
        if summary:
            try:
                latest = await self.get_latest_handover(project_id)
            except TymelineNotFoundError:
                latest = None
        return build_resume_info(briefing, latest)

    def resume_session(self, project_id, **session_kwargs):
        """A capture session preloaded with the project's resume view."""
        session_kwargs.setdefault("resume", True)
        return AsyncSession(self, project_id, **session_kwargs)

    # -- reads ---------------------------------------------------------------------
    async def recall(self, tymeline_id):
        return await self._request(
            "GET", f"/v1/events/{quote(str(tymeline_id), safe='')}")

    async def search_memory(self, query="", *, project_id=None, type=None,
                            status=None, agent_id=None, include_archived=False,
                            limit=50, mode=None):
        """Search memories; ``mode="hybrid"`` selects  hybrid
        ranking (vector similarity under the active embedding
        model, no cursor pagination)."""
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
        return await self._request("GET", "/v1/search", params=params)

    async def search(self, query="", **kw):
        return await self.search_memory(query, **kw)

    async def get_project_state(self, project_id):
        return await self._request(
            "GET", f"/v1/projects/{quote(str(project_id), safe='')}/state")

    async def get_state(self, project_id):
        return await self.get_project_state(project_id)

    async def get_timeline(self, project_id, *, type=None, status=None,
                           agent_id=None, limit=50, cursor=None):
        params = {"limit": limit}
        if type is not None:
            params["type"] = type
        if status is not None:
            params["status"] = status
        if agent_id is not None:
            params["agent_id"] = agent_id
        if cursor is not None:
            params["cursor"] = cursor
        return await self._request(
            "GET", f"/v1/projects/{quote(str(project_id), safe='')}/timeline",
            params=params)

    async def get_briefing(self, project_id):
        return await self._request(
            "GET", f"/v1/projects/{quote(str(project_id), safe='')}/briefing")

    async def verify(self, project_id=None):
        body = {} if project_id is None else {"project_id": project_id}
        return await self._request("POST", "/v1/verify", json_body=body)

    async def health(self):
        return await self._request("GET", "/v1/health")

    # -- agent identity and key lifecycle (Phase 2 §5) -----------------------------
    async def register_agent(self, agent_id, *, kind="agent",
                             display_name=None, owner=None, model=None,
                             provider=None, capabilities=None, scopes=None,
                             project_scopes=None):
        """Register an agent or human principal (human principals only)."""
        body = {"agent_id": agent_id, "kind": kind}
        for field, value in (("display_name", display_name),
                             ("owner", owner), ("model", model),
                             ("provider", provider),
                             ("capabilities", capabilities),
                             ("scopes", scopes),
                             ("project_scopes", project_scopes)):
            if value is not None:
                body[field] = value
        return await self._request("POST", "/v1/agents", json_body=body)

    async def list_agents(self):
        """List registered principals: ``{"agents": [...]}``."""
        return await self._request("GET", "/v1/agents")

    async def get_agent(self, agent_id):
        """Fetch one registry entry by id."""
        return await self._request(
            "GET", f"/v1/agents/{quote(str(agent_id), safe='')}")

    async def update_agent(self, agent_id, *, status=None, scopes=None,
                           project_scopes=None, display_name=None,
                           capabilities=None):
        """Patch a registry entry; only the fields given are sent."""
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
        return await self._request(
            "PATCH", f"/v1/agents/{quote(str(agent_id), safe='')}",
            json_body=body)

    async def issue_key(self, agent_id, scopes, *, projects=None,
                        project_scopes=None, label=None):
        """Issue an API key; the returned ``api_key`` is shown only once."""
        body = {"scopes": list(scopes)}
        if projects is not None:
            body["projects"] = list(projects)
        if project_scopes is not None:
            body["project_scopes"] = project_scopes
        if label is not None:
            body["label"] = label
        return await self._request(
            "POST", f"/v1/agents/{quote(str(agent_id), safe='')}/keys",
            json_body=body)

    async def list_keys(self, agent_id):
        """List key metadata for an agent (never key secrets)."""
        return await self._request(
            "GET", f"/v1/agents/{quote(str(agent_id), safe='')}/keys")

    async def rotate_key(self, agent_id, key_id, *, grace_seconds=None):
        """Rotate a key, optionally keeping the old one valid briefly."""
        body = {}
        if grace_seconds is not None:
            body["grace_seconds"] = grace_seconds
        return await self._request(
            "POST",
            f"/v1/agents/{quote(str(agent_id), safe='')}/keys/"
            f"{quote(str(key_id), safe='')}/rotate",
            json_body=body)

    async def revoke_key(self, agent_id, key_id):
        """Revoke a key immediately; returns the revocation receipt."""
        return await self._request(
            "DELETE",
            f"/v1/agents/{quote(str(agent_id), safe='')}/keys/"
            f"{quote(str(key_id), safe='')}")

    # -- sessions -------------------------------------------------------------------
    async def create_session(self, project_id, briefing_manifest_sha256=None):
        """Open a server-issued session for a project, optionally
        recording the briefing manifest it starts from."""
        body = {"project_id": project_id}
        if briefing_manifest_sha256 is not None:
            body["briefing_manifest_sha256"] = briefing_manifest_sha256
        return await self._request("POST", "/v1/sessions", json_body=body)

    async def get_session(self, session_id):
        """Fetch a server session by id."""
        return await self._request(
            "GET", f"/v1/sessions/{quote(str(session_id), safe='')}")

    async def end_session(self, session_id):
        """End a server session; returns it with ``ended_at`` set."""
        return await self._request(
            "POST", f"/v1/sessions/{quote(str(session_id), safe='')}/end",
            json_body={})

    # -- spool -----------------------------------------------------------------------
    def pending_spool_count(self) -> int:
        if self.spool is None:
            return 0
        return self.spool.pending_count()

    async def _replay_entry(self, entry):
        kind = entry["kind"]
        payload = entry["payload"]
        key = entry.get("idempotency_key")
        if kind == "event":
            return await self._request("POST", "/v1/events", json_body=payload,
                                       idempotency_key=key)
        if kind == "promotion":
            return await self._request("POST", "/v1/promotions", json_body=payload)
        if kind == "handover":
            return await self._replay_handover(entry)
        if kind == "remember_global":
            event_key = payload.get("idempotency_key") or key
            ack = await self._request("POST", "/v1/events",
                                      json_body=payload["event"],
                                      idempotency_key=event_key)
            promotion = payload.get("promotion") or {}
            proposal = await self._request("POST", "/v1/promotions", json_body={
                "source_ids": [ack["tymeline_id"]],
                "target_file": promotion.get("target_file", "CROSS_PROJECT_MEMORY.md"),
                "reason": promotion.get("reason", "")})
            return {"event": ack, "promotion": proposal}
        raise TymelineError(f"unknown spool kind: {kind}", code="unknown_spool_kind")

    async def _replay_handover(self, entry):
        """Replay a handover entry (see the sync client)."""
        payload = entry["payload"]
        session_id = payload.get("session_id")
        project_id = payload.get("project_id")
        structured = payload.get("structured")
        if structured is None:
            return await self._request(
                "POST", f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                json_body={"session_id": session_id})
        acked = self.spool.acked_results() if self.spool else {}
        body, _unresolved = resolve_handover_refs(structured, acked)
        body.pop("session_id", None)
        try:
            return await self._post_structured_handover(session_id, body)
        except TymelineNotFoundError:
            if not project_id:
                raise
            return await self._request(
                "POST", f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                json_body={"session_id": session_id, **body})
        except TymelineHandoverValidationError as error:
            if not error.unknown_ids:
                raise
            pruned = prune_unknown_ids(body, error.unknown_ids)
            try:
                return await self._post_structured_handover(session_id, pruned)
            except TymelineNotFoundError:
                if not project_id:
                    raise
                return await self._request(
                    "POST",
                    f"/v1/projects/{quote(str(project_id), safe='')}/handover",
                    json_body={"session_id": session_id, **pruned})

    @staticmethod
    def _result_id(kind, response):
        if not isinstance(response, dict):
            return None
        if kind == "remember_global":
            return (response.get("event") or {}).get("tymeline_id")
        if kind == "handover":
            if response.get("handover_id"):
                return response["handover_id"]
            return (response.get("handover_event") or {}).get("tymeline_id")
        return response.get("tymeline_id") or response.get("id")

    async def _supersede_corrections(self, summary, corrections_by_session,
                                     handover_sessions):
        for session_id, info in corrections_by_session.items():
            if session_id in handover_sessions:
                continue
            entry = {"session_id": session_id,
                     "correction_ids": info["correction_ids"]}
            try:
                current = await self.get_session_handover(session_id)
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
                result = await self._post_structured_handover(session_id, payload)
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

    async def flush_spool(self, supersede_corrections=None):
        """Replay pending spool entries in order (see the sync client
        for the  reconciliation contract)."""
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
                response = await self._replay_entry(entry)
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
            await self._supersede_corrections(summary, corrections_by_session,
                                              handover_sessions)
        summary["remaining"] = self.spool.pending_count()
        if acked > 0 and (summary["remaining"] == 0 or acked >= 20):
            self.spool.compact()
        return summary

    def session(self, project_id, **session_kwargs):
        return AsyncSession(self, project_id, **session_kwargs)


class AsyncSession:
    """Async context manager emitting capture hooks automatically.

    Mirrors :class:`tymeline_sdk.Session`, including the 
    continuity protocol: briefing-first entry with the manifest
    recorded on the server session, server-canonical boundaries (no
    SDK boundary events for server-issued sessions), an asyncio
    heartbeat task (failures recorded, never raised), tracked work and
    a structured handover on clean exit with plain-end fallback on
    validation failure. Offline sessions spool boundary events and the
    handover in order, exactly as before.
    """

    def __init__(self, client: AsyncTymelineClient, project_id, *,
                 heartbeat_interval=None, handover_on_exit=True,
                 fetch_briefing=True, resume=False,
                 supersede_corrections=True, next_agent_instructions=None):
        self.client = client
        self.project_id = project_id
        self.session_id = f"SES-{uuid.uuid4().hex[:20].upper()}"
        self.heartbeat_interval = float(
            client.heartbeat_interval if heartbeat_interval is None
            else heartbeat_interval)
        self.handover_on_exit = bool(handover_on_exit)
        self.fetch_briefing = bool(fetch_briefing)
        self.resume_requested = bool(resume)
        self.supersede_corrections = bool(supersede_corrections)
        self.spooled = []
        self.server_issued = False
        self.server_session = None
        self.end_session_error = None
        self.handover_error = None
        self.handover_result = None
        self.briefing = None
        self.briefing_error = None
        self.briefing_manifest_sha256 = None
        self.resume_info = None
        self.inherited_outstanding = []
        self.outstanding_inferred = False
        self.partial_warning = False
        self.inherited_next_agent_instructions = ""
        self.heartbeat_errors = []
        self.heartbeat_count = 0
        self.corrections = []
        self.canonical_boundaries = {}
        self.superseding_handover = None
        self.filtered_notes = 0
        self._tracker = HandoverTracker()
        self._next_agent_instructions = next_agent_instructions
        self._heartbeat_task = None
        self._entered = False
        self._exited = False

    @property
    def completed_ids(self):
        return list(self._tracker.completed)

    @property
    def decision_ids(self):
        return list(self._tracker.decisions)

    @property
    def in_progress(self):
        return [{"task_id": ref, "status": status}
                for ref, status in self._tracker.in_progress.items()]

    @property
    def blockers(self):
        return list(self._tracker.blockers)

    @property
    def outstanding_items(self):
        return list(self._tracker.outstanding)

    @property
    def last_heartbeat_error(self):
        return self.heartbeat_errors[-1] if self.heartbeat_errors else None

    def _track(self, result):
        if isinstance(result, dict):
            if result.get("spooled"):
                self.spooled.append(result)
            if result.get("correction_id"):
                self.corrections.append(result["correction_id"])
        return result

    def _track_write(self, result, *, type_, status, sections,
                     outstanding=None):
        self._track(result)
        self._tracker.track_write(result, type_=type_, status=status,
                                  sections=sections,
                                  outstanding=outstanding)
        return result

    def _apply_resume_info(self, info):
        self.resume_info = info
        self.inherited_outstanding = list(info.get("outstanding") or [])
        self.outstanding_inferred = bool(info.get("outstanding_inferred"))
        self.partial_warning = bool(info.get("partial_warning"))
        self.inherited_next_agent_instructions = \
            info.get("next_agent_instructions") or ""
        return info

    async def _fetch_briefing(self):
        try:
            self.briefing = await self.client.get_briefing(self.project_id)
        except TymelineError as error:
            self.briefing_error = error
            return
        info = build_resume_info(self.briefing)
        self.briefing_manifest_sha256 = info.get("briefing_manifest_sha256")
        self._apply_resume_info(info)

    async def _open_server_session(self):
        try:
            record = await self.client.create_session(
                self.project_id,
                briefing_manifest_sha256=self.briefing_manifest_sha256)
        except TymelineError:
            return
        session_id = record.get("session_id") if isinstance(record, dict) \
            else None
        if session_id:
            self.session_id = session_id
            self.server_session = record
            self.server_issued = True

    async def _emit_boundary(self, kind, exc_type=None):
        if kind == "start":
            return self._track(await self.client.record_event(
                self.project_id, "Session started",
                {"Action": "Agent session started.",
                 "Reason": "Automatic capture: session_start hook.",
                 "Execution": f"Session {self.session_id} opened by {self.client.agent_id}.",
                 "Outcome": "Session active.",
                 "Decisions": "None",
                 "Outstanding actions": "None",
                 "Next agent instructions": "Continue the current task."},
                status="started", session_id=self.session_id))
        outstanding = "; ".join(self._tracker.outstanding) \
            if self._tracker.outstanding else "None"
        return self._track(await self.client.record_event(
            self.project_id, "Session ended",
            {"Action": "Agent session ended; handover recorded.",
             "Reason": "Automatic capture: session_end hook.",
             "Execution": "Session closed; handover package requested.",
             "Outcome": "Failed with exception." if exc_type else "Session completed.",
             "Decisions": "None",
             "Outstanding actions": outstanding,
             "Next agent instructions": self._next_instructions(exc_type)},
            status="failed" if exc_type else "completed",
            session_id=self.session_id))

    async def _heartbeat_loop(self):
        while True:
            await asyncio.sleep(self.heartbeat_interval)
            try:
                await self.client.heartbeat(self.session_id)
                self.heartbeat_count += 1
            except asyncio.CancelledError:
                raise
            except Exception as error:  # recorded, never raised
                self.heartbeat_errors.append(error)

    def _start_heartbeat(self):
        if not self.server_issued or self.heartbeat_interval <= 0:
            return
        self._heartbeat_task = asyncio.ensure_future(self._heartbeat_loop())

    async def _stop_heartbeat(self):
        task = self._heartbeat_task
        self._heartbeat_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def heartbeat_now(self):
        """Send one heartbeat immediately; returns the session object."""
        record = await self.client.heartbeat(self.session_id)
        self.heartbeat_count += 1
        if isinstance(record, dict):
            self.server_session = record
        return record

    def _next_instructions(self, exc_type=None):
        if self._next_agent_instructions:
            return self._next_agent_instructions
        if exc_type is not None:
            return (f"The previous session ended with an exception "
                    f"({exc_type.__name__}); review its records and "
                    "continue the outstanding work.")
        if self._tracker.outstanding:
            return ("Continue outstanding work: "
                    + "; ".join(self._tracker.outstanding))
        return "Read PROJECT_STATE.md and continue outstanding actions."

    def handover_payload(self, exc_type=None):
        """The structured handover payload tracked so far."""
        if exc_type is not None:
            HandoverTracker.add(
                self._tracker.blockers,
                f"Session ended with exception: {exc_type.__name__}")
        return self._tracker.payload(self._next_instructions(exc_type))

    async def handover(self, payload=None):
        """Record the structured handover now (see the sync Session)."""
        body = payload if payload is not None else self.handover_payload()
        if self.server_issued:
            result = await self.client.create_structured_handover(
                self.session_id, payload=body, project_id=self.project_id)
        else:
            result = await self.client.create_handover(
                self.project_id, self.session_id, structured=body)
        self._track(result)
        if isinstance(result, dict) and not result.get("spooled"):
            self.handover_result = result
            if isinstance(result.get("session"), dict):
                self.server_session = result["session"]
        return result

    async def _close_with_handover(self, exc_type):
        try:
            result = await self.handover(self.handover_payload(exc_type))
        except TymelineError as error:
            self.handover_error = error
            await self._plain_end()
            return
        if isinstance(result, dict) and result.get("spooled"):
            self.handover_result = result

    async def _plain_end(self):
        if self.server_issued:
            try:
                self.server_session = await self.client.end_session(
                    self.session_id)
            except TymelineError as error:
                self.end_session_error = error
        else:
            try:
                self._track(await self.client.create_handover(
                    self.project_id, self.session_id))
            except TymelineError as error:
                self.end_session_error = error

    async def __aenter__(self):
        if self._entered:
            return self
        self._entered = True
        if self.fetch_briefing:
            await self._fetch_briefing()
        await self._open_server_session()
        if self.server_issued:
            self._start_heartbeat()
        else:
            await self._emit_boundary("start")
        if self.resume_requested and self.resume_info is None \
                and self.briefing is not None:
            self._apply_resume_info(build_resume_info(self.briefing))
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._exited:
            return False
        self._exited = True
        await self._stop_heartbeat()
        if self.server_issued:
            if self.handover_on_exit:
                await self._close_with_handover(exc_type)
            else:
                await self._plain_end()
        else:
            await self._emit_boundary("end", exc_type)
            if self.handover_on_exit:
                await self._close_with_handover(exc_type)
        return False

    async def resume(self):
        """Fetch the resume view and make inherited work available."""
        return self._apply_resume_info(
            await self.client.resume(self.project_id))

    async def flush_spool(self):
        """Replay the spool and adopt canonical ids / superseding
        handovers for this session."""
        summary = await self.client.flush_spool(
            supersede_corrections=self.supersede_corrections)
        for adopted in summary.get("adopted_sessions", []):
            if adopted.get("session_id") == self.session_id \
                    and adopted.get("boundary"):
                self.canonical_boundaries[adopted["boundary"]] = \
                    adopted["tymeline_id"]
        for item in summary.get("results", []):
            if item.get("session_id") == self.session_id \
                    and item.get("correction_id"):
                self.corrections.append(item["correction_id"])
        for superseding in summary.get("superseding_handovers", []):
            if superseding.get("session_id") == self.session_id:
                self.superseding_handover = superseding
        return summary

    async def action_completed(self, title, sections, *, outstanding=None, **kw):
        return self._track_write(
            await self.client.record_event(self.project_id, title, sections,
                                           session_id=self.session_id, **kw),
            type_=kw.get("type_", "timeline_event"),
            status=kw.get("status", "completed"), sections=sections,
            outstanding=outstanding)

    async def decision_made(self, title, sections, **kw):
        return self._track_write(
            await self.client.record_event(self.project_id, title, sections,
                                           type_="decision",
                                           session_id=self.session_id, **kw),
            type_="decision", status=kw.get("status", "completed"),
            sections=sections)

    async def task_state_change(self, title, sections, *, status,
                                outstanding=None, **kw):
        return self._track_write(
            await self.client.record_event(self.project_id, title, sections,
                                           type_="task", status=status,
                                           session_id=self.session_id, **kw),
            type_="task", status=status, sections=sections,
            outstanding=outstanding)

    async def remember_global(self, title, sections, **kw):
        return self._track(await self.client.remember_global(
            self.project_id, title, sections, session_id=self.session_id, **kw))

    def _note_text(self, text):
        try:
            return prepare_note_text(text, self.client.exclude_patterns, "note")
        except CaptureFiltered:
            self.filtered_notes += 1
            return None

    def note_outstanding(self, text):
        cleaned = self._note_text(text)
        if cleaned:
            HandoverTracker.add(self._tracker.outstanding, cleaned)

    def note_blocker(self, text):
        cleaned = self._note_text(text)
        if cleaned:
            HandoverTracker.add(self._tracker.blockers, cleaned)

    def note_failed_approach(self, text):
        cleaned = self._note_text(text)
        if cleaned:
            HandoverTracker.add(self._tracker.failed_approaches, cleaned)

    def note_completed(self, tymeline_id):
        HandoverTracker.add(self._tracker.completed, str(tymeline_id))
        self._tracker.in_progress.pop(str(tymeline_id), None)

    def note_decision(self, tymeline_id):
        HandoverTracker.add(self._tracker.decisions, str(tymeline_id))

    def note_in_progress(self, task_id, status="started"):
        self._tracker.in_progress[str(task_id)] = status

    def set_next_agent_instructions(self, text):
        cleaned = self._note_text(text)
        if cleaned:
            self._next_agent_instructions = cleaned
