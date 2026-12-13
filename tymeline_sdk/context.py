"""Context assembly and briefing-summary helpers (Phase 2 spec
).

Standalone mixins for the shipped clients; the coordinator wires them
in by adding :class:`ContextMixin` to ``TymelineClient``'s bases and
:class:`AsyncContextMixin` to ``AsyncTymelineClient``'s bases (and
re-exporting the helpers from ``tymeline_sdk/__init__.py``). Response
dicts are returned exactly as received, matching the rest of the SDK;
the TypedDicts below document the shapes without narrowing them.

Coordinator note on headers: ``briefing(..., llm_api_key=...)`` sends
the caller's BYOK key in the ``X-LLM-API-Key`` header only — never
stored, never logged by the SDK. The current ``_request`` signature
takes no extra headers, so the mixins detect a ``headers`` parameter
on ``_request`` (the preferred wiring: add ``headers=None`` to
``_request``/``_request_with_retries`` and merge it over
``_headers()``) and otherwise fall back to a direct ``http.request``
with the client's own auth headers, mapping errors through
``error_from_response``. The fallback skips the retry/refresh loop
for that one call; wiring the parameter restores full parity.
"""
from __future__ import annotations

import inspect
from typing import TypedDict
from urllib.parse import quote

from .errors import error_from_response


class ScoreComponents(TypedDict, total=False):
    full_text: float
    vector: float
    recency: float
    importance: float


class ContextProvenance(TypedDict, total=False):
    path: str
    tymeline_id: str
    sha256: str
    line_start: int
    line_end: int


class ContextBlock(TypedDict, total=False):
    tymeline_id: str
    path: str
    project_id: str
    timestamp: str
    type: str
    status: str
    content: str
    tokens: int
    score: float
    score_components: ScoreComponents
    why_selected: str
    provenance: ContextProvenance
    superseded: bool


class ContextResponse(TypedDict, total=False):
    request_id: str
    project_id: str | None
    project_ids: list
    query: str
    token_budget: int
    tokens_used: int
    tokenizer: str
    blocks: list
    excluded_summary: dict
    budget: dict
    importance_source: str
    weights: dict
    debug: dict


def build_context_body(query, token_budget, *, project_id=None,
                       project_ids=None, filters=None, debug=False,
                       include_provenance=True, tokenizer=None):
    """Build the POST /v1/context body (snake_case wire format).

    Exactly one of ``project_id`` / ``project_ids`` is required.
    ``filters`` is passed through as given (keys: types, status,
    since, until, tags, agent_id, include_archived)."""
    if (project_id is None) == (project_ids is None):
        raise ValueError(
            "exactly one of project_id or project_ids is required")
    body = {"query": query, "token_budget": token_budget}
    if project_id is not None:
        body["project_id"] = project_id
    else:
        body["project_ids"] = list(project_ids)
    if filters is not None:
        body["filters"] = dict(filters)
    if debug:
        body["debug"] = True
    if not include_provenance:
        body["include_provenance"] = False
    if tokenizer is not None:
        body["tokenizer"] = tokenizer
    return body


def build_briefing_request(*, summary=False, llm_api_key=None, model=None):
    """(params, headers) for the briefing summary opt-in. The BYOK
    key travels in the X-LLM-API-Key header only."""
    params = {}
    if summary:
        params["summary"] = "true"
    if model is not None:
        params["model"] = model
    headers = {}
    if llm_api_key is not None:
        headers["X-LLM-API-Key"] = llm_api_key
    return params, headers


def _request_supports_headers(request_fn):
    try:
        return "headers" in inspect.signature(request_fn).parameters
    except (TypeError, ValueError):
        return False


def _parse_direct_response(resp):
    if 200 <= resp.status_code < 300:
        if not resp.content:
            return {}
        try:
            parsed = resp.json()
        except ValueError:
            return {"raw_text": resp.text}
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    raise error_from_response(resp.status_code, resp.headers, resp.text)


class ContextMixin:
    """Context + summary-capable briefing for TymelineClient."""

    def _context_request(self, method, path, *, json_body=None,
                         params=None, headers=None):
        if not headers:
            return self._request(method, path, json_body=json_body,
                                 params=params)
        if _request_supports_headers(self._request):
            return self._request(method, path, json_body=json_body,
                                 params=params, headers=headers)
        merged = {**self._headers(), **headers}
        resp = self.http.request(method, path, json=json_body,
                                 params=params, headers=merged)
        return _parse_direct_response(resp)

    def context(self, query, *, token_budget, project_id=None,
                project_ids=None, filters=None, debug=False,
                include_provenance=True, tokenizer=None):
        """Assemble ranked context within a token budget .

        Returns the server response dict: blocks with provenance and
        why-selected, ``tokens_used`` never above ``token_budget``.
        With ``debug=True`` the response adds per-candidate scores
        and exclusion reasons; ranking is identical either way .
        An empty ``query`` is browse mode (recency-ranked)."""
        body = build_context_body(
            query, token_budget, project_id=project_id,
            project_ids=project_ids, filters=filters, debug=debug,
            include_provenance=include_provenance, tokenizer=tokenizer)
        return self._request("POST", "/v1/context", json_body=body)

    def briefing(self, project_id, *, summary=False, llm_api_key=None,
                 model=None):
        """Pre-execution briefing , with the optional BYOK
        summary. The deterministic sections are always present; with
        ``summary=True`` the response adds a derived ``summary``
        field produced through ``llm_api_key`` (sent as the
        X-LLM-API-Key header for this call only, never stored)."""
        params, headers = build_briefing_request(
            summary=summary, llm_api_key=llm_api_key, model=model)
        return self._context_request(
            "GET",
            f"/v1/projects/{quote(str(project_id), safe='')}/briefing",
            params=params or None, headers=headers or None)


class AsyncContextMixin:
    """Async mirror of :class:`ContextMixin`."""

    async def _context_request(self, method, path, *, json_body=None,
                               params=None, headers=None):
        if not headers:
            return await self._request(method, path, json_body=json_body,
                                       params=params)
        if _request_supports_headers(self._request):
            return await self._request(method, path, json_body=json_body,
                                       params=params, headers=headers)
        merged = {**await self._headers(), **headers}
        resp = await self.http.request(method, path, json=json_body,
                                       params=params, headers=merged)
        return _parse_direct_response(resp)

    async def context(self, query, *, token_budget, project_id=None,
                      project_ids=None, filters=None, debug=False,
                      include_provenance=True, tokenizer=None):
        """Assemble ranked context within a token budget ."""
        body = build_context_body(
            query, token_budget, project_id=project_id,
            project_ids=project_ids, filters=filters, debug=debug,
            include_provenance=include_provenance, tokenizer=tokenizer)
        return await self._request("POST", "/v1/context", json_body=body)

    async def briefing(self, project_id, *, summary=False,
                       llm_api_key=None, model=None):
        """Pre-execution briefing with the optional BYOK summary."""
        params, headers = build_briefing_request(
            summary=summary, llm_api_key=llm_api_key, model=model)
        return await self._context_request(
            "GET",
            f"/v1/projects/{quote(str(project_id), safe='')}/briefing",
            params=params or None, headers=headers or None)
