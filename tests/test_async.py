"""Async client tests (asyncio.run; no pytest-asyncio dependency)."""
import asyncio
import json
from urllib.parse import parse_qs

import httpx
import pytest

from tymeline_sdk import (AsyncTymelineClient, TymelineAuthError,
                          exchange_code_async, refresh_tokens_async,
                          revoke_token_async)

SECTIONS = {"Action": "Async work.", "Reason": "Testing.",
            "Execution": "Ran.", "Outcome": "Works.", "Decisions": "None",
            "Outstanding actions": "None",
            "Next agent instructions": "Continue."}


async def _no_sleep(delay):
    return None


def _client(handler, tmp_path, **kw):
    kw.setdefault("sleep", _no_sleep)
    kw.setdefault("spool_path", str(tmp_path / "async-spool.jsonl"))
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                             base_url="http://testserver")
    if not any(k in kw for k in
               ("api_key", "access_token", "token_provider")):
        kw["api_key"] = "test-key"
    return AsyncTymelineClient(agent_id="sdk-agent", http_client=http, **kw)


def test_async_remember_and_reads(tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/v1/events" and request.method == "POST":
            return httpx.Response(201, json={"tymeline_id": "TYM-A1"})
        return httpx.Response(200, json={"status": "ok"})

    async def run():
        client = _client(handler, tmp_path)
        ack = await client.remember("demo", "timeline_event", SECTIONS,
                                    title="Async event")
        assert ack["tymeline_id"] == "TYM-A1"
        assert (await client.health())["status"] == "ok"
        await client.aclose()

    asyncio.run(run())
    assert requests[0].headers["User-Agent"] == "tymeline-sdk-python/0.7.1"


def test_async_offline_spool_and_flush(tmp_path):
    state = {"down": True}
    replayed = []

    def handler(request):
        if state["down"]:
            raise httpx.ConnectError("down", request=request)
        replayed.append(json.loads(request.content)["title"])
        return httpx.Response(201, json={"tymeline_id": "TYM-A2"})

    async def run():
        client = _client(handler, tmp_path, max_retries=0)
        result = await client.remember("demo", "timeline_event", SECTIONS,
                                       title="Async offline")
        assert result["spooled"] is True
        assert client.pending_spool_count() == 1
        state["down"] = False
        summary = await client.flush_spool()
        assert summary["replayed"] == 1
        assert summary["remaining"] == 0
        await client.aclose()

    asyncio.run(run())
    assert replayed == ["Async offline"]


def test_async_session(tmp_path):
    titles = []

    def handler(request):
        if request.url.path == "/v1/events":
            titles.append(json.loads(request.content)["title"])
            return httpx.Response(201, json={"tymeline_id": "TYM-A3"})
        return httpx.Response(200, json={"state": {}, "handover_event": {}})

    async def run():
        client = _client(handler, tmp_path)
        async with client.session("demo") as session:
            await session.action_completed("Async action", SECTIONS)
        assert session.spooled == []
        # The mock returns no session_id, so the local fallback applies.
        assert session.server_issued is False
        await client.aclose()

    asyncio.run(run())
    assert titles == ["Session started", "Async action", "Session ended"]


# -- : token auth, refresh, administration, server sessions -------------------

def test_async_bearer_and_async_token_provider(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"status": "ok"})

    async def provider():
        return "async-token"

    async def run():
        client = _client(handler, tmp_path, token_provider=provider)
        assert (await client.health())["status"] == "ok"
        await client.aclose()

    asyncio.run(run())
    assert seen == ["Bearer async-token"]


def test_async_401_refresh_with_async_refresher(tmp_path):
    persisted = []

    def handler(request):
        if request.headers.get("Authorization") == "Bearer fresh":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(401, json={"code": 401, "message": "stale",
                                         "request_id": "r-401"})

    async def refresher():
        return {"access_token": "fresh", "refresh_token": "r2"}

    async def on_refresh(tokens):
        persisted.append(tokens)

    async def run():
        client = _client(handler, tmp_path, access_token="stale",
                         token_refresher=refresher,
                         on_token_refresh=on_refresh)
        assert (await client.health())["status"] == "ok"
        await client.aclose()

    asyncio.run(run())
    assert persisted == [{"access_token": "fresh", "refresh_token": "r2"}]


def test_async_401_refresh_via_oauth_helper(tmp_path):
    forms = []

    def handler(request):
        if request.url.path == "/oauth/token":
            forms.append(parse_qs(request.content.decode()))
            return httpx.Response(200, json={"access_token": "fresh",
                                             "refresh_token": "r2"})
        if request.headers.get("Authorization") == "Bearer fresh":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(401, json={"code": 401, "message": "stale",
                                         "request_id": "r-401"})

    async def run():
        client = _client(handler, tmp_path, access_token="stale",
                         refresh_token="r1", oauth_client_id="cli")
        assert (await client.health())["status"] == "ok"
        await client.aclose()

    asyncio.run(run())
    assert forms == [{"grant_type": ["refresh_token"],
                      "refresh_token": ["r1"], "client_id": ["cli"]}]


def test_async_401_without_refresh_raises(tmp_path):
    def handler(request):
        return httpx.Response(401, json={"code": 401, "message": "stale",
                                         "request_id": "r-401"})

    async def run():
        client = _client(handler, tmp_path, access_token="stale")
        with pytest.raises(TymelineAuthError):
            await client.health()
        await client.aclose()

    asyncio.run(run())


def test_async_admin_and_session_helpers(tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        path = request.url.path
        if path == "/v1/agents" and request.method == "POST":
            return httpx.Response(201, json={"agent_id": "new-agent"})
        if path.endswith("/keys") and request.method == "POST":
            return httpx.Response(201, json={"key_id": "k1",
                                             "api_key": "tym_x"})
        if path == "/v1/sessions":
            return httpx.Response(201, json={"session_id": "SES-A9",
                                             "status": "active"})
        if path.endswith("/end"):
            return httpx.Response(200, json={"session_id": "SES-A9",
                                             "status": "ended",
                                             "ended_at": "t"})
        return httpx.Response(200, json={"revoked": True})

    async def run():
        client = _client(handler, tmp_path)
        await client.register_agent("new-agent", scopes=["read"])
        issued = await client.issue_key("new-agent", ["read"],
                                        projects=["demo"])
        assert issued["key_id"] == "k1"
        assert (await client.create_session("demo"))["session_id"] == "SES-A9"
        assert (await client.end_session("SES-A9"))["status"] == "ended"
        assert (await client.revoke_key("new-agent", "k1"))["revoked"]
        await client.aclose()

    asyncio.run(run())
    paths = [(r.method, r.url.path) for r in requests]
    assert paths == [("POST", "/v1/agents"),
                     ("POST", "/v1/agents/new-agent/keys"),
                     ("POST", "/v1/sessions"),
                     ("POST", "/v1/sessions/SES-A9/end"),
                     ("DELETE", "/v1/agents/new-agent/keys/k1")]
    assert json.loads(requests[1].content) == {"scopes": ["read"],
                                               "projects": ["demo"]}


def test_async_session_adopts_server_session(tmp_path):
    paths = []
    event_sessions = []
    bodies = []

    def handler(request):
        paths.append((request.method, request.url.path))
        if request.content:
            bodies.append(json.loads(request.content))
        if request.url.path == "/v1/projects/demo/briefing":
            return httpx.Response(200, json={
                "project_id": "demo", "generated_from": "manifest-async",
                "continuity": {"latest_handover": None,
                               "orphaned_sessions": [], "active_sessions": [],
                               "conflicts": []}})
        if request.url.path == "/v1/sessions":
            return httpx.Response(201, json={"session_id": "SES-ASYNC-1",
                                             "status": "active"})
        if request.url.path == "/v1/events":
            event_sessions.append(json.loads(request.content)["session_id"])
            return httpx.Response(201, json={"tymeline_id": "TYM-A9"})
        if request.url.path == "/v1/sessions/SES-ASYNC-1/handover":
            return httpx.Response(201, json={
                "handover_id": "TYM-H9", "partial": False,
                "session": {"session_id": "SES-ASYNC-1", "status": "ended"}})
        return httpx.Response(200, json={"handover": "written"})

    async def run():
        client = _client(handler, tmp_path)
        async with client.session("demo", heartbeat_interval=0) as session:
            assert session.server_issued is True
            await session.action_completed("Async action", SECTIONS)
        assert session.server_session["status"] == "ended"
        assert session.handover_result["handover_id"] == "TYM-H9"
        await client.aclose()

    asyncio.run(run())
    # : briefing first, manifest recorded, no SDK boundary events,
    # structured handover ends the session.
    assert event_sessions == ["SES-ASYNC-1"]
    assert paths == [("GET", "/v1/projects/demo/briefing"),
                     ("POST", "/v1/sessions"),
                     ("POST", "/v1/events"),
                     ("POST", "/v1/sessions/SES-ASYNC-1/handover")]
    assert bodies[0] == {"project_id": "demo",
                         "briefing_manifest_sha256": "manifest-async"}
    assert bodies[-1]["completed"] == ["TYM-A9"]


def test_async_oauth_helpers(tmp_path):
    forms = []

    def handler(request):
        if request.url.path == "/oauth/token":
            forms.append(parse_qs(request.content.decode()))
            return httpx.Response(200, json={"access_token": "a1",
                                             "refresh_token": "r1"})
        return httpx.Response(204)

    async def run():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                 base_url="http://testserver")
        tokens = await exchange_code_async(
            http_client=http, code="c1", redirect_uri="http://r",
            client_id="cli", code_verifier="v" * 43)
        assert tokens["access_token"] == "a1"
        rotated = await refresh_tokens_async(
            http_client=http, refresh_token="r1", client_id="cli")
        assert rotated["refresh_token"] == "r1"
        assert await revoke_token_async(http_client=http, token="a1") == {}
        await http.aclose()

    asyncio.run(run())
    assert forms[0]["grant_type"] == ["authorization_code"]
    assert forms[0]["code"] == ["c1"]
    assert forms[1]["grant_type"] == ["refresh_token"]
