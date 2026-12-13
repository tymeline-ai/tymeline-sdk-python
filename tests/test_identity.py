""" tests: token authentication, refresh-on-401, OAuth/PKCE helpers,
agent/key administration, and server-issued sessions (MockTransport)."""
import json
import re
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from tymeline_sdk import (TymelineAuthError, TymelineClient,
                          TymelinePermissionError, TymelineValidationError,
                          build_authorize_url, code_challenge_for,
                          exchange_code, generate_pkce_pair, refresh_tokens,
                          revoke_token, start_authorization)
from tymeline_sdk.oauth import OAUTH_SCOPES

SECTIONS = {"Action": "Implemented the parser.", "Reason": "Needed for launch.",
            "Execution": "Wrote code.", "Outcome": "Works.", "Decisions": "None",
            "Outstanding actions": "None",
            "Next agent instructions": "Continue."}

RFC7636_VERIFIER = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
RFC7636_CHALLENGE = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


class Recorder:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.behaviour(request, len(self.requests))

    def bodies(self):
        return [json.loads(r.content) for r in self.requests if r.content]

    def paths(self):
        return [(r.method, r.url.path) for r in self.requests]


def make_client(recorder, tmp_path, **kw):
    kw.setdefault("sleep", lambda delay: None)
    kw.setdefault("spool_path", str(tmp_path / "spool.jsonl"))
    http = httpx.Client(transport=httpx.MockTransport(recorder),
                        base_url="http://testserver")
    agent_id = kw.pop("agent_id", "sdk-agent")
    if not any(k in kw for k in
               ("api_key", "access_token", "token_provider")):
        kw["api_key"] = "test-key"
    return TymelineClient(agent_id=agent_id, http_client=http, **kw)


def ok_health(request, n):
    return httpx.Response(200, json={"status": "ok"})


def unauthorized(request, n):
    return httpx.Response(401, json={"code": 401, "message": "bad token",
                                     "request_id": "req-401"})


# -- constructor validation ----------------------------------------------------

def test_constructor_requires_exactly_one_credential(tmp_path):
    http = httpx.Client(transport=httpx.MockTransport(ok_health),
                        base_url="http://testserver")
    with pytest.raises(ValueError):
        TymelineClient(agent_id="a", http_client=http,
                       spool_path=str(tmp_path / "s.jsonl"))
    with pytest.raises(ValueError):
        TymelineClient(api_key="k", access_token="t", agent_id="a",
                       http_client=http, spool_path=str(tmp_path / "s.jsonl"))
    with pytest.raises(ValueError):
        TymelineClient(api_key="k", token_provider=lambda: "t",
                       agent_id="a", http_client=http,
                       spool_path=str(tmp_path / "s.jsonl"))
    with pytest.raises(ValueError):  # agent_id still required
        TymelineClient(api_key="k", http_client=http,
                       spool_path=str(tmp_path / "s.jsonl"))
    with pytest.raises(TypeError):
        TymelineClient(token_provider="not-callable", agent_id="a",
                       http_client=http, spool_path=str(tmp_path / "s.jsonl"))


# -- bearer authentication -------------------------------------------------------

def test_access_token_uses_bearer_header(tmp_path):
    recorder = Recorder(ok_health)
    client = make_client(recorder, tmp_path, access_token="oauth-token-1")
    assert client.health()["status"] == "ok"
    headers = recorder.requests[0].headers
    assert headers["Authorization"] == "Bearer oauth-token-1"
    assert "X-API-Key" not in headers


def test_api_key_still_uses_x_api_key_header(tmp_path):
    recorder = Recorder(ok_health)
    client = make_client(recorder, tmp_path)
    client.health()
    headers = recorder.requests[0].headers
    assert headers["X-API-Key"] == "test-key"
    assert "Authorization" not in headers


def test_token_provider_called_per_request(tmp_path):
    recorder = Recorder(ok_health)
    tokens = iter(["token-a", "token-b"])
    client = make_client(recorder, tmp_path,
                         token_provider=lambda: next(tokens))
    client.health()
    client.health()
    sent = [r.headers["Authorization"] for r in recorder.requests]
    assert sent == ["Bearer token-a", "Bearer token-b"]


def test_empty_provider_token_raises_auth_error(tmp_path):
    recorder = Recorder(ok_health)
    client = make_client(recorder, tmp_path, token_provider=lambda: "")
    with pytest.raises(TymelineAuthError):
        client.health()
    assert recorder.requests == []


# -- refresh on 401 ---------------------------------------------------------------

def test_401_refresh_via_refresher_returning_string(tmp_path):
    calls = {"refresh": 0}

    def behaviour(request, n):
        if request.headers.get("Authorization") == "Bearer fresh":
            return ok_health(request, n)
        return unauthorized(request, n)

    def refresher():
        calls["refresh"] += 1
        return "fresh"

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path, access_token="stale",
                         token_refresher=refresher)
    assert client.health()["status"] == "ok"
    assert calls["refresh"] == 1
    assert [r.headers["Authorization"] for r in recorder.requests] == \
        ["Bearer stale", "Bearer fresh"]
    # The refreshed token sticks for later requests.
    client.health()
    assert recorder.requests[-1].headers["Authorization"] == "Bearer fresh"
    assert calls["refresh"] == 1


def test_401_refresh_via_refresher_returning_dict_persists_rotation(tmp_path):
    persisted = []

    def behaviour(request, n):
        if request.headers.get("Authorization") == "Bearer fresh":
            return ok_health(request, n)
        return unauthorized(request, n)

    pair = {"access_token": "fresh", "refresh_token": "refresh-2",
            "token_type": "Bearer", "expires_in": 3600, "scope": "read"}

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path, access_token="stale",
                         token_refresher=lambda: pair,
                         on_token_refresh=persisted.append)
    client.health()
    assert persisted == [pair]


def test_401_refresh_via_provider_store_update(tmp_path):
    store = {"token": "stale"}

    def behaviour(request, n):
        if request.headers.get("Authorization") == "Bearer fresh":
            return ok_health(request, n)
        return unauthorized(request, n)

    def refresher():
        store["token"] = "fresh"
        return None

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path,
                         token_provider=lambda: store["token"],
                         token_refresher=refresher)
    assert client.health()["status"] == "ok"
    assert len(recorder.requests) == 2


def test_401_refresh_failure_surfaces_original_401(tmp_path):
    def refresher():
        raise RuntimeError("refresh endpoint down")

    recorder = Recorder(unauthorized)
    client = make_client(recorder, tmp_path, access_token="stale",
                         token_refresher=refresher)
    with pytest.raises(TymelineAuthError) as excinfo:
        client.health()
    assert excinfo.value.request_id == "req-401"
    assert len(recorder.requests) == 1  # no retry after failed refresh


def test_401_after_refresh_raises_without_second_refresh(tmp_path):
    calls = {"refresh": 0}

    def refresher():
        calls["refresh"] += 1
        return "still-bad"

    recorder = Recorder(unauthorized)
    client = make_client(recorder, tmp_path, access_token="stale",
                         token_refresher=refresher)
    with pytest.raises(TymelineAuthError):
        client.health()
    assert calls["refresh"] == 1
    assert len(recorder.requests) == 2


def test_401_without_refresh_config_raises(tmp_path):
    recorder = Recorder(unauthorized)
    client = make_client(recorder, tmp_path, access_token="stale")
    with pytest.raises(TymelineAuthError):
        client.health()
    assert len(recorder.requests) == 1


def test_401_refresh_via_oauth_helper(tmp_path):
    persisted = []
    token_forms = []

    def behaviour(request, n):
        if request.url.path == "/oauth/token":
            token_forms.append(parse_qs(request.content.decode()))
            return httpx.Response(200, json={
                "access_token": "fresh", "refresh_token": "refresh-2",
                "token_type": "Bearer", "expires_in": 3600,
                "scope": "read write"})
        if request.headers.get("Authorization") == "Bearer fresh":
            return ok_health(request, n)
        return unauthorized(request, n)

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path, access_token="stale",
                         refresh_token="refresh-1",
                         oauth_client_id="tymeline-cli",
                         on_token_refresh=persisted.append)
    assert client.health()["status"] == "ok"
    assert token_forms == [{"grant_type": ["refresh_token"],
                            "refresh_token": ["refresh-1"],
                            "client_id": ["tymeline-cli"]}]
    assert persisted[0]["refresh_token"] == "refresh-2"
    # Rotated pair is used from now on without another token call.
    client.health()
    assert len(token_forms) == 1
    assert recorder.requests[-1].headers["Authorization"] == "Bearer fresh"


def test_update_tokens_replaces_credentials(tmp_path):
    recorder = Recorder(ok_health)
    client = make_client(recorder, tmp_path, access_token="old")
    client.update_tokens("new-token", refresh_token="refresh-9")
    client.health()
    assert recorder.requests[0].headers["Authorization"] == "Bearer new-token"


# -- PKCE and authorise URL ---------------------------------------------------------

def test_pkce_rfc7636_vector():
    assert code_challenge_for(RFC7636_VERIFIER) == RFC7636_CHALLENGE


def test_generate_pkce_pair_shape_and_uniqueness():
    pair = generate_pkce_pair()
    assert re.fullmatch(r"[A-Za-z0-9\-._~]{43,128}", pair.code_verifier)
    assert pair.code_challenge == code_challenge_for(pair.code_verifier)
    assert pair.code_challenge_method == "S256"
    assert generate_pkce_pair().code_verifier != pair.code_verifier
    with pytest.raises(ValueError):
        code_challenge_for("too-short")


def test_build_authorize_url_parameters():
    pair = generate_pkce_pair()
    url = build_authorize_url(
        "http://127.0.0.1:8765/", client_id="tymeline-cli",
        redirect_uri="http://localhost:8766/callback",
        scopes=["read", "write"], state="state-1",
        code_challenge=pair.code_challenge)
    parsed = urlparse(url)
    assert parsed.path == "/oauth/authorize"
    query = parse_qs(parsed.query)
    assert query["response_type"] == ["code"]
    assert query["client_id"] == ["tymeline-cli"]
    assert query["redirect_uri"] == ["http://localhost:8766/callback"]
    assert query["scope"] == ["read write"]
    assert query["state"] == ["state-1"]
    assert query["code_challenge"] == [pair.code_challenge]
    assert query["code_challenge_method"] == ["S256"]


def test_build_authorize_url_derives_challenge_and_requires_pkce():
    url = build_authorize_url(
        "http://h", client_id="c", redirect_uri="http://r",
        code_verifier=RFC7636_VERIFIER)
    assert parse_qs(urlparse(url).query)["code_challenge"] == \
        [RFC7636_CHALLENGE]
    with pytest.raises(ValueError):
        build_authorize_url("http://h", client_id="c",
                            redirect_uri="http://r")


def test_start_authorization_bundles_url_pair_and_state():
    request = start_authorization(
        "http://127.0.0.1:8765", client_id="c",
        redirect_uri="http://r", scopes="read promote")
    query = parse_qs(urlparse(request.url).query)
    assert query["state"] == [request.state]
    assert query["code_challenge"] == [request.code_challenge]
    assert request.code_challenge == code_challenge_for(request.code_verifier)
    assert query["scope"] == ["read promote"]
    assert "promote-propose" in OAUTH_SCOPES


# -- token endpoint helpers ------------------------------------------------------------

def _oauth_http(recorder):
    return httpx.Client(transport=httpx.MockTransport(recorder),
                        base_url="http://testserver")


def test_exchange_code_form_shape():
    def behaviour(request, n):
        return httpx.Response(200, json={
            "access_token": "a1", "refresh_token": "r1",
            "token_type": "Bearer", "expires_in": 3600, "scope": "read"})

    recorder = Recorder(behaviour)
    tokens = exchange_code(http_client=_oauth_http(recorder), code="code-1",
                           redirect_uri="http://r", client_id="c",
                           code_verifier=RFC7636_VERIFIER)
    assert tokens["access_token"] == "a1"
    request = recorder.requests[0]
    assert request.url.path == "/oauth/token"
    assert "application/x-www-form-urlencoded" in \
        request.headers["Content-Type"]
    form = parse_qs(request.content.decode())
    assert form == {"grant_type": ["authorization_code"], "code": ["code-1"],
                    "redirect_uri": ["http://r"], "client_id": ["c"],
                    "code_verifier": [RFC7636_VERIFIER]}


def test_refresh_tokens_form_shape():
    recorder = Recorder(lambda req, n: httpx.Response(
        200, json={"access_token": "a2", "refresh_token": "r2"}))
    tokens = refresh_tokens(http_client=_oauth_http(recorder),
                            refresh_token="r1", client_id="c")
    assert tokens["refresh_token"] == "r2"
    form = parse_qs(recorder.requests[0].content.decode())
    assert form == {"grant_type": ["refresh_token"],
                    "refresh_token": ["r1"], "client_id": ["c"]}


def test_oauth_error_body_maps_to_typed_error():
    recorder = Recorder(lambda req, n: httpx.Response(400, json={
        "error": "invalid_grant",
        "error_description": "authorisation code expired"}))
    with pytest.raises(TymelineValidationError) as excinfo:
        exchange_code(http_client=_oauth_http(recorder), code="x",
                      redirect_uri="http://r", client_id="c",
                      code_verifier=RFC7636_VERIFIER)
    assert excinfo.value.code == "invalid_grant"
    assert "expired" in excinfo.value.message


def test_revoke_token_body_and_empty_response():
    recorder = Recorder(lambda req, n: httpx.Response(204))
    result = revoke_token(http_client=_oauth_http(recorder), token="a1",
                          client_id="c")
    assert result == {}
    request = recorder.requests[0]
    assert request.url.path == "/oauth/revoke"
    # RFC 7009 form body, matching the server's form parser.
    assert "application/x-www-form-urlencoded" in \
        request.headers["Content-Type"]
    assert parse_qs(request.content.decode()) == {"token": ["a1"],
                                                  "client_id": ["c"]}


# -- administration helpers -------------------------------------------------------------

def _admin_recorder():
    def behaviour(request, n):
        path = request.url.path
        if path == "/v1/agents" and request.method == "POST":
            return httpx.Response(201, json={"agent_id": "new-agent",
                                             "kind": "agent"})
        if path == "/v1/agents":
            return httpx.Response(200, json={"agents": [{"agent_id": "a"}]})
        if path.endswith("/keys") and request.method == "POST":
            return httpx.Response(201, json={
                "key_id": "key-1", "api_key": "tym_secret",
                "scopes": ["read"], "projects": None,
                "created_at": "2026-12-07T00:00:00Z"})
        if path.endswith("/keys"):
            return httpx.Response(200, json={"keys": [{
                "key_id": "key-1", "scopes": ["read"], "projects": None,
                "created_at": "2026-12-07T00:00:00Z",
                "last_used_at": None, "status": "active"}]})
        if path.endswith("/rotate"):
            return httpx.Response(200, json={"key_id": "key-2",
                                             "api_key": "tym_new"})
        if request.method == "DELETE":
            return httpx.Response(200, json={"revoked": True})
        return httpx.Response(200, json={"agent_id": "a", "status": "active"})

    return Recorder(behaviour)


def test_register_agent_request_shape(tmp_path):
    recorder = _admin_recorder()
    client = make_client(recorder, tmp_path)
    entry = client.register_agent(
        "new-agent", display_name="Parser Bot", model="m-1",
        provider="acme", capabilities=["code"], scopes=["read", "write"],
        project_scopes={"demo": ["read"]})
    assert entry["agent_id"] == "new-agent"
    assert recorder.paths() == [("POST", "/v1/agents")]
    assert recorder.bodies()[0] == {
        "agent_id": "new-agent", "kind": "agent",
        "display_name": "Parser Bot", "model": "m-1", "provider": "acme",
        "capabilities": ["code"], "scopes": ["read", "write"],
        "project_scopes": {"demo": ["read"]}}
    # Minimal registration omits optional fields entirely.
    client.register_agent("bare", kind="human")
    assert recorder.bodies()[1] == {"agent_id": "bare", "kind": "human"}


def test_list_and_get_agent(tmp_path):
    recorder = _admin_recorder()
    client = make_client(recorder, tmp_path)
    assert client.list_agents()["agents"][0]["agent_id"] == "a"
    client.get_agent("agent/with slash")
    assert recorder.paths()[0] == ("GET", "/v1/agents")
    # httpx decodes %2F in .path; check the raw path for quoting.
    assert recorder.requests[1].url.raw_path == \
        b"/v1/agents/agent%2Fwith%20slash"


def test_update_agent_patch_shape(tmp_path):
    recorder = _admin_recorder()
    client = make_client(recorder, tmp_path)
    client.update_agent("a", status="disabled", scopes=[],
                        display_name="Renamed")
    assert recorder.paths() == [("PATCH", "/v1/agents/a")]
    assert recorder.bodies()[0] == {"status": "disabled", "scopes": [],
                                    "display_name": "Renamed"}
    with pytest.raises(ValueError):
        client.update_agent("a")
    assert len(recorder.requests) == 1


def test_issue_list_rotate_revoke_key_shapes(tmp_path):
    recorder = _admin_recorder()
    client = make_client(recorder, tmp_path)
    issued = client.issue_key("a", ["read", "promote-propose"],
                              projects=["demo"], label="ci")
    assert issued["api_key"] == "tym_secret"
    assert recorder.bodies()[0] == {
        "scopes": ["read", "promote-propose"], "projects": ["demo"],
        "label": "ci"}
    keys = client.list_keys("a")
    assert keys["keys"][0]["key_id"] == "key-1"
    assert "api_key" not in keys["keys"][0]
    rotated = client.rotate_key("a", "key-1", grace_seconds=300)
    assert rotated["key_id"] == "key-2"
    assert recorder.bodies()[-1] == {"grace_seconds": 300}
    client.rotate_key("a", "key-2")  # grace omitted -> empty body
    assert recorder.bodies()[-1] == {}
    assert client.revoke_key("a", "key-2") == {"revoked": True}
    assert recorder.paths() == [
        ("POST", "/v1/agents/a/keys"), ("GET", "/v1/agents/a/keys"),
        ("POST", "/v1/agents/a/keys/key-1/rotate"),
        ("POST", "/v1/agents/a/keys/key-2/rotate"),
        ("DELETE", "/v1/agents/a/keys/key-2")]


def test_admin_calls_never_spool(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        403, json={"code": 403, "message": "human only",
                   "request_id": "r-403"}))
    client = make_client(recorder, tmp_path)
    with pytest.raises(TymelinePermissionError):
        client.register_agent("x")
    assert client.pending_spool_count() == 0


# -- sessions ----------------------------------------------------------------------------

def test_session_endpoint_helpers(tmp_path):
    def behaviour(request, n):
        if request.url.path == "/v1/sessions":
            return httpx.Response(201, json={
                "session_id": "SES-SERVER-1", "principal_id": "sdk-agent",
                "project_id": "demo", "created_at": "2026-12-07T00:00:00Z",
                "status": "active"})
        if request.url.path.endswith("/end"):
            return httpx.Response(200, json={
                "session_id": "SES-SERVER-1", "status": "ended",
                "ended_at": "2026-12-07T01:00:00Z"})
        return httpx.Response(200, json={"session_id": "SES-SERVER-1",
                                         "status": "active"})

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path)
    created = client.create_session("demo")
    assert created["session_id"] == "SES-SERVER-1"
    assert client.get_session("SES-SERVER-1")["status"] == "active"
    assert client.end_session("SES-SERVER-1")["ended_at"]
    assert recorder.paths() == [("POST", "/v1/sessions"),
                                ("GET", "/v1/sessions/SES-SERVER-1"),
                                ("POST", "/v1/sessions/SES-SERVER-1/end")]
    assert recorder.bodies()[0] == {"project_id": "demo"}


def _session_server_recorder(end_status=200, handover_status=201):
    """A mock server implementing briefing, sessions, events, handover."""
    def behaviour(request, n):
        path = request.url.path
        if path == "/v1/projects/demo/briefing":
            return httpx.Response(200, json={
                "project_id": "demo", "generated_from": "manifest-abc",
                "continuity": {"latest_handover": None,
                               "orphaned_sessions": [], "active_sessions": [],
                               "conflicts": []}})
        if path == "/v1/sessions":
            return httpx.Response(201, json={
                "session_id": "SES-SERVER-42", "principal_id": "sdk-agent",
                "project_id": "demo", "created_at": "2026-12-07T00:00:00Z",
                "status": "active",
                "briefing_manifest_sha256": "manifest-abc"})
        if path == "/v1/sessions/SES-SERVER-42/end":
            if end_status != 200:
                return httpx.Response(end_status, text="end failed")
            return httpx.Response(200, json={
                "session_id": "SES-SERVER-42", "status": "ended",
                "ended_at": "2026-12-07T01:00:00Z"})
        if path == "/v1/sessions/SES-SERVER-42/handover":
            if handover_status == 422:
                return httpx.Response(422, json={
                    "code": 422, "message": "missing required handover fields",
                    "request_id": "r-422",
                    "missing_fields": ["outstanding"],
                    "unknown_ids": ["TYM-UNKNOWN"], "invalid_fields": []})
            return httpx.Response(201, json={
                "handover_id": "TYM-HANDOVER-1", "partial": False,
                "duplicate": False, "continues": [],
                "session": {"session_id": "SES-SERVER-42",
                            "status": "ended",
                            "ended_at": "2026-12-07T01:00:00Z"}})
        if path == "/v1/events":
            return httpx.Response(201, json={"tymeline_id": f"TYM-{n:04d}"})
        if path.endswith("/handover"):
            return httpx.Response(200, json={"handover": "written"})
        return httpx.Response(404, json={"code": 404, "message": "nope",
                                         "request_id": "r-404"})

    return Recorder(behaviour)


def test_session_adopts_server_issued_id_and_ends_it(tmp_path):
    recorder = _session_server_recorder()
    client = make_client(recorder, tmp_path)
    with client.session("demo", heartbeat_interval=0) as session:
        assert session.server_issued is True
        assert session.session_id == "SES-SERVER-42"
        session.action_completed("Did work", SECTIONS,
                                 outstanding="Follow up the work")
    event_bodies = [json.loads(r.content) for r in recorder.requests
                    if r.url.path == "/v1/events"]
    # : server boundaries are canonical, so the SDK emits no
    # Session started/ended events for a server-issued session.
    assert [b["title"] for b in event_bodies] == ["Did work"]
    assert all(b["session_id"] == "SES-SERVER-42" for b in event_bodies)
    # Order: briefing first, session creation carrying its manifest,
    # work, then the structured handover (which ends the session).
    assert recorder.paths() == [
        ("GET", "/v1/projects/demo/briefing"),
        ("POST", "/v1/sessions"),
        ("POST", "/v1/events"),
        ("POST", "/v1/sessions/SES-SERVER-42/handover")]
    create_body = json.loads(recorder.requests[1].content)
    assert create_body == {"project_id": "demo",
                           "briefing_manifest_sha256": "manifest-abc"}
    handover_body = json.loads(recorder.requests[-1].content)
    assert handover_body["completed"] == ["TYM-0003"]
    assert handover_body["outstanding"] == ["Follow up the work"]
    assert handover_body["next_agent_instructions"]
    assert session.handover_result["handover_id"] == "TYM-HANDOVER-1"
    assert session.server_session["status"] == "ended"
    assert session.end_session_error is None
    assert session.handover_error is None
    assert session.spooled == []


def test_session_falls_back_when_sessions_endpoint_missing(tmp_path):
    def behaviour(request, n):
        if request.url.path == "/v1/events":
            return httpx.Response(201, json={"tymeline_id": "TYM-1"})
        if request.url.path.endswith("/handover"):
            return httpx.Response(200, json={"handover": "written"})
        return httpx.Response(404, json={"code": 404, "message": "nope",
                                         "request_id": "r-404"})

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path)
    with client.session("demo") as session:
        session.action_completed("Did work", SECTIONS)
    assert session.server_issued is False
    assert re.fullmatch(r"SES-[0-9A-F]{20}", session.session_id)
    assert session.spooled == []
    assert ("POST", "/v1/sessions/SES-SERVER-42/end") not in recorder.paths()
    assert not any(p.endswith("/end") for _, p in recorder.paths())


def test_session_offline_fallback_still_spools_in_order(tmp_path):
    def down(request, n):
        raise httpx.ConnectError("connection refused", request=request)

    recorder = Recorder(down)
    client = make_client(recorder, tmp_path, max_retries=0)
    with client.session("demo") as session:
        session.action_completed("Did work", SECTIONS)
    assert session.server_issued is False
    assert len(session.spooled) == 4  # start, action, end, handover
    assert client.pending_spool_count() == 4


def test_session_end_failure_is_recorded_not_raised(tmp_path):
    # Handover validation fails (422): the session falls back to a
    # plain end, surfaces the typed handover error, and records the
    # end failure too — nothing is silently lost, nothing raises.
    recorder = _session_server_recorder(end_status=500, handover_status=422)
    client = make_client(recorder, tmp_path, max_retries=0)
    with client.session("demo", heartbeat_interval=0) as session:
        pass
    assert session.server_issued is True
    assert session.handover_error is not None
    assert session.handover_error.missing_fields == ["outstanding"]
    assert session.handover_error.unknown_ids == ["TYM-UNKNOWN"]
    assert session.end_session_error is not None
    assert session.end_session_error.status == 500
    paths = recorder.paths()
    assert paths.index(("POST", "/v1/sessions/SES-SERVER-42/handover")) < \
        paths.index(("POST", "/v1/sessions/SES-SERVER-42/end"))


# -- promote-propose scope ----------------------------------------------------------------

def test_propose_promotion_403_raises_and_does_not_spool(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(403, json={
        "code": 403, "message": "promote-propose scope required",
        "request_id": "r-scope"}))
    client = make_client(recorder, tmp_path)
    with pytest.raises(TymelinePermissionError):
        client.propose_promotion(["TYM-1"], reason="useful")
    assert client.pending_spool_count() == 0
