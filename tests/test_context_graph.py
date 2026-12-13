""" SDK helpers: context assembly, briefing summary opt-in
and graph queries (MockTransport; request shaping + header hygiene)."""
import json

import httpx
import pytest

from tymeline_sdk import TymelineClient, TymelinePermissionError


class Recorder:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.behaviour(request, len(self.requests))


def make_client(recorder, tmp_path):
    http = httpx.Client(transport=httpx.MockTransport(recorder),
                        base_url="http://testserver")
    return TymelineClient("test-key", "sdk-agent", http_client=http,
                          sleep=lambda delay: None,
                          spool_path=str(tmp_path / "spool.jsonl"))


def test_context_posts_documented_body(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        200, json={"tokens_used": 42, "blocks": []}))
    client = make_client(recorder, tmp_path)
    result = client.context(
        "rotating keys", token_budget=1000, project_id="demo",
        filters={"types": ["decision"], "tags": ["security"]}, debug=True)
    assert result["tokens_used"] == 42
    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/context"
    body = json.loads(request.content)
    assert body == {"query": "rotating keys", "token_budget": 1000,
                    "project_id": "demo",
                    "filters": {"types": ["decision"], "tags": ["security"]},
                    "debug": True}
    assert request.headers["User-Agent"] == "tymeline-sdk-python/0.7.1"


def test_search_hybrid_mode_param(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        200, json={"results": [], "search": {"mode": "hybrid"}}))
    client = make_client(recorder, tmp_path)
    result = client.search_memory("alpha", project_id="demo", mode="hybrid")
    assert result["search"]["mode"] == "hybrid"
    request = recorder.requests[0]
    assert request.url.path == "/v1/search"
    assert request.url.params["mode"] == "hybrid"
    client.search_memory("alpha")
    assert "mode" not in recorder.requests[1].url.params


def test_briefing_summary_sends_byok_header_only(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        200, json={"project_id": "demo", "summary": {"text": "ok"}}))
    client = make_client(recorder, tmp_path)
    client.briefing("demo", summary=True, llm_api_key="sk-byok-123",
                    model="model-x")
    request = recorder.requests[0]
    assert request.url.path == "/v1/projects/demo/briefing"
    assert request.url.params["summary"] == "true"
    assert request.url.params["model"] == "model-x"
    assert request.headers["X-LLM-API-Key"] == "sk-byok-123"
    # The BYOK key never rides in the URL or body.
    assert "sk-byok-123" not in str(request.url)
    assert b"sk-byok-123" not in request.content

    plain = make_client(recorder, tmp_path)
    plain.briefing("demo")
    request = recorder.requests[1]
    assert "X-LLM-API-Key" not in request.headers
    assert "summary" not in request.url.params


def test_graph_query_paths_and_params(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(200, json={"ok": True}))
    client = make_client(recorder, tmp_path)
    client.graph_neighbours("TYM-ABC", depth=2, edge_types=["references"],
                            project_id="demo")
    client.graph_path("TYM-A", "TYM-B", max_depth=4)
    client.graph_subgraph(project_id="demo", types=["task"], limit=10,
                          aggregate=True)
    client.graph_communities(project_id="demo", resolution=1.5)
    client.graph_importance(project_id="demo", limit=5)
    paths = [r.url.path for r in recorder.requests]
    assert paths == ["/v1/graph/neighbours/TYM-ABC", "/v1/graph/path",
                     "/v1/graph/subgraph", "/v1/graph/communities",
                     "/v1/graph/importance"]
    params = [dict(r.url.params) for r in recorder.requests]
    assert params[0]["depth"] == "2"
    assert params[0]["edge_types"] == "references"
    assert params[0]["include_below_threshold"] == "false"
    assert params[1] == {"from": "TYM-A", "to": "TYM-B", "max_depth": "4",
                         "include_inferred": "true",
                         "include_below_threshold": "false"}
    assert params[2]["aggregate"] == "true"
    assert params[3]["resolution"] == "1.5"
    assert params[4]["limit"] == "5"


def test_graph_writes_never_spool(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        403, json={"code": 403, "message": "nope", "request_id": "r"}))
    client = make_client(recorder, tmp_path)
    with pytest.raises(TymelinePermissionError):
        client.edit_relationship("TYM-A", "references", "TYM-B")
    with pytest.raises(TymelinePermissionError):
        client.propose_graph_edge("edge-123", reason="x")
    with pytest.raises(TymelinePermissionError):
        client.decide_graph_approval("appr-1", approve=True)
    assert not (tmp_path / "spool.jsonl").exists() or \
        (tmp_path / "spool.jsonl").read_text() == ""
    bodies = [json.loads(r.content) for r in recorder.requests]
    assert bodies[0] == {"source_id": "TYM-A", "verb": "references",
                         "target_id": "TYM-B", "action": "add"}
    assert recorder.requests[1].url.path == \
        "/v1/graph/edges/inferred/edge-123/propose"
    assert recorder.requests[2].url.path == "/v1/graph/approvals/appr-1/approve"
