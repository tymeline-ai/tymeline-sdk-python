"""Phase 0 tests for the chat transport abstraction + OpenRouter.

All OpenRouter calls are mocked (MockTransport); no real key, no network,
no spend. Covers the kickoff-brief acceptance criteria: mocked round-trip
through the abstraction, attribution headers + Private-profile routing
constraints on the captured request, and clean failure that leaves vault
files untouched and never leaks the key.
"""
import hashlib
import json
import logging

import httpx
import pytest

from tymeline_sdk import (ChatOptions, OpenRouterTransport,
                          TymelineNetworkError, TymelineServerError)

FAKE_KEY = "sk-or-test-not-a-real-key"
MESSAGES = [{"role": "system", "content": "You have persistent memory."},
            {"role": "user", "content": "Continue my project."}]


class Recorder:
    """MockTransport handler recording requests; behaviour switchable."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.behaviour(request, len(self.requests))

    def bodies(self):
        return [json.loads(r.content) for r in self.requests if r.content]


def completion(request, n):
    return httpx.Response(200, json={
        "id": "gen-test-1",
        "model": "some-provider/some-model",
        "choices": [{"message": {"role": "assistant",
                                 "content": "Picking up where we left off."},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 7,
                  "total_tokens": 49},
    })


def make_transport(recorder, **kw):
    http = httpx.Client(transport=httpx.MockTransport(recorder))
    return OpenRouterTransport(FAKE_KEY, http_client=http, **kw)


def test_mocked_round_trip_through_transport_abstraction():
    recorder = Recorder(completion)
    transport = make_transport(recorder)

    result = transport.chat(None, MESSAGES)

    assert result.content == "Picking up where we left off."
    assert result.model == "some-provider/some-model"
    assert result.usage["total_tokens"] == 49
    assert result.raw["id"] == "gen-test-1"
    assert len(recorder.requests) == 1
    request = recorder.requests[0]
    assert str(request.url) == \
        "https://openrouter.ai/api/v1/chat/completions"
    body = recorder.bodies()[0]
    # Auto Router is the default; no model picker on day one.
    assert body["model"] == "openrouter/auto"
    assert body["messages"] == MESSAGES


def test_attribution_headers_and_private_routing_on_every_request():
    recorder = Recorder(completion)
    transport = make_transport(
        recorder, provider_allowlist=["provider-a", "provider-b"])

    transport.chat("pinned/model-slug", MESSAGES,
                   ChatOptions(temperature=0.2, max_tokens=256,
                               fallback_models=["fallback/model"]))

    request = recorder.requests[0]
    assert request.headers["HTTP-Referer"] == "https://www.tymelineai.com"
    assert request.headers["X-OpenRouter-Title"] == "Tymeline"
    assert request.headers["X-OpenRouter-Categories"] == "personal-agent,cli-agent"
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"

    body = recorder.bodies()[0]
    assert body["model"] == "pinned/model-slug"  # pinning possible
    assert body["models"] == ["pinned/model-slug", "fallback/model"]
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 256
    # Private profile: ZDR-only, no data collection, allowlist-confined.
    assert body["provider"] == {
        "zdr": True,
        "data_collection": "deny",
        "only": ["provider-a", "provider-b"],
        "allow_fallbacks": False,
    }
    # No logging / data-use opt-ins are ever sent.
    assert "transforms" not in body
    assert FAKE_KEY not in request.content.decode()


def test_private_constraints_apply_without_allowlist_too():
    recorder = Recorder(completion)
    make_transport(recorder).chat(None, MESSAGES)
    assert recorder.bodies()[0]["provider"] == {
        "zdr": True, "data_collection": "deny"}


def _vault_snapshot(vault):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(vault.iterdir())}


def test_http_failure_leaves_vault_untouched_and_key_unleaked(
        tmp_path, caplog):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "status.md").write_text("# Status\nSync engine in progress.\n")
    (vault / "next-steps.md").write_text("# Next\nFinish conflict handling.\n")
    before = _vault_snapshot(vault)

    recorder = Recorder(lambda req, n: httpx.Response(
        503, json={"error": {"message": "provider unavailable",
                             "code": 503}}))
    transport = make_transport(recorder)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(TymelineServerError) as excinfo:
            transport.chat(None, MESSAGES)

    assert excinfo.value.status == 503
    assert "provider unavailable" in str(excinfo.value)
    assert _vault_snapshot(vault) == before
    assert FAKE_KEY not in str(excinfo.value)
    assert FAKE_KEY not in repr(transport)
    assert FAKE_KEY not in caplog.text


def test_network_failure_is_clean_typed_error(tmp_path):
    def refuse(request, n):
        raise httpx.ConnectError("connection refused", request=request)

    transport = make_transport(Recorder(refuse))
    with pytest.raises(TymelineNetworkError):
        transport.chat(None, MESSAGES)


def test_missing_key_or_messages_rejected_before_any_request():
    with pytest.raises(ValueError):
        OpenRouterTransport("")
    recorder = Recorder(completion)
    with pytest.raises(ValueError):
        make_transport(recorder).chat(None, [])
    assert recorder.requests == []


def test_cheap_routing_caps_and_structured_output_options():
    """Phase 2: max_price caps + response_format + require_parameters
    tighten routing without weakening the Private profile."""
    recorder = Recorder(completion)
    schema = {"type": "json_schema",
              "json_schema": {"name": "tymeline_summarise", "strict": True,
                              "schema": {"type": "object"}}}
    make_transport(recorder).chat(
        "openrouter/free", MESSAGES,
        ChatOptions(max_tokens=512, max_price_prompt=2.0,
                    max_price_completion=8.0, response_format=schema,
                    require_parameters=True))
    body = recorder.bodies()[0]
    assert body["model"] == "openrouter/free"
    assert body["response_format"] == schema
    assert body["provider"] == {
        "zdr": True, "data_collection": "deny",
        "max_price": {"prompt": 2.0, "completion": 8.0},
        "require_parameters": True}
