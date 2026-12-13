"""Phase 1 tests: Connect OpenRouter (OAuth PKCE) + golden path.

All OpenRouter calls mocked; no real key/code, no network beyond a
127.0.0.1 callback server in the localhost-flow test, no spend.
"""
import hashlib
import json
import urllib.parse
import urllib.request

import httpx
import pytest

from tymeline_sdk import (OpenRouterTransport, TymelineError,
                          connect_openrouter_headless,
                          connect_openrouter_localhost,
                          exchange_openrouter_code, start_openrouter_connect)
from tymeline_sdk.oauth import code_challenge_for

FAKE_CODE = "auth_code_testonly"
FAKE_KEY = "sk-or-testonly-not-a-real-key"


class Recorder:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.behaviour(request, len(self.requests))


def exchange_ok(request, n):
    return httpx.Response(200, json={"key": FAKE_KEY})


def mock_client(recorder):
    return httpx.Client(transport=httpx.MockTransport(recorder))


# -- authorisation URL ---------------------------------------------------------

def test_localhost_connect_url():
    req = start_openrouter_connect("http://localhost:51423/callback")
    parsed = urllib.parse.urlparse(req.url)
    params = urllib.parse.parse_qs(parsed.query)
    assert parsed.scheme == "https" and parsed.netloc == "openrouter.ai"
    assert parsed.path == "/auth"
    assert params["callback_url"] == ["http://localhost:51423/callback"]
    assert params["code_challenge_method"] == ["S256"]
    assert params["code_challenge"] == [code_challenge_for(req.code_verifier)]
    assert params["state"] == [req.state]
    assert params["key_label"] == ["Tymeline"]
    assert req.code_verifier not in req.url  # verifier never in a URL
    assert not req.headless


def test_headless_connect_url_omits_callback_and_state():
    req = start_openrouter_connect(None)
    params = urllib.parse.parse_qs(urllib.parse.urlparse(req.url).query)
    assert "callback_url" not in params
    assert "state" not in params  # not returned in headless mode
    assert params["code_challenge_method"] == ["S256"]
    assert req.headless and req.state is None


def test_each_connect_request_gets_fresh_pkce_and_state():
    a = start_openrouter_connect("http://localhost:1/callback")
    b = start_openrouter_connect("http://localhost:1/callback")
    assert a.code_verifier != b.code_verifier
    assert a.state != b.state


# -- code exchange -------------------------------------------------------------

def test_exchange_posts_code_and_verifier_with_attribution():
    req = start_openrouter_connect(None)
    rec = Recorder(exchange_ok)
    conn = exchange_openrouter_code(FAKE_CODE, req.code_verifier,
                                    http_client=mock_client(rec))
    assert conn.api_key == FAKE_KEY
    assert FAKE_KEY not in repr(conn)
    (sent,) = rec.requests
    assert str(sent.url) == "https://openrouter.ai/api/v1/auth/keys"
    assert sent.headers["http-referer"] == "https://www.tymelineai.com"
    assert sent.headers["x-openrouter-title"] == "Tymeline"
    body = json.loads(sent.content)
    assert body == {"code": FAKE_CODE,
                    "code_verifier": req.code_verifier,
                    "code_challenge_method": "S256"}
    # The exchanged key drives a transport with Private routing intact.
    transport = conn.transport()
    assert isinstance(transport, OpenRouterTransport)
    assert FAKE_KEY not in repr(transport)


@pytest.mark.parametrize("status,message", [
    (400, "Invalid code_challenge_method"),
    (403, "Invalid code or code_verifier"),
    (403, "Authorization code expired"),
])
def test_exchange_error_paths(status, message):
    rec = Recorder(lambda r, n: httpx.Response(
        status, json={"error": {"message": message, "code": status}}))
    with pytest.raises(TymelineError) as excinfo:
        exchange_openrouter_code(FAKE_CODE, "v" * 43,
                                 http_client=mock_client(rec))
    assert excinfo.value.status == status
    assert message in str(excinfo.value)
    assert FAKE_CODE not in str(excinfo.value)


def test_exchange_rejects_missing_code_or_verifier_before_request():
    rec = Recorder(exchange_ok)
    with pytest.raises(ValueError):
        exchange_openrouter_code("", "v" * 43, http_client=mock_client(rec))
    with pytest.raises(ValueError):
        exchange_openrouter_code(FAKE_CODE, "", http_client=mock_client(rec))
    assert rec.requests == []


def test_exchange_missing_key_in_response_is_an_error():
    rec = Recorder(lambda r, n: httpx.Response(200, json={}))
    with pytest.raises(TymelineError):
        exchange_openrouter_code(FAKE_CODE, "v" * 43,
                                 http_client=mock_client(rec))


# -- convenience flows ---------------------------------------------------------

def test_headless_flow_prompts_for_pasted_code():
    shown, prompts = [], []
    rec = Recorder(exchange_ok)
    conn = connect_openrouter_headless(
        prompt=lambda text: prompts.append(text) or FAKE_CODE,
        show=shown.append, http_client=mock_client(rec))
    assert conn.api_key == FAKE_KEY
    assert any("openrouter.ai/auth" in line for line in shown)
    assert all("callback_url" not in line for line in shown)
    assert prompts  # user was asked to paste the code


def test_localhost_flow_any_port_state_checked_and_exchanged():
    rec = Recorder(exchange_ok)

    def fake_browser(url):
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        callback = params["callback_url"][0]
        state = params["state"][0]
        target = f"{callback}?code={FAKE_CODE}&state={state}"
        with urllib.request.urlopen(target, timeout=5) as resp:
            assert resp.status == 200

    conn = connect_openrouter_localhost(open_browser=fake_browser,
                                        http_client=mock_client(rec),
                                        timeout=10)
    assert conn.api_key == FAKE_KEY
    assert len(rec.requests) == 1


def test_localhost_flow_rejects_state_mismatch():
    rec = Recorder(exchange_ok)

    def fake_browser(url):
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        target = f"{params['callback_url'][0]}?code={FAKE_CODE}&state=wrong"
        with urllib.request.urlopen(target, timeout=5):
            pass

    with pytest.raises(TymelineError) as excinfo:
        connect_openrouter_localhost(open_browser=fake_browser,
                                     http_client=mock_client(rec), timeout=10)
    assert excinfo.value.code == "openrouter_state_mismatch"
    assert rec.requests == []  # never exchanged


# -- golden path: Model A writes memory, Model B uses it ----------------------

FACT = "sync conflict-handling is half-built; two tests failing"


def test_golden_path_model_b_uses_memory_written_by_model_a(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    status = vault / "status.md"
    status.write_text("# Status\n\n(nothing yet)\n", encoding="utf-8")

    def model_a(request, n):
        body = json.loads(request.content)
        assert body["model"] == "model-a/pinned"
        assert body["provider"] == {"zdr": True,
                                    "data_collection": "deny"}
        assert request.headers["http-referer"] == \
            "https://www.tymelineai.com"
        return httpx.Response(200, json={
            "model": "model-a/pinned",
            "choices": [{"message": {"content":
                                     f"Status update: {FACT}."}}],
            "usage": {"total_tokens": 20}})

    def model_b(request, n):
        body = json.loads(request.content)
        assert body["model"] == "model-b/pinned"
        context = "\n".join(m["content"] for m in body["messages"])
        # Demonstrably uses it: the answer can only contain the fact if
        # the memory written by Model A reached Model B's request.
        answer = (f"Picking up where we left off: {FACT}. Shall we "
                  "finish it?" if FACT in context else
                  "I don't have any context on your project.")
        return httpx.Response(200, json={
            "model": "model-b/pinned",
            "choices": [{"message": {"content": answer}}],
            "usage": {"total_tokens": 30}})

    transport_a = OpenRouterTransport(
        FAKE_KEY, http_client=mock_client(Recorder(model_a)))
    result_a = transport_a.chat("model-a/pinned", [
        {"role": "user", "content": "Summarise where the project stands."}])
    # Validated write-back into the Markdown vault (source of truth).
    assert FACT in result_a.content
    status.write_text(f"# Status\n\n{result_a.content}\n", encoding="utf-8")

    # Fresh session, different model: memory comes from the vault file.
    memory = status.read_text(encoding="utf-8")
    transport_b = OpenRouterTransport(
        FAKE_KEY, http_client=mock_client(Recorder(model_b)))
    result_b = transport_b.chat("model-b/pinned", [
        {"role": "system",
         "content": f"Your persistent memory:\n\n{memory}"},
        {"role": "user", "content": "Continue my project."}])
    assert FACT in result_b.content
    assert "Shall we finish it?" in result_b.content


def test_golden_path_failure_leaves_vault_untouched(tmp_path):
    status = tmp_path / "status.md"
    status.write_text("# Status\n\noriginal\n", encoding="utf-8")
    before = hashlib.sha256(status.read_bytes()).hexdigest()
    rec = Recorder(lambda r, n: httpx.Response(
        503, json={"error": {"message": "provider down", "code": 503}}))
    transport = OpenRouterTransport(FAKE_KEY,
                                    http_client=mock_client(rec))
    with pytest.raises(TymelineError):
        transport.chat(None, [{"role": "user", "content": "Continue."}])
    assert hashlib.sha256(status.read_bytes()).hexdigest() == before
