"""Unit tests for the sync client: retries, typed errors, redaction,
filtering, and the offline spool (MockTransport; no real server)."""
import base64
import json
import os
import stat
import time

import httpx
import pytest

from tymeline_sdk import (TymelineAuthError, TymelineClient,
                          TymelineNetworkError, TymelineNotFoundError,
                          TymelinePermissionError, TymelineRateLimitError,
                          TymelineServerError, TymelineValidationError)
from tymeline_sdk.spool import SpoolError

SECTIONS = {"Action": "Implemented the parser.", "Reason": "Needed for launch.",
            "Execution": "Wrote code.", "Outcome": "Works.", "Decisions": "None",
            "Outstanding actions": "None",
            "Next agent instructions": "Continue."}
SECRET = "sk-1234567890abcdefghij"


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


def make_client(recorder, tmp_path, **kw):
    kw.setdefault("sleep", lambda delay: None)
    kw.setdefault("spool_path", str(tmp_path / "spool.jsonl"))
    http = httpx.Client(transport=httpx.MockTransport(recorder),
                        base_url="http://testserver")
    return TymelineClient("test-key", "sdk-agent", http_client=http, **kw)


def ok_event(request, n):
    return httpx.Response(201, json={"tymeline_id": f"TYM-{n:04d}",
                                     "path": "p", "duplicate": False})


def test_retry_on_429_then_success_same_idempotency_key(tmp_path):
    delays = []

    def behaviour(request, n):
        if n == 1:
            return httpx.Response(429, json={"code": 429, "message": "slow down",
                                             "request_id": "req-1"},
                                  headers={"RateLimit-Reset": str(int(time.time()) + 2)})
        return ok_event(request, n)

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path, sleep=delays.append)
    ack = client.remember("demo", "timeline_event", SECTIONS, title="Parser")
    assert ack["tymeline_id"] == "TYM-0002"
    assert len(recorder.requests) == 2
    keys = [r.headers["Idempotency-Key"] for r in recorder.requests]
    assert keys[0] == keys[1]
    assert keys[0].startswith("sdk-agent:")
    assert all(r.headers["X-API-Key"] == "test-key" for r in recorder.requests)
    assert all(r.headers["User-Agent"] == "tymeline-sdk-python/0.7.1"
               for r in recorder.requests)
    # Plain backoff would be <=0.4s; the reset hint pushes it higher.
    assert len(delays) == 1 and 0.9 <= delays[0] <= 5.0


def test_retry_after_header_honoured(tmp_path):
    delays = []

    def behaviour(request, n):
        if n == 1:
            return httpx.Response(503, text="busy", headers={"Retry-After": "3"})
        return ok_event(request, n)

    client = make_client(Recorder(behaviour), tmp_path, sleep=delays.append)
    client.remember("demo", "timeline_event", SECTIONS, title="Parser")
    assert delays and 3.0 <= delays[0] <= 5.0


def test_no_retry_on_422_typed_validation_error(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        422, json={"code": 422, "message": "section too large: Action",
                   "request_id": "req-42"}))
    client = make_client(recorder, tmp_path)
    with pytest.raises(TymelineValidationError) as excinfo:
        client.remember("demo", "timeline_event", SECTIONS, title="Parser")
    assert len(recorder.requests) == 1
    assert excinfo.value.status == 422
    assert excinfo.value.request_id == "req-42"
    assert "section too large" in excinfo.value.message
    assert client.pending_spool_count() == 0  # 4xx never spools


@pytest.mark.parametrize("status,exc_type", [
    (401, TymelineAuthError),
    (403, TymelinePermissionError),
    (404, TymelineNotFoundError),
    (413, TymelineValidationError),
    (500, TymelineServerError),
])
def test_typed_error_mapping(tmp_path, status, exc_type):
    recorder = Recorder(lambda req, n: httpx.Response(
        status, json={"code": status, "message": "nope", "request_id": "r-9"}))
    client = make_client(recorder, tmp_path, max_retries=0)
    with pytest.raises(exc_type) as excinfo:
        client.recall("TYM-XYZ")
    assert excinfo.value.status == status
    assert excinfo.value.request_id == "r-9"


def test_rate_limit_error_carries_reset(tmp_path):
    reset = int(time.time()) + 30
    recorder = Recorder(lambda req, n: httpx.Response(
        429, json={"code": 429, "message": "limited", "request_id": "r-1"},
        headers={"RateLimit-Reset": str(reset)}))
    client = make_client(recorder, tmp_path, max_retries=0)
    with pytest.raises(TymelineRateLimitError) as excinfo:
        client.recall("TYM-XYZ")
    assert excinfo.value.reset == reset


def test_non_json_error_body_tolerated(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(500, text="boom: disk on fire"))
    client = make_client(recorder, tmp_path, max_retries=0)
    with pytest.raises(TymelineServerError) as excinfo:
        client.recall("TYM-XYZ")
    assert excinfo.value.status == 500
    assert "boom" in excinfo.value.message


def test_forward_compatibility_unknown_fields_preserved(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(200, json={
        "status": "ok", "future_field": {"nested": [1, 2, 3]}}))
    client = make_client(recorder, tmp_path)
    assert client.health()["future_field"] == {"nested": [1, 2, 3]}


def test_redaction_before_send(tmp_path):
    recorder = Recorder(ok_event)
    client = make_client(recorder, tmp_path)
    sections = dict(SECTIONS,
                    Execution=f"Deployed with api_key = {SECRET} and "
                              "password: hunter2secret-value")
    client.remember("demo", "timeline_event", sections,
                    title=f"Deploy {SECRET}")
    body = recorder.bodies()[0]
    sent = json.dumps(body)
    assert SECRET not in sent
    assert "hunter2secret-value" not in sent
    assert "REDACTED" in body["sections"]["Execution"]
    assert "REDACTED" in body["title"]


def test_exclusion_filter_returns_filtered(tmp_path):
    recorder = Recorder(ok_event)
    client = make_client(recorder, tmp_path, exclude_patterns=["internal-only"])
    sections = dict(SECTIONS, Execution="internal-only scratch work")
    assert client.remember("demo", "timeline_event", sections) == {"filtered": True}
    assert client.record_event("demo", "Scratch", sections) == {"filtered": True}
    assert recorder.requests == []
    assert client.pending_spool_count() == 0


def down(request, n):
    raise httpx.ConnectError("connection refused", request=request)


def test_offline_write_spools_with_0600_and_no_secret(tmp_path):
    recorder = Recorder(down)
    client = make_client(recorder, tmp_path, max_retries=1)
    sections = dict(SECTIONS, Execution=f"used {SECRET} while offline")
    result = client.remember("demo", "timeline_event", sections, title="Offline")
    assert result["spooled"] is True
    assert result["idempotency_key"].startswith("sdk-agent:")
    assert client.pending_spool_count() == 1
    spool_file = tmp_path / "spool.jsonl"
    if os.name != "nt":  # POSIX permission bits; Windows chmod only toggles read-only
        assert stat.S_IMODE(os.stat(spool_file).st_mode) == 0o600
    assert SECRET.encode() not in spool_file.read_bytes()
    entry = json.loads(spool_file.read_text().splitlines()[0])
    assert entry["kind"] == "event"
    assert entry["seq"] == 1
    assert entry["payload"]["title"] == "Offline"


def test_spool_disabled_raises_network_error(tmp_path):
    client = make_client(Recorder(down), tmp_path, max_retries=0,
                         spool_path=False)
    with pytest.raises(TymelineNetworkError):
        client.remember("demo", "timeline_event", SECTIONS)


def test_other_5xx_raises_without_spooling(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        500, json={"code": 500, "message": "internal error", "request_id": "r"}))
    client = make_client(recorder, tmp_path, max_retries=1)
    with pytest.raises(TymelineServerError):
        client.remember("demo", "timeline_event", SECTIONS)
    assert client.pending_spool_count() == 0


def test_503_after_retries_spools(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(503, text="unavailable"))
    client = make_client(recorder, tmp_path, max_retries=1)
    result = client.remember("demo", "timeline_event", SECTIONS)
    assert result["spooled"] is True
    assert client.pending_spool_count() == 1


def test_reads_raise_network_error_offline(tmp_path):
    client = make_client(Recorder(down), tmp_path, max_retries=0)
    with pytest.raises(TymelineNetworkError):
        client.recall("TYM-XYZ")
    with pytest.raises(TymelineNetworkError):
        client.get_project_state("demo")


def _spool_three(tmp_path):
    recorder = Recorder(down)
    client = make_client(recorder, tmp_path, max_retries=0)
    for title in ("First", "Second", "Third"):
        client.remember("demo", "timeline_event", SECTIONS, title=title)
    assert client.pending_spool_count() == 3
    return recorder


def test_flush_replay_order_ack_and_second_flush_noop(tmp_path):
    recorder = _spool_three(tmp_path)
    replayed_titles = []

    def behaviour(request, n):
        replayed_titles.append(json.loads(request.content)["title"])
        return ok_event(request, n)

    recorder.behaviour = behaviour
    client = make_client(recorder, tmp_path, max_retries=0)
    summary = client.flush_spool()
    assert summary["replayed"] == 3
    assert summary["dead_lettered"] == 0
    assert summary["remaining"] == 0
    assert replayed_titles == ["First", "Second", "Third"]
    assert [r["status"] for r in summary["results"]] == ["replayed"] * 3
    calls_after = len(recorder.requests)
    again = client.flush_spool()
    assert again == {"replayed": 0, "dead_lettered": 0, "remaining": 0,
                     "results": [], "corrections": [],
                     "superseding_handovers": [], "adopted_sessions": []}
    assert len(recorder.requests) == calls_after


def test_flush_dead_letters_permanent_4xx_and_continues(tmp_path):
    recorder = _spool_three(tmp_path)

    def behaviour(request, n):
        title = json.loads(request.content)["title"]
        if title == "Second":
            return httpx.Response(422, json={"code": 422, "message": "bad",
                                             "request_id": "r-2"})
        return ok_event(request, n)

    recorder.behaviour = behaviour
    client = make_client(recorder, tmp_path, max_retries=0)
    summary = client.flush_spool()
    assert summary["replayed"] == 2
    assert summary["dead_lettered"] == 1
    assert summary["remaining"] == 0
    assert [r["status"] for r in summary["results"]] == \
        ["replayed", "dead", "replayed"]
    dead_file = tmp_path / "spool.jsonl.dead.jsonl"
    assert dead_file.exists()
    dead = json.loads(dead_file.read_text().splitlines()[0])
    assert dead["entry"]["payload"]["title"] == "Second"
    assert dead["error"]["status"] == 422


def test_flush_stops_on_retryable_failure(tmp_path):
    recorder = _spool_three(tmp_path)
    client = make_client(recorder, tmp_path, max_retries=0)
    summary = client.flush_spool()  # still down
    assert summary["replayed"] == 0
    assert summary["remaining"] == 3
    assert [r["status"] for r in summary["results"]] == ["pending"] * 3


def test_remember_global_offline_spools_as_pair_and_flushes(tmp_path):
    recorder = Recorder(down)
    client = make_client(recorder, tmp_path, max_retries=0)
    result = client.remember_global("demo", "Global lesson", SECTIONS,
                                    reason="useful everywhere")
    assert result["spooled"] is True
    assert result["event"] is None and result["promotion"] is None
    entry = json.loads((tmp_path / "spool.jsonl").read_text().splitlines()[0])
    assert entry["kind"] == "remember_global"
    assert entry["payload"]["promotion"]["target_file"] == "CROSS_PROJECT_MEMORY.md"

    seen = []

    def behaviour(request, n):
        seen.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/v1/events":
            return httpx.Response(201, json={"tymeline_id": "TYM-G1"})
        return httpx.Response(201, json={"id": "APR-1", "status": "pending"})

    recorder.behaviour = behaviour
    client2 = make_client(recorder, tmp_path, max_retries=0)
    summary = client2.flush_spool()
    assert summary["replayed"] == 1
    assert seen[0][0] == "/v1/events"
    assert seen[1] == ("/v1/promotions",
                       {"source_ids": ["TYM-G1"],
                        "target_file": "CROSS_PROJECT_MEMORY.md",
                        "reason": "useful everywhere"})


def test_spool_encryption_roundtrip(tmp_path, monkeypatch):
    key = base64.b64encode(os.urandom(32)).decode()
    monkeypatch.setenv("TYMELINE_SPOOL_KEY", key)
    recorder = Recorder(down)
    client = make_client(recorder, tmp_path, max_retries=0)
    client.remember("demo", "timeline_event", SECTIONS,
                    title="EncryptedTitleMarker")
    raw = (tmp_path / "spool.jsonl").read_bytes()
    assert b"EncryptedTitleMarker" not in raw
    line = json.loads(raw.splitlines()[0])
    assert line["enc"] == 1 and "nonce" in line and "ct" in line
    recorder.behaviour = ok_event
    client2 = make_client(recorder, tmp_path, max_retries=0)
    summary = client2.flush_spool()
    assert summary["replayed"] == 1
    assert recorder.bodies()[-1]["title"] == "EncryptedTitleMarker"


def test_invalid_spool_key_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("TYMELINE_SPOOL_KEY", "not-a-valid-key")
    with pytest.raises(SpoolError):
        make_client(Recorder(ok_event), tmp_path)


def test_session_spools_offline_in_order(tmp_path):
    recorder = Recorder(down)
    client = make_client(recorder, tmp_path, max_retries=0)
    with client.session("demo") as session:
        session.action_completed("Did work", SECTIONS)
    assert len(session.spooled) == 4  # start, action, end, handover
    entries = [json.loads(line) for line in
               (tmp_path / "spool.jsonl").read_text().splitlines()]
    kinds = [e["kind"] for e in entries]
    assert kinds == ["event", "event", "event", "handover"]
    titles = [e["payload"].get("title") for e in entries[:3]]
    assert titles == ["Session started", "Did work", "Session ended"]
    assert [e["seq"] for e in entries] == [1, 2, 3, 4]


def test_get_briefing_and_verify_paths(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(200, json={"ok": True}))
    client = make_client(recorder, tmp_path)
    client.get_briefing("demo")
    client.verify()
    client.verify("demo")
    paths = [(r.method, r.url.path) for r in recorder.requests]
    assert paths == [("GET", "/v1/projects/demo/briefing"),
                     ("POST", "/v1/verify"), ("POST", "/v1/verify")]
    assert recorder.bodies()[-1] == {"project_id": "demo"}
