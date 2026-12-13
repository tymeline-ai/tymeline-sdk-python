""" SDK webhook helpers: signature verification (parity with
the server's signing scheme), typed event parsing, and subscription
management request shaping (MockTransport)."""
import hashlib
import hmac
import json

import httpx
import pytest

from tymeline_sdk import (TymelineClient, TymelinePermissionError,
                          WebhookEvent, parse_webhook_event,
                          verify_webhook_signature)

SECRET = "whsec_" + "cd" * 32
BODY = (b'{"data":{"project_id":"demo","tymeline_id":"TYM-01J"},'
        b'"event_id":"EVT-01J","project_id":"demo",'
        b'"timestamp":"2026-12-07T16:00:00Z","type":"record.created"}')
TIMESTAMP = 1_800_000_000


def sign(secret, body, timestamp, previous=None):
    def v1(sec):
        return hmac.new(sec.encode(), f"{timestamp}.".encode() + body,
                        hashlib.sha256).hexdigest()
    header = f"t={timestamp},v1={v1(secret)}"
    if previous:
        header += f",v1={v1(previous)}"
    return header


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


# -- receiver-side verification ----------------------------------------------


def test_verify_signature_accepts_documented_scheme():
    header = sign(SECRET, BODY, TIMESTAMP)
    assert verify_webhook_signature(SECRET, BODY, header,
                                    now=TIMESTAMP + 60)
    # str bodies are encoded as UTF-8.
    assert verify_webhook_signature(SECRET, BODY.decode(), header,
                                    now=TIMESTAMP + 60)


def test_verify_signature_rejects_tamper_and_wrong_secret():
    header = sign(SECRET, BODY, TIMESTAMP)
    tampered = BODY.replace(b"TYM-01J", b"TYM-99Z")
    assert not verify_webhook_signature(SECRET, tampered, header,
                                        now=TIMESTAMP)
    assert not verify_webhook_signature("whsec_wrong", BODY, header,
                                        now=TIMESTAMP)
    assert not verify_webhook_signature(SECRET, BODY, "t=abc,v1=00",
                                        now=TIMESTAMP)
    assert not verify_webhook_signature(SECRET, BODY, "", now=TIMESTAMP)
    assert not verify_webhook_signature("", BODY, header, now=TIMESTAMP)


def test_verify_signature_replay_window():
    header = sign(SECRET, BODY, TIMESTAMP)
    assert verify_webhook_signature(SECRET, BODY, header,
                                    now=TIMESTAMP + 300)
    assert not verify_webhook_signature(SECRET, BODY, header,
                                        now=TIMESTAMP + 301)
    assert not verify_webhook_signature(SECRET, BODY, header,
                                        now=TIMESTAMP - 301)
    assert verify_webhook_signature(SECRET, BODY, header,
                                    now=TIMESTAMP + 301,
                                    tolerance_seconds=900)


def test_verify_signature_rotation_grace_dual_v1():
    header = sign("whsec_new", BODY, TIMESTAMP, previous="whsec_old")
    assert verify_webhook_signature("whsec_new", BODY, header,
                                    now=TIMESTAMP)
    assert verify_webhook_signature("whsec_old", BODY, header,
                                    now=TIMESTAMP)


def test_verify_signature_matches_server_signing():
    """Parity: the server's sign_body output verifies in the SDK."""
    sign_body = pytest.importorskip("tymeline.webhooks").sign_body
    header = sign_body(SECRET, BODY, TIMESTAMP)
    assert verify_webhook_signature(SECRET, BODY, header,
                                    now=TIMESTAMP + 5)


def test_parse_webhook_event_typed():
    event = parse_webhook_event(BODY)
    assert isinstance(event, WebhookEvent)
    assert event.event_id == "EVT-01J"
    assert event.type == "record.created"
    assert event.project_id == "demo"
    assert event.data["tymeline_id"] == "TYM-01J"
    assert parse_webhook_event(BODY.decode()).event_id == "EVT-01J"
    with pytest.raises(ValueError):
        parse_webhook_event(b'{"type":"record.created"}')
    with pytest.raises(ValueError):
        parse_webhook_event(b"not json")


# -- management surface --------------------------------------------------------


SUB = {"id": "WHK-1", "url": "https://example.com/hook",
       "events": ["record.created"], "project_id": "demo",
       "active": True, "allow_private": False, "description": None,
       "secret_hint": "cdcd", "secret_grace_until": None,
       "created_by": "owner", "created_at": "2026-12-07T16:00:00Z",
       "updated_at": "2026-12-07T16:00:00Z"}


def test_create_webhook_shapes_body_and_returns_secret(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        201, json={**SUB, "secret": SECRET}))
    client = make_client(recorder, tmp_path)
    sub = client.create_webhook(
        "https://example.com/hook", ["record.created", "session.ended"],
        project_id="demo", description="CI")
    assert sub.secret == SECRET
    assert sub.id == "WHK-1"
    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/webhooks"
    assert json.loads(request.content) == {
        "url": "https://example.com/hook",
        "events": ["record.created", "session.ended"],
        "allow_private": False, "project_id": "demo",
        "description": "CI"}


def test_list_get_update_delete_rotate(tmp_path):
    def behaviour(req, n):
        if req.method == "GET" and req.url.path == "/v1/webhooks":
            return httpx.Response(200, json={"webhooks": [SUB]})
        if req.url.path.endswith("/rotate-secret"):
            return httpx.Response(200, json={**SUB, "secret": "whsec_new"})
        if req.method == "DELETE":
            return httpx.Response(200, json={"id": "WHK-1",
                                             "deleted": True})
        return httpx.Response(200, json=SUB)

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path)
    subs = client.list_webhooks(project_id="demo", active=True)
    assert [s.id for s in subs] == ["WHK-1"]
    assert recorder.requests[0].url.params["active"] == "true"
    assert client.get_webhook("WHK-1").secret is None
    updated = client.update_webhook("WHK-1", active=False)
    assert json.loads(recorder.requests[2].content) == {"active": False}
    rotated = client.rotate_webhook_secret("WHK-1", grace_seconds=60)
    assert rotated.secret == "whsec_new"
    assert json.loads(recorder.requests[3].content) == \
        {"grace_seconds": 60}
    assert client.delete_webhook("WHK-1")["deleted"] is True


def test_deliveries_and_redeliver(tmp_path):
    delivery = {"delivery_id": "DLV-1", "event_id": "EVT-1",
                "subscription_id": "WHK-1", "status": "dead",
                "attempt_count": 6, "last_status_code": 500,
                "last_error": "max_attempts", "attempts": []}

    def behaviour(req, n):
        if req.url.path.endswith("/redeliver"):
            return httpx.Response(202, json={
                "delivery_id": "DLV-2", "event_id": "EVT-1",
                "status": "pending", "redelivery_of": "DLV-1"})
        return httpx.Response(200, json={"deliveries": [delivery],
                                         "next_cursor": "cur-1"})

    recorder = Recorder(behaviour)
    client = make_client(recorder, tmp_path)
    deliveries, cursor = client.list_webhook_deliveries(
        "WHK-1", status="dead", limit=10)
    assert deliveries[0].status == "dead"
    assert cursor == "cur-1"
    assert recorder.requests[0].url.params["status"] == "dead"
    result = client.redeliver_webhook("WHK-1", "DLV-1")
    assert result["delivery_id"] == "DLV-2"
    assert recorder.requests[1].url.path == \
        "/v1/webhooks/WHK-1/deliveries/DLV-1/redeliver"


def test_create_webhook_permission_error_is_typed(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        403, json={"code": 403, "message": "human only",
                   "request_id": "req-1"}))
    client = make_client(recorder, tmp_path)
    with pytest.raises(TymelinePermissionError):
        client.create_webhook("https://example.com/h", ["record.created"])


def test_webhook_event_types(tmp_path):
    recorder = Recorder(lambda req, n: httpx.Response(
        200, json={"events": [{"type": "record.created"}],
                   "aliases": {}}))
    client = make_client(recorder, tmp_path)
    result = client.webhook_event_types()
    assert result["events"][0]["type"] == "record.created"
    assert recorder.requests[0].url.path == "/v1/webhooks/event-types"
