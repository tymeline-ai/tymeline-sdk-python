"""Webhook helpers ().

Two halves:

- **Receiver side** (no client needed): :func:`verify_webhook_signature`
  implements the documented signing scheme — HMAC-SHA256 over
  ``"<timestamp>.<body>"``, header ``X-Tymeline-Signature:
  t=<unix>,v1=<hex>`` — with a constant-time comparison and a replay
  tolerance (5 minutes by default). During a secret-rotation grace
  window the server appends a second ``v1`` value signed with the
  previous secret; verification accepts a match on any ``v1``.
  :func:`parse_webhook_event` turns a verified body into a typed
  :class:`WebhookEvent`. Always verify against the *raw* request
  body bytes, before any JSON re-serialisation.
- **Management side**: ``WebhooksMixin`` / ``AsyncWebhooksMixin``
  mirror the ``/v1/webhooks`` REST surface (create/list/get/update/
  delete subscriptions, rotate secrets, inspect the delivery log,
  redeliver). Subscription creation is restricted server-side to
  human principals (spec section 11); the secret is returned exactly
  once, in the create/rotate response — store it in your secret
  manager immediately. Management calls raise typed errors and never
  spool (they are administrative calls, not memory events).

Delivery is at-least-once: deduplicate on ``event_id`` (stable
across retries), and treat ``X-Tymeline-Delivery`` as the per-attempt
delivery identifier. Event payloads carry ids and minimal fields,
never record bodies; fetch the record via the API when you need it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass, field
from urllib.parse import quote

REPLAY_TOLERANCE_SECONDS = 300

#: Canonical event types (spec section 11 + additive refinements).
WEBHOOK_EVENT_TYPES = (
    "record.created",
    "promotion.proposed",
    "promotion.approved",
    "promotion.rejected",
    "verification.failed",
    "session.ended",
    "record.superseded",
    "handover.created",
    "session.orphaned",
    "graph.edge_promoted",
)


def verify_webhook_signature(secret, body, signature_header,
                             tolerance_seconds=REPLAY_TOLERANCE_SECONDS,
                             now=None):
    """Verify a Tymeline webhook delivery signature.

    ``body`` is the raw request body (bytes, or str encoded as
    UTF-8); ``signature_header`` is the ``X-Tymeline-Signature``
    value. Returns True when any ``v1`` signature matches under
    ``secret`` (constant-time comparison) and the header timestamp
    is within ``tolerance_seconds`` of ``now`` (epoch seconds;
    defaults to the current time). Malformed headers return False.
    """
    if isinstance(body, str):
        body = body.encode("utf-8")
    if not secret or not signature_header:
        return False
    timestamp = None
    signatures = []
    for part in str(signature_header).split(","):
        part = part.strip()
        if part.startswith("t="):
            try:
                timestamp = int(part[2:])
            except ValueError:
                return False
        elif part.startswith("v1="):
            signatures.append(part[3:])
    if timestamp is None or not signatures:
        return False
    current = int(time.time()) if now is None else int(now)
    if abs(current - timestamp) > tolerance_seconds:
        return False
    signed = f"{timestamp}.".encode("utf-8") + body
    expected = hmac.new(secret.encode("utf-8"), signed,
                        hashlib.sha256).hexdigest()
    return any(hmac.compare_digest(expected, sig) for sig in signatures)


@dataclass
class WebhookEvent:
    """A parsed webhook delivery payload (ids + minimal fields)."""

    event_id: str
    type: str
    timestamp: str
    project_id: str | None
    data: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("webhook event payload must be a JSON object")
        for key in ("event_id", "type", "timestamp"):
            if key not in payload:
                raise ValueError(f"webhook event payload missing {key!r}")
        return cls(event_id=payload["event_id"], type=payload["type"],
                   timestamp=payload["timestamp"],
                   project_id=payload.get("project_id"),
                   data=payload.get("data") or {}, raw=payload)


def parse_webhook_event(body):
    """Parse a (verified) webhook body into a :class:`WebhookEvent`.

    Accepts bytes, str or an already-decoded dict. Raises
    ValueError on malformed payloads. Verify the signature first —
    parsing is not authentication."""
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8")
    if isinstance(body, str):
        body = json.loads(body)
    return WebhookEvent.from_dict(body)


@dataclass
class WebhookSubscription:
    """A webhook subscription as returned by the management API.

    ``secret`` is populated only on the create/rotate responses
    (shown once); it is None on every other read."""

    id: str
    url: str
    events: list
    project_id: str | None = None
    active: bool = True
    allow_private: bool = False
    description: str | None = None
    secret_hint: str | None = None
    secret_grace_until: str | None = None
    created_by: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    secret: str | None = None
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, payload):
        return cls(
            id=payload["id"], url=payload["url"],
            events=list(payload.get("events") or []),
            project_id=payload.get("project_id"),
            active=bool(payload.get("active", True)),
            allow_private=bool(payload.get("allow_private", False)),
            description=payload.get("description"),
            secret_hint=payload.get("secret_hint"),
            secret_grace_until=payload.get("secret_grace_until"),
            created_by=payload.get("created_by"),
            created_at=payload.get("created_at"),
            updated_at=payload.get("updated_at"),
            secret=payload.get("secret"), raw=payload)


@dataclass
class WebhookDelivery:
    """One delivery-log entry with its attempt history."""

    delivery_id: str
    event_id: str
    subscription_id: str
    status: str
    attempt_count: int = 0
    last_status_code: int | None = None
    last_error: str | None = None
    next_attempt_at: str | None = None
    redelivery_of: str | None = None
    attempts: list = field(default_factory=list)
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, payload):
        return cls(
            delivery_id=payload["delivery_id"],
            event_id=payload["event_id"],
            subscription_id=payload["subscription_id"],
            status=payload["status"],
            attempt_count=payload.get("attempt_count", 0),
            last_status_code=payload.get("last_status_code"),
            last_error=payload.get("last_error"),
            next_attempt_at=payload.get("next_attempt_at"),
            redelivery_of=payload.get("redelivery_of"),
            attempts=list(payload.get("attempts") or []), raw=payload)


def _create_body(url, events, project_id, description, allow_private):
    body = {"url": url, "events": list(events),
            "allow_private": bool(allow_private)}
    if project_id is not None:
        body["project_id"] = project_id
    if description is not None:
        body["description"] = description
    return body


def _list_params(project_id, active):
    params = {}
    if project_id is not None:
        params["project_id"] = project_id
    if active is not None:
        params["active"] = "true" if active else "false"
    return params


def _deliveries_params(status, limit, cursor):
    params = {"limit": limit}
    if status is not None:
        params["status"] = status
    if cursor is not None:
        params["cursor"] = cursor
    return params


class WebhooksMixin:
    """Webhook management methods for the synchronous client."""

    def webhook_event_types(self):
        """The server's event catalogue (types + accepted aliases)."""
        return self._request("GET", "/v1/webhooks/event-types")

    def create_webhook(self, url, events, *, project_id=None,
                       description=None, allow_private=False):
        """Create a subscription. Returns a WebhookSubscription whose
        ``secret`` is shown this once — store it immediately.
        Human principals only (server-enforced)."""
        result = self._request(
            "POST", "/v1/webhooks",
            json_body=_create_body(url, events, project_id, description,
                                   allow_private))
        return WebhookSubscription.from_dict(result)

    def list_webhooks(self, *, project_id=None, active=None):
        result = self._request(
            "GET", "/v1/webhooks",
            params=_list_params(project_id, active))
        return [WebhookSubscription.from_dict(s)
                for s in result.get("webhooks") or []]

    def get_webhook(self, subscription_id):
        result = self._request(
            "GET", f"/v1/webhooks/{quote(str(subscription_id), safe='')}")
        return WebhookSubscription.from_dict(result)

    def update_webhook(self, subscription_id, *, url=None, events=None,
                       active=None, description=None, allow_private=None):
        body = {}
        if url is not None:
            body["url"] = url
        if events is not None:
            body["events"] = list(events)
        if active is not None:
            body["active"] = bool(active)
        if description is not None:
            body["description"] = description
        if allow_private is not None:
            body["allow_private"] = bool(allow_private)
        result = self._request(
            "PATCH", f"/v1/webhooks/{quote(str(subscription_id), safe='')}",
            json_body=body)
        return WebhookSubscription.from_dict(result)

    def delete_webhook(self, subscription_id):
        return self._request(
            "DELETE",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}")

    def rotate_webhook_secret(self, subscription_id, *,
                              grace_seconds=86400):
        """Rotate the signing secret (key-overlap pattern): the new
        secret is shown once; the old secret keeps verifying until
        the grace window ends."""
        result = self._request(
            "POST",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}"
            "/rotate-secret",
            json_body={"grace_seconds": int(grace_seconds)})
        return WebhookSubscription.from_dict(result)

    def list_webhook_deliveries(self, subscription_id, *, status=None,
                                limit=50, cursor=None):
        """Delivery log page: (deliveries, next_cursor)."""
        result = self._request(
            "GET",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}"
            "/deliveries",
            params=_deliveries_params(status, limit, cursor))
        deliveries = [WebhookDelivery.from_dict(d)
                      for d in result.get("deliveries") or []]
        return deliveries, result.get("next_cursor")

    def redeliver_webhook(self, subscription_id, delivery_id):
        """Queue a fresh delivery of a dead/delivered event."""
        return self._request(
            "POST",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}"
            f"/deliveries/{quote(str(delivery_id), safe='')}/redeliver")


class AsyncWebhooksMixin:
    """Webhook management methods for the asynchronous client."""

    async def webhook_event_types(self):
        return await self._request("GET", "/v1/webhooks/event-types")

    async def create_webhook(self, url, events, *, project_id=None,
                             description=None, allow_private=False):
        result = await self._request(
            "POST", "/v1/webhooks",
            json_body=_create_body(url, events, project_id, description,
                                   allow_private))
        return WebhookSubscription.from_dict(result)

    async def list_webhooks(self, *, project_id=None, active=None):
        result = await self._request(
            "GET", "/v1/webhooks",
            params=_list_params(project_id, active))
        return [WebhookSubscription.from_dict(s)
                for s in result.get("webhooks") or []]

    async def get_webhook(self, subscription_id):
        result = await self._request(
            "GET", f"/v1/webhooks/{quote(str(subscription_id), safe='')}")
        return WebhookSubscription.from_dict(result)

    async def update_webhook(self, subscription_id, *, url=None,
                             events=None, active=None, description=None,
                             allow_private=None):
        body = {}
        if url is not None:
            body["url"] = url
        if events is not None:
            body["events"] = list(events)
        if active is not None:
            body["active"] = bool(active)
        if description is not None:
            body["description"] = description
        if allow_private is not None:
            body["allow_private"] = bool(allow_private)
        result = await self._request(
            "PATCH", f"/v1/webhooks/{quote(str(subscription_id), safe='')}",
            json_body=body)
        return WebhookSubscription.from_dict(result)

    async def delete_webhook(self, subscription_id):
        return await self._request(
            "DELETE",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}")

    async def rotate_webhook_secret(self, subscription_id, *,
                                    grace_seconds=86400):
        result = await self._request(
            "POST",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}"
            "/rotate-secret",
            json_body={"grace_seconds": int(grace_seconds)})
        return WebhookSubscription.from_dict(result)

    async def list_webhook_deliveries(self, subscription_id, *,
                                      status=None, limit=50, cursor=None):
        result = await self._request(
            "GET",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}"
            "/deliveries",
            params=_deliveries_params(status, limit, cursor))
        deliveries = [WebhookDelivery.from_dict(d)
                      for d in result.get("deliveries") or []]
        return deliveries, result.get("next_cursor")

    async def redeliver_webhook(self, subscription_id, delivery_id):
        return await self._request(
            "POST",
            f"/v1/webhooks/{quote(str(subscription_id), safe='')}"
            f"/deliveries/{quote(str(delivery_id), safe='')}/redeliver")
