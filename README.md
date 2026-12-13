# Tymeline Python SDK

Tymeline · Portable Persistent memory, the source of truth

The Python SDK for Tymeline, the portable Markdown-native memory platform
for AI agents. It wraps the Tymeline REST API (v1) with automatic capture
hooks, secret redaction, typed errors, and a durable offline spool so
memories are never lost when the server is unreachable.

Requires Python 3.10+ and `httpx`. Install the optional `crypto` extra
(`pip install "tymeline-sdk[crypto]"`) to encrypt the offline spool at rest.

## Quickstart

```python
from tymeline_sdk import TymelineClient

client = TymelineClient(api_key="tym_...", agent_id="my-agent",
 base_url="http://127.0.0.1:8765")

ack = client.remember(
 "my-project", "timeline_event",
 {"Action": "Implemented the parser.",
 "Reason": "Needed for launch.",
 "Execution": "Wrote the recursive-descent parser.",
 "Outcome": "All parser tests pass.",
 "Decisions": "Recursive descent over table-driven.",
 "Outstanding actions": "Benchmark large inputs.",
 "Next agent instructions": "Run the benchmark suite."},
 title="Parser implemented")

print(ack["tymeline_id"])

results = client.search_memory("parser", project_id="my-project")
state = client.get_project_state("my-project")
briefing = client.get_briefing("my-project")
```

Every write carries a client-generated idempotency key that is reused
across retries and spool replay, so the server deduplicates exactly-once.

## Authentication

Pass exactly one credential to the client constructor:

- `api_key="tym_..."` — a scoped agent key, sent as `X-API-Key` (the
 usual choice for agents);
- `access_token="..."` — a static OAuth access token, sent as
 `Authorization: Bearer`;
- `token_provider=callable` — a callable returning the current access
 token, called before every request (use this when another component
 owns token storage).

`agent_id` is the principal id events are attributed to: the agent id
for keys, the human principal id for OAuth tokens.

On a 401 the client attempts one refresh and retries the request once.
Refresh comes from `token_refresher` when given (return the new access
token, a token dict, or `None` after updating the provider's store),
otherwise from the OAuth helper when `oauth_client_id` and
`refresh_token` are configured. Rotated token pairs are passed to
`on_token_refresh` so you can persist them — refresh tokens rotate on
every use, and reusing an old one revokes the whole token family, so
persistence must keep up. `client.update_tokens(access, refresh)`
replaces the stored pair after an out-of-band re-authorisation.

### OAuth for humans

`tymeline_sdk.oauth` implements the authorisation-code flow with PKCE
(S256). Humans authorise in the browser; the SDK builds the URL and
exchanges the returned code:

```python
from tymeline_sdk import TymelineClient, exchange_code, start_authorization

request = start_authorization(
 "http://127.0.0.1:8765", client_id="tymeline-cli",
 redirect_uri="http://localhost:8766/callback",
 scopes=["read", "write", "promote"])
# Send the human's browser to request.url; keep request.code_verifier
# and request.state for the callback, and verify the returned state.

tokens = exchange_code(
 "http://127.0.0.1:8765", code=callback_code,
 redirect_uri="http://localhost:8766/callback",
 client_id="tymeline-cli", code_verifier=request.code_verifier)

client = TymelineClient(
 access_token=tokens["access_token"], agent_id="founder",
 refresh_token=tokens["refresh_token"], oauth_client_id="tymeline-cli",
 on_token_refresh=persist_tokens) # your storage callback
```

`refresh_tokens` and `revoke_token` (plus `*_async` variants) cover
rotation and sign-out; `generate_pkce_pair`, `code_challenge_for` and
`build_authorize_url` are available for custom flows. Scopes are
`read`, `write`, `promote-propose` and `promote`; `promote` is
human-only.

## Agent administration and keys

Human principals (holding the `promote` scope) manage the registry and
key lifecycle through the client:

```python
human.register_agent("parser-bot", display_name="Parser Bot",
 scopes=["read", "write"],
 project_scopes={"my-project": ["read", "write"]})
issued = human.issue_key("parser-bot", ["read", "write"], label="ci")
print(issued["api_key"]) # shown only once — store it immediately

human.list_agents(); human.get_agent("parser-bot")
human.list_keys("parser-bot") # metadata only, never secrets
rotated = human.rotate_key("parser-bot", issued["key_id"], grace_seconds=300)
human.revoke_key("parser-bot", rotated["key_id"])
human.update_agent("parser-bot", status="disabled")
```

Administrative calls raise typed errors and never spool. Proposing a
promotion (`propose_promotion`, and the promotion step of
`remember_global`) requires the `promote-propose` scope and answers
403 without it: local agent keys are granted `promote-propose` by
default, while hosted keys need an explicit grant.

## Sessions: automatic capture and continuity

A session emits Timeline events as work happens — hook events for
completed actions, decisions and task state changes — and records a
structured handover on exit, without manual event calls:

```python
with client.session("my-project") as session:
 session.action_completed("Parser implemented", sections,
 outstanding="Write parser tests")
 session.decision_made("Use recursive descent", sections)
 session.task_state_change("Parser tests", sections, status="started")
 session.remember_global("Escalation pattern", sections,
 reason="useful across projects")
```

Sessions are briefing-first and server-issued where possible. On entry
the session fetches the project briefing, then opens a server session
(`POST /v1/sessions`) passing the briefing's manifest hash as
`briefing_manifest_sha256`, so the session records the state it
started from; the briefing's continuity view is available as
`session.resume_info` (with `session.inherited_outstanding`,
`session.partial_warning` and `session.outstanding_inferred`). Server
boundaries are canonical : a server-issued session emits no
boundary events of its own, so exactly one start/end pair exists per
session. `session.server_issued` and `session.server_session` expose
the outcome. When the server cannot issue a session — unreachable, or
an older server — the session falls back to a locally generated id,
emits its own boundary events and spools, exactly as before (see
*Offline adoption* below). The underlying endpoints are also available
directly as `create_session`, `get_session`, `end_session`,
`heartbeat`, `create_structured_handover`, `get_latest_handover`,
`get_session_handover`, `list_sessions` and `sweep_sessions`.

### Heartbeat

A server-issued session heartbeats in a daemon thread so it is never
mistaken for an orphan while the agent is alive. The interval is
`heartbeat_interval` on the client or per session (default 60
seconds; `0` disables):

```python
client = TymelineClient(..., heartbeat_interval=30)
with client.session("my-project", heartbeat_interval=15) as session:
 ...
```

The thread never keeps the process alive, and failures are recorded
on `session.heartbeat_errors` (latest via
`session.last_heartbeat_error`) rather than raised;
`session.heartbeat_count` counts successful beats and
`session.heartbeat_now()` sends one immediately.

### Structured handover on exit

The session tracks completed work, in-progress tasks, decisions,
blockers and outstanding items from the hook calls, plus explicit
notes (`note_outstanding`, `note_blocker`, `note_failed_approach`,
`note_completed`, `note_decision`, `note_in_progress`,
`set_next_agent_instructions`). On clean exit it records the
structured handover (`POST /v1/sessions/{id}/handover`), which ends
the server session and links the handover chain:

```python
with client.session("my-project") as session:
 task = session.task_state_change("Parser tests", sections,
 status="started",
 outstanding="Write parser tests")
 session.note_blocker("Waiting on the grammar review")
# exit: structured handover recorded; session.handover_result holds it
```

Pass `handover_on_exit=False` to end without a handover. If the
handover fails validation, the session falls back to a plain end and
keeps the failure on `session.handover_error` — a
`TymelineHandoverValidationError` carrying `missing_fields`,
`unknown_ids` and `invalid_fields` — rather than losing it silently;
a failed fallback end is kept on `session.end_session_error`.
`session.handover()` records the handover explicitly and raises the
typed error; `session.handover_payload()` shows what would be sent.
The tracked views are readable at any time: `completed_ids`,
`decision_ids`, `in_progress`, `blockers`, `outstanding_items`.

### Resuming work

`client.resume(project_id)` returns the continuity view a starting
agent needs: `briefing`, `latest_handover`, `outstanding`,
`next_agent_instructions`, `partial_warning`, `outstanding_inferred`,
`orphaned_sessions`, `conflicts` and `active_sessions`. When the
latest handover is a partial (derived by the server after the
previous agent vanished), `partial_warning` and
`outstanding_inferred` are `True`: the outstanding work is inferred
from the departed agent's records, not confirmed by it, and must be
treated accordingly.

```python
info = client.resume("my-project")
if info["partial_warning"]:
 print("Previous agent vanished; outstanding work is inferred:")
 print(info["outstanding"])

with client.resume_session("my-project") as session:
 # session.inherited_outstanding is already populated
 ...
```

`session.resume()` refreshes the view mid-session.

### Offline adoption and correction supersede

Offline (local-id) sessions keep emitting boundary events and spool
in order, including a structured handover whose references to spooled
writes resolve to server ids at replay. On replay the server adopts
the local boundaries as canonical; `session.flush_spool()` records
the adopted ids on `session.canonical_boundaries`, and the flush
summary reports `adopted_sessions`. If replayed writes land after
the session was closed-partial (the agent was killed and swept), the
acks carry `correction_id`; by default (`supersede_corrections=True`
on the client or session) the flush then records a full handover
superseding the partial, reported under `corrections` and
`superseding_handovers` in the summary and as
`session.superseding_handover`.

`remember_global` records the event in the project and proposes a
promotion to global memory; nothing reaches `Global_Memory` without human
approval. Content matching an exclusion pattern
(`TymelineClient(..., exclude_patterns=[r"internal-only"])`) is dropped
before anything leaves the process, and every write method then returns
`{"filtered": True}`. Secret-shaped strings (API keys, tokens, private
keys, passwords, JWTs and similar) are redacted from section values,
titles and reasons before sending and before spooling.

## Offline behaviour and the spool

When a write cannot be delivered — a transport failure, HTTP 429 or 503
after retries — the redacted write is appended to a durable on-disk spool
and the call returns a receipt instead of raising:

```python
result = client.remember("my-project", "timeline_event", sections)
if result.get("spooled"):
 print("queued offline as", result["spool_id"])
```

The spool is an append-only JSON Lines file (mode `0600`, fsynced on every
append, so entries survive `SIGKILL`). Its path comes from the
`spool_path` argument, the `TYMELINE_SPOOL_PATH` environment variable, or
`~/.tymeline/spool-{agent}.jsonl` by default. Pass `spool_path=False` to
disable spooling, in which case offline writes raise
`TymelineNetworkError`.

Call `flush_spool()` when connectivity returns to replay queued writes in
order:

```python
summary = client.flush_spool()
# {"replayed": 3, "dead_lettered": 0, "remaining": 0, "results": [...],
# "corrections": [...], "superseding_handovers": [...],
# "adopted_sessions": [...]}
```

Replay stops at the first retryable failure, leaving the rest queued;
entries the server permanently rejects (4xx other than 429) are moved to
a dead-letter file (`<spool>.dead.jsonl`) and replay continues. Other 5xx
responses raise `TymelineServerError` without spooling, and reads raise
`TymelineNetworkError` while offline.

### Spool encryption

Set `TYMELINE_SPOOL_KEY` to a base64- or hex-encoded 32-byte key to
encrypt spool entries at rest with AES-GCM (requires the `crypto` extra):

```bash
export TYMELINE_SPOOL_KEY="$(python -c 'import os,base64; print(base64.b64encode(os.urandom(32)).decode())')"
```

A set-but-invalid key, or a missing `cryptography` install, raises
`SpoolError` at client construction — the spool fails closed rather than
writing plaintext.

## Errors

All errors derive from `TymelineError` and carry `status`, `code`,
`message` and `request_id` (parsed from the server's
`{code, message, request_id}` body; non-JSON bodies are tolerated):

| Exception | Meaning |
|---|---|
| `TymelineAuthError` | 401 — missing or invalid credential (after one refresh attempt, when configured) |
| `TymelinePermissionError` | 403 — scope or project access denied |
| `TymelineNotFoundError` | 404 — record not found |
| `TymelineValidationError` | 422 and other 4xx — request rejected |
| `TymelineHandoverValidationError` | 422 handover rejection — carries `missing_fields`, `unknown_ids`, `invalid_fields` |
| `TymelineRateLimitError` | 429 — rate limited (`.reset`, `.retry_after`) |
| `TymelineServerError` | 5xx — server failure |
| `TymelineNetworkError` | transport failure after retries |

Retryable failures (429, 503, other 5xx, transport errors) are retried
with exponential backoff plus jitter, honouring `Retry-After` and
`RateLimit-Reset` headers (delays capped at 5 seconds). Other 4xx
responses are never retried.

## Sync between your machines

Your own computer is the hub. On the machine that holds the vault, run
`tymeline serve my-vault --host 0.0.0.0 --port 8765` and register a
syncer key (`tymeline agents my-vault register syncer --scopes
read,write`). From any other vault, reconcile with it in Python:

```python
from tymeline_sdk import sync_vault

result = sync_vault("other-vault", "http://<hub-address>:8765",
                    api_key="<syncer key>")
```

Sync is manifest-diff over `Projects/` and `Global_Memory/` only —
identity, audit log and config stay per-replica. When the hub is off,
the local vault is the queue: work continues offline, sync reports
`queued`, and the next successful sync reconciles everything.
Divergent versions are preserved as conflict copies; nothing is
deleted except explicit erase tombstones. Re-syncing with no changes
copies nothing.


## Async

`AsyncTymelineClient` mirrors the sync client, including spool, retry
and continuity semantics, and `AsyncSession` mirrors the session hooks
(heartbeat as an asyncio task, briefing-first entry, structured
handover on exit, `resume()`). Authentication
matches too, except `token_provider`, `token_refresher` and
`on_token_refresh` may be synchronous or asynchronous callables, and
the OAuth helpers have `*_async` variants:

```python
import asyncio
from tymeline_sdk import AsyncTymelineClient

async def main():
 async with AsyncTymelineClient(api_key="tym_...", agent_id="my-agent") as client:
 async with client.session("my-project") as session:
 await session.action_completed("Parser implemented", sections)
 await client.flush_spool()

asyncio.run(main())
```

## Context, briefing summary and graph ()

`client.context(query, token_budget=..., project_id=..., filters=...,
debug=False)` assembles ranked whole-block context under a hard token
budget : every block carries provenance (path, line range,
SHA-256) and a `why_selected`; `debug=True` adds per-candidate scores
and exclusion reasons without changing ranking . An empty query is
browse mode. `client.briefing(project_id, summary=False,
llm_api_key=None, model=None)` returns the full §8 briefing; with
`summary=True` the caller's BYOK key is sent as `X-LLM-API-Key` for
that call only (never stored or logged) and the response gains a
derived `summary` field. The async client mirrors both.

Graph helpers : `graph_neighbours`, `graph_path`,
`graph_subgraph`, `graph_communities`, `graph_importance`,
`edit_relationship`, `propose_graph_edge`, `list_graph_approvals` and
`decide_graph_approval` (`approve_graph_edge`/`reject_graph_edge`).
Inferred edges surface only at confidence ≥ 0.75 and are never
auto-promoted; approvals require a human promote principal. Graph
writes are administrative: typed errors, never spooled.

## Webhooks 

Management: `create_webhook(url, events, project_id=...)`,
`list_webhooks`, `get_webhook`, `update_webhook`, `delete_webhook`,
`rotate_webhook_secret`, `list_webhook_deliveries`,
`redeliver_webhook` and `webhook_event_types` mirror the
`/v1/webhooks` API and return typed `WebhookSubscription` /
`WebhookDelivery` objects. Creation is human-only server-side; the
returned `secret` is shown once — store it immediately.

Receiver side (no client needed):

```python
from tymeline_sdk import parse_webhook_event, verify_webhook_signature

def handle(raw_body: bytes, headers) -> None:
 if not verify_webhook_signature(SECRET, raw_body,
 headers["X-Tymeline-Signature"]):
 raise ValueError("bad signature")
 event = parse_webhook_event(raw_body)
 # Delivery is at-least-once: deduplicate on event.event_id.
```

Verification is HMAC-SHA256 over `"<timestamp>.<body>"` with a
constant-time comparison and a 5-minute replay window; during
secret-rotation grace either secret verifies. Always verify
against the raw body bytes. See `WEBHOOKS.md` in the
tymeline-format repository for the full contract (events, retries, SSRF rules).

## Compatibility

Response dictionaries are returned exactly as received; unknown fields
are preserved, so this SDK remains compatible with newer servers. The
Phase 1 method names `record_event`, `search` and `get_state` are kept as
aliases. `__version__` is `0.7.1` and `API_VERSION` is `"v1"`; requests
send `User-Agent: tymeline-sdk-python/0.7.1`. Since 0.7.0,
`search_memory(..., mode="hybrid")` selects hybrid ranking
(vector similarity under the server's active embedding model; the
response reports `search.embedding_model` and per-result
`score_components`).

## Licence

Apache License, Version 2.0. Copyright 2026 Mr Palmer.
See `LICENSE` and `NOTICE` in this package, for the full licensing summary (the Tymeline
format/specification documents are CC-BY 4.0; the Tymeline name and
the "Tymeline-compatible" mark are reserved trademarks and are not
licensed).
