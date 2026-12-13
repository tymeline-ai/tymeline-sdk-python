"""Integration tests against the real server app via FastAPI TestClient,
including the kill -9 spool durability check."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
try:
    from fastapi.testclient import TestClient
    from tymeline.api import create_app
    from tymeline.vault import Vault
except ImportError:  # server package not installed (standalone SDK repo)
    pytest.skip("requires the Tymeline server package", allow_module_level=True)
from tymeline_sdk import (TymelineAuthError, TymelineClient, TymelineError,
                          exchange_code, refresh_tokens, revoke_token,
                          start_authorization)

SECTIONS = {"Action": "Implemented the parser.", "Reason": "Needed for launch.",
            "Execution": "Wrote code.", "Outcome": "Works.", "Decisions": "None",
            "Outstanding actions": "None",
            "Next agent instructions": "Continue."}
SDK_DIR = Path(__file__).resolve().parents[1]
WRITER = Path(__file__).resolve().parent / "spool_writer.py"


@pytest.fixture()
def env(tmp_path):
    vault = Vault.init(tmp_path / "vault")
    vault.create_project("demo")
    agent_key = vault.register_agent("sdk-agent", kind="agent",
                                     scopes=("read", "write"))
    app = create_app(tmp_path / "vault")
    http = TestClient(app)
    client = TymelineClient(agent_key, "sdk-agent", http_client=http,
                            spool_path=str(tmp_path / "spool.jsonl"),
                            sleep=lambda delay: None)
    return vault, client, http, agent_key, tmp_path


def _timeline_titles(vault):
    items, _ = vault.index.timeline("demo", limit=100)
    titles = []
    for item in items:
        rec = vault.read_event(tymeline_id=item["tymeline_id"])
        titles.append((item["type"], rec["body"].splitlines()[0].lstrip("# ")))
    return titles


def test_session_emits_start_end_and_handover(env):
    vault, client, _, _, _ = env
    with client.session("demo") as session:
        ack = session.action_completed("Parser implemented", SECTIONS,
                                       outstanding="Write parser tests")
        session.decision_made("Use recursive descent", SECTIONS)
        session.task_state_change("Parser tests", SECTIONS, status="started")
    titles = _timeline_titles(vault)
    kinds = [t for _, t in titles]
    assert "Session started" in kinds
    assert "Parser implemented" in kinds
    assert "Session ended" in kinds
    assert "Session handover" in kinds
    assert ("decision", "Use recursive descent") in titles
    assert ("task", "Parser tests") in titles
    assert session.spooled == []
    # The server issued the session and the SDK ended it.
    assert session.server_issued is True
    assert session.server_session["status"] == "ended"
    assert client.get_session(session.session_id)["status"] == "ended"

    state = client.get_project_state("demo")
    assert state["stale"] is False
    recalled = client.recall(ack["tymeline_id"])
    assert recalled["frontmatter"]["tymeline_id"] == ack["tymeline_id"]
    found = client.search_memory("parser", project_id="demo")
    assert any(r["tymeline_id"] == ack["tymeline_id"] for r in found["results"])
    timeline = client.get_timeline("demo", limit=100)
    assert len(timeline["items"]) == len(titles)
    assert client.verify()["ok"] is True
    assert client.health()["status"] == "ok"
    assert vault.verify()["ok"]


def test_remember_global_waits_for_human_approval(env):
    vault, client, http, _, _ = env
    human_key = vault.register_agent("founder", kind="human",
                                     scopes=("read", "write", "promote"))
    result = client.remember_global(
        "demo", "Customer escalation pattern",
        dict(SECTIONS, Action="Enterprise customers escalate via the support lead."),
        reason="useful across projects")
    global_text = (vault.root / "Global_Memory" / "CROSS_PROJECT_MEMORY.md").read_text()
    assert "Enterprise customers escalate" not in global_text
    approvals = http.get("/v1/approvals", headers={"X-API-Key": human_key},
                         params={"status": "pending"}).json()["approvals"]
    assert any(a["id"] == result["promotion"]["id"] for a in approvals)
    rec = vault.read_event(tymeline_id=result["event"]["tymeline_id"])
    assert rec["frontmatter"]["sensitivity"] == "sensitive"


def test_kill9_spooled_writes_replay_exactly_once(env):
    vault, client, _, agent_key, tmp_path = env
    spool_path = str(tmp_path / "kill9-spool.jsonl")
    proc_env = dict(os.environ)
    proc_env["PYTHONPATH"] = str(SDK_DIR) + os.pathsep + proc_env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, str(WRITER), spool_path, "sdk-agent"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=proc_env)
    try:
        deadline = time.time() + 20
        ready = False
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if line.strip() == "READY":
                ready = True
                break
        assert ready, f"writer did not spool; stderr: {proc.stderr.read() if proc.poll() else ''}"
        proc.kill()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    survivor = TymelineClient(agent_key, "sdk-agent", http_client=client.http,
                              spool_path=spool_path, sleep=lambda delay: None)
    assert survivor.pending_spool_count() == 3
    summary = survivor.flush_spool()
    assert summary["replayed"] == 3
    assert summary["remaining"] == 0
    titles = [t for _, t in _timeline_titles(vault)]
    assert sorted(titles) == ["Killed write 1", "Killed write 2", "Killed write 3"]
    # Exactly-once: a second flush changes nothing (server dedups by
    # idempotency key even if an ack were lost).
    again = survivor.flush_spool()
    assert again["replayed"] == 0
    items, _ = vault.index.timeline("demo", limit=100)
    assert len(items) == 3
    assert vault.verify()["ok"]


# --  live: identity, key lifecycle, OAuth -----------------------------------

def _human_client(vault, http, tmp_path):
    human_key = vault.register_agent(
        "founder", kind="human", scopes=("read", "write", "promote"))
    return TymelineClient(human_key, "founder", http_client=http,
                          spool_path=str(tmp_path / "human-spool.jsonl"),
                          sleep=lambda delay: None)


def test_admin_key_lifecycle_live(env):
    vault, _, http, _, tmp_path = env
    human = _human_client(vault, http, tmp_path)

    entry = human.register_agent(
        "worker", display_name="Worker Bot", scopes=["read", "write"],
        project_scopes={"demo": ["read", "write"]})
    assert entry["agent_id"] == "worker"
    assert any(a["agent_id"] == "worker"
               for a in human.list_agents()["agents"])
    assert human.get_agent("worker")["display_name"] == "Worker Bot"

    issued = human.issue_key("worker", ["read", "write"], label="ci")
    assert issued["api_key"].startswith("tym_")
    worker = TymelineClient(issued["api_key"], "worker", http_client=http,
                            spool_path=str(tmp_path / "worker.jsonl"),
                            sleep=lambda delay: None)
    ack = worker.remember("demo", "timeline_event", SECTIONS,
                          title="Worker event")
    assert ack["tymeline_id"]

    keys = human.list_keys("worker")["keys"]
    assert [k["key_id"] for k in keys] == [issued["key_id"]]
    assert "api_key" not in keys[0]

    rotated = human.rotate_key("worker", issued["key_id"], grace_seconds=0)
    assert rotated["key_id"] != issued["key_id"]
    worker2 = TymelineClient(rotated["api_key"], "worker", http_client=http,
                             spool_path=str(tmp_path / "worker2.jsonl"),
                             sleep=lambda delay: None)
    assert worker2.recall(ack["tymeline_id"])["frontmatter"]["tymeline_id"] \
        == ack["tymeline_id"]

    receipt = human.revoke_key("worker", rotated["key_id"])
    assert receipt["key_id"] == rotated["key_id"] and receipt["revoked_at"]
    with pytest.raises(TymelineAuthError):
        worker2.recall(ack["tymeline_id"])

    human.update_agent("worker", status="disabled")
    assert human.get_agent("worker")["status"] == "disabled"
    human.update_agent("worker", status="active")
    assert human.get_agent("worker")["status"] == "active"


def test_oauth_flow_live(env):
    vault, _, http, _, tmp_path = env
    vault.register_agent("founder", kind="human",
                         scopes=("read", "write", "promote"))
    vault.create_oauth_client("tymeline-cli",
                              ["http://localhost:8766/callback"])
    vault.create_human_user("founder-user", "correct-horse-battery",
                            "founder")

    request = start_authorization(
        "http://testserver", client_id="tymeline-cli",
        redirect_uri="http://localhost:8766/callback",
        scopes=["read", "write", "promote"])
    parsed = urlparse(request.url)
    page = http.get(f"{parsed.path}?{parsed.query}")
    assert page.status_code == 200
    query = parse_qs(parsed.query)
    form = {k: v[0] for k, v in query.items()}
    form.update({"username": "founder-user",
                 "password": "correct-horse-battery", "approve": "yes"})
    redirect = http.post("/oauth/authorize", data=form,
                         follow_redirects=False)
    assert redirect.status_code == 302
    callback = parse_qs(urlparse(redirect.headers["location"]).query)
    assert callback["state"] == [request.state]
    code = callback["code"][0]

    tokens = exchange_code(http_client=http, code=code,
                           redirect_uri="http://localhost:8766/callback",
                           client_id="tymeline-cli",
                           code_verifier=request.code_verifier)
    assert tokens["token_type"] == "Bearer"
    assert tokens["access_token"] and tokens["refresh_token"]

    client = TymelineClient(access_token=tokens["access_token"],
                            agent_id="founder", http_client=http,
                            spool_path=str(tmp_path / "oauth.jsonl"),
                            sleep=lambda delay: None)
    ack = client.remember("demo", "timeline_event", SECTIONS,
                          title="OAuth event")
    assert client.recall(ack["tymeline_id"])["frontmatter"]["agent_id"] \
        == "founder"

    # Refresh rotates the pair.
    rotated = refresh_tokens(http_client=http,
                             refresh_token=tokens["refresh_token"],
                             client_id="tymeline-cli")
    assert rotated["refresh_token"] != tokens["refresh_token"]

    # Refresh-on-401: a bad access token recovers via the OAuth helper.
    persisted = []
    recovering = TymelineClient(
        access_token="invalid-token", agent_id="founder", http_client=http,
        refresh_token=rotated["refresh_token"],
        oauth_client_id="tymeline-cli", on_token_refresh=persisted.append,
        spool_path=str(tmp_path / "oauth2.jsonl"),
        sleep=lambda delay: None)
    state = recovering.get_project_state("demo")
    assert state["project_id"] == "demo"
    assert persisted and persisted[0]["access_token"] != "invalid-token"

    # Revoking the refresh token kills the family: the access token
    # stops working and refresh can no longer recover it.
    revoke_token(http_client=http, token=persisted[0]["refresh_token"])
    with pytest.raises(TymelineAuthError):
        recovering.get_project_state("demo")

    # Reusing an already-rotated refresh token is rejected (and, per
    # OAuth reuse detection, revokes the token family — so this probe
    # runs last).
    with pytest.raises(TymelineError) as excinfo:
        refresh_tokens(http_client=http,
                       refresh_token=tokens["refresh_token"],
                       client_id="tymeline-cli")
    assert "reuse" in excinfo.value.message
