""" SDK continuity tests: briefing-first server sessions with
canonical boundary pairs, heartbeat liveness, structured handovers and
chains, resume with partial warnings, offline adoption, correction
supersede on replay, the SIGKILL orphan scenario, and the 
cross-language (Python → TypeScript → Python) continuity acceptance."""
import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml
try:
    from fastapi.testclient import TestClient
    from tymeline.api import create_app
    from tymeline.continuity import detect_boundary, session_records
    from tymeline.vault import Vault
except ImportError:  # server package not installed (standalone SDK repo)
    pytest.skip('requires the Tymeline server package', allow_module_level=True)
from tymeline_sdk import (AsyncTymelineClient, TymelineClient,
                          TymelineHandoverValidationError,
                          TymelineNotFoundError)

SECTIONS = {"Action": "Did the work.", "Reason": "Continuity test.",
            "Execution": "Ran it.", "Outcome": "Works.", "Decisions": "None",
            "Outstanding actions": "None",
            "Next agent instructions": "Continue."}
ROOT = Path(__file__).resolve().parents[3]
SDK_DIR = Path(__file__).resolve().parents[1]
TS_DIST = ROOT / "sdks" / "typescript" / "dist" / "index.js"


def set_threshold(root, seconds):
    config_path = Path(root) / "tymeline.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["session_orphan_threshold_seconds"] = seconds
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    Vault(root).storage.rebuild_manifest()


def boundary_counts(vault, session_id, project="demo"):
    starts = ends = 0
    for rec in session_records(vault, project, session_id):
        fm = rec["frontmatter"]
        kind = fm.get("boundary_kind") or detect_boundary(
            fm.get("tags"), rec["title"], rec["sections"])
        if kind == "start":
            starts += 1
        elif kind == "end":
            ends += 1
    return starts, ends


def make_client(key, agent, http, tmp_path, name="spool", **kw):
    kw.setdefault("sleep", lambda delay: None)
    return TymelineClient(key, agent, http_client=http,
                          spool_path=str(tmp_path / f"{name}.jsonl"), **kw)


@pytest.fixture()
def env(tmp_path):
    vault = Vault.init(tmp_path / "vault")
    vault.create_project("demo")
    agent_key = vault.register_agent("agent-1", scopes=("read", "write"))
    agent2_key = vault.register_agent("agent-2", scopes=("read", "write"))
    human_key = vault.register_agent("founder", kind="human",
                                     scopes=("read", "write", "promote"))
    http = TestClient(create_app(tmp_path / "vault"))
    return {"vault": vault, "root": tmp_path / "vault", "http": http,
            "tmp": tmp_path,
            "a": make_client(agent_key, "agent-1", http, tmp_path, "a"),
            "b": make_client(agent2_key, "agent-2", http, tmp_path, "b"),
            "human": make_client(human_key, "founder", http, tmp_path, "h"),
            "agent_key": agent_key, "agent2_key": agent2_key,
            "human_key": human_key}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live(tmp_path):
    """A real server subprocess (needed for heartbeat threads, the
    SIGKILL orphan scenario and the cross-language test)."""
    root = tmp_path / "vault"
    vault = Vault.init(root)
    vault.create_project("demo")
    agent_key = vault.register_agent("agent-1", scopes=("read", "write"))
    agent2_key = vault.register_agent("agent-2", scopes=("read", "write"))
    human_key = vault.register_agent("founder", kind="human",
                                     scopes=("read", "write", "promote"))
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc_env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.Popen(
        [sys.executable, "-c", "from tymeline.cli import main; main()",
         "serve", str(root), "--port", str(port)],
        cwd=str(ROOT), env=proc_env, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/v1/health", timeout=2,
                         trust_env=False).status_code == 200:
                break
        except httpx.TransportError:
            time.sleep(0.2)
    else:
        proc.kill()
        raise RuntimeError("server did not start")

    def client(key, agent, name, **kw):
        c = TymelineClient(key, agent, base_url=base,
                           spool_path=str(tmp_path / f"{name}.jsonl"),
                           max_retries=1, backoff_base=0.05, **kw)
        c.http = httpx.Client(base_url=base, timeout=10, trust_env=False)
        return c

    yield {"root": root, "base": base, "tmp": tmp_path,
           "a": client(agent_key, "agent-1", "a"),
           "b": client(agent2_key, "agent-2", "b"),
           "human": client(human_key, "founder", "h"),
           "agent_key": agent_key, "agent2_key": agent2_key,
           "human_key": human_key,
           "fresh_vault": lambda: Vault(root)}
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


# -- online sessions -------------------------------------------------------------

def test_online_session_exactly_one_boundary_pair(env):
    client, vault = env["a"], env["vault"]
    with client.session("demo", heartbeat_interval=0) as session:
        decision = session.decision_made("Use recursive descent", SECTIONS)
        task = session.task_state_change("Parser tests", SECTIONS,
                                         status="started")
        action = session.action_completed(
            "Parser core", SECTIONS, outstanding="Write parser tests")
        session.note_blocker("Waiting on schema review")
        session.set_next_agent_instructions("Write the parser tests next.")
    sid = session.session_id
    assert session.server_issued is True
    assert boundary_counts(vault, sid) == (1, 1)
    # The briefing manifest fetched at entry is recorded on the session
    # and on the canonical start boundary.
    assert session.briefing_manifest_sha256
    assert session.server_session["briefing_manifest_sha256"] == \
        session.briefing_manifest_sha256
    start_rec = vault.read_event(
        tymeline_id=session.server_session["start_record_id"])
    assert start_rec["frontmatter"]["briefing_manifest_sha256"] == \
        session.briefing_manifest_sha256
    # Structured handover carries the tracked work.
    assert session.handover_error is None
    handover = client.get_session_handover(sid)
    assert handover["partial"] is False
    assert sorted(handover["completed"]) == sorted(
        [action["tymeline_id"], decision["tymeline_id"]])
    assert handover["in_progress"] == [
        {"task_id": task["tymeline_id"], "status": "started"}]
    assert handover["decisions"] == [decision["tymeline_id"]]
    assert handover["outstanding"] == ["Write parser tests"]
    assert handover["blockers"] == ["Waiting on schema review"]
    assert handover["next_agent_instructions"] == \
        "Write the parser tests next."
    assert session.handover_result["handover_id"] == handover["handover_id"]
    assert session.server_session["status"] == "ended"
    assert vault.verify()["ok"]


def test_structured_handover_chain_and_resume(env):
    a, b = env["a"], env["b"]
    with a.session("demo", heartbeat_interval=0) as session_a:
        task = session_a.task_state_change(
            "Exporter task", SECTIONS, status="started",
            outstanding="P2T2: finish the exporter")
    handover_a = session_a.handover_result["handover_id"]

    resume = b.resume("demo")
    assert resume["partial_warning"] is False
    assert resume["outstanding_inferred"] is False
    assert "P2T2: finish the exporter" in resume["outstanding"]
    assert resume["next_agent_instructions"]
    assert resume["latest_handover"]["handover_id"] == handover_a
    assert resume["in_progress"][0]["task_id"] == task["tymeline_id"]

    with b.resume_session("demo", heartbeat_interval=0) as session_b:
        assert "P2T2: finish the exporter" in session_b.inherited_outstanding
        assert session_b.partial_warning is False
        done = session_b.task_state_change(
            "Exporter task", SECTIONS, status="completed")
        session_b.note_completed(task["tymeline_id"])
        session_b.note_outstanding("P2T2 next: ship exporter docs")
    handover_b = session_b.handover_result
    assert handover_b["continues"] == [handover_a]
    latest = b.get_latest_handover("demo")
    assert latest["handover_id"] == handover_b["handover_id"]
    assert latest["agent_id"] == "agent-2"
    assert done["tymeline_id"] in latest["completed"]
    assert task["tymeline_id"] in latest["completed"]
    assert latest["outstanding"] == ["P2T2 next: ship exporter docs"]
    brief = b.get_briefing("demo")
    assert brief["continuity"]["latest_handover"]["id"] == \
        handover_b["handover_id"]
    assert boundary_counts(env["vault"], session_b.session_id) == (1, 1)


def test_resume_partial_warning_after_orphaned_predecessor(env):
    a, b, human = env["a"], env["b"], env["human"]
    session_a = a.session("demo", heartbeat_interval=0)
    session_a.__enter__()
    session_a.task_state_change(
        "Orphan task", dict(SECTIONS,
                            **{"Outstanding actions": "Finish the orphan task"}),
        status="started")
    sid = session_a.session_id
    # The agent vanishes: no exit, no heartbeat. Sweep closes it partial.
    set_threshold(env["root"], 0)
    sweep = human.sweep_sessions("demo")
    assert sweep["closed_partial"] == [sid]

    resume = b.resume("demo")
    assert resume["partial_warning"] is True
    assert resume["outstanding_inferred"] is True
    assert "Finish the orphan task" in resume["outstanding"]
    assert resume["latest_handover"]["partial"] is True
    assert any(s["session_id"] == sid for s in resume["orphaned_sessions"])
    with b.resume_session("demo", heartbeat_interval=0) as session_b:
        assert session_b.partial_warning is True
        assert session_b.outstanding_inferred is True
        assert "Finish the orphan task" in session_b.inherited_outstanding
    assert boundary_counts(env["vault"], sid) == (1, 1)


def test_handover_validation_typed_error_and_fallback(env):
    a = env["a"]
    session = a.create_session("demo")
    sid = session["session_id"]
    with pytest.raises(TymelineHandoverValidationError) as excinfo:
        a.create_structured_handover(
            sid, payload={"completed": ["TYM-01M98BNA6VK5VCZ97WRT52ZS4S"]})
    error = excinfo.value
    assert set(error.missing_fields) == {
        "in_progress", "decisions", "blockers", "outstanding",
        "next_agent_instructions"}
    assert error.unknown_ids == ["TYM-01M98BNA6VK5VCZ97WRT52ZS4S"]
    assert error.to_dict()["missing_fields"] == error.missing_fields
    a.end_session(sid)

    # Session-level: an unknown noted id fails validation on exit, the
    # error is surfaced on the session, and the plain-end fallback runs.
    with a.session("demo", heartbeat_interval=0) as bad:
        bad.note_completed("TYM-01M98BNA6VK5VCZ97WRT52ZS4S")
    assert isinstance(bad.handover_error, TymelineHandoverValidationError)
    assert bad.handover_error.unknown_ids == ["TYM-01M98BNA6VK5VCZ97WRT52ZS4S"]
    assert bad.end_session_error is None
    assert a.get_session(bad.session_id)["status"] == "ended"
    with pytest.raises(TymelineNotFoundError):
        a.get_session_handover(bad.session_id)
    assert boundary_counts(env["vault"], bad.session_id) == (1, 1)


# -- heartbeat ---------------------------------------------------------------------

def test_heartbeat_keeps_session_active_while_peer_orphans(live):
    set_threshold(live["root"], 3)
    a, human = live["a"], live["human"]
    quiet = a.session("demo", heartbeat_interval=0)
    quiet.__enter__()
    beating = a.session("demo", heartbeat_interval=0.3)
    beating.__enter__()
    try:
        time.sleep(3.6)
        sweep = human.sweep_sessions("demo")
        assert quiet.session_id in sweep["closed_partial"]
        assert beating.session_id not in sweep["closed_partial"]
        assert a.get_session(beating.session_id)["status"] == "active"
        assert beating.heartbeat_count >= 5
        assert beating.heartbeat_errors == []
    finally:
        beating.__exit__(None, None, None)
    assert beating.server_session["status"] == "ended"


def _mock_client(handler, tmp_path, **kw):
    kw.setdefault("sleep", lambda delay: None)
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="http://testserver")
    return TymelineClient("test-key", "sdk-agent", http_client=http,
                          spool_path=str(tmp_path / "spool.jsonl"), **kw)


def _continuity_handler(heartbeat_status=200):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        path = request.url.path
        if path.endswith("/briefing"):
            return httpx.Response(200, json={
                "generated_from": "manifest-mock",
                "continuity": {"latest_handover": None,
                               "orphaned_sessions": [], "active_sessions": [],
                               "conflicts": []}})
        if path == "/v1/sessions":
            return httpx.Response(201, json={"session_id": "SES-MOCK-1",
                                             "status": "active"})
        if path.endswith("/heartbeat"):
            return httpx.Response(heartbeat_status,
                                  json={"session_id": "SES-MOCK-1",
                                        "status": "active"})
        if path.endswith("/handover"):
            return httpx.Response(201, json={
                "handover_id": "TYM-HMOCK", "partial": False,
                "session": {"session_id": "SES-MOCK-1", "status": "ended"}})
        if path == "/v1/events":
            return httpx.Response(201, json={"tymeline_id": "TYM-M1"})
        return httpx.Response(404, json={"code": 404, "message": "nope",
                                         "request_id": "r"})

    return handler, calls


def _wait_until(predicate, timeout=5.0):
    """Poll until predicate() is true or the deadline passes.

    Heartbeat timing on loaded CI runners (macOS especially) is not
    wall-clock reliable, so tests must wait for the condition rather
    than sleep a fixed duration and hope enough beats landed.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_heartbeat_thread_counts_and_records_failures(tmp_path):
    handler, calls = _continuity_handler()
    client = _mock_client(handler, tmp_path)
    with client.session("demo", heartbeat_interval=0.05) as session:
        assert _wait_until(lambda: session.heartbeat_count >= 2)
    assert session.heartbeat_count >= 2
    assert session.heartbeat_errors == []
    assert session.handover_result["handover_id"] == "TYM-HMOCK"
    assert calls.count("/v1/sessions/SES-MOCK-1/heartbeat") >= 2

    handler, _ = _continuity_handler(heartbeat_status=500)
    client = _mock_client(handler, tmp_path, max_retries=0)
    with client.session("demo", heartbeat_interval=0.05) as session:
        assert _wait_until(lambda: len(session.heartbeat_errors) >= 2)
    # Failures are recorded, never raised; the handover still lands.
    assert session.heartbeat_count == 0
    assert len(session.heartbeat_errors) >= 2
    assert session.handover_result["handover_id"] == "TYM-HMOCK"


def test_async_session_continuity_parity(tmp_path):
    handler, calls = _continuity_handler()
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                             base_url="http://testserver")

    async def run():
        client = AsyncTymelineClient(
            "test-key", "sdk-agent", http_client=http,
            spool_path=str(tmp_path / "async.jsonl"),
            sleep=lambda delay: asyncio.sleep(0))
        async with client.session("demo", heartbeat_interval=0.05) as session:
            await session.action_completed("Async work", SECTIONS,
                                           outstanding="Async follow-up")
            deadline = time.monotonic() + 5.0
            while (session.heartbeat_count < 1
                   and time.monotonic() < deadline):
                await asyncio.sleep(0.01)
        assert session.server_issued is True
        assert session.heartbeat_count >= 1
        assert session.handover_result["handover_id"] == "TYM-HMOCK"
        assert session.briefing_manifest_sha256 == "manifest-mock"
        resume = await client.resume("demo")
        assert resume["partial_warning"] is False
        await client.aclose()

    asyncio.run(run())
    assert "/v1/events" in calls
    assert calls.count("/v1/events") == 1  # no SDK boundary events


# -- offline adoption + correction supersede -----------------------------------------

def test_offline_session_replay_adopts_one_boundary_pair(env):
    tmp = env["tmp"]
    spool = str(tmp / "offline.jsonl")
    dead = TymelineClient(env["agent_key"], "agent-1",
                          base_url="http://127.0.0.1:9", spool_path=spool,
                          max_retries=0, timeout=1.0,
                          sleep=lambda delay: None)
    dead.http = httpx.Client(base_url="http://127.0.0.1:9", timeout=1.0,
                             trust_env=False)
    with dead.session("demo", heartbeat_interval=0) as session:
        assert session.server_issued is False
        session.action_completed("Offline work", SECTIONS,
                                 outstanding="Offline follow-up")
        session.task_state_change("Offline task", SECTIONS, status="started")
    sid = session.session_id
    assert len(session.spooled) == 5  # start, action, task, end, handover
    # Reconnect: the same session object flushes and adopts canonical ids.
    session.client.http = env["http"]
    summary = session.flush_spool()
    assert summary["replayed"] == 5 and summary["remaining"] == 0
    assert boundary_counts(env["vault"], sid) == (1, 1)
    assert session.canonical_boundaries.get("start")
    assert session.canonical_boundaries.get("end")
    listed = env["a"].list_sessions("demo")["sessions"]
    adopted = [s for s in listed if s["session_id"] == sid]
    assert len(adopted) == 1
    assert adopted[0]["adopted_from_spool"] is True
    assert adopted[0]["status"] == "ended"
    handover = env["a"].get_session_handover(sid)
    assert handover["partial"] is False
    assert handover["outstanding"] == ["Offline follow-up"]
    assert len(handover["completed"]) == 1  # spool ref resolved at replay
    assert handover["in_progress"][0]["status"] == "started"
    assert env["vault"].verify()["ok"]


def test_correction_supersede_on_replay(env):
    a, human = env["a"], env["human"]
    session = a.session("demo", heartbeat_interval=0)
    session.__enter__()
    session.action_completed("Early work", SECTIONS)
    sid = session.session_id
    # A late write spools while the server is unreachable...
    dead = TymelineClient(env["agent_key"], "agent-1",
                          base_url="http://127.0.0.1:9",
                          spool_path=str(env["tmp"] / "late.jsonl"),
                          max_retries=0, timeout=1.0,
                          sleep=lambda delay: None)
    dead.http = httpx.Client(base_url="http://127.0.0.1:9", timeout=1.0,
                             trust_env=False)
    spooled = dead.remember(
        "demo", "timeline_event",
        dict(SECTIONS, **{"Outstanding actions": "Late outstanding"}),
        title="Late work", session_id=sid)
    assert spooled["spooled"] is True
    # ...the session is orphan-closed with a partial handover...
    set_threshold(env["root"], 0)
    human.sweep_sessions("demo")
    partial = a.get_session_handover(sid)
    assert partial["partial"] is True
    # ...then the spool replays: correction + superseding full handover.
    survivor = make_client(env["agent_key"], "agent-1", env["http"],
                           env["tmp"], "late")
    summary = survivor.flush_spool()
    assert summary["replayed"] == 1
    assert summary["results"][0]["correction_id"]
    assert len(summary["superseding_handovers"]) == 1
    superseding = summary["superseding_handovers"][0]
    assert superseding["supersedes"] == [partial["handover_id"]]
    latest = a.get_latest_handover("demo")
    assert latest["handover_id"] == superseding["handover_id"]
    assert latest["partial"] is False
    assert summary["results"][0]["tymeline_id"] in latest["completed"]
    assert "Late outstanding" in latest["outstanding"]
    assert boundary_counts(env["vault"], sid) == (1, 1)
    assert env["vault"].verify()["ok"]


# -- SIGKILL orphan scenario -------------------------------------------------------------

AGENT_A = '''
import sys, time
sys.path.insert(0, {sdk!r})
from tymeline_sdk import TymelineClient
import httpx

base, key, spool, ready, spooled_flag = sys.argv[1:6]
client = TymelineClient(key, "agent-1", base_url=base, spool_path=spool,
                        max_retries=1, backoff_base=0.05)
client.http = httpx.Client(base_url=base, timeout=10, trust_env=False)
session = client.session("demo", heartbeat_interval=0.3)
session.__enter__()
session.task_state_change(
    "Orphan exporter task",
    {{"Action": "Started the exporter.", "Reason": " orphan test.",
      "Execution": "Skeleton written.", "Outcome": "In progress.",
      "Decisions": "None",
      "Outstanding actions": "Finish the orphan exporter",
      "Next agent instructions": "Finish the exporter."}},
    status="started")
session.action_completed(
    "Exporter skeleton",
    {{"Action": "Wrote the exporter skeleton.", "Reason": ".",
      "Execution": "Code written.", "Outcome": "Skeleton compiles.",
      "Decisions": "None",
      "Outstanding actions": "Finish the orphan exporter",
      "Next agent instructions": "Finish the exporter."}})
open(ready, "w").write(session.session_id)
dead = TymelineClient(key, "agent-1", base_url="http://127.0.0.1:9",
                      spool_path=spool, max_retries=0, timeout=1.0)
dead.http = httpx.Client(base_url="http://127.0.0.1:9", timeout=1.0,
                         trust_env=False)
dead.remember("demo", "timeline_event",
              {{"Action": "Late exporter work.", "Reason": "Offline.",
                "Execution": "More code.", "Outcome": "Nearly done.",
                "Decisions": "None",
                "Outstanding actions": "Finish the orphan exporter",
                "Next agent instructions": "Finish the exporter."}},
              title="Late exporter work", session_id=session.session_id)
open(spooled_flag, "w").write("spooled")
time.sleep(120)
'''


def test_orphan_subprocess_kill_partial_resume_and_supersede(live):
    set_threshold(live["root"], 2)
    tmp = live["tmp"]
    script = tmp / "agent_a.py"
    script.write_text(AGENT_A.format(sdk=str(SDK_DIR)))
    spool = str(tmp / "agent-a-spool.jsonl")
    ready, spooled_flag = tmp / "ready.txt", tmp / "spooled.txt"
    proc = subprocess.Popen(
        [sys.executable, str(script), live["base"], live["agent_key"],
         spool, str(ready), str(spooled_flag)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 30
        while time.time() < deadline and not spooled_flag.exists():
            if proc.poll() is not None:
                raise RuntimeError(f"agent A exited early: {proc.stderr.read()}")
            time.sleep(0.1)
        assert spooled_flag.exists(), "agent A did not spool its late write"
        sid = ready.read_text().strip()
        proc.kill()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    time.sleep(2.4)  # past the orphan threshold; heartbeats have stopped
    sweep = live["human"].sweep_sessions("demo")
    assert sid in sweep["closed_partial"]
    partial = live["a"].get_session_handover(sid)
    assert partial["partial"] is True
    assert partial["derived"] is True
    assert "Finish the orphan exporter" in partial["outstanding"]

    resume = live["b"].resume("demo")
    assert resume["partial_warning"] is True
    assert resume["outstanding_inferred"] is True
    assert "Finish the orphan exporter" in resume["outstanding"]

    survivor = TymelineClient(live["agent_key"], "agent-1",
                              base_url=live["base"], spool_path=spool,
                              max_retries=1, backoff_base=0.05)
    survivor.http = httpx.Client(base_url=live["base"], timeout=10,
                                 trust_env=False)
    summary = survivor.flush_spool()
    assert summary["replayed"] == 1
    assert summary["results"][0]["correction_id"]
    assert len(summary["superseding_handovers"]) == 1
    latest = live["a"].get_latest_handover("demo")
    assert latest["partial"] is False
    assert latest["supersedes"] == [partial["handover_id"]]
    assert summary["results"][0]["tymeline_id"] in latest["completed"]
    assert boundary_counts(live["fresh_vault"](), sid) == (1, 1)
    assert live["a"].verify()["ok"] is True


# --  cross-language ------------------------------------------------------------------

TS_AGENT_B = '''
import { readFileSync } from "node:fs";
import { TymelineClient } from "__DIST__";

const cfg = JSON.parse(readFileSync(process.argv[2], "utf8"));
const client = new TymelineClient({
  baseUrl: cfg.baseUrl, apiKey: cfg.key, agentId: "agent-2",
  spoolPath: cfg.spoolPath, maxRetries: 1,
});
const resume = await client.resume(cfg.project);
if (!resume.outstanding.includes(cfg.marker)) {
  throw new Error(`resume outstanding lacks marker: ${JSON.stringify(resume.outstanding)}`);
}
if (resume.partialWarning !== false) throw new Error("unexpected partial warning");
const session = client.resumeSession(cfg.project, { heartbeatIntervalMs: 0 });
await session.start();
if (!session.inheritedOutstanding.includes(cfg.marker)) {
  throw new Error("session did not inherit the outstanding item");
}
const done = await session.taskStateChange("Cross-language exporter task", {
  Action: "Finished the exporter.", Reason: "Picked up from agent A.",
  Execution: "Completed the exporter implementation.",
  Outcome: "Exporter ships.", Decisions: "None",
  "Outstanding actions": "None",
  "Next agent instructions": "Ship the exporter docs.",
}, { status: "completed" });
session.noteCompleted(cfg.taskId);
session.noteOutstanding("P2T2-XL next: ship exporter docs");
const end = await session.end();
console.log(JSON.stringify({
  sessionId: session.sessionId,
  resumedOutstanding: resume.outstanding,
  partialWarning: resume.partialWarning,
  completedId: done.tymeline_id,
  handoverId: end.handover.handover_id,
  continues: end.handover.continues,
}));
'''


def test_p2_t2_cross_language_python_typescript_python(live):
    if not shutil.which("node"):
        pytest.skip("node is not available")
    if not TS_DIST.exists():
        pytest.skip("TypeScript SDK dist not built")
    a = live["a"]
    with a.session("demo", heartbeat_interval=0) as session_a:
        task = session_a.task_state_change(
            "Cross-language exporter task", SECTIONS, status="started",
            outstanding="P2T2-XL: finish the exporter")
    handover_a = session_a.handover_result["handover_id"]

    tmp = live["tmp"]
    script = tmp / "agent_b.mjs"
    script.write_text(TS_AGENT_B.replace("__DIST__", TS_DIST.as_uri()))
    cfg = {"baseUrl": live["base"], "key": live["agent2_key"],
           "spoolPath": str(tmp / "ts-spool.jsonl"), "project": "demo",
           "marker": "P2T2-XL: finish the exporter",
           "taskId": task["tymeline_id"]}
    cfg_path = tmp / "agent_b_cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    proc = subprocess.run(["node", str(script), str(cfg_path)],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ts = json.loads(proc.stdout.strip().splitlines()[-1])
    assert ts["partialWarning"] is False
    assert ts["continues"] == [handover_a]

    # Python side: the briefing shows B's completion and the chain.
    brief = a.get_briefing("demo")
    latest = brief["continuity"]["latest_handover"]
    assert latest["id"] == ts["handoverId"]
    assert latest["agent_id"] == "agent-2"
    assert latest["partial"] is False
    assert latest["outstanding"] == ["P2T2-XL next: ship exporter docs"]
    handover_b = a.get_session_handover(ts["sessionId"])
    assert handover_b["continues"] == [handover_a]
    assert ts["completedId"] in handover_b["completed"]
    assert task["tymeline_id"] in handover_b["completed"]
    chain_a = a.get_session_handover(session_a.session_id)
    assert chain_a["continues"] == []
    assert boundary_counts(live["fresh_vault"](), ts["sessionId"]) == (1, 1)
    assert boundary_counts(live["fresh_vault"](), session_a.session_id) == (1, 1)
    assert a.verify()["ok"] is True
