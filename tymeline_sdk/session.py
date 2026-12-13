"""Session capture hooks with  continuity.

A :class:`Session` emits Timeline events automatically as work happens —
hook events for completed actions, decisions and task state changes,
then a structured handover on exit — without the agent making manual
event calls. Exceptions inside the ``with`` block are never suppressed.

Continuity protocol (the server-boundary rule):

- On entry the session fetches the project briefing first (unless
  ``fetch_briefing=False``) and passes its manifest hash to
  ``POST /v1/sessions``, so the server records which briefing the
  session started from. The briefing also populates the resume view
  (``session.resume_info``, inherited outstanding work, partial-handover
  warning).
- Server boundaries are canonical: a session that adopted a
  server-issued id emits **no** boundary events of its own — the server
  wrote ``session_start`` at creation and writes ``session_end`` at
  handover/end, so exactly one boundary pair exists per session.
- A daemon heartbeat thread calls ``POST /v1/sessions/{id}/heartbeat``
  every ``heartbeat_interval`` seconds (default 60; 0 disables). It
  never keeps the process alive and failures are recorded on
  ``session.heartbeat_errors``, never raised.
- Work is tracked as it happens (completed ids, in-progress tasks,
  decisions, blockers, outstanding items, failed approaches — from the
  hook calls plus the ``note_*`` helpers) and a clean exit records the
  structured handover (``handover_on_exit``, default true). A handover
  that fails validation falls back to a plain session end, with the
  typed error kept on ``session.handover_error`` — surfaced, never
  silently lost.
- Offline (local-id) sessions keep emitting boundary events and spool
  in order exactly as before; the handover spools behind the work it
  references and resolves server ids at replay. ``session.flush_spool()``
  adopts canonical boundary ids from replay acks and exposes any
  correction-superseding handover.
"""
from __future__ import annotations

import threading
import uuid

from .continuity import HandoverTracker, build_resume_info, prepare_note_text
from .errors import CaptureFiltered, TymelineError


class Session:
    """Context manager emitting capture hooks automatically."""

    def __init__(self, client, project_id, *, heartbeat_interval=None,
                 handover_on_exit=True, fetch_briefing=True, resume=False,
                 supersede_corrections=True, next_agent_instructions=None):
        self.client = client
        self.project_id = project_id
        self.session_id = f"SES-{uuid.uuid4().hex[:20].upper()}"
        self.heartbeat_interval = float(
            client.heartbeat_interval if heartbeat_interval is None
            else heartbeat_interval)
        self.handover_on_exit = bool(handover_on_exit)
        self.fetch_briefing = bool(fetch_briefing)
        self.resume_requested = bool(resume)
        self.supersede_corrections = bool(supersede_corrections)
        self.spooled = []
        self.server_issued = False
        self.server_session = None
        self.end_session_error = None
        self.handover_error = None
        self.handover_result = None
        self.briefing = None
        self.briefing_error = None
        self.briefing_manifest_sha256 = None
        self.resume_info = None
        self.inherited_outstanding = []
        self.outstanding_inferred = False
        self.partial_warning = False
        self.inherited_next_agent_instructions = ""
        self.heartbeat_errors = []
        self.heartbeat_count = 0
        self.corrections = []
        self.canonical_boundaries = {}
        self.superseding_handover = None
        self.filtered_notes = 0
        self._tracker = HandoverTracker()
        self._next_agent_instructions = next_agent_instructions
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = None
        self._entered = False
        self._exited = False

    # -- tracked handover content (read views) --------------------------------
    @property
    def completed_ids(self):
        return list(self._tracker.completed)

    @property
    def decision_ids(self):
        return list(self._tracker.decisions)

    @property
    def in_progress(self):
        return [{"task_id": ref, "status": status}
                for ref, status in self._tracker.in_progress.items()]

    @property
    def blockers(self):
        return list(self._tracker.blockers)

    @property
    def outstanding_items(self):
        """Outstanding work noted during *this* session (the inherited
        resume items live on ``inherited_outstanding``)."""
        return list(self._tracker.outstanding)

    @property
    def last_heartbeat_error(self):
        return self.heartbeat_errors[-1] if self.heartbeat_errors else None

    # -- internals --------------------------------------------------------------
    def _track(self, result):
        if isinstance(result, dict):
            if result.get("spooled"):
                self.spooled.append(result)
            if result.get("correction_id"):
                self.corrections.append(result["correction_id"])
        return result

    def _track_write(self, result, *, type_, status, sections,
                     outstanding=None):
        self._track(result)
        self._tracker.track_write(result, type_=type_, status=status,
                                  sections=sections,
                                  outstanding=outstanding)
        return result

    def _apply_resume_info(self, info):
        self.resume_info = info
        self.inherited_outstanding = list(info.get("outstanding") or [])
        self.outstanding_inferred = bool(info.get("outstanding_inferred"))
        self.partial_warning = bool(info.get("partial_warning"))
        self.inherited_next_agent_instructions = \
            info.get("next_agent_instructions") or ""
        return info

    def _fetch_briefing(self):
        try:
            self.briefing = self.client.get_briefing(self.project_id)
        except TymelineError as error:
            self.briefing_error = error
            return
        info = build_resume_info(self.briefing)
        self.briefing_manifest_sha256 = info.get("briefing_manifest_sha256")
        self._apply_resume_info(info)

    def _open_server_session(self):
        """Adopt a server-issued session id when the server offers one."""
        try:
            record = self.client.create_session(
                self.project_id,
                briefing_manifest_sha256=self.briefing_manifest_sha256)
        except TymelineError:
            return  # unreachable or pre- server: keep the local id
        session_id = record.get("session_id") if isinstance(record, dict) \
            else None
        if session_id:
            self.session_id = session_id
            self.server_session = record
            self.server_issued = True

    def _emit_boundary(self, kind, exc_type=None):
        if kind == "start":
            return self._track(self.client.record_event(
                self.project_id, "Session started",
                {"Action": "Agent session started.",
                 "Reason": "Automatic capture: session_start hook.",
                 "Execution": f"Session {self.session_id} opened by {self.client.agent_id}.",
                 "Outcome": "Session active.",
                 "Decisions": "None",
                 "Outstanding actions": "None",
                 "Next agent instructions": "Continue the current task."},
                status="started", session_id=self.session_id))
        outstanding = "; ".join(self._tracker.outstanding) \
            if self._tracker.outstanding else "None"
        return self._track(self.client.record_event(
            self.project_id, "Session ended",
            {"Action": "Agent session ended; handover recorded.",
             "Reason": "Automatic capture: session_end hook.",
             "Execution": "Session closed; handover package requested.",
             "Outcome": "Failed with exception." if exc_type else "Session completed.",
             "Decisions": "None",
             "Outstanding actions": outstanding,
             "Next agent instructions": self._next_instructions(exc_type)},
            status="failed" if exc_type else "completed",
            session_id=self.session_id))

    # -- heartbeat ---------------------------------------------------------------
    def _heartbeat_loop(self):
        while not self._heartbeat_stop.wait(self.heartbeat_interval):
            try:
                self.client.heartbeat(self.session_id)
                self.heartbeat_count += 1
            except Exception as error:  # recorded, never raised
                self.heartbeat_errors.append(error)

    def _start_heartbeat(self):
        if not self.server_issued or self.heartbeat_interval <= 0:
            return
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name=f"tymeline-heartbeat-{self.session_id}",
            daemon=True)
        self._heartbeat_thread.start()

    def _stop_heartbeat(self):
        self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._heartbeat_thread = None

    def heartbeat_now(self):
        """Send one heartbeat immediately; returns the session object."""
        record = self.client.heartbeat(self.session_id)
        self.heartbeat_count += 1
        if isinstance(record, dict):
            self.server_session = record
        return record

    # -- handover ------------------------------------------------------------------
    def _next_instructions(self, exc_type=None):
        if self._next_agent_instructions:
            return self._next_agent_instructions
        if exc_type is not None:
            return (f"The previous session ended with an exception "
                    f"({exc_type.__name__}); review its records and "
                    "continue the outstanding work.")
        if self._tracker.outstanding:
            return ("Continue outstanding work: "
                    + "; ".join(self._tracker.outstanding))
        return "Read PROJECT_STATE.md and continue outstanding actions."

    def handover_payload(self, exc_type=None):
        """The structured handover payload tracked so far."""
        if exc_type is not None:
            HandoverTracker.add(
                self._tracker.blockers,
                f"Session ended with exception: {exc_type.__name__}")
        return self._tracker.payload(self._next_instructions(exc_type))

    def handover(self, payload=None):
        """Record the structured handover now (explicit form of the
        clean-exit handover). Raises
        :class:`TymelineHandoverValidationError` on an incomplete
        payload; network failures spool and return the receipt."""
        body = payload if payload is not None else self.handover_payload()
        if self.server_issued:
            result = self.client.create_structured_handover(
                self.session_id, payload=body, project_id=self.project_id)
        else:
            result = self.client.create_handover(
                self.project_id, self.session_id, structured=body)
        self._track(result)
        if isinstance(result, dict) and not result.get("spooled"):
            self.handover_result = result
            if isinstance(result.get("session"), dict):
                self.server_session = result["session"]
        return result

    def _close_with_handover(self, exc_type):
        try:
            result = self.handover(self.handover_payload(exc_type))
        except TymelineError as error:
            # Validation (or other) failure: surface it, fall back to a
            # plain end so the session never dangles.
            self.handover_error = error
            self._plain_end()
            return
        if isinstance(result, dict) and result.get("spooled"):
            self.handover_result = result

    def _plain_end(self):
        if self.server_issued:
            try:
                self.server_session = self.client.end_session(self.session_id)
            except TymelineError as error:
                self.end_session_error = error
        else:
            # Local session: the plain end is the legacy derived
            # handover (the server adopts the session at its boundary).
            try:
                self._track(self.client.create_handover(
                    self.project_id, self.session_id))
            except TymelineError as error:
                self.end_session_error = error

    # -- context manager -------------------------------------------------------------
    def __enter__(self):
        if self._entered:
            return self
        self._entered = True
        if self.fetch_briefing:
            self._fetch_briefing()
        self._open_server_session()
        if self.server_issued:
            # Server boundaries are canonical : emit none.
            self._start_heartbeat()
        else:
            self._emit_boundary("start")
        if self.resume_requested and self.resume_info is None \
                and self.briefing is not None:
            self._apply_resume_info(build_resume_info(self.briefing))
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._exited:
            return False
        self._exited = True
        self._stop_heartbeat()
        if self.server_issued:
            if self.handover_on_exit:
                self._close_with_handover(exc_type)
            else:
                self._plain_end()
        else:
            self._emit_boundary("end", exc_type)
            if self.handover_on_exit:
                self._close_with_handover(exc_type)
        return False

    # -- resume + replay ---------------------------------------------------------------
    def resume(self):
        """Fetch the project's continuity resume view and make the
        inherited outstanding work available on this session."""
        return self._apply_resume_info(self.client.resume(self.project_id))

    def flush_spool(self):
        """Replay the client's spool and adopt the outcome: canonical
        boundary ids for this session and any correction-superseding
        handover are recorded on the session."""
        summary = self.client.flush_spool(
            supersede_corrections=self.supersede_corrections)
        for item in summary.get("results", []):
            if item.get("session_id") != self.session_id:
                continue
            if item.get("canonical_tymeline_id"):
                boundary = "start" if item.get("boundary_adopted") and \
                    not self.canonical_boundaries.get("start") else None
                # Boundary kind is reported via adopted_sessions; fall
                # back to ordering (first canonical id is the start).
                if boundary is None:
                    boundary = "start" if "start" not in self.canonical_boundaries \
                        else "end"
                self.canonical_boundaries[boundary] = \
                    item["canonical_tymeline_id"]
            if item.get("correction_id"):
                self.corrections.append(item["correction_id"])
        for adopted in summary.get("adopted_sessions", []):
            if adopted.get("session_id") == self.session_id \
                    and adopted.get("boundary"):
                self.canonical_boundaries[adopted["boundary"]] = \
                    adopted["tymeline_id"]
        for superseding in summary.get("superseding_handovers", []):
            if superseding.get("session_id") == self.session_id:
                self.superseding_handover = superseding
        return summary

    # -- hooks ---------------------------------------------------------------------
    def action_completed(self, title, sections, *, outstanding=None, **kw):
        status = kw.get("status", "completed")
        return self._track_write(
            self.client.record_event(self.project_id, title, sections,
                                     session_id=self.session_id, **kw),
            type_=kw.get("type_", "timeline_event"), status=status,
            sections=sections, outstanding=outstanding)

    def decision_made(self, title, sections, **kw):
        return self._track_write(
            self.client.record_event(self.project_id, title, sections,
                                     type_="decision",
                                     session_id=self.session_id, **kw),
            type_="decision", status=kw.get("status", "completed"),
            sections=sections)

    def task_state_change(self, title, sections, *, status, outstanding=None, **kw):
        return self._track_write(
            self.client.record_event(self.project_id, title, sections,
                                     type_="task", status=status,
                                     session_id=self.session_id, **kw),
            type_="task", status=status, sections=sections,
            outstanding=outstanding)

    def remember_global(self, title, sections, **kw):
        return self._track(self.client.remember_global(
            self.project_id, title, sections, session_id=self.session_id, **kw))

    # -- explicit handover notes -------------------------------------------------------
    def _note_text(self, text):
        try:
            return prepare_note_text(text, self.client.exclude_patterns, "note")
        except CaptureFiltered:
            self.filtered_notes += 1
            return None

    def note_outstanding(self, text):
        """Add an outstanding item to the exit handover."""
        cleaned = self._note_text(text)
        if cleaned:
            HandoverTracker.add(self._tracker.outstanding, cleaned)

    def note_blocker(self, text):
        """Add a blocker to the exit handover."""
        cleaned = self._note_text(text)
        if cleaned:
            HandoverTracker.add(self._tracker.blockers, cleaned)

    def note_failed_approach(self, text):
        """Add a failed approach to the exit handover."""
        cleaned = self._note_text(text)
        if cleaned:
            HandoverTracker.add(self._tracker.failed_approaches, cleaned)

    def note_completed(self, tymeline_id):
        """Mark an existing record as completed by this session."""
        HandoverTracker.add(self._tracker.completed, str(tymeline_id))
        self._tracker.in_progress.pop(str(tymeline_id), None)

    def note_decision(self, tymeline_id):
        """Reference an existing decision in the exit handover."""
        HandoverTracker.add(self._tracker.decisions, str(tymeline_id))

    def note_in_progress(self, task_id, status="started"):
        """Mark a task as in progress in the exit handover."""
        self._tracker.in_progress[str(task_id)] = status

    def set_next_agent_instructions(self, text):
        """Set the next-agent instructions for the exit handover."""
        cleaned = self._note_text(text)
        if cleaned:
            self._next_agent_instructions = cleaned
