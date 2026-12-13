"""Session continuity helpers (the continuity contract), shared by the sync and async
clients and their sessions: structured-handover payload preparation,
spool-reference resolution, correction-supersede derivation, the resume
view, and the per-session work tracker."""
from __future__ import annotations

import re

from .errors import CaptureFiltered
from .redaction import redact_secrets

SPOOL_REF_PREFIX = "SPOOLREF:"


def _excluded(text, exclusions):
    for pattern in exclusions or []:
        if hasattr(pattern, "search"):
            if pattern.search(text):
                return True
        elif re.search(pattern, text):
            return True
    return False


def prepare_note_text(text, exclusions, what="content"):
    """Exclusion-check then redact a note string (raises CaptureFiltered)."""
    text = "" if text is None else str(text)
    if _excluded(text, exclusions):
        raise CaptureFiltered(f"{what} excluded by capture filter")
    return redact_secrets(text)


def spool_ref(spool_id):
    """Placeholder for a spooled write inside a handover payload built
    before the server assigned the record id. Resolved at replay."""
    return f"{SPOOL_REF_PREFIX}{spool_id}"


def is_spool_ref(value):
    return isinstance(value, str) and value.startswith(SPOOL_REF_PREFIX)


def briefing_manifest_sha256(briefing):
    """The manifest hash a briefing was derived from, for recording on
    the session that starts from it (``generated_from``)."""
    if not isinstance(briefing, dict):
        return None
    return briefing.get("generated_from") or briefing.get("manifest_sha256")


def _clean_text_list(values, exclusions):
    cleaned = []
    for value in values or []:
        if is_spool_ref(value):
            cleaned.append(value)
            continue
        text = "" if value is None else str(value)
        if _excluded(text, exclusions):
            continue  # excluded items drop out of the handover entirely
        cleaned.append(redact_secrets(text))
    return cleaned


def prepare_handover_body(payload, exclusions):
    """Filter a structured handover payload before it leaves the process.

    Secret-shaped strings are redacted from every text field; list items
    matching an exclusion pattern are dropped. Record ids (and spool
    references) pass through untouched. Keys whose value is ``None``
    are omitted so the server reports them as missing fields."""
    payload = payload or {}
    body = {}
    for field in ("completed", "decisions"):
        if payload.get(field) is not None:
            body[field] = [v if is_spool_ref(v) else str(v)
                           for v in payload[field]]
    if payload.get("in_progress") is not None:
        entries = []
        for entry in payload["in_progress"]:
            if isinstance(entry, dict):
                entries.append({"task_id": str(entry.get("task_id", "")),
                                "status": entry.get("status")})
        body["in_progress"] = entries
    for field in ("blockers", "outstanding", "failed_approaches"):
        if payload.get(field) is not None:
            body[field] = _clean_text_list(payload[field], exclusions)
    nxt = payload.get("next_agent_instructions")
    if nxt is not None:
        body["next_agent_instructions"] = redact_secrets(str(nxt))
    return body


def build_handover_body(payload=None, exclusions=(), **fields):
    """Assemble a structured handover body from a payload dict or
    keyword fields. Keyword lists default to ``[]``; an omitted
    ``next_agent_instructions`` stays omitted so the server's 422
    names it as missing."""
    if payload is not None:
        return prepare_handover_body(payload, exclusions)
    assembled = {}
    for field in ("completed", "in_progress", "decisions", "blockers",
                  "outstanding", "failed_approaches"):
        value = fields.get(field)
        assembled[field] = list(value) if value is not None else []
    if fields.get("next_agent_instructions") is not None:
        assembled["next_agent_instructions"] = fields["next_agent_instructions"]
    return prepare_handover_body(assembled, exclusions)


def resolve_handover_refs(body, acked_results):
    """Substitute spool references with replayed server ids.

    Returns ``(resolved_body, unresolved_refs)``. References whose
    writes have not landed (still pending or dead-lettered) are dropped
    from the payload rather than sent as unknown ids."""
    resolved = dict(body or {})
    unresolved = []

    def resolve_id(value):
        if is_spool_ref(value):
            spool_id = value[len(SPOOL_REF_PREFIX):]
            real = (acked_results or {}).get(spool_id)
            if real:
                return real
            unresolved.append(value)
            return None
        return value

    for field in ("completed", "decisions"):
        if field in resolved:
            resolved[field] = [r for r in (resolve_id(v) for v in resolved[field])
                               if r]
    if "in_progress" in resolved:
        entries = []
        for entry in resolved["in_progress"]:
            task_id = resolve_id(entry.get("task_id"))
            if task_id:
                entries.append({"task_id": task_id, "status": entry.get("status")})
        resolved["in_progress"] = entries
    return resolved, unresolved


def prune_unknown_ids(body, unknown_ids):
    """Drop ids the server rejected as unknown (422 repair at replay)."""
    unknown = set(unknown_ids or ())
    pruned = dict(body or {})
    for field in ("completed", "decisions"):
        if field in pruned:
            pruned[field] = [v for v in pruned[field] if v not in unknown]
    if "in_progress" in pruned:
        pruned["in_progress"] = [e for e in pruned["in_progress"]
                                 if e.get("task_id") not in unknown]
    return pruned


def replay_record_info(entry, response):
    """Summarise a replayed spool entry for handover derivation."""
    if not isinstance(response, dict):
        return None
    payload = entry.get("payload") or {}
    if entry.get("kind") == "remember_global":
        payload = payload.get("event") or {}
        response = response.get("event") or {}
    tymeline_id = response.get("tymeline_id")
    if not tymeline_id:
        return None
    sections = payload.get("sections") or {}
    return {"tymeline_id": tymeline_id, "type": payload.get("type"),
            "status": payload.get("status"),
            "session_id": payload.get("session_id"),
            "outstanding_text": sections.get("Outstanding actions", ""),
            "outcome": sections.get("Outcome", "")}


def _dedup(values):
    seen, out = set(), []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def merge_supersede_payload(partial, records, correction_ids=()):
    """Build the full handover that supersedes a partial after spool
    replay: the partial's derived content merged with the late records
    that landed. Deterministic; nothing is invented — the next-agent
    instructions state the reconciliation factually."""
    partial = partial or {}
    completed = list(partial.get("completed") or [])
    decisions = list(partial.get("decisions") or [])
    in_progress = {e["task_id"]: e["status"]
                   for e in (partial.get("in_progress") or [])
                   if isinstance(e, dict) and e.get("task_id")}
    blockers = list(partial.get("blockers") or [])
    outstanding = list(partial.get("outstanding") or [])
    failed = list(partial.get("failed_approaches") or [])
    for rec in records or []:
        rid, status = rec["tymeline_id"], rec.get("status")
        if rec.get("type") == "decision":
            decisions.append(rid)
        if rec.get("type") == "task":
            if status in ("completed", "verified"):
                in_progress.pop(rid, None)
                completed.append(rid)
            elif status in ("planned", "started", "blocked"):
                in_progress[rid] = status
        elif status in ("completed", "verified"):
            completed.append(rid)
        text = rec.get("outstanding_text") or ""
        if text and text != "None" and text not in outstanding:
            outstanding.append(text)
        if status in ("blocked", "failed"):
            blocker = text if text and text != "None" else \
                f"{rid}: {rec.get('outcome', '')}"
            if blocker not in blockers:
                blockers.append(blocker)
        if status == "failed":
            failed.append(f"{rid}: {rec.get('outcome', '')}")
    partial_id = partial.get("handover_id") or partial.get("id")
    corrections = ", ".join(correction_ids) if correction_ids else "none"
    nxt = (f"Supersedes partial handover {partial_id} after spool replay; "
           f"late records reconciled (corrections: {corrections}). "
           "Continue the outstanding work above.")
    return {"completed": _dedup(completed),
            "in_progress": [{"task_id": k, "status": v}
                            for k, v in in_progress.items()],
            "decisions": _dedup(decisions), "blockers": blockers,
            "outstanding": outstanding, "failed_approaches": failed,
            "next_agent_instructions": nxt}


def build_resume_info(briefing, latest_handover=None):
    """Derive the resume view from a briefing (and the full latest
    handover when fetched). Partial-handover content is labelled
    inferred: it was derived by the server, never confirmed by the
    departing agent."""
    briefing = briefing or {}
    continuity = briefing.get("continuity") or {}
    summary = continuity.get("latest_handover")
    latest = latest_handover or summary
    partial_warning = bool(latest and latest.get("partial"))
    if latest is not None:
        outstanding = list(latest.get("outstanding") or [])
        next_instructions = latest.get("next_agent_instructions") or ""
        blockers = list(latest.get("blockers") or [])
        in_progress = list(latest.get("in_progress") or [])
        completed = list(latest.get("completed") or [])
        decisions = list(latest.get("decisions") or [])
        failed = list(latest.get("failed_approaches") or [])
        corrections = list(latest.get("corrections") or [])
        if corrections and isinstance(corrections[0], dict):
            corrections = [c.get("id") for c in corrections]
    else:
        outstanding = [o.get("text") for o in
                       (briefing.get("outstanding_actions") or [])
                       if isinstance(o, dict) and o.get("text")]
        next_instructions = briefing.get("recommended_next_action") or ""
        blockers = [f"{b.get('tymeline_id')}: {b.get('outcome', '')}"
                    for b in (briefing.get("blockers") or [])
                    if isinstance(b, dict)]
        in_progress, completed, decisions, failed, corrections = [], [], [], [], []
    return {"briefing": briefing, "latest_handover": latest,
            "outstanding": outstanding,
            "outstanding_inferred": partial_warning,
            "next_agent_instructions": next_instructions,
            "partial_warning": partial_warning,
            "orphaned_sessions": list(continuity.get("orphaned_sessions") or []),
            "conflicts": list(continuity.get("conflicts")
                              or briefing.get("conflicts") or []),
            "active_sessions": list(continuity.get("active_sessions") or []),
            "blockers": blockers, "in_progress": in_progress,
            "completed": completed, "decisions": decisions,
            "failed_approaches": failed, "corrections": corrections,
            "briefing_manifest_sha256": briefing_manifest_sha256(briefing)}


def _meaningful(text):
    return bool(text) and str(text).strip() not in ("", "None")


class HandoverTracker:
    """Handover content tracked during a session.

    Record references are server ids when the write landed live, or
    ``SPOOLREF:<spool_id>`` placeholders when it spooled; placeholders
    resolve at replay (see :func:`resolve_handover_refs`)."""

    def __init__(self):
        self.completed = []
        self.in_progress = {}      # ref -> status, insertion ordered
        self.decisions = []
        self.blockers = []
        self.outstanding = []
        self.failed_approaches = []

    @staticmethod
    def add(values, value):
        if value and value not in values:
            values.append(value)

    def track_write(self, ack, *, type_, status, sections, outstanding=None):
        if not isinstance(ack, dict) or ack.get("filtered"):
            return
        ref = ack.get("tymeline_id") or (
            spool_ref(ack["spool_id"]) if ack.get("spooled") else None)
        if outstanding:
            self.add(self.outstanding, outstanding)
        section_out = (sections or {}).get("Outstanding actions", "")
        if _meaningful(section_out):
            self.add(self.outstanding, section_out)
        if ref is None:
            return
        if type_ == "decision":
            self.add(self.decisions, ref)
        if type_ == "task":
            if status in ("completed", "verified"):
                self.in_progress.pop(ref, None)
                self.add(self.completed, ref)
            elif status in ("planned", "started", "blocked"):
                self.in_progress[ref] = status
        elif status in ("completed", "verified"):
            self.add(self.completed, ref)
        if status in ("blocked", "failed"):
            outcome = (sections or {}).get("Outcome", "")
            blocker = section_out if _meaningful(section_out) else \
                f"{ref}: {outcome}"
            self.add(self.blockers, blocker)
        if status == "failed":
            self.add(self.failed_approaches,
                     f"{ref}: {(sections or {}).get('Outcome', '')}")

    def payload(self, next_agent_instructions):
        return {"completed": list(self.completed),
                "in_progress": [{"task_id": ref, "status": status}
                                for ref, status in self.in_progress.items()],
                "decisions": list(self.decisions),
                "blockers": list(self.blockers),
                "outstanding": list(self.outstanding),
                "failed_approaches": list(self.failed_approaches),
                "next_agent_instructions": next_agent_instructions}
