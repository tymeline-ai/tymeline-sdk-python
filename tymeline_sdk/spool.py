"""Durable offline spool for Tymeline writes.

The spool is an append-only JSON Lines file. Each entry is
``{spool_id, seq, enqueued_at, kind, payload, idempotency_key}`` with a
monotonic ``seq`` defining replay order. Every append is flushed and
fsynced before returning, so a spooled write survives ``SIGKILL`` and
power loss (subject to the storage stack honouring fsync).

Acknowledgements live in ``<path>.ack.jsonl``; permanently rejected
entries are moved to ``<path>.dead.jsonl``. ``pending()`` is the spool
entries minus the acked ids, in ``seq`` order. ``compact()`` rewrites
the spool with pending entries only via temp file + fsync + rename +
directory fsync, then truncates the ack file; every step is safe under
kill.

Files are created with mode 0600. When ``TYMELINE_SPOOL_KEY`` is set
(base64 or hex encoding of a 32-byte key) entries are encrypted with
AES-GCM (``cryptography`` package) and stored as
``{"enc": 1, "nonce": ..., "ct": ...}`` lines. A set-but-invalid key, or
a missing ``cryptography`` install, raises :class:`SpoolError` — the
spool fails closed rather than writing plaintext. Plaintext and
encrypted lines may be mixed in one file (for example after enabling
encryption on an existing spool).
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None


def _lock_exclusive(fd) -> None:
    """Take the inter-process spool lock (released when fd closes).

    POSIX: flock. Windows: msvcrt byte-range lock on byte 0 —
    mandatory locking, so it also excludes other processes' reads of
    that byte; LK_LOCK retries internally, and we loop for longer
    contention. Without either (exotic platform), the in-process
    thread lock is the only guard."""
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX)
    elif msvcrt is not None:  # pragma: no cover - Windows only
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                return
            except OSError:
                time.sleep(0.05)

SPOOL_KINDS = ("event", "promotion", "handover", "remember_global")


class SpoolError(Exception):
    """The spool cannot be used safely (bad key, missing crypto, IO failure)."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_key():
    raw = os.environ.get("TYMELINE_SPOOL_KEY")
    if raw is None or raw == "":
        return None
    raw = raw.strip()
    key = None
    # Hex form: exactly 64 hex characters.
    if len(raw) == 64:
        try:
            key = bytes.fromhex(raw)
        except ValueError:
            key = None
    if key is None:
        candidate = raw
        # Accept base64 with or without padding, standard or URL-safe.
        padded = candidate + "=" * (-len(candidate) % 4)
        decoders = (lambda s: base64.b64decode(s, validate=False),
                    lambda s: base64.b64decode(s, altchars=b"-_", validate=False))
        for decoder in decoders:
            try:
                decoded = decoder(padded)
            except (binascii.Error, ValueError, TypeError):
                continue
            if len(decoded) == 32:
                key = decoded
                break
    if key is None or len(key) != 32:
        raise SpoolError(
            "TYMELINE_SPOOL_KEY is set but is not a 32-byte key "
            "(expected base64 or hex); refusing to spool in plaintext")
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise SpoolError(
            "TYMELINE_SPOOL_KEY is set but the 'cryptography' package is "
            "not installed; install tymeline-sdk[crypto]") from exc
    return AESGCM(key)


def _fsync_dir(dirpath: Path) -> None:
    try:
        fd = os.open(str(dirpath), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class Spool:
    """Append-only durable queue of pending writes at ``path``."""

    def __init__(self, path):
        self.path = Path(path)
        self.ack_path = Path(str(path) + ".ack.jsonl")
        self.dead_path = Path(str(path) + ".dead.jsonl")
        self.lock_path = Path(str(path) + ".lock")
        self._lock = threading.Lock()
        self._aesgcm = _load_key()  # raises SpoolError when misconfigured

    # -- low-level file handling -------------------------------------------
    def _ensure_parent(self):
        parent = self.path.parent
        if str(parent) and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _file_lock(self):
        """Inter-process lock on a stable lockfile (flock on POSIX,
        msvcrt byte lock on Windows), held across append and compact
        critical sections. Locking the spool file itself is not
        enough: compact replaces the spool inode, so the lock lives
        on ``<spool>.lock``, which is never replaced. Released by
        closing the fd, including on process death."""
        self._ensure_parent()
        fd = os.open(str(self.lock_path),
                     os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        try:
            _lock_exclusive(fd)
            yield
        finally:
            os.close(fd)

    def _open_append(self, target: Path):
        self._ensure_parent()
        fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND
                     | getattr(os, "O_BINARY", 0), 0o600)
        try:
            os.chmod(str(target), 0o600)
        except OSError:
            pass
        return os.fdopen(fd, "a", encoding="utf-8", newline="\n")

    def _append_line(self, target: Path, line: str) -> None:
        with self._open_append(target) as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _encode_entry(self, entry: dict) -> str:
        raw = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        if self._aesgcm is None:
            return raw
        nonce = os.urandom(12)
        ct = self._aesgcm.encrypt(nonce, raw.encode("utf-8"), None)
        return json.dumps(
            {"enc": 1,
             "nonce": base64.b64encode(nonce).decode("ascii"),
             "ct": base64.b64encode(ct).decode("ascii")},
            separators=(",", ":"))

    def _decode_line(self, line: str):
        """Decode one spool line to an entry dict, or None for a torn line."""
        line = line.strip()
        if not line:
            return None
        try:
            parsed = json.loads(line)
        except ValueError:
            return None  # torn tail write from a killed process; skip it
        if not isinstance(parsed, dict):
            return None
        if parsed.get("enc") == 1:
            if self._aesgcm is None:
                raise SpoolError(
                    "spool contains encrypted entries but TYMELINE_SPOOL_KEY "
                    "is not set; refusing to guess")
            try:
                nonce = base64.b64decode(parsed["nonce"])
                ct = base64.b64decode(parsed["ct"])
                raw = self._aesgcm.decrypt(nonce, ct, None)
                return json.loads(raw.decode("utf-8"))
            except SpoolError:
                raise
            except Exception as exc:
                raise SpoolError(f"cannot decrypt spool entry: {exc}") from exc
        return parsed

    def _read_entries(self):
        if not self.path.exists():
            return []
        entries = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                entry = self._decode_line(line)
                if entry is not None and "spool_id" in entry:
                    entries.append(entry)
        entries.sort(key=lambda e: e.get("seq", 0))
        return entries

    def _read_acked_ids(self):
        acked = set()
        if not self.ack_path.exists():
            return acked
        with open(self.ack_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get("spool_id"):
                    acked.add(rec["spool_id"])
        return acked

    def acked_results(self):
        """Map of spool_id → server result id for acked entries.

        Used at replay time to resolve handover payload references to
        writes that were spooled before their server ids existed
        ( structured handovers built offline)."""
        results = {}
        if not self.ack_path.exists():
            return results
        with open(self.ack_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get("spool_id") \
                        and rec.get("result_id"):
                    results[rec["spool_id"]] = rec["result_id"]
        return results

    # -- public API ----------------------------------------------------------
    def append(self, kind: str, payload: dict, idempotency_key=None) -> dict:
        """Durably append a write. Returns the stored entry."""
        if kind not in SPOOL_KINDS:
            raise SpoolError(f"unknown spool kind: {kind}")
        with self._lock, self._file_lock():
            self._ensure_parent()
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT
                         | getattr(os, "O_BINARY", 0), 0o600)
            try:
                try:
                    os.chmod(str(self.path), 0o600)
                except OSError:
                    pass
                fh = os.fdopen(fd, "r+", encoding="utf-8", newline="\n")
                fd = None
                try:
                    max_seq = 0
                    fh.seek(0)
                    for line in fh:
                        entry = self._decode_line(line)
                        if entry is not None:
                            try:
                                max_seq = max(max_seq, int(entry.get("seq", 0)))
                            except (TypeError, ValueError):
                                pass
                    entry = {
                        "spool_id": uuid.uuid4().hex,
                        "seq": max_seq + 1,
                        "enqueued_at": _utc_now_iso(),
                        "kind": kind,
                        "payload": payload,
                        "idempotency_key": idempotency_key,
                    }
                    fh.seek(0, os.SEEK_END)
                    fh.write(self._encode_entry(entry) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                    return entry
                finally:
                    fh.close()
            finally:
                if fd is not None:
                    os.close(fd)

    def pending(self):
        """Unacked entries in replay (seq) order."""
        with self._lock:
            acked = self._read_acked_ids()
            return [e for e in self._read_entries() if e["spool_id"] not in acked]

    def pending_count(self) -> int:
        return len(self.pending())

    def ack(self, spool_id: str, result_id=None) -> None:
        """Record that an entry was replayed successfully (fsynced)."""
        with self._lock:
            rec = {"spool_id": spool_id, "result_id": result_id,
                   "acked_at": _utc_now_iso()}
            self._append_line(self.ack_path,
                              json.dumps(rec, separators=(",", ":")))

    def dead_letter(self, entry: dict, error: dict) -> None:
        """Move an entry to the dead-letter file, then ack it."""
        with self._lock:
            rec = {"entry": entry, "error": error, "dead_at": _utc_now_iso()}
            self._append_line(self.dead_path, self._encode_entry(rec))
        self.ack(entry["spool_id"])

    def compact(self) -> None:
        """Rewrite the spool with pending entries only; truncate acks.

        Kill-safe: the replacement is written to a temp file, fsynced,
        renamed over the spool, and the directory is fsynced before the
        ack file is truncated. A kill between rename and truncate leaves
        harmless acks for ids that no longer exist.
        """
        with self._lock, self._file_lock():
            acked = self._read_acked_ids()
            pending = [e for e in self._read_entries()
                       if e["spool_id"] not in acked]
            self._ensure_parent()
            tmp = Path(str(self.path) + f".tmp-{os.getpid()}")
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                         | getattr(os, "O_BINARY", 0), 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                    for entry in pending:
                        fh.write(self._encode_entry(entry) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(str(tmp), str(self.path))
                _fsync_dir(self.path.parent)
            except BaseException:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            # Truncate the ack file now that acked entries are gone.
            fd = os.open(str(self.ack_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                         | getattr(os, "O_BINARY", 0), 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                    fh.flush()
                    os.fsync(fh.fileno())
                try:
                    os.chmod(str(self.ack_path), 0o600)
                except OSError:
                    pass
            except BaseException:
                pass
            _fsync_dir(self.path.parent)
