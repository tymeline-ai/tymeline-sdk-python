"""Built-in vault sync client: reconcile a local vault directory with
the user's own Tymeline server (hub) via manifest-diff.

Only Projects/ and Global_Memory/ travel. Divergent versions are
preserved as conflict copies; nothing is deleted except explicit
erase tombstones. The API key is sent as a header only and is never
logged or included in errors. If the hub is unreachable the local
vault is the queue: sync_vault returns {"status": "queued", ...}
and a later call reconciles everything.
"""
import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .errors import TymelineError, TymelineNetworkError

SYNC_PREFIXES = ("Projects/", "Global_Memory/")
DERIVED_FILES = ("PROJECT_STATE.md", "PROJECT_INDEX.md")


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _local_manifest(root):
    """Manifest view of a local vault: prefer manifest.json + journal
    merge semantics via file scan with manifest updated_at values."""
    root = Path(root)
    recorded = {}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            recorded = {f["path"]: f for f in manifest.get("files", [])}
            tombstones = {t["path"]: t for t in manifest.get("tombstones", [])}
        except (OSError, json.JSONDecodeError):
            tombstones = {}
    else:
        tombstones = {}
    journal = root / "manifest.journal.jsonl"
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("deleted"):
                recorded.pop(entry["path"], None)
                tombstones[entry["path"]] = {"path": entry["path"],
                                             "deleted_at": entry["deleted_at"]}
            else:
                recorded[entry["path"]] = entry
                tombstones.pop(entry["path"], None)
    files = {}
    for prefix in SYNC_PREFIXES:
        base = root / prefix.rstrip("/")
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name.startswith(".tmp-") \
                    or path.name in DERIVED_FILES:
                continue
            rel = path.relative_to(root).as_posix()
            data = path.read_bytes()
            entry = dict(recorded.get(rel) or {})
            entry.update({"path": rel, "sha256": _sha(data),
                          "bytes": len(data)})
            entry.setdefault("updated_at", _now())
            files[rel] = entry
    return {"files": files,
            "tombstones": {p: t for p, t in tombstones.items()
                           if p.startswith(SYNC_PREFIXES)}}


class VaultSync:
    def __init__(self, vault_path, server_url, api_key=None, *,
                 http_client=None, timeout=30):
        self.root = Path(vault_path)
        self.base = server_url.rstrip("/")
        self._api_key = api_key
        if http_client is not None:
            self._client = http_client
        else:
            from .client import make_http_client
            self._client = make_http_client(self.base, timeout)

    def _request(self, method, path, **kw):
        headers = dict(kw.pop("headers", {}))
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        try:
            resp = self._client.request(method, path, headers=headers, **kw)
        except httpx.TransportError as exc:
            raise TymelineNetworkError(f"sync server unreachable: {exc}") from None
        if resp.status_code >= 400:
            try:
                message = resp.json().get("message", "")
            except Exception:
                message = ""
            raise TymelineError(
                f"sync server returned {resp.status_code}: {message}".strip())
        return resp.json()

    def _remote_manifest(self):
        manifest = self._request("GET", "/v1/sync/manifest")
        return {"files": {f["path"]: f for f in manifest["files"]},
                "tombstones": {t["path"]: t
                               for t in manifest.get("tombstones", [])}}

    def _download(self, path):
        result = self._request("GET", "/v1/sync/file", params={"path": path})
        data = base64.b64decode(result["content_b64"])
        if _sha(data) != result["sha256"]:
            raise TymelineError(f"hash mismatch downloading {path}")
        return data

    def _upload(self, path, data):
        return self._request("PUT", "/v1/sync/file", json={
            "path": path, "sha256": _sha(data),
            "content_b64": base64.b64encode(data).decode()})

    def _write_local(self, path, data):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(".tmp-" + target.name)
        tmp.write_bytes(data)
        os.replace(tmp, target)

    def _conflict_copy_local(self, path):
        stamp = _now().replace(":", "").replace("-", "")
        conflict = f"{path}.conflict-{stamp}-sync.md"
        self._write_local(conflict, (self.root / path).read_bytes())
        return conflict

    def sync(self):
        copied, conflicts, deleted = [], [], []
        try:
            for _round in range(3):
                local = _local_manifest(self.root)
                remote = self._remote_manifest()
                changed = False
                paths = sorted(set(local["files"]) | set(remote["files"])
                               | set(local["tombstones"])
                               | set(remote["tombstones"]))
                for path in paths:
                    loc, rem = local["files"].get(path), remote["files"].get(path)
                    tombs = [t["deleted_at"] for t in
                             (local["tombstones"].get(path),
                              remote["tombstones"].get(path)) if t]
                    entries = [e["updated_at"] for e in (loc, rem) if e]
                    if tombs and (not entries or max(tombs) >= max(entries)):
                        if loc:
                            (self.root / path).unlink(missing_ok=True)
                            deleted.append(path)
                            changed = True
                        if rem:
                            self._request("DELETE", "/v1/sync/file",
                                          params={"path": path})
                            deleted.append(path)
                            changed = True
                        continue
                    if loc and rem and loc["sha256"] == rem["sha256"]:
                        continue
                    if loc and (not rem or loc["updated_at"] >= rem["updated_at"]):
                        if rem:
                            # Preserve the hub's losing version beside it.
                            stamp = _now().replace(":", "").replace("-", "")
                            conflict = f"{path}.conflict-{stamp}-sync.md"
                            self._upload(conflict, self._download(path))
                            conflicts.append(conflict)
                        self._upload(path, (self.root / path).read_bytes())
                    else:
                        if loc:
                            conflicts.append(self._conflict_copy_local(path))
                        self._write_local(path, self._download(path))
                    copied.append(path)
                    changed = True
                if not changed:
                    break
            self._request("POST", "/v1/sync/complete", json={
                "copied": copied, "conflicts": conflicts, "deleted": deleted})
        except TymelineNetworkError as exc:
            return {"status": "queued", "server": self.base,
                    "reason": str(exc), "pending": True}
        return {"status": "synced", "server": self.base, "copied": copied,
                "conflicts": conflicts, "deleted": deleted}


def sync_vault(vault_path, server_url, api_key=None, **kw):
    """Reconcile a local vault directory with your own Tymeline server."""
    return VaultSync(vault_path, server_url, api_key=api_key, **kw).sync()
