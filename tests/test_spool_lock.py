"""Inter-process spool locking (Windows round: msvcrt/flock lockfile).

Two processes appending concurrently must mint unique, gapless seq
numbers — the lockfile serialises the rescan+append critical section
on every platform."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from tymeline_sdk.spool import Spool

SDK_ROOT = Path(__file__).resolve().parents[1]

WRITER = textwrap.dedent("""
    import sys
    from tymeline_sdk.spool import Spool
    spool = Spool(sys.argv[1])
    for i in range(20):
        spool.append("event", {"n": i}, idempotency_key=f"{sys.argv[2]}-{i}")
""")


def test_concurrent_processes_mint_unique_seqs(tmp_path):
    path = tmp_path / "spool.jsonl"
    env = dict(os.environ, PYTHONPATH=str(SDK_ROOT))
    procs = [
        subprocess.Popen([sys.executable, "-c", WRITER, str(path), tag],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        for tag in ("a", "b")
    ]
    for p in procs:
        _, err = p.communicate(timeout=120)
        assert p.returncode == 0, err.decode("utf-8", "replace")
    entries = Spool(path).pending()
    assert len(entries) == 40
    assert sorted(e["seq"] for e in entries) == list(range(1, 41))
    assert len({e["spool_id"] for e in entries}) == 40
