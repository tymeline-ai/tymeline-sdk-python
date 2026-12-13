"""Helper for the kill -9 durability test: spool three writes against a
dead server, announce readiness, then sleep until killed."""
import os
import sys
import time

for _var in list(os.environ):
    if _var.lower().endswith("_proxy"):
        del os.environ[_var]

from tymeline_sdk import TymelineClient

SECTIONS = {"Action": "Work done while the server was down.",
             "Reason": "Kill -9 durability check.",
             "Execution": "Spooled locally.",
             "Outcome": "Pending replay.",
             "Decisions": "None",
             "Outstanding actions": "Replay on reconnect.",
             "Next agent instructions": "Flush the spool."}


def main():
    spool_path, agent_id = sys.argv[1], sys.argv[2]
    client = TymelineClient(
        "unused-key", agent_id, base_url="http://127.0.0.1:9",
        spool_path=spool_path, timeout=2.0, max_retries=0,
        sleep=lambda delay: None)
    for i in (1, 2, 3):
        result = client.remember("demo", "timeline_event", SECTIONS,
                                 title=f"Killed write {i}")
        assert result.get("spooled"), result
    print("READY", flush=True)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
