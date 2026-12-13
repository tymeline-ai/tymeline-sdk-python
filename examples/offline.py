"""Offline behaviour: writes spool while the server is down and replay
on reconnect.

Run with the server stopped to see spooling, then start the server and
run again to flush. Optionally set TYMELINE_SPOOL_KEY (base64 or hex
32-byte key) to encrypt the spool at rest.
"""
import os

from tymeline_sdk import TymelineClient

SECTIONS = {
    "Action": "Worked while offline.",
    "Reason": "The server was unreachable.",
    "Execution": "The SDK spooled the write locally.",
    "Outcome": "No memory lost.",
    "Decisions": "None",
    "Outstanding actions": "Flush the spool on reconnect.",
    "Next agent instructions": "Check the replayed timeline.",
}


def main():
    client = TymelineClient(
        api_key=os.environ.get("TYMELINE_API_KEY", "unused-while-offline"),
        agent_id=os.environ.get("TYMELINE_AGENT_ID", "my-agent"),
        base_url=os.environ.get("TYMELINE_BASE_URL", "http://127.0.0.1:8765"),
        spool_path=os.environ.get("TYMELINE_SPOOL_PATH", "tymeline-spool.jsonl"))

    result = client.remember("demo", "timeline_event", SECTIONS,
                             title="Offline note")
    if result.get("spooled"):
        print("server unreachable; spooled as", result["spool_id"])
    else:
        print("recorded directly:", result["tymeline_id"])

    print("pending spool entries:", client.pending_spool_count())
    summary = client.flush_spool()
    print("flush:", summary["replayed"], "replayed,",
          summary["dead_lettered"], "dead-lettered,",
          summary["remaining"], "remaining")


if __name__ == "__main__":
    main()
