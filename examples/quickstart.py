"""Quickstart: remember, search and run a captured session.

Start a server first (``tymeline serve``) and set TYMELINE_API_KEY and
TYMELINE_AGENT_ID, then run:  python examples/quickstart.py
"""
import os

from tymeline_sdk import TymelineClient

SECTIONS = {
    "Action": "Implemented the parser.",
    "Reason": "Needed for launch.",
    "Execution": "Wrote the recursive-descent parser.",
    "Outcome": "All parser tests pass.",
    "Decisions": "Recursive descent over table-driven.",
    "Outstanding actions": "Benchmark large inputs.",
    "Next agent instructions": "Run the benchmark suite.",
}


def main():
    client = TymelineClient(
        api_key=os.environ["TYMELINE_API_KEY"],
        agent_id=os.environ.get("TYMELINE_AGENT_ID", "my-agent"),
        base_url=os.environ.get("TYMELINE_BASE_URL", "http://127.0.0.1:8765"))

    print("health:", client.health())

    with client.session("demo") as session:
        ack = session.action_completed("Parser implemented", SECTIONS,
                                       outstanding="Benchmark large inputs")
        session.decision_made("Use recursive descent", SECTIONS)
    print("recorded:", ack["tymeline_id"])

    found = client.search_memory("parser", project_id="demo")
    print("search results:", [r["tymeline_id"] for r in found["results"]])

    state = client.get_project_state("demo")
    print("project state stale:", state["stale"])
    print("verify:", client.verify()["ok"])


if __name__ == "__main__":
    main()
