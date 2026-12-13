"""SDK vault sync against a real hub app (TestClient transport)."""
import pytest

try:
    from fastapi.testclient import TestClient

    from tymeline.api import create_app
    from tymeline.vault import Vault
except ImportError:  # server package not installed (standalone SDK repo)
    pytest.skip('requires the Tymeline server package', allow_module_level=True)
from tymeline_sdk import sync_vault

SECTIONS = {"Action": "SDK sync record.", "Reason": "Test.",
            "Execution": "Wrote.", "Outcome": "Recorded.",
            "Decisions": "None", "Outstanding actions": "None",
            "Next agent instructions": "Continue."}


def test_sdk_sync_vault_round_trip_and_offline_queue(tmp_path):
    hub = Vault.init(tmp_path / "hub")
    hub.create_project("demo")
    key = hub.register_agent("syncer", scopes=("read", "write"))
    local = Vault.init(tmp_path / "local")
    local.create_project("demo")
    ack = local.write_event("demo", "agent-1", SECTIONS, title="Event",
                            idempotency_key="sdk-sync-1")

    dead = sync_vault(tmp_path / "local", "http://127.0.0.1:9", api_key=key,
                      timeout=2)
    assert dead["status"] == "queued" and dead["pending"]
    assert key not in str(dead)

    client = TestClient(create_app(tmp_path / "hub"))
    result = sync_vault(tmp_path / "local", "http://hub.test", api_key=key,
                        http_client=client)
    assert result["status"] == "synced"
    assert (hub.root / ack["path"]).exists()

    again = sync_vault(tmp_path / "local", "http://hub.test", api_key=key,
                       http_client=client)
    assert again["copied"] == [] and again["conflicts"] == []
