"""OS-keychain storage tests: mock keyring, no real keychain/key."""
import warnings

import pytest

from tymeline_sdk.keystore import (InMemoryKeyStore, KeyringKeyStore,
                                   default_key_store, delete_openrouter_key,
                                   load_openrouter_key, store_openrouter_key)

FAKE_KEY = "sk-or-testonly-not-a-real-key"


class FakeKeyring:
    def __init__(self):
        self.data = {}
        self.calls = []

    def set_password(self, service, account, secret):
        self.calls.append(("set", service, account))
        self.data[(service, account)] = secret

    def get_password(self, service, account):
        return self.data.get((service, account))

    def delete_password(self, service, account):
        if (service, account) not in self.data:
            raise RuntimeError("not found")
        del self.data[(service, account)]


def test_keyring_store_load_delete():
    fake = FakeKeyring()
    store = KeyringKeyStore(fake)
    assert store_openrouter_key(FAKE_KEY, store=store) == "os-keychain"
    assert fake.calls == [("set", "tymeline", "openrouter")]
    assert load_openrouter_key(store=store) == FAKE_KEY
    assert FAKE_KEY not in repr(store)
    assert delete_openrouter_key(store=store) is True
    assert load_openrouter_key(store=store) is None
    assert delete_openrouter_key(store=store) is False


def test_inmemory_fallback_warns_and_redacts():
    store = InMemoryKeyStore()
    with pytest.warns(UserWarning, match="process memory only"):
        backend = store_openrouter_key(FAKE_KEY, store=store)
    assert backend.startswith("in-memory")
    assert load_openrouter_key(store=store) == FAKE_KEY
    assert FAKE_KEY not in repr(store)
    # warns once only
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store_openrouter_key(FAKE_KEY, store=store)
    assert delete_openrouter_key(store=store) is True


def test_default_store_falls_back_without_keyring(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_keyring(name, *a, **k):
        if name == "keyring":
            raise ImportError("no keyring")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_keyring)
    assert isinstance(default_key_store(), InMemoryKeyStore)


def test_empty_key_rejected():
    with pytest.raises(ValueError):
        store_openrouter_key("  ", store=InMemoryKeyStore(warn=False))
