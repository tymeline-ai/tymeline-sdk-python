"""OS-keychain storage for SDK secrets (OpenRouter keys).

Residual-risk closure: persisting a connected OpenRouter key is no
longer solely the caller's problem. With the optional ``keyring``
extra installed (``pip install tymeline-sdk[keychain]``) the key goes
to the OS keychain (macOS Keychain, Windows Credential Manager,
Linux Secret Service). Without it — or if no usable backend exists —
storage falls back to process memory only, with a clear warning: the
key is never written to disk, Markdown, logs or reprs by this module.

Keys are secrets that can spend the user's credits: never log, print
or include them in error messages.
"""
from __future__ import annotations

import warnings
from typing import Optional, Protocol

SERVICE_NAME = "tymeline"
DEFAULT_ACCOUNT = "openrouter"


class KeyStore(Protocol):
    """Minimal secret-store interface (injectable for tests)."""

    backend_name: str

    def set(self, account: str, secret: str) -> None: ...
    def get(self, account: str) -> Optional[str]: ...
    def delete(self, account: str) -> bool: ...


class InMemoryKeyStore:
    """Fallback: process memory only, redacted repr, warns on use."""

    backend_name = "in-memory (not persisted)"

    def __init__(self, *, warn: bool = True):
        self._secrets: dict[str, str] = {}
        self._warn = warn

    def __repr__(self):
        return "InMemoryKeyStore(<redacted>)"

    def _warn_once(self):
        if self._warn:
            warnings.warn(
                "OS keychain unavailable: Tymeline SDK secret held in "
                "process memory only and will not persist. Install "
                "tymeline-sdk[keychain] for OS-keychain storage.",
                UserWarning, stacklevel=3)
            self._warn = False

    def set(self, account: str, secret: str) -> None:
        self._warn_once()
        self._secrets[account] = secret

    def get(self, account: str) -> Optional[str]:
        return self._secrets.get(account)

    def delete(self, account: str) -> bool:
        return self._secrets.pop(account, None) is not None


class KeyringKeyStore:
    """OS keychain via the optional ``keyring`` package."""

    backend_name = "os-keychain"

    def __init__(self, keyring_module=None, *, service: str = SERVICE_NAME):
        if keyring_module is None:
            import keyring as keyring_module  # optional extra
        self._keyring = keyring_module
        self._service = service

    def __repr__(self):
        return f"KeyringKeyStore(service={self._service!r})"

    def set(self, account: str, secret: str) -> None:
        self._keyring.set_password(self._service, account, secret)

    def get(self, account: str) -> Optional[str]:
        return self._keyring.get_password(self._service, account)

    def delete(self, account: str) -> bool:
        try:
            self._keyring.delete_password(self._service, account)
        except Exception:
            return False
        return True


def _usable_keyring(module) -> bool:
    """Reject keyring's fail/null backends (no real keychain)."""
    try:
        backend = module.get_keyring()
    except Exception:
        return False
    name = f"{type(backend).__module__}.{type(backend).__qualname__}"
    return "fail" not in name and "null" not in name.lower()


def default_key_store() -> KeyStore:
    """OS keychain if the optional extra + a real backend exist,
    else warned in-memory fallback. Never raises for missing keyring."""
    try:
        import keyring
    except ImportError:
        return InMemoryKeyStore()
    if not _usable_keyring(keyring):
        return InMemoryKeyStore()
    return KeyringKeyStore(keyring)


# -- OpenRouter key helpers ---------------------------------------------------

def store_openrouter_key(api_key: str, *, store: Optional[KeyStore] = None,
                         account: str = DEFAULT_ACCOUNT) -> str:
    """Persist the user's OpenRouter key; returns backend name used."""
    if not api_key or not str(api_key).strip():
        raise ValueError("an OpenRouter API key is required")
    store = store if store is not None else default_key_store()
    store.set(account, api_key)
    return store.backend_name


def load_openrouter_key(*, store: Optional[KeyStore] = None,
                        account: str = DEFAULT_ACCOUNT) -> Optional[str]:
    store = store if store is not None else default_key_store()
    return store.get(account)


def delete_openrouter_key(*, store: Optional[KeyStore] = None,
                          account: str = DEFAULT_ACCOUNT) -> bool:
    store = store if store is not None else default_key_store()
    return store.delete(account)
