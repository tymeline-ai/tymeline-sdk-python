"""Tymeline Python SDK — portable Markdown-native memory for AI agents.

Response dicts are returned exactly as received from the server; unknown
fields are preserved so this SDK stays compatible with newer servers.
"""
from . import oauth
from .async_client import AsyncSession, AsyncTymelineClient
from .client import API_VERSION, TymelineClient, __version__
from .context import (AsyncContextMixin, ContextBlock, ContextMixin,
                      ContextProvenance, ContextResponse, ScoreComponents,
                      build_briefing_request, build_context_body)
from .graph import AsyncGraphMixin, GraphMixin
from .errors import (CaptureFiltered, TymelineAuthError, TymelineError,
                     TymelineHandoverValidationError, TymelineNetworkError,
                     TymelineNotFoundError, TymelinePermissionError,
                     TymelineRateLimitError, TymelineServerError,
                     TymelineValidationError)
from .oauth import (OAUTH_SCOPES, AuthorizationRequest, PKCEPair,
                    build_authorize_url, code_challenge_for,
                    exchange_code, exchange_code_async, generate_pkce_pair,
                    refresh_tokens, refresh_tokens_async, revoke_token,
                    revoke_token_async, start_authorization)
from .redaction import REDACTED, SECRET_PATTERNS, redact_secrets
from .session import Session
from .spool import Spool, SpoolError
from .keystore import (DEFAULT_ACCOUNT, SERVICE_NAME, InMemoryKeyStore,
                       KeyringKeyStore, default_key_store,
                       delete_openrouter_key, load_openrouter_key,
                       store_openrouter_key)
from .openrouter_auth import (DEFAULT_KEY_LABEL, OPENROUTER_AUTH_URL,
                              OpenRouterConnection,
                              OpenRouterConnectRequest,
                              connect_openrouter_headless,
                              connect_openrouter_localhost,
                              exchange_openrouter_code,
                              start_openrouter_connect)
from .transport import (ATTRIBUTION_REFERER, ATTRIBUTION_TITLE,
                        DEFAULT_MODEL, OPENROUTER_BASE_URL, ChatOptions,
                        ChatResult, ChatTransport, OpenRouterTransport)
from .sync import VaultSync, sync_vault
from .webhooks import (WEBHOOK_EVENT_TYPES, AsyncWebhooksMixin,
                       WebhookDelivery, WebhookEvent, WebhookSubscription,
                       WebhooksMixin, parse_webhook_event,
                       verify_webhook_signature)

__all__ = [
    "TymelineClient",
    "AsyncTymelineClient",
    "Session",
    "AsyncSession",
    "Spool",
    "SpoolError",
    "redact_secrets",
    "REDACTED",
    "SECRET_PATTERNS",
    "TymelineError",
    "TymelineAuthError",
    "TymelinePermissionError",
    "TymelineNotFoundError",
    "TymelineValidationError",
    "TymelineHandoverValidationError",
    "TymelineRateLimitError",
    "TymelineServerError",
    "TymelineNetworkError",
    "CaptureFiltered",
    "__version__",
    "API_VERSION",
    # OAuth (Phase 2 §5); also available as tymeline_sdk.oauth
    "oauth",
    "OAUTH_SCOPES",
    "PKCEPair",
    "AuthorizationRequest",
    "generate_pkce_pair",
    "code_challenge_for",
    "build_authorize_url",
    "start_authorization",
    "exchange_code",
    "exchange_code_async",
    "refresh_tokens",
    "refresh_tokens_async",
    "revoke_token",
    "revoke_token_async",
    # Context assembly + briefing summary (Phase 2 §7-8)
    "ContextMixin",
    "AsyncContextMixin",
    "build_context_body",
    "build_briefing_request",
    "ContextResponse",
    "ContextBlock",
    "ContextProvenance",
    "ScoreComponents",
    # Knowledge graph (Phase 2 §9)
    "GraphMixin",
    "AsyncGraphMixin",
    # Webhooks (Phase 2 §11)
    "WebhooksMixin",
    "AsyncWebhooksMixin",
    "verify_webhook_signature",
    "parse_webhook_event",
    "WebhookEvent",
    "WebhookSubscription",
    "WebhookDelivery",
    "WEBHOOK_EVENT_TYPES",
    # Connect OpenRouter — OAuth PKCE (Phase 1)
    "start_openrouter_connect",
    "exchange_openrouter_code",
    "connect_openrouter_localhost",
    "connect_openrouter_headless",
    "OpenRouterConnectRequest",
    "OpenRouterConnection",
    "OPENROUTER_AUTH_URL",
    "DEFAULT_KEY_LABEL",
    # OS-keychain secret storage
    "default_key_store",
    "store_openrouter_key",
    "load_openrouter_key",
    "delete_openrouter_key",
    "InMemoryKeyStore",
    "KeyringKeyStore",
    "SERVICE_NAME",
    "DEFAULT_ACCOUNT",
    # Chat transport + OpenRouter (Phase 0 spike)
    "ChatTransport",
    "ChatOptions",
    "ChatResult",
    "OpenRouterTransport",
    "OPENROUTER_BASE_URL",
    "DEFAULT_MODEL",
    "ATTRIBUTION_REFERER",
    "ATTRIBUTION_TITLE",
    "VaultSync",
    "sync_vault",
]
