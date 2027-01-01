"""Central configuration — the single source of every runtime default.

All settings live here with their defaults, loaded from environment variables
(and a local ``.env``). To override in deployment, set the env var / secret —
no other module hardcodes a default. Each field name is the lowercase of its
env var (matching ``.env.example``), so pydantic-settings binds them
automatically (case-insensitive) with no aliases needed.
"""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Process-wide settings, sourced from env + .env (env wins)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ─── LLM backend (default: local Ollama, $0, no key) ───────────
    iterate_backend_url: str = "http://localhost:11434/v1"
    iterate_backend_api_key: str = "ollama"
    iterate_model: str = "qwen3:14b"  # emits structured tool calls (qwen2.5-coder does not)
    iterate_backend_timeout: float = 120.0
    # Ollama's NATIVE endpoint — its own client (OllamaClient) uses this, because the
    # OpenAI-compatible /v1 layer above cannot disable qwen3 thinking (think:false works
    # only here): ~20s vs ~128s per tool call.
    ollama_host: str = "http://localhost:11434"
    # Context window to request from Ollama. Its server default (4096) silently
    # FRONT-truncates a growing cell-by-cell session — dropping the system prompt and
    # tool schema first (confirmed live: "truncating input prompt" limit=4096 keep=4).
    # qwen3:14b supports 40960; 16384 balances that against laptop KV-cache memory.
    ollama_num_ctx: int = 16384
    # Local models legitimately take minutes per call once the session transcript
    # grows (prefill is compute-bound on a laptop) — far past the cloud default.
    ollama_timeout: float = 600.0

    # ─── Sandbox + dataset access ──────────────────────────────────
    e2b_api_key: str | None = None
    kaggle_api_token: str | None = None
    # An older key comes with the name of its user.
    kaggle_username: str | None = None
    kaggle_key: str | None = None

    # ─── Optional cloud LLM keys ───────────────────────────────────
    groq_api_key: str | None = None
    together_api_key: str | None = None
    deepseek_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    # ─── Optional live machine prices ──────────────────────────────
    # Not GOOGLE_API_KEY, which Gemini's library reads first.
    gcp_pricing_api_key: str | None = None

    # ─── Optional paper search ─────────────────────────────────────
    # A search needs none. A free one has searches of its own each day.
    openalex_api_key: str | None = None

    # ─── Optional logging adapters ─────────────────────────────────
    notion_api_key: str | None = None
    notion_database_id: str | None = None
    slack_webhook_url: str | None = None

    # ─── Optional tracing ──────────────────────────────────────────
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str | None = None

    # ─── Local paths ───────────────────────────────────────────────
    iterate_memory_db: str = ".iterate/memory.db"
    iterate_runs_dir: str = ".iterate/runs"

    @field_validator("ollama_host")
    @classmethod
    def _as_ollama_reads_it(cls, host: str) -> str:
        return as_ollama_reads_it(host) or str(cls.model_fields["ollama_host"].default)


def as_ollama_reads_it(host: str) -> str:
    """An address of Ollama as its own OLLAMA_HOST is read: 0.0.0.0:11434 is a whole one, and
    where it listens on every address it is called at this machine's. "" for none."""
    scheme, _, rest = host.strip().strip("\"'").rpartition("://")
    if not rest:
        return ""
    address, _, path = rest.partition("/")
    login, at, address = address.rpartition("@")
    name, port = address, ""
    # An IPv6 address has colons of its own, and brackets where a port follows it.
    if "]:" in address or address.count(":") == 1:
        name, _, port = address.rpartition(":")
    name = name.strip("[]")
    if name in ("", "0.0.0.0", "::"):
        name = "127.0.0.1"
    if not port and not scheme:
        port = "11434"
    return (
        f"{scheme or 'http'}://{login}{at}{f'[{name}]' if ':' in name else name}"
        + (f":{port}" if port else "")
        + (f"/{path}" if path else "")
    )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached after first load)."""
    return Settings()


__all__ = ["Settings", "get_settings"]
