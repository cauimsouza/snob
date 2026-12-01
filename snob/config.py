"""Settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


@dataclass
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.environ.get("SNOB_DB", "data/snob.db")))
    tmdb_api_key: str | None = field(default_factory=lambda: os.environ.get("TMDB_API_KEY") or None)
    tmdb_read_token: str | None = field(default_factory=lambda: os.environ.get("TMDB_READ_TOKEN") or None)
    letterboxd_user: str | None = field(default_factory=lambda: os.environ.get("LETTERBOXD_USER") or None)
    region: str = field(default_factory=lambda: os.environ.get("SNOB_REGION", "GB"))
    # auto = Claude if ANTHROPIC_API_KEY is set, else Gemini if GEMINI_API_KEY is set, else no LLM.
    # Or force one: anthropic | gemini | ollama | none.
    llm_provider: str = field(default_factory=lambda: os.environ.get("SNOB_LLM_PROVIDER", "auto").lower())
    llm_model: str = field(default_factory=lambda: os.environ.get("SNOB_LLM_MODEL", "claude-opus-5-5"))
    ollama_host: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.environ.get("SNOB_OLLAMA_MODEL", "qwen2.5:3b"))
    gemini_api_key: str | None = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None
    )
    gemini_model: str = field(
        default_factory=lambda: os.environ.get(
            "SNOB_GEMINI_MODEL", "gemini-3.8-flash,gemini-3.5-flash,gemini-3.1-flash-lite"  # fallback chain
        ))
    # Rerank "For you" with the LLM? Default: yes for Claude/Ollama, no for Gemini (free tier is often
    # overloaded, which would make Regenerate slow and stop the automatic refresh).
    openrouter_api_key: str | None = field(default_factory=lambda: os.environ.get("OPENROUTER_API_KEY") or None)
    openrouter_model: str = field(
        default_factory=lambda: os.environ.get(
            "SNOB_OPENROUTER_MODEL",
            # Free models with structured outputs (fallback chain; the free lineup changes over time)
            "nvidia/nemotron-3.5-super-vl:free,baidu/ernie-5.5-flash-preview:free,google/gemma-4-31b-it:free",
        )
    )
    llm_rerank: str = field(default_factory=lambda: os.environ.get("SNOB_LLM_RERANK", "auto").lower())
    llm_effort: str = field(default_factory=lambda: os.environ.get("SNOB_LLM_EFFORT", "low"))
    cf_access_team_domain: str | None = field(default_factory=lambda: os.environ.get("CF_ACCESS_TEAM_DOMAIN") or None)
    cf_access_aud: str | None = field(default_factory=lambda: os.environ.get("CF_ACCESS_AUD") or None)
    allowed_emails: str = field(default_factory=lambda: os.environ.get("SNOB_ALLOWED_EMAILS", ""))
    root_path: str = field(default_factory=lambda: os.environ.get("SNOB_ROOT_PATH", ""))
    weights_json: str | None = field(default_factory=lambda: os.environ.get("SNOB_WEIGHTS") or None)
    embed_model: str = field(
        default_factory=lambda: os.environ.get("SNOB_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    @property
    def has_tmdb(self) -> bool:
        return bool(self.tmdb_api_key or self.tmdb_read_token)

    @property
    def has_anthropic(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    @property
    def rerank_provider(self) -> str | None:
        """Which LLM is used (reranking and prompts): 'anthropic', 'gemini', 'ollama', or None."""
        if self.llm_provider == "auto":
            if self.has_anthropic:
                return "anthropic"
            if self.openrouter_api_key:
                return "openrouter"
            return "gemini" if self.gemini_api_key else None
        if self.llm_provider in ("none", "off", ""):
            return None
        if self.llm_provider == "anthropic" and not self.has_anthropic:
            return None
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            return None
        if self.llm_provider == "openrouter" and not self.openrouter_api_key:
            return None
        return self.llm_provider

    @property
    def for_you_llm(self) -> str | None:
        """The LLM provider used to rerank "For you", or None for the instant scoring-only list."""
        provider = self.rerank_provider
        if provider is None or self.llm_rerank in ("off", "0", "false", "no"):
            return None
        if self.llm_rerank in ("on", "1", "true", "yes"):
            return provider
        return None if provider in ("gemini", "openrouter") else provider

    @property
    def rerank_model(self) -> str:
        return {"ollama": self.ollama_model, "gemini": self.gemini_model, "openrouter": self.openrouter_model}.get(
            self.rerank_provider, self.llm_model
        )

    @property
    def llm_api_key(self) -> str | None:
        """The key for the hosted providers that take one as a parameter (Claude reads its own)."""
        return {"gemini": self.gemini_api_key, "openrouter": self.openrouter_api_key}.get(self.rerank_provider)


def get_settings() -> Settings:
    load_dotenv()
    return Settings()
