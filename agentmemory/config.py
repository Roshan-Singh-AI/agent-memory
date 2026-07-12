"""
Config — loads settings from environment / .env.

Keeps all the "where do secrets and knobs come from" logic in one place so the
rest of the library never touches os.environ directly. Everything here is
optional: with no .env and no API key the library still runs fully offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    http_proxy: str = ""
    https_proxy: str = ""
    embedding_model: str = "all-MiniLM-L6-v2"

    @property
    def proxy(self) -> str | None:
        """
        Single proxy URL for httpx (0.28+ takes `proxy=<str>`, not `proxies=`).
        Prefers the HTTPS proxy since Groq is HTTPS; falls back to HTTP.
        """
        return self.https_proxy or self.http_proxy or None

    @property
    def has_llm(self) -> bool:
        """True when a Groq key is present, so callers can pick the LLM path."""
        return bool(self.groq_api_key)


def load_config() -> Config:
    """
    Load config from environment variables, populating from a local .env first
    if python-dotenv is installed. Never hard-codes secrets.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv()  # reads .env in cwd if present; no-op otherwise
    except ImportError:
        pass  # dotenv is optional; env vars still work without it

    return Config(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        http_proxy=os.getenv("HTTP_PROXY", os.getenv("http_proxy", "")),
        https_proxy=os.getenv("HTTPS_PROXY", os.getenv("https_proxy", "")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    )
