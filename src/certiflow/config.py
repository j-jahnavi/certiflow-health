"""Application configuration with HIPAA/GDPR zero-retention and BAA controls."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the CertiFlow Health certification pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="CERTIFLOW_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CertiFlow Health Certification API"
    environment: Literal["development", "staging", "production"] = "development"
    api_auth_key: str = Field(
        default="",
        description="Optional API key for /api/v1/* endpoints (required in production).",
    )

    # NFR-2: Security & Zero-PHI / HIPAA BAA settings
    # 32-byte base64 key or passphrase derived via SHA-256 if shorter in dev
    encryption_key_b64: str = Field(
        default="certiflow-dev-only-32-byte-aes-key!!",
        description="AES-256 key material for at-rest encryption of immutable source transcripts.",
    )
    strict_baa_endpoints: bool = True
    allowed_llm_hosts: tuple[str, ...] = (
        "localhost",
        "127.0.0.1",
        "vllm",
        "api.anthropic.com",
        "api.openai.com",
    )
    zero_data_retention_header: bool = True

    # LLM Structured Output (instructor + OpenAI/Anthropic BAA or vLLM Llama-3/Qwen-2.5)
    llm_provider: Literal["deterministic", "openai_baa", "anthropic_baa", "vllm"] = "deterministic"
    llm_model: str = "Qwen/Qwen2.5-72B-Instruct"
    llm_base_url: str = "http://localhost:8001/v1"
    llm_api_key: str = ""
    llm_timeout_seconds: float = 4.0

    # Stage 1: ASR Settings
    asr_provider: Literal["mock", "faster_whisper", "deepgram_medical"] = "mock"
    asr_model: str = "Systran/faster-whisper-large-v3"
    deepgram_api_key: str = ""
    asr_low_confidence_threshold: float = 0.85

    # Stage 1 & Audit Persistence (memory | postgres)
    persistence_backend: Literal["memory", "postgres"] = "memory"

    # Stage 3: Terminology Engine (PostgreSQL + pgvector or in-memory hybrid)
    terminology_backend: Literal["memory", "postgres"] = "memory"
    postgres_dsn: str = "postgresql+psycopg://certiflow:certiflow@localhost:5432/certiflow_terminology"
    terminology_top_k: int = 5
    terminology_min_confidence: float = 0.42

    # Stage 5: HAPI FHIR R4 Validator ($validate)
    hapi_fhir_base_url: str = "http://localhost:8080/fhir"
    hapi_validation_mode: Literal["local_fallback", "hapi_only", "hapi_with_fallback"] = (
        "hapi_with_fallback"
    )
    hapi_timeout_seconds: float = 5.0
    max_repair_attempts: int = 1

    # NFR-1: End-to-end latency budget (seconds)
    latency_budget_seconds: float = 8.0

    def validate_llm_endpoint_baa(self) -> None:
        """Ensure external LLM endpoints satisfy BAA / self-hosted host allowlist (NFR-2)."""
        if self.llm_provider == "deterministic" or not self.strict_baa_endpoints:
            return
        parsed = urlparse(self.llm_base_url)
        host = (parsed.hostname or "").lower()
        if host not in {h.lower() for h in self.allowed_llm_hosts}:
            raise ValueError(
                f"LLM endpoint host '{host}' is not in the approved BAA/self-hosted allowlist."
            )

    def validate_production_security(self) -> None:
        """Reject insecure default keys or unauthenticated API exposure in production."""
        if self.environment != "production":
            return
        if not self.api_auth_key.strip():
            raise ValueError(
                "CERTIFLOW_API_AUTH_KEY must be set when CERTIFLOW_ENVIRONMENT=production."
            )
        if self.encryption_key_b64 in {
            "",
            "certiflow-dev-only-32-byte-aes-key!!",
            "replace-with-base64-encoded-32-byte-aes-256-key",
        }:
            raise ValueError(
                "CERTIFLOW_ENCRYPTION_KEY_B64 must be replaced with a real 32-byte key in production."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
