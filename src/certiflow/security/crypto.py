"""AES-256-GCM at-rest encryption, SHA-256 content integrity, and BAA endpoint validation (NFR-2)."""

from __future__ import annotations

import base64
import hashlib
import os
from urllib.parse import urlparse

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def derive_aes256_key(key_material: str) -> bytes:
    """Derive a deterministic 32-byte AES-256 key from base64 or passphrase material."""
    try:
        decoded = base64.urlsafe_b64decode(key_material.encode("utf-8"))
        if len(decoded) == 32:
            return decoded
    except Exception:
        pass
    return hashlib.sha256(key_material.encode("utf-8")).digest()


def sha256_hex(text: str) -> str:
    """Return canonical SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encrypt_text_aes256(plaintext: str, key_material: str) -> str:
    """Encrypt plaintext using AES-256-GCM with a random 96-bit nonce; return urlsafe base64."""
    key = derive_aes256_key(key_material)
    nonce = os.urandom(12)
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
    return base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")


def decrypt_text_aes256(token_b64: str, key_material: str) -> str:
    """Decrypt an AES-256-GCM token produced by encrypt_text_aes256."""
    raw = base64.urlsafe_b64decode(token_b64.encode("ascii"))
    nonce, ciphertext = raw[:12], raw[12:]
    key = derive_aes256_key(key_material)
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(nonce, ciphertext, None).decode("utf-8")


def normalize_psycopg_dsn(dsn: str) -> str:
    """Convert SQLAlchemy-style postgresql+psycopg:// DSNs to psycopg-compatible URIs."""
    return dsn.replace("postgresql+psycopg://", "postgresql://", 1)


def assert_baa_zero_retention_url(base_url: str, allowed_hosts: tuple[str, ...]) -> None:
    """Reject non-BAA or unapproved external LLM endpoints (NFR-2)."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host not in {h.lower() for h in allowed_hosts}:
        raise PermissionError(
            f"Blocked non-BAA / unapproved LLM endpoint host '{host}'. "
            "Configure an approved BAA endpoint or self-hosted vLLM host."
        )
