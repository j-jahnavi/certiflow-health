"""Security primitives: AES-256-GCM encryption, BAA endpoint guardrails, and PHI audit trail."""

from certiflow.security.audit import AuditRecord, PHIAuditLogger
from certiflow.security.crypto import (
    assert_baa_zero_retention_url,
    decrypt_text_aes256,
    encrypt_text_aes256,
    sha256_hex,
)

__all__ = [
    "AuditRecord",
    "PHIAuditLogger",
    "assert_baa_zero_retention_url",
    "decrypt_text_aes256",
    "encrypt_text_aes256",
    "sha256_hex",
]
