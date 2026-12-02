"""Stage 1: Immutable character-indexed source store with AES-256 at-rest encryption (FR-1.1, FR-1.3)."""

from __future__ import annotations

import json
import os
from threading import Lock

from certiflow.config import Settings
from certiflow.ingestion.asr import DEFAULT_MEDICAL_VOCABULARY, ASRProvider, build_asr_provider
from certiflow.models import DocumentType, ImmutableSourceDocument, SourceModality, WordTimestamp
from certiflow.security.audit import PHIAuditLogger
from certiflow.security.crypto import (
    decrypt_text_aes256,
    encrypt_text_aes256,
    normalize_psycopg_dsn,
    sha256_hex,
)

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".m4a"})

_SOURCE_DOCS_DDL = """
CREATE TABLE IF NOT EXISTS source_documents (
    document_id TEXT PRIMARY KEY,
    document_type TEXT NOT NULL,
    modality TEXT NOT NULL,
    encrypted_payload_b64 TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    word_timestamps_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    asr_provider TEXT,
    created_at TIMESTAMPTZ NOT NULL
);
"""


class ImmutableSourceStore:
    """Append-only store guaranteeing immutable verbatim text and strict character indexing."""

    def __init__(
        self,
        settings: Settings,
        audit_logger: PHIAuditLogger,
        asr_provider: ASRProvider | None = None,
    ) -> None:
        self._settings = settings
        self._audit = audit_logger
        self._asr = asr_provider or build_asr_provider(settings)
        self._lock = Lock()
        self._docs: dict[str, ImmutableSourceDocument] = {}
        self._dsn = (
            normalize_psycopg_dsn(settings.postgres_dsn)
            if settings.persistence_backend == "postgres"
            else None
        )
        if self._dsn:
            import psycopg

            with psycopg.connect(self._dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(_SOURCE_DOCS_DDL)
                conn.commit()

    def ingest_text(
        self,
        raw_text: str,
        document_type: DocumentType,
        *,
        actor: str = "system",
        word_timestamps: tuple[WordTimestamp, ...] = (),
    ) -> ImmutableSourceDocument:
        """Ingest raw SOAP note or discharge summary text without mutating whitespace or characters."""
        content_hash = sha256_hex(raw_text)
        encrypted = encrypt_text_aes256(raw_text, self._settings.encryption_key_b64)
        doc = ImmutableSourceDocument(
            document_type=document_type,
            modality=SourceModality.TEXT,
            raw_text=raw_text,
            sha256_hash=content_hash,
            word_timestamps=word_timestamps,
            encrypted_payload_b64=encrypted,
        )
        self._persist(doc, actor=actor)
        return doc

    def ingest_audio(
        self,
        audio_bytes: bytes,
        filename: str,
        document_type: DocumentType,
        *,
        actor: str = "system",
        medical_vocab: tuple[str, ...] = DEFAULT_MEDICAL_VOCABULARY,
    ) -> ImmutableSourceDocument:
        """Validate audio format (.wav, .mp3, .m4a), run medical ASR, and store immutable transcript."""
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. Allowed formats: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
            )
        asr_result = self._asr.transcribe(audio_bytes, filename, medical_vocab=medical_vocab)
        content_hash = sha256_hex(asr_result.raw_text)
        encrypted = encrypt_text_aes256(asr_result.raw_text, self._settings.encryption_key_b64)
        doc = ImmutableSourceDocument(
            document_type=document_type,
            modality=SourceModality.AUDIO,
            raw_text=asr_result.raw_text,
            sha256_hash=content_hash,
            word_timestamps=asr_result.word_timestamps,
            asr_provider=asr_result.provider_name,
            encrypted_payload_b64=encrypted,
        )
        self._persist(doc, actor=actor)
        return doc

    def _persist(self, doc: ImmutableSourceDocument, *, actor: str) -> None:
        if self._dsn:
            import psycopg

            wt_json = json.dumps([wt.model_dump(mode="json") for wt in doc.word_timestamps])
            with psycopg.connect(self._dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO source_documents
                            (document_id, document_type, modality, encrypted_payload_b64, sha256_hash, word_timestamps_json, asr_provider, created_at)
                        VALUES
                            (%(document_id)s, %(document_type)s, %(modality)s, %(encrypted_payload_b64)s, %(sha256_hash)s, %(word_timestamps_json)s::jsonb, %(asr_provider)s, %(created_at)s)
                        """,
                        {
                            "document_id": doc.document_id,
                            "document_type": doc.document_type.value,
                            "modality": doc.modality.value,
                            "encrypted_payload_b64": doc.encrypted_payload_b64,
                            "sha256_hash": doc.sha256_hash,
                            "word_timestamps_json": wt_json,
                            "asr_provider": doc.asr_provider,
                            "created_at": doc.created_at,
                        },
                    )
                conn.commit()
        else:
            with self._lock:
                if doc.document_id in self._docs:
                    raise RuntimeError(f"Immutable document '{doc.document_id}' already exists.")
                self._docs[doc.document_id] = doc
        self._audit.record(
            actor=actor,
            action="INGEST_IMMUTABLE_SOURCE",
            document_id=doc.document_id,
            resource_hash=doc.sha256_hash,
            metadata={"modality": doc.modality.value, "document_type": doc.document_type.value},
        )

    def get(self, document_id: str, *, actor: str = "system") -> ImmutableSourceDocument:
        """Retrieve immutable document and log PHI access."""
        doc: ImmutableSourceDocument | None = None
        if self._dsn:
            import psycopg

            with psycopg.connect(self._dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT document_id, document_type, modality, encrypted_payload_b64, sha256_hash, word_timestamps_json, asr_provider, created_at
                        FROM source_documents
                        WHERE document_id = %(doc_id)s
                        """,
                        {"doc_id": document_id},
                    )
                    row = cur.fetchone()
            if row is not None:
                doc_id, doc_type, modality, enc_b64, sha, wt_raw, asr_prov, created_at = row
                raw_text = decrypt_text_aes256(enc_b64, self._settings.encryption_key_b64)
                if sha256_hex(raw_text) != sha:
                    raise RuntimeError("Integrity check failed: stored document SHA-256 mismatch.")
                wt_list = wt_raw if isinstance(wt_raw, list) else json.loads(wt_raw or "[]")
                doc = ImmutableSourceDocument(
                    document_id=doc_id,
                    document_type=DocumentType(doc_type),
                    modality=SourceModality(modality),
                    raw_text=raw_text,
                    sha256_hash=sha,
                    word_timestamps=tuple(WordTimestamp.model_validate(item) for item in wt_list),
                    asr_provider=asr_prov,
                    created_at=created_at,
                    encrypted_payload_b64=enc_b64,
                )
        else:
            with self._lock:
                doc = self._docs.get(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found.")
        self._audit.record(
            actor=actor,
            action="READ_IMMUTABLE_SOURCE",
            document_id=doc.document_id,
            resource_hash=doc.sha256_hash,
        )
        return doc

    def decrypt_raw_text(self, document_id: str, *, actor: str = "system") -> str:
        """Decrypt AES-256-GCM payload and verify SHA-256 integrity."""
        doc = self.get(document_id, actor=actor)
        if not doc.encrypted_payload_b64:
            return doc.raw_text
        plaintext = decrypt_text_aes256(doc.encrypted_payload_b64, self._settings.encryption_key_b64)
        if sha256_hex(plaintext) != doc.sha256_hash:
            raise RuntimeError("Integrity check failed: decrypted text SHA-256 mismatch.")
        return plaintext

    @staticmethod
    def align_span_to_audio(
        doc: ImmutableSourceDocument,
        char_start: int,
        char_end: int,
    ) -> tuple[float | None, float | None, float | None]:
        """Return (audio_start_sec, audio_end_sec, min_asr_confidence) overlapping [char_start, char_end)."""
        if not doc.word_timestamps:
            return None, None, None
        overlapping = [
            wt
            for wt in doc.word_timestamps
            if wt.char_end > char_start and wt.char_start < char_end
        ]
        if not overlapping:
            return None, None, None
        start_sec = min(wt.start_sec for wt in overlapping)
        end_sec = max(wt.end_sec for wt in overlapping)
        min_conf = min(wt.confidence for wt in overlapping)
        return start_sec, end_sec, min_conf
