"""Tamper-evident HIPAA/GDPR PHI access audit logger (NFR-2)."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from threading import Lock
from typing import Any

from pydantic import BaseModel, Field

from certiflow.security.crypto import normalize_psycopg_dsn

logger = logging.getLogger("certiflow.audit")

_AUDIT_DDL = """
CREATE TABLE IF NOT EXISTS phi_audit_log (
    sequence BIGINT PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    document_id TEXT NOT NULL,
    resource_hash TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    prev_entry_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_phi_audit_document_id ON phi_audit_log (document_id);
"""


def _compute_entry_hash(
    *,
    sequence: int,
    actor: str,
    action: str,
    document_id: str,
    resource_hash: str,
    metadata: dict[str, Any],
    prev_entry_hash: str,
) -> str:
    payload = json.dumps(
        {
            "sequence": sequence,
            "actor": actor,
            "action": action,
            "document_id": document_id,
            "resource_hash": resource_hash,
            "metadata": metadata,
            "prev_entry_hash": prev_entry_hash,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditRecord(BaseModel):
    """Append-only chained audit log entry."""

    sequence: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    actor: str
    action: str
    document_id: str
    resource_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    prev_entry_hash: str
    entry_hash: str


class PHIAuditLogger:
    """In-memory or PostgreSQL hash-chained audit trail for PHI/clinical document access."""

    def __init__(self, postgres_dsn: str | None = None) -> None:
        self._lock = Lock()
        self._records: list[AuditRecord] = []
        self._last_hash = "0" * 64
        self._dsn = normalize_psycopg_dsn(postgres_dsn) if postgres_dsn else None
        if self._dsn:
            import psycopg

            with psycopg.connect(self._dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(_AUDIT_DDL)
                conn.commit()

    def record(
        self,
        *,
        actor: str,
        action: str,
        document_id: str,
        resource_hash: str,
        metadata: dict[str, Any] | None = None,
    ) -> AuditRecord:
        meta = metadata or {}
        if self._dsn:
            import psycopg

            with self._lock:
                with psycopg.connect(self._dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute("LOCK TABLE phi_audit_log IN EXCLUSIVE MODE")
                        cur.execute(
                            "SELECT sequence, entry_hash FROM phi_audit_log ORDER BY sequence DESC LIMIT 1"
                        )
                        row = cur.fetchone()
                        seq = int(row[0]) + 1 if row else 1
                        prev_hash = str(row[1]) if row else ("0" * 64)
                        entry_hash = _compute_entry_hash(
                            sequence=seq,
                            actor=actor,
                            action=action,
                            document_id=document_id,
                            resource_hash=resource_hash,
                            metadata=meta,
                            prev_entry_hash=prev_hash,
                        )
                        rec = AuditRecord(
                            sequence=seq,
                            actor=actor,
                            action=action,
                            document_id=document_id,
                            resource_hash=resource_hash,
                            metadata=meta,
                            prev_entry_hash=prev_hash,
                            entry_hash=entry_hash,
                        )
                        cur.execute(
                            """
                            INSERT INTO phi_audit_log
                                (sequence, timestamp, actor, action, document_id, resource_hash, metadata_json, prev_entry_hash, entry_hash)
                            VALUES
                                (%(sequence)s, %(timestamp)s, %(actor)s, %(action)s, %(document_id)s, %(resource_hash)s, %(metadata_json)s::jsonb, %(prev_entry_hash)s, %(entry_hash)s)
                            """,
                            {
                                "sequence": rec.sequence,
                                "timestamp": rec.timestamp,
                                "actor": rec.actor,
                                "action": rec.action,
                                "document_id": rec.document_id,
                                "resource_hash": rec.resource_hash,
                                "metadata_json": json.dumps(rec.metadata),
                                "prev_entry_hash": rec.prev_entry_hash,
                                "entry_hash": rec.entry_hash,
                            },
                        )
                    conn.commit()
                logger.info("phi_audit %s", rec.model_dump_json())
                return rec

        with self._lock:
            seq = len(self._records) + 1
            entry_hash = _compute_entry_hash(
                sequence=seq,
                actor=actor,
                action=action,
                document_id=document_id,
                resource_hash=resource_hash,
                metadata=meta,
                prev_entry_hash=self._last_hash,
            )
            rec = AuditRecord(
                sequence=seq,
                actor=actor,
                action=action,
                document_id=document_id,
                resource_hash=resource_hash,
                metadata=meta,
                prev_entry_hash=self._last_hash,
                entry_hash=entry_hash,
            )
            self._records.append(rec)
            self._last_hash = entry_hash
            logger.info("phi_audit %s", rec.model_dump_json())
            return rec

    def list_records(self, document_id: str | None = None) -> list[AuditRecord]:
        if self._dsn:
            import psycopg

            sql = (
                "SELECT sequence, timestamp, actor, action, document_id, resource_hash, metadata_json, prev_entry_hash, entry_hash "
                "FROM phi_audit_log "
                + ("WHERE document_id = %(doc_id)s " if document_id is not None else "")
                + "ORDER BY sequence ASC"
            )
            params = {"doc_id": document_id} if document_id is not None else {}
            with psycopg.connect(self._dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
            return [
                AuditRecord(
                    sequence=int(r[0]),
                    timestamp=r[1],
                    actor=r[2],
                    action=r[3],
                    document_id=r[4],
                    resource_hash=r[5],
                    metadata=r[6] if isinstance(r[6], dict) else json.loads(r[6] or "{}"),
                    prev_entry_hash=r[7],
                    entry_hash=r[8],
                )
                for r in rows
            ]

        with self._lock:
            if document_id is None:
                return list(self._records)
            return [r for r in self._records if r.document_id == document_id]

    def verify_chain(self) -> bool:
        """Verify hash-chain integrity across all audit entries."""
        records = self.list_records()
        prev = "0" * 64
        for rec in records:
            if rec.prev_entry_hash != prev:
                return False
            expected = _compute_entry_hash(
                sequence=rec.sequence,
                actor=rec.actor,
                action=rec.action,
                document_id=rec.document_id,
                resource_hash=rec.resource_hash,
                metadata=rec.metadata,
                prev_entry_hash=rec.prev_entry_hash,
            )
            if expected != rec.entry_hash:
                return False
            prev = rec.entry_hash
        return True
