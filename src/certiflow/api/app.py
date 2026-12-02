"""FastAPI application exposing the CertiFlow Health 5-Stage Certification Pipeline."""

from __future__ import annotations

import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from certiflow.config import Settings, get_settings
from certiflow.models import (
    CertificationResult,
    DocumentType,
    EncounterMetadata,
    WordTimestamp,
)
from certiflow.pipeline import CertiFlowPipeline


class CertifyTextRequest(BaseModel):
    """Request payload for raw clinical text certification (SOAP note or discharge summary)."""

    raw_text: str = Field(min_length=1)
    document_type: DocumentType = DocumentType.SOAP_NOTE
    encounter_meta: EncounterMetadata | None = None
    word_timestamps: list[WordTimestamp] = Field(default_factory=list)
    actor: str = "clinician-api"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI instance."""
    resolved_settings = settings or get_settings()
    pipeline = CertiFlowPipeline(settings=resolved_settings)

    application = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        description="Zero-PHI Clinical AI & Ambient Scribe Certification Pipeline (FHIR R4 + US Core).",
    )
    application.state.pipeline = pipeline

    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    if ui_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(ui_dir)), name="static")

        @application.get("/", include_in_schema=False)
        def serve_ui() -> FileResponse:
            return FileResponse(ui_dir / "index.html")

    def require_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> None:
        expected = resolved_settings.api_auth_key.strip()
        if not expected:
            return
        candidate = (x_api_key or "").strip()
        if not candidate and authorization and authorization.lower().startswith("bearer "):
            candidate = authorization[7:].strip()
        if not candidate or not secrets.compare_digest(candidate, expected):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key. Provide X-API-Key or Authorization: Bearer <key>.",
            )

    auth_deps = [Depends(require_api_key)]

    @application.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "certiflow-health",
            "environment": resolved_settings.environment,
            "auth_required": bool(resolved_settings.api_auth_key.strip()),
        }

    @application.post(
        "/api/v1/certify/text",
        response_model=CertificationResult,
        dependencies=auth_deps,
    )
    def certify_text(req: CertifyTextRequest) -> CertificationResult:
        try:
            return pipeline.certify_text(
                req.raw_text,
                req.document_type,
                encounter_meta=req.encounter_meta,
                word_timestamps=tuple(req.word_timestamps),
                actor=req.actor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post(
        "/api/v1/certify/audio",
        response_model=CertificationResult,
        dependencies=auth_deps,
    )
    async def certify_audio(
        file: UploadFile = File(...),
        document_type: DocumentType = Form(DocumentType.SOAP_NOTE),
        actor: str = Form("clinician-api"),
    ) -> CertificationResult:
        audio_bytes = await file.read()
        filename = file.filename or "recording.wav"
        try:
            return pipeline.certify_audio(
                audio_bytes,
                filename,
                document_type,
                actor=actor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/v1/documents/{document_id}/source", dependencies=auth_deps)
    def get_source_document(document_id: str, actor: str = "auditor") -> dict[str, object]:
        try:
            doc = pipeline.store.get(document_id, actor=actor)
            decrypted = pipeline.store.decrypt_raw_text(document_id, actor=actor)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "document_id": doc.document_id,
            "document_type": doc.document_type.value,
            "modality": doc.modality.value,
            "sha256_hash": doc.sha256_hash,
            "raw_text": decrypted,
            "word_timestamps_count": len(doc.word_timestamps),
            "created_at": doc.created_at.isoformat(),
        }

    @application.get("/api/v1/metrics", dependencies=auth_deps)
    def get_metrics() -> dict[str, object]:
        return {
            "counters": pipeline.telemetry.snapshot(),
            "avg_latency_ms": round(pipeline.telemetry.avg_latency_ms(), 2),
            "recent_hallucination_catches": [
                ev.model_dump(mode="json") for ev in pipeline.telemetry.recent_events(50)
            ],
        }

    @application.get("/api/v1/audit", dependencies=auth_deps)
    def get_audit_trail(document_id: str | None = None) -> dict[str, object]:
        records = pipeline.audit.list_records(document_id=document_id)
        return {
            "chain_valid": pipeline.audit.verify_chain(),
            "count": len(records),
            "records": [r.model_dump(mode="json") for r in records],
        }

    return application


app = create_app()
