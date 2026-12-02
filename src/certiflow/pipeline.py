"""End-to-end 5-Stage CertiFlow Health Certification Pipeline Orchestrator."""

from __future__ import annotations

import time

from certiflow.config import Settings, get_settings
from certiflow.extraction.extractor import ClinicalExtractor, build_extractor
from certiflow.fhir.mapper import map_to_fhir_bundle
from certiflow.ingestion.asr import DEFAULT_MEDICAL_VOCABULARY, ASRProvider
from certiflow.ingestion.store import ImmutableSourceStore
from certiflow.models import (
    CertificationResult,
    ClinicianReviewPayload,
    DocumentType,
    EncounterMetadata,
    ImmutableSourceDocument,
    MedicationAction,
    WordTimestamp,
)
from certiflow.security.audit import PHIAuditLogger
from certiflow.telemetry.metrics import TelemetryCollector
from certiflow.terminology.index import ClosedWorldTerminologyEngine
from certiflow.validation.validator import FHIRValidatorGate


class CertiFlowPipeline:
    """Orchestrates Stages 1 through 5 with strict zero-hallucination invariants."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        extractor: ClinicalExtractor | None = None,
        terminology_engine: ClosedWorldTerminologyEngine | None = None,
        validator: FHIRValidatorGate | None = None,
        asr_provider: ASRProvider | None = None,
        audit_logger: PHIAuditLogger | None = None,
        telemetry: TelemetryCollector | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.validate_production_security()
        self.settings.validate_llm_endpoint_baa()
        audit_dsn = (
            self.settings.postgres_dsn
            if self.settings.persistence_backend == "postgres"
            else None
        )
        self.audit = audit_logger or PHIAuditLogger(postgres_dsn=audit_dsn)
        self.telemetry = telemetry or TelemetryCollector()
        self.store = ImmutableSourceStore(
            self.settings, self.audit, asr_provider=asr_provider
        )
        self.extractor = extractor or build_extractor(self.settings)
        self.terminology = terminology_engine or ClosedWorldTerminologyEngine(self.settings)
        self.validator = validator or FHIRValidatorGate(self.settings)

    def certify_text(
        self,
        raw_text: str,
        document_type: DocumentType,
        *,
        encounter_meta: EncounterMetadata | None = None,
        word_timestamps: tuple[WordTimestamp, ...] = (),
        actor: str = "api-user",
    ) -> CertificationResult:
        """Run Stages 1-5 on raw clinical text (SOAP note or discharge summary)."""
        t0 = time.perf_counter()
        doc = self.store.ingest_text(
            raw_text,
            document_type,
            actor=actor,
            word_timestamps=word_timestamps,
        )
        return self._run_stages_2_to_5(doc, t0=t0, encounter_meta=encounter_meta, actor=actor)

    def certify_audio(
        self,
        audio_bytes: bytes,
        filename: str,
        document_type: DocumentType,
        *,
        encounter_meta: EncounterMetadata | None = None,
        medical_vocab: tuple[str, ...] = DEFAULT_MEDICAL_VOCABULARY,
        actor: str = "api-user",
    ) -> CertificationResult:
        """Run Stages 1-5 on an uploaded clinical audio recording (.wav, .mp3, .m4a)."""
        t0 = time.perf_counter()
        doc = self.store.ingest_audio(
            audio_bytes,
            filename,
            document_type,
            actor=actor,
            medical_vocab=medical_vocab,
        )
        return self._run_stages_2_to_5(doc, t0=t0, encounter_meta=encounter_meta, actor=actor)

    def _run_stages_2_to_5(
        self,
        doc: ImmutableSourceDocument,
        *,
        t0: float,
        encounter_meta: EncounterMetadata | None,
        actor: str,
    ) -> CertificationResult:
        # Stage 2: Extractive Span & Assertion Engine
        extracted, stage2_events = self.extractor.extract(doc, telemetry=self.telemetry)

        # Stage 3: Closed-World Terminology Grounding + LASA Guardrail
        grounded, stage3_events = self.terminology.ground_all(
            extracted, telemetry=self.telemetry
        )

        # Stage 4: Schema-Constrained FHIR R4 Mapping
        bundle_dict, provenance_links = map_to_fhir_bundle(
            doc, grounded, encounter_meta=encounter_meta
        )

        # Stage 5: Deterministic Validation & Repair Loop
        verified_bundle, val_report, stage5_events = self.validator.validate_and_gate(
            bundle_dict, doc.document_type, telemetry=self.telemetry
        )

        unmapped = [g for g in grounded if g.status == "UNMAPPED"]
        lasa_alerts = [alert for g in grounded for alert in g.lasa_alerts]
        stopped_meds = [
            link
            for link, g in zip(
                provenance_links,
                [x for x in grounded if x.status == "MAPPED" and x.selected_concept is not None],
            )
            if g.entity.medication_action in {MedicationAction.STOPPED, MedicationAction.HOLD}
        ]

        # Never silently pass invalid FHIR payloads; also route LASA conflicts / unmapped items for review
        needs_review = (not val_report.valid) or bool(lasa_alerts) or bool(unmapped)
        status = "NEEDS_CLINICIAN_REVIEW" if needs_review else "CERTIFIED"

        self.telemetry.increment("documents.processed")
        if status == "CERTIFIED":
            self.telemetry.increment("documents.certified")
        else:
            self.telemetry.increment("documents.needs_clinician_review")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.telemetry.record_latency(latency_ms)

        self.audit.record(
            actor=actor,
            action="CERTIFY_CLINICAL_NOTE",
            document_id=doc.document_id,
            resource_hash=doc.sha256_hash,
            metadata={
                "status": status,
                "fhir_valid": val_report.valid,
                "lasa_alerts": len(lasa_alerts),
                "latency_ms": latency_ms,
            },
        )

        review_payload = ClinicianReviewPayload(
            document_id=doc.document_id,
            document_type=doc.document_type,
            review_status=status,
            source_text=doc.raw_text,
            source_sha256=doc.sha256_hash,
            provenance_links=provenance_links,
            unmapped_entities=unmapped,
            lasa_alerts=lasa_alerts,
            stopped_medications=stopped_meds,
            hallucination_catches=[*stage2_events, *stage3_events, *stage5_events],
            validation_report=val_report,
        )

        return CertificationResult(
            document_id=doc.document_id,
            status=status,
            fhir_bundle=verified_bundle,
            clinician_review=review_payload,
            latency_ms=latency_ms,
            metrics_snapshot=self.telemetry.snapshot(),
        )
