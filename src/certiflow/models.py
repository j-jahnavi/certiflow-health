"""Core typed data models for all five CertiFlow Health certification stages."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentType(str, Enum):
    """Clinical document workflows supported by Stage 4 FHIR profiles (FR-4.2)."""

    SOAP_NOTE = "SOAP_NOTE"
    DISCHARGE_SUMMARY = "DISCHARGE_SUMMARY"


class SourceModality(str, Enum):
    TEXT = "TEXT"
    AUDIO = "AUDIO"


class EntityCategory(str, Enum):
    """Clinical entity types extracted in Stage 2 (FR-2.1)."""

    CONDITION = "CONDITION"
    SYMPTOM = "SYMPTOM"
    VITAL = "VITAL"
    LAB = "LAB"
    MEDICATION = "MEDICATION"
    PROCEDURE = "PROCEDURE"
    FOLLOW_UP = "FOLLOW_UP"


class AssertionStatus(str, Enum):
    """Assertion status required by FR-2.3."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    DIFFERENTIAL = "DIFFERENTIAL"
    FAMILY_HISTORY = "FAMILY_HISTORY"
    CONDITIONAL = "CONDITIONAL"


class Temporality(str, Enum):
    """Temporal status required by FR-2.3."""

    ACUTE_CURRENT = "ACUTE_CURRENT"
    HISTORICAL = "HISTORICAL"
    PLANNED = "PLANNED"


class MedicationAction(str, Enum):
    """Medication reconciliation status for discharge summaries & SOAP notes."""

    ACTIVE = "ACTIVE"
    NEW = "NEW"
    STOPPED = "STOPPED"
    HOLD = "HOLD"
    HISTORICAL = "HISTORICAL"


class TerminologySystem(str, Enum):
    """Closed-world coding systems supported by Stage 3."""

    SNOMED_CT = "http://snomed.info/sct"
    RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
    LOINC = "http://loinc.org"


class HallucinationCategory(str, Enum):
    """Structured telemetry categories for NFR-3 hallucination catches."""

    SUBSTRING_MISMATCH = "SUBSTRING_MISMATCH"
    OFFSET_MISMATCH = "OFFSET_MISMATCH"
    UNGROUNDED_CODE = "UNGROUNDED_CODE"
    LOW_CONFIDENCE_UNMAPPED = "LOW_CONFIDENCE_UNMAPPED"
    LASA_CONFLICT = "LASA_CONFLICT"
    FHIR_VALIDATION_ERROR = "FHIR_VALIDATION_ERROR"


class WordTimestamp(BaseModel):
    """Word-level ASR alignment metadata (FR-1.2)."""

    model_config = ConfigDict(frozen=True)

    word: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class ImmutableSourceDocument(BaseModel):
    """Stage 1 immutable source record with strict character indexing (FR-1.3)."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(default_factory=lambda: f"doc-{uuid4().hex[:12]}")
    document_type: DocumentType
    modality: SourceModality
    raw_text: str
    sha256_hash: str
    word_timestamps: tuple[WordTimestamp, ...] = ()
    asr_provider: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    encrypted_payload_b64: str | None = None

    @field_validator("raw_text")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("raw_text must be non-empty.")
        return value


class CandidateSpan(BaseModel):
    """Raw extractive span proposed by an LLM or extractor before Layer 1 quote verification."""

    verbatim_text: str
    char_start: int | None = None
    char_end: int | None = None
    category: EntityCategory
    assertion: AssertionStatus = AssertionStatus.PRESENT
    temporality: Temporality = Temporality.ACUTE_CURRENT
    medication_action: MedicationAction | None = None
    dose_text: str | None = None
    frequency_text: str | None = None
    route_text: str | None = None
    value_text: str | None = None
    unit_text: str | None = None
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class ExtractedEntity(BaseModel):
    """Verified Stage 2 entity guaranteed to match raw_text[char_start:char_end] verbatim."""

    model_config = ConfigDict(frozen=True)

    entity_id: str = Field(default_factory=lambda: f"ent-{uuid4().hex[:10]}")
    verbatim_text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    context_sentence: str
    category: EntityCategory
    assertion: AssertionStatus
    temporality: Temporality
    medication_action: MedicationAction | None = None
    dose_text: str | None = None
    frequency_text: str | None = None
    route_text: str | None = None
    value_text: str | None = None
    unit_text: str | None = None
    audio_timestamp_start: float | None = None
    audio_timestamp_end: float | None = None
    asr_confidence: float | None = None
    extraction_confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class HallucinationEvent(BaseModel):
    """Logged whenever Anti-Hallucination Layers 1, 2, or 3 catch an error (NFR-3)."""

    event_id: str = Field(default_factory=lambda: f"hal-{uuid4().hex[:10]}")
    category: HallucinationCategory
    stage: Literal["STAGE_2_EXTRACTION", "STAGE_3_TERMINOLOGY", "STAGE_5_VALIDATION"]
    detail: str
    rejected_value: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TerminologyConcept(BaseModel):
    """Authoritative terminology concept from RxNorm, SNOMED CT, or LOINC."""

    model_config = ConfigDict(frozen=True)

    code: str
    display: str
    system: TerminologySystem
    semantic_tag: str
    synonyms: tuple[str, ...] = ()
    standard_strengths_mg: tuple[float, ...] = ()
    standard_forms: tuple[str, ...] = ()


class TerminologyCandidate(BaseModel):
    """Retrieved concept with hybrid lexical + dense similarity score."""

    concept: TerminologyConcept
    lexical_score: float = Field(ge=0.0, le=1.0)
    vector_score: float = Field(ge=0.0, le=1.0)
    hybrid_score: float = Field(ge=0.0, le=1.0)


class LASAAlert(BaseModel):
    """Look-Alike / Sound-Alike guardrail warning (FR-3.3)."""

    drug_a: str
    drug_b: str
    reason: str
    severity: Literal["HIGH", "MEDIUM"] = "HIGH"
    asr_confidence: float | None = None
    observed_dose: str | None = None
    expected_strengths_mg: tuple[float, ...] = ()


class GroundedEntity(BaseModel):
    """Stage 3 output linking a verified verbatim span to a closed-world concept (or UNMAPPED)."""

    entity: ExtractedEntity
    status: Literal["MAPPED", "UNMAPPED"]
    selected_concept: TerminologyConcept | None = None
    candidates: list[TerminologyCandidate] = Field(default_factory=list)
    grounding_confidence: float = Field(ge=0.0, le=1.0)
    lasa_alerts: list[LASAAlert] = Field(default_factory=list)
    needs_review: bool = False


class ProvenanceLink(BaseModel):
    """Frontend highlight & audit provenance record (FR-5.3)."""

    resource_id: str
    resource_type: str
    provenance_id: str
    entity_id: str
    verbatim_text: str
    char_start: int
    char_end: int
    audio_timestamp_start: float | None = None
    audio_timestamp_end: float | None = None
    confidence_score: float
    assertion: AssertionStatus
    temporality: Temporality
    terminology_code: str | None = None
    terminology_system: str | None = None
    terminology_display: str | None = None
    lasa_alerts: list[LASAAlert] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    """FHIR R4 / US Core validation diagnostic."""

    severity: Literal["fatal", "error", "warning", "information"]
    location: str
    code: str
    diagnostics: str


class ValidationReport(BaseModel):
    """Result of HAPI FHIR $validate + deterministic US Core checks (FR-5.1, FR-5.2)."""

    valid: bool
    validator_source: Literal["hapi_fhir", "local_us_core_r4", "hapi_and_local"]
    repair_attempted: bool = False
    repair_succeeded: bool = False
    issues: list[ValidationIssue] = Field(default_factory=list)


class ClinicianReviewPayload(BaseModel):
    """UI-ready clinician review artifact paired with the verified FHIR Bundle."""

    document_id: str
    document_type: DocumentType
    review_status: Literal["CERTIFIED", "NEEDS_CLINICIAN_REVIEW"]
    source_text: str
    source_sha256: str
    provenance_links: list[ProvenanceLink]
    unmapped_entities: list[GroundedEntity] = Field(default_factory=list)
    lasa_alerts: list[LASAAlert] = Field(default_factory=list)
    stopped_medications: list[ProvenanceLink] = Field(default_factory=list)
    hallucination_catches: list[HallucinationEvent] = Field(default_factory=list)
    validation_report: ValidationReport


class EncounterMetadata(BaseModel):
    """Optional clinical encounter context for SOAP or Discharge Summary profiles (FR-4.2)."""

    patient_id: str = "patient-zero-phi"
    patient_display: str = "De-identified Patient"
    practitioner_id: str = "practitioner-certiflow"
    practitioner_display: str = "Attending Clinician"
    encounter_id: str | None = None
    admission_datetime: datetime | None = None
    discharge_datetime: datetime | None = None
    discharge_disposition_code: str = "home"
    discharge_disposition_display: str = "Home"


class CertificationResult(BaseModel):
    """Top-level pipeline response returned by POST /api/v1/certify."""

    document_id: str
    status: Literal["CERTIFIED", "NEEDS_CLINICIAN_REVIEW"]
    fhir_bundle: dict[str, Any]
    clinician_review: ClinicianReviewPayload
    latency_ms: float
    metrics_snapshot: dict[str, int]
