"""Unit & integration tests for Anti-Hallucination Layers 1-3, LASA, ASR, Security, Repair, and NFR-1 Latency."""

from __future__ import annotations

import io
import json
import time
import wave

import pytest

from certiflow.api.app import create_app
from certiflow.config import Settings
from certiflow.extraction.verifier import verify_and_ground_spans
from certiflow.ingestion.asr import MockMedicalASRProvider, _build_word_timestamps_from_text
from certiflow.models import (
    AssertionStatus,
    CandidateSpan,
    DocumentType,
    EntityCategory,
    ExtractedEntity,
    HallucinationCategory,
    ImmutableSourceDocument,
    MedicationAction,
    SourceModality,
    Temporality,
)
from certiflow.pipeline import CertiFlowPipeline
from certiflow.security.crypto import (
    assert_baa_zero_retention_url,
    decrypt_text_aes256,
    encrypt_text_aes256,
    sha256_hex,
)
from certiflow.telemetry.metrics import TelemetryCollector
from certiflow.terminology.index import ClosedWorldTerminologyEngine, _ClosedWorldSelectionSchema
from certiflow.validation.validator import FHIRValidatorGate


def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


def test_layer1_quote_check_rejects_fabricated_span_and_fixes_bad_offset() -> None:
    raw = "Patient has acute chest pain and denies fever."
    doc = ImmutableSourceDocument(
        document_type=DocumentType.SOAP_NOTE,
        modality=SourceModality.TEXT,
        raw_text=raw,
        sha256_hash=sha256_hex(raw),
    )
    telemetry = TelemetryCollector()
    candidates = [
        # Fabricated entity not in raw_text -> MUST be discarded (FR-2.2)
        CandidateSpan(
            verbatim_text="metastatic lung cancer",
            category=EntityCategory.CONDITION,
            assertion=AssertionStatus.PRESENT,
        ),
        # Real substring with corrupted offset -> logged OFFSET_MISMATCH and re-anchored
        CandidateSpan(
            verbatim_text="chest pain",
            char_start=0,
            char_end=10,
            category=EntityCategory.SYMPTOM,
            assertion=AssertionStatus.PRESENT,
        ),
    ]
    verified, events = verify_and_ground_spans(doc, candidates, telemetry=telemetry)
    assert len(verified) == 1
    assert verified[0].verbatim_text == "chest pain"
    assert raw[verified[0].char_start : verified[0].char_end] == "chest pain"

    categories = {e.category for e in events}
    assert HallucinationCategory.SUBSTRING_MISMATCH in categories
    assert HallucinationCategory.OFFSET_MISMATCH in categories
    assert telemetry.snapshot()["hallucination.SUBSTRING_MISMATCH"] == 1


def test_layer2_closed_world_blocks_llm_invented_code() -> None:
    settings = Settings(llm_provider="deterministic", terminology_backend="memory")
    engine = ClosedWorldTerminologyEngine(settings)
    telemetry = TelemetryCollector()
    entity = ExtractedEntity(
        verbatim_text="hypertension",
        char_start=11,
        char_end=23,
        context_sentence="History of hypertension.",
        category=EntityCategory.CONDITION,
        assertion=AssertionStatus.PRESENT,
        temporality=Temporality.ACUTE_CURRENT,
    )
    # Simulate an LLM attempting to emit an ungrounded SNOMED/ICD code not in candidates
    rogue_selection = _ClosedWorldSelectionSchema(
        decision="SELECT",
        candidate_index=0,
        proposed_code="99999999-HALLUCINATED",
        confidence=0.99,
    )
    grounded, events = engine.ground_entity(
        entity, telemetry=telemetry, override_selection=rogue_selection
    )
    assert grounded.status == "UNMAPPED"
    assert grounded.selected_concept is None
    assert grounded.needs_review is True
    assert any(e.category == HallucinationCategory.UNGROUNDED_CODE for e in events)


def test_lasa_guardrail_flags_low_asr_confidence_and_dosage_mismatch() -> None:
    # Case A: Low ASR confidence on hydralazine (LASA pair with hydroxyzine)
    transcript = "Started hydralazine 25 mg PO TID for blood pressure."
    timestamps = _build_word_timestamps_from_text(
        transcript, word_confidences={"hydralazine": 0.61}
    )
    asr = MockMedicalASRProvider(
        override_text=transcript,
        word_confidences={"hydralazine": 0.61},
    )
    pipeline = CertiFlowPipeline(
        settings=Settings(
            llm_provider="deterministic",
            terminology_backend="memory",
            hapi_validation_mode="local_fallback",
        ),
        asr_provider=asr,
    )
    wav_bytes = _make_wav_bytes(1.5)
    res_asr = pipeline.certify_audio(wav_bytes, "dictation.wav", DocumentType.SOAP_NOTE)
    assert res_asr.status == "NEEDS_CLINICIAN_REVIEW"
    assert len(res_asr.clinician_review.lasa_alerts) >= 1
    assert any("hydrALAZINE" in a.drug_a and "hydroxyzine" in a.drug_b for a in res_asr.clinician_review.lasa_alerts)
    assert any(
        link.audio_timestamp_start is not None and link.audio_timestamp_end is not None
        for link in res_asr.clinician_review.provenance_links
    )

    # Case B: Dosage mismatch on Celexa 200 mg (200 mg is Celebrex strength, Celexa is 10/20/40 mg)
    res_dose = pipeline.certify_text("Continue Celexa 200 mg daily.", DocumentType.SOAP_NOTE)
    assert res_dose.status == "NEEDS_CLINICIAN_REVIEW"
    assert any("citalopram" in a.drug_a and "celecoxib" in a.drug_b for a in res_dose.clinician_review.lasa_alerts)
    assert len(timestamps) > 0


def test_stage5_repair_loop_and_auto_rejection() -> None:
    settings = Settings(hapi_validation_mode="local_fallback", max_repair_attempts=1)
    gate = FHIRValidatorGate(settings)
    telemetry = TelemetryCollector()

    # Construct a Bundle missing timestamp & MedicationRequest.requester (repairable)
    pipeline = CertiFlowPipeline(settings=settings)
    res = pipeline.certify_text("Patient has hypertension. On lisinopril 10 mg daily.", DocumentType.SOAP_NOTE)
    broken_bundle = dict(res.fhir_bundle)
    broken_bundle.pop("timestamp", None)
    for entry in broken_bundle["entry"]:
        if entry["resource"]["resourceType"] == "MedicationRequest":
            entry["resource"].pop("requester", None)

    repaired, report, _ = gate.validate_and_gate(
        broken_bundle, DocumentType.SOAP_NOTE, telemetry=telemetry
    )
    assert report.repair_attempted is True
    assert report.repair_succeeded is True
    assert report.valid is True
    assert "timestamp" in repaired

    # Construct an unrepairable Bundle (wrong Composition LOINC code) -> must stay invalid (no silent pass!)
    unrepairable = dict(res.fhir_bundle)
    unrepairable["entry"][0]["resource"]["type"]["coding"][0]["code"] = "WRONG-LOINC"
    _, bad_report, events = gate.validate_and_gate(
        unrepairable, DocumentType.SOAP_NOTE, telemetry=telemetry
    )
    assert bad_report.valid is False
    assert any(e.category == HallucinationCategory.FHIR_VALIDATION_ERROR for e in events)


def test_security_aes256_baa_and_audit_chain() -> None:
    key = "super-secret-certiflow-aes256-key"
    raw = "Verbatim clinical note with special chars: BP 140/90 mmHg."
    enc = encrypt_text_aes256(raw, key)
    assert enc != raw
    assert decrypt_text_aes256(enc, key) == raw

    assert_baa_zero_retention_url("https://api.openai.com/v1", ("api.openai.com", "localhost"))
    with pytest.raises(PermissionError):
        assert_baa_zero_retention_url("https://untrusted-llm.example.com/v1", ("api.openai.com", "localhost"))

    pipeline = CertiFlowPipeline(settings=Settings(hapi_validation_mode="local_fallback"))
    pipeline.certify_text(raw, DocumentType.SOAP_NOTE)
    assert pipeline.audit.verify_chain() is True


def test_fastapi_endpoints_and_audio_rejection() -> None:
    from fastapi import HTTPException
    from certiflow.api.app import CertifyTextRequest

    app = create_app(
        Settings(
            llm_provider="deterministic",
            terminology_backend="memory",
            hapi_validation_mode="local_fallback",
        )
    )
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}

    health_body = routes["/health"]()
    assert health_body["status"] == "ok"

    cert_res = routes["/api/v1/certify/text"](
        CertifyTextRequest(
            raw_text="Discharge Summary: Discontinued lisinopril 20 mg due to hyperkalemia. Continue atorvastatin 40 mg daily.",
            document_type=DocumentType.DISCHARGE_SUMMARY,
        )
    )
    doc_id = cert_res.document_id
    assert cert_res.fhir_bundle["entry"][0]["resource"]["type"]["coding"][0]["code"] == "18842-5"

    src_body = routes["/api/v1/documents/{document_id}/source"](doc_id)
    assert src_body["sha256_hash"] == cert_res.clinician_review.source_sha256

    with pytest.raises(HTTPException) as not_found:
        routes["/api/v1/documents/{document_id}/source"]("doc-missing")
    assert not_found.value.status_code == 404

    with pytest.raises(ValueError, match="Unsupported audio format"):
        app.state.pipeline.certify_audio(b"OggS", "note.ogg", DocumentType.SOAP_NOTE)

    metrics_body = routes["/api/v1/metrics"]()
    assert metrics_body["counters"]["documents.processed"] >= 1

    audit_body = routes["/api/v1/audit"]()
    assert audit_body["chain_valid"] is True


def test_nfr1_latency_1500_word_note_under_8_seconds() -> None:
    base_paragraph = (
        "Patient presents with acute chest pain and shortness of breath. "
        "Denies fever or chills. History of hypertension and type 2 diabetes mellitus. "
        "Rule out pulmonary embolism. BP 138/86 mmHg, HR 88 bpm, SpO2 96%. "
        "Labs show troponin I 0.12 ng/mL, creatinine 1.1 mg/dL, potassium 4.2 mEq/L. "
        "Discontinued metformin 500 mg prior to contrast; continue lisinopril 10 mg daily. "
    )
    # ~60 words * 26 = ~1,560 words
    long_note = " ".join([base_paragraph] * 26)
    assert len(long_note.split()) >= 1500

    pipeline = CertiFlowPipeline(settings=Settings(hapi_validation_mode="local_fallback"))
    t0 = time.perf_counter()
    res = pipeline.certify_text(long_note, DocumentType.DISCHARGE_SUMMARY)
    elapsed = time.perf_counter() - t0

    assert elapsed < 8.0, f"Latency {elapsed:.2f}s exceeded 8.0s NFR-1 SLA"
    assert res.clinician_review.validation_report.valid is True


def test_postgres_dsn_normalization_for_psycopg() -> None:
    from certiflow.terminology.index import PgVectorTerminologyIndex

    idx = PgVectorTerminologyIndex("postgresql+psycopg://certiflow:certiflow@localhost:5432/certiflow_terminology")
    assert idx.dsn == "postgresql://certiflow:certiflow@localhost:5432/certiflow_terminology"


def test_web_ui_and_http_certification_flow() -> None:
    from pathlib import Path

    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    from certiflow.api.app import CertifyTextRequest

    app = create_app(
        Settings(
            llm_provider="deterministic",
            terminology_backend="memory",
            hapi_validation_mode="local_fallback",
        )
    )
    route_map = {r.path: r for r in app.routes}
    assert "/" in route_map
    assert "/static" in route_map

    home_resp = route_map["/"].endpoint()
    assert isinstance(home_resp, FileResponse)
    html_path = Path(home_resp.path)
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "CertiFlow Health" in html_text
    assert "/static/styles.css" in html_text
    assert "/static/app.js" in html_text

    static_app: StaticFiles = route_map["/static"].app
    css_full, _ = static_app.lookup_path("styles.css")
    js_full, _ = static_app.lookup_path("app.js")
    assert Path(css_full).is_file()
    assert Path(js_full).is_file()

    text_res = route_map["/api/v1/certify/text"].endpoint(
        CertifyTextRequest(
            raw_text="HPI: Acute chest pain, denies fever. Continue lisinopril 10 mg daily.",
            document_type=DocumentType.SOAP_NOTE,
            actor="clinician-web-ui",
        )
    )
    assert text_res.clinician_review.validation_report.valid is True
    assert len(text_res.clinician_review.provenance_links) >= 2

    audio_res = app.state.pipeline.certify_audio(
        _make_wav_bytes(1.0),
        "visit.wav",
        DocumentType.SOAP_NOTE,
        actor="clinician-web-ui",
    )
    assert audio_res.clinician_review.validation_report.valid is True
    assert route_map["/api/v1/metrics"].endpoint()["counters"]["documents.processed"] >= 2
    assert route_map["/api/v1/audit"].endpoint()["chain_valid"] is True


def test_production_security_guard_and_api_key_auth() -> None:
    import base64
    import os

    from fastapi import HTTPException

    bad_prod_settings = Settings(environment="production", api_auth_key="")
    with pytest.raises(ValueError, match="CERTIFLOW_API_AUTH_KEY"):
        bad_prod_settings.validate_production_security()

    bad_key_settings = Settings(environment="production", api_auth_key="cfh_test_key")
    with pytest.raises(ValueError, match="CERTIFLOW_ENCRYPTION_KEY_B64"):
        bad_key_settings.validate_production_security()

    real_aes_b64 = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")
    app = create_app(
        Settings(
            environment="production",
            api_auth_key="cfh_secret_prod_token",
            encryption_key_b64=real_aes_b64,
            hapi_validation_mode="local_fallback",
        )
    )
    route_map = {r.path: r for r in app.routes}
    assert route_map["/health"].endpoint()["auth_required"] is True

    certify_route = route_map["/api/v1/certify/text"]
    dep_fn = certify_route.dependant.dependencies[0].call

    with pytest.raises(HTTPException) as unauth:
        dep_fn(x_api_key=None, authorization=None)
    assert unauth.value.status_code == 401

    with pytest.raises(HTTPException) as wrong:
        dep_fn(x_api_key="wrong", authorization=None)
    assert wrong.value.status_code == 401

    dep_fn(x_api_key="cfh_secret_prod_token", authorization=None)
    dep_fn(x_api_key=None, authorization="Bearer cfh_secret_prod_token")
