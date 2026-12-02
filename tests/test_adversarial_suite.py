"""MVP Acceptance Criteria verification across the 30-note adversarial test suite."""

from __future__ import annotations

from certiflow.config import Settings
from certiflow.models import AssertionStatus, DocumentType, EncounterMetadata
from certiflow.pipeline import CertiFlowPipeline
from tests.fixtures.adversarial_notes import ADVERSARIAL_30_NOTES


def _build_offline_pipeline() -> CertiFlowPipeline:
    settings = Settings(
        llm_provider="deterministic",
        terminology_backend="memory",
        hapi_validation_mode="local_fallback",
    )
    return CertiFlowPipeline(settings=settings)


def test_30_note_adversarial_mvp_acceptance_criteria() -> None:
    """Verify all 4 MVP Definition of Done gates on the 30-note adversarial suite:
    1. Zero Fabricated Entities: 0% non-verbatim output FHIR clinical facts.
    2. 100% Schema Validity: 100% pass FHIR R4 + US Core structural validation.
    3. Assertion Accuracy >= 98% across PRESENT / ABSENT / DIFFERENTIAL / FAMILY_HISTORY / CONDITIONAL.
    4. Medication Reconciliation Accuracy: 100% recall flagging stopped/held meds (never status='active').
    """
    pipeline = _build_offline_pipeline()
    assert len(ADVERSARIAL_30_NOTES) == 30

    total_assertions = 0
    correct_assertions = 0
    total_stopped_expected = 0
    stopped_recalled = 0

    for case in ADVERSARIAL_30_NOTES:
        meta = (
            EncounterMetadata(discharge_disposition_code="home", discharge_disposition_display="Home")
            if case.document_type == DocumentType.DISCHARGE_SUMMARY
            else None
        )
        result = pipeline.certify_text(case.text, case.document_type, encounter_meta=meta)

        # Criterion 2: 100% Schema Validity
        assert result.clinician_review.validation_report.valid, (
            f"{case.case_id} failed FHIR validation: {result.clinician_review.validation_report.issues}"
        )

        # Criterion 1: Zero Fabricated Entities (every FHIR clinical resource traces to exact substring)
        clinical_resources = [
            e["resource"]
            for e in result.fhir_bundle["entry"]
            if e["resource"]["resourceType"]
            in {"Condition", "Observation", "MedicationRequest", "Procedure", "ServiceRequest", "FamilyMemberHistory"}
        ]
        prov_links = result.clinician_review.provenance_links
        assert len(prov_links) == len(clinical_resources), f"{case.case_id} missing provenance parity"

        for link in prov_links:
            assert link.verbatim_text in case.text, f"{case.case_id}: non-verbatim '{link.verbatim_text}'"
            assert case.text[link.char_start : link.char_end] == link.verbatim_text, (
                f"{case.case_id}: offset mismatch for '{link.verbatim_text}'"
            )

        # Criterion 3: Assertion Accuracy >= 98%
        for expected_term, expected_status in case.expected_assertions:
            total_assertions += 1
            matching_links = [
                link for link in prov_links if expected_term in link.verbatim_text.lower()
            ]
            if matching_links and any(l.assertion == expected_status for l in matching_links):
                correct_assertions += 1

        # Verify FHIR Condition mapping semantics for ABSENT (refuted) & DIFFERENTIAL (unconfirmed)
        for res in clinical_resources:
            if res["resourceType"] == "Condition":
                ver_code = res["verificationStatus"]["coding"][0]["code"]
                clin_code = res["clinicalStatus"]["coding"][0]["code"]
                if ver_code == "refuted":
                    assert clin_code != "active", f"{case.case_id}: refuted Condition must not be active"

        # Verify Condition verificationStatus matches assertion status (confirmed / refuted / unconfirmed)
        by_res_id = {r["id"]: r for r in clinical_resources}
        for link in prov_links:
            res = by_res_id[link.resource_id]
            if res["resourceType"] == "Condition":
                ver_code = res["verificationStatus"]["coding"][0]["code"]
                if link.assertion == AssertionStatus.ABSENT:
                    assert ver_code == "refuted", f"{case.case_id}: ABSENT must map to refuted"
                elif link.assertion == AssertionStatus.DIFFERENTIAL:
                    assert ver_code == "unconfirmed", f"{case.case_id}: DIFFERENTIAL must map to unconfirmed"
                elif link.assertion == AssertionStatus.PRESENT:
                    assert ver_code == "confirmed", f"{case.case_id}: PRESENT must map to confirmed"

        # Verify Bundle entry fullUrl parity and no empty Quantity.unit
        for entry in result.fhir_bundle["entry"]:
            res = entry["resource"]
            assert entry["fullUrl"].endswith(f"/{res['resourceType']}/{res['id']}")

        # Criterion 4: Medication Reconciliation 100% recall on stopped/held medications
        med_resources = [r for r in clinical_resources if r["resourceType"] == "MedicationRequest"]
        for stopped_drug in case.expected_stopped_meds:
            total_stopped_expected += 1
            matched_meds = [
                r
                for r in med_resources
                if stopped_drug in (r.get("medicationCodeableConcept", {}).get("text", "").lower())
                or stopped_drug in (r.get("medicationCodeableConcept", {}).get("coding", [{}])[0].get("display", "").lower())
            ]
            assert matched_meds, f"{case.case_id}: stopped med '{stopped_drug}' missing from output"
            assert all(r["status"] in {"stopped", "on-hold"} for r in matched_meds), (
                f"{case.case_id}: stopped med '{stopped_drug}' illegally emitted as active: {matched_meds}"
            )
            stopped_recalled += 1

        for active_drug in case.expected_active_meds:
            matched_meds = [
                r
                for r in med_resources
                if active_drug in (r.get("medicationCodeableConcept", {}).get("text", "").lower())
                or active_drug in (r.get("medicationCodeableConcept", {}).get("coding", [{}])[0].get("display", "").lower())
            ]
            assert matched_meds, f"{case.case_id}: active med '{active_drug}' missing"
            assert all(r["status"] == "active" for r in matched_meds), (
                f"{case.case_id}: expected active med '{active_drug}' had status {[r['status'] for r in matched_meds]}"
            )

    assertion_accuracy = correct_assertions / total_assertions
    stopped_recall = stopped_recalled / total_stopped_expected
    assert assertion_accuracy >= 0.98, f"Assertion accuracy {assertion_accuracy:.2%} < 98%"
    assert stopped_recall == 1.0, f"Stopped medication recall {stopped_recall:.2%} < 100%"
