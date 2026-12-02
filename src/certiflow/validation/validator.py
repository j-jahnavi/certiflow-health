"""Stage 5 Deterministic FHIR R4 Validator Gate ($validate + US Core rules) & Repair Loop (FR-5.1, FR-5.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx
from fhir.resources.R4B.bundle import Bundle

from certiflow.config import Settings
from certiflow.models import (
    DocumentType,
    HallucinationCategory,
    HallucinationEvent,
    ValidationIssue,
    ValidationReport,
)
from certiflow.telemetry.metrics import TelemetryCollector

_COND_CLINICAL_CODES = {"active", "recurrence", "relapse", "inactive", "remission", "resolved"}
_COND_VERIF_CODES = {"unconfirmed", "provisional", "differential", "confirmed", "refuted", "entered-in-error"}
_MED_STATUS_CODES = {"active", "on-hold", "cancelled", "completed", "entered-in-error", "stopped", "draft", "unknown"}


class FHIRValidatorGate:
    """Validates FHIR Bundles via HAPI FHIR $validate and local US Core R4 structural rules."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _validate_with_hapi(self, bundle_dict: dict[str, Any]) -> tuple[bool, list[ValidationIssue]] | None:
        """Call local Dockerized HAPI FHIR R4 $validate endpoint; return None if unreachable in fallback mode."""
        if self.settings.hapi_validation_mode == "local_fallback":
            return None

        url = f"{self.settings.hapi_fhir_base_url.rstrip('/')}/Bundle/$validate"
        try:
            with httpx.Client(timeout=self.settings.hapi_timeout_seconds) as client:
                resp = client.post(
                    url,
                    json=bundle_dict,
                    headers={"Content-Type": "application/fhir+json", "Accept": "application/fhir+json"},
                )
        except httpx.HTTPError as exc:
            if self.settings.hapi_validation_mode == "hapi_only":
                return False, [
                    ValidationIssue(
                        severity="fatal",
                        location="HAPI_FHIR",
                        code="hapi-unreachable",
                        diagnostics=f"HAPI FHIR $validate endpoint unreachable: {exc}",
                    )
                ]
            return None

        issues: list[ValidationIssue] = []
        data = resp.json() if resp.content else {}
        if data.get("resourceType") == "OperationOutcome":
            for raw_issue in data.get("issue", []):
                sev = raw_issue.get("severity", "information")
                issues.append(
                    ValidationIssue(
                        severity=sev if sev in {"fatal", "error", "warning", "information"} else "error",
                        location=", ".join(raw_issue.get("expression", []) or raw_issue.get("location", []) or ["Bundle"]),
                        code=raw_issue.get("code", "structure"),
                        diagnostics=raw_issue.get("diagnostics", "HAPI FHIR validation issue."),
                    )
                )
        elif resp.status_code >= 400:
            issues.append(
                ValidationIssue(
                    severity="error",
                    location="Bundle",
                    code="http-error",
                    diagnostics=f"HAPI FHIR $validate returned HTTP {resp.status_code}",
                )
            )
        has_errors = any(i.severity in {"fatal", "error"} for i in issues)
        return (not has_errors), issues

    def _validate_local_us_core(
        self,
        bundle_dict: dict[str, Any],
        document_type: DocumentType,
    ) -> list[ValidationIssue]:
        """Deterministic Pydantic R4B + US Core R4 structural and mustSupport validator."""
        issues: list[ValidationIssue] = []
        try:
            Bundle.model_validate(bundle_dict)
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    severity="fatal",
                    location="Bundle",
                    code="pydantic-r4-schema",
                    diagnostics=str(exc),
                )
            )
            return issues

        if bundle_dict.get("type") != "document":
            issues.append(
                ValidationIssue(
                    severity="error",
                    location="Bundle.type",
                    code="bdl-document",
                    diagnostics="Bundle.type must be 'document'.",
                )
            )
        if not bundle_dict.get("identifier"):
            issues.append(
                ValidationIssue(
                    severity="error",
                    location="Bundle.identifier",
                    code="bdl-identifier",
                    diagnostics="Document Bundle must include Bundle.identifier.",
                )
            )
        if not bundle_dict.get("timestamp"):
            issues.append(
                ValidationIssue(
                    severity="error",
                    location="Bundle.timestamp",
                    code="bdl-timestamp",
                    diagnostics="Document Bundle must include Bundle.timestamp.",
                )
            )

        entries = bundle_dict.get("entry", [])
        if not entries:
            issues.append(
                ValidationIssue(
                    severity="fatal",
                    location="Bundle.entry",
                    code="bdl-empty",
                    diagnostics="Document Bundle must not be empty.",
                )
            )
            return issues

        first_res = entries[0].get("resource", {})
        if first_res.get("resourceType") != "Composition":
            issues.append(
                ValidationIssue(
                    severity="error",
                    location="Bundle.entry[0].resource",
                    code="bdl-11",
                    diagnostics="Document Bundle entry[0] must be a Composition resource.",
                )
            )
        else:
            expected_loinc = "18842-5" if document_type == DocumentType.DISCHARGE_SUMMARY else "11506-3"
            codings = first_res.get("type", {}).get("coding", [])
            if not any(c.get("code") == expected_loinc and c.get("system") == "http://loinc.org" for c in codings):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        location="Composition.type",
                        code="us-core-composition-type",
                        diagnostics=f"Composition.type must include LOINC {expected_loinc}.",
                    )
                )
            for req_field in ("status", "subject", "date", "author", "title"):
                if not first_res.get(req_field):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"Composition.{req_field}",
                            code="must-support-missing",
                            diagnostics=f"Composition.{req_field} is required.",
                        )
                    )

        # Index available resource references
        resource_refs: set[str] = set()
        provenance_targets: set[str] = set()
        clinical_refs: set[str] = set()

        for idx, entry in enumerate(entries):
            res = entry.get("resource", {})
            rtype = res.get("resourceType")
            rid = res.get("id")
            if rtype and rid:
                ref = f"{rtype}/{rid}"
                resource_refs.add(ref)
                if rtype in {"Condition", "Observation", "MedicationRequest", "Procedure", "ServiceRequest", "FamilyMemberHistory"}:
                    clinical_refs.add(ref)
            if rtype == "Provenance":
                for tgt in res.get("target", []):
                    if tgt.get("reference"):
                        provenance_targets.add(tgt["reference"])

            loc = f"Bundle.entry[{idx}].resource({rtype}/{rid})"
            if rtype in {"Patient", "Practitioner"}:
                names = res.get("name") or []
                if not names or not any(
                    isinstance(n, dict) and (n.get("family") or n.get("given")) for n in names
                ):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"{loc}.name",
                            code="us-core-6",
                            diagnostics=f"US Core {rtype}.name requires family and/or given name.",
                        )
                    )
            elif rtype == "Encounter":
                cls_code = (res.get("class") or {}).get("code")
                expected_cls = "IMP" if document_type == DocumentType.DISCHARGE_SUMMARY else "AMB"
                if cls_code != expected_cls:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"{loc}.class",
                            code="encounter-class-mismatch",
                            diagnostics=f"Expected Encounter.class='{expected_cls}' for {document_type.value}, got '{cls_code}'.",
                        )
                    )
                if document_type == DocumentType.DISCHARGE_SUMMARY:
                    if not (res.get("period") or {}).get("start") or not (res.get("period") or {}).get("end"):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                location=f"{loc}.period",
                                code="discharge-period-missing",
                                diagnostics="Discharge Summary inpatient Encounter requires period.start and period.end.",
                            )
                        )
                    if not (res.get("hospitalization") or {}).get("dischargeDisposition"):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                location=f"{loc}.hospitalization.dischargeDisposition",
                                code="discharge-disposition-missing",
                                diagnostics="Discharge Summary Encounter requires hospitalization.dischargeDisposition.",
                            )
                        )

            elif rtype == "Condition":
                clin = next(iter((res.get("clinicalStatus") or {}).get("coding", [])), {}).get("code")
                ver = next(iter((res.get("verificationStatus") or {}).get("coding", [])), {}).get("code")
                if clin not in _COND_CLINICAL_CODES:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"{loc}.clinicalStatus",
                            code="us-core-condition-clinical-status",
                            diagnostics=f"Invalid or missing Condition.clinicalStatus '{clin}'.",
                        )
                    )
                if ver not in _COND_VERIF_CODES:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"{loc}.verificationStatus",
                            code="us-core-condition-verif-status",
                            diagnostics=f"Invalid or missing Condition.verificationStatus '{ver}'.",
                        )
                    )
                # R4 invariant con-4
                if ver in {"refuted", "entered-in-error"} and clin in {"active", "recurrence", "relapse"}:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=loc,
                            code="con-4",
                            diagnostics="FHIR R4 con-4: refuted Condition must not have active clinicalStatus.",
                        )
                    )
                if not res.get("code") or not res.get("subject"):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=loc,
                            code="us-core-must-support",
                            diagnostics="Condition requires code and subject.",
                        )
                    )

            elif rtype == "MedicationRequest":
                status = res.get("status")
                if status not in _MED_STATUS_CODES:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"{loc}.status",
                            code="invalid-med-status",
                            diagnostics=f"Invalid MedicationRequest.status '{status}'.",
                        )
                    )
                for req in ("intent", "subject", "authoredOn", "requester"):
                    if not res.get(req):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                location=f"{loc}.{req}",
                                code="us-core-must-support",
                                diagnostics=f"US Core MedicationRequest requires {req}.",
                            )
                        )
                if not res.get("medicationCodeableConcept") and not res.get("medicationReference"):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            location=f"{loc}.medication[x]",
                            code="us-core-must-support",
                            diagnostics="US Core MedicationRequest requires medication[x].",
                        )
                    )

            elif rtype == "Observation":
                for req in ("status", "category", "code", "subject"):
                    if not res.get(req):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                location=f"{loc}.{req}",
                                code="us-core-must-support",
                                diagnostics=f"US Core Observation requires {req}.",
                            )
                        )
                vq = res.get("valueQuantity")
                if isinstance(vq, dict):
                    if "unit" in vq and vq.get("unit") == "":
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                location=f"{loc}.valueQuantity.unit",
                                code="ele-1",
                                diagnostics="FHIR Quantity.unit must not be an empty string.",
                            )
                        )
                    cat_codes = {
                        c.get("code")
                        for cat in res.get("category", [])
                        for c in cat.get("coding", [])
                    }
                    if "vital-signs" in cat_codes and (
                        vq.get("system") != "http://unitsofmeasure.org" or not vq.get("code")
                    ):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                location=f"{loc}.valueQuantity",
                                code="us-core-vital-signs-ucum",
                                diagnostics="US Core Vital Signs Observation.valueQuantity requires UCUM system and code.",
                            )
                        )

        # FR-5.3 Check every clinical resource has Provenance
        missing_prov = sorted(clinical_refs - provenance_targets)
        for ref in missing_prov:
            issues.append(
                ValidationIssue(
                    severity="error",
                    location=ref,
                    code="missing-provenance",
                    diagnostics=f"Clinical resource {ref} is missing a corresponding Provenance resource.",
                )
            )

        return issues

    def _repair_once(self, bundle_dict: dict[str, Any]) -> dict[str, Any]:
        """Single targeted deterministic repair pass for repairable mustSupport fields (FR-5.2)."""
        repaired = dict(bundle_dict)
        now_iso = datetime.now(timezone.utc).isoformat()
        if not repaired.get("timestamp"):
            repaired["timestamp"] = now_iso
        if not repaired.get("identifier"):
            repaired["identifier"] = {
                "system": "https://certiflowhealth.in/bundles",
                "value": repaired.get("id", "bundle-repaired"),
            }

        patient_ref = "Patient/patient-zero-phi"
        pract_ref = "Practitioner/practitioner-certiflow"
        for entry in repaired.get("entry", []):
            res = entry.get("resource", {})
            if res.get("resourceType") == "Patient" and res.get("id"):
                patient_ref = f"Patient/{res['id']}"
            elif res.get("resourceType") == "Practitioner" and res.get("id"):
                pract_ref = f"Practitioner/{res['id']}"

        for entry in repaired.get("entry", []):
            res = entry.get("resource", {})
            rtype = res.get("resourceType")
            if rtype == "Condition":
                ver = next(iter((res.get("verificationStatus") or {}).get("coding", [])), {}).get("code")
                clin = next(iter((res.get("clinicalStatus") or {}).get("coding", [])), {}).get("code")
                if ver in {"refuted", "entered-in-error"} and clin in {"active", "recurrence", "relapse"}:
                    res["clinicalStatus"] = {
                        "coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "inactive"}]
                    }
            elif rtype == "MedicationRequest":
                res.setdefault("authoredOn", now_iso)
                res.setdefault("requester", {"reference": pract_ref})
                res.setdefault("subject", {"reference": patient_ref})
            elif rtype == "Observation":
                res.setdefault("status", "final")
                res.setdefault("subject", {"reference": patient_ref})

        return repaired

    def validate_and_gate(
        self,
        bundle_dict: dict[str, Any],
        document_type: DocumentType,
        telemetry: TelemetryCollector | None = None,
    ) -> tuple[dict[str, Any], ValidationReport, list[HallucinationEvent]]:
        """Validate Bundle against HAPI FHIR $validate & US Core R4; trigger <=1 repair pass (FR-5.2)."""
        events: list[HallucinationEvent] = []

        def run_checks(payload: dict[str, Any]) -> tuple[bool, ValidationReport]:
            local_issues = self._validate_local_us_core(payload, document_type)
            hapi_res = self._validate_with_hapi(payload)
            if hapi_res is None:
                all_issues = local_issues
                source = "local_us_core_r4"
            else:
                _, hapi_issues = hapi_res
                all_issues = [*local_issues, *hapi_issues]
                source = "hapi_and_local"
            is_valid = not any(i.severity in {"fatal", "error"} for i in all_issues)
            return is_valid, ValidationReport(
                valid=is_valid,
                validator_source=source,
                issues=all_issues,
            )

        valid, report = run_checks(bundle_dict)
        if valid or self.settings.max_repair_attempts <= 0:
            if not valid:
                for issue in report.issues:
                    if issue.severity in {"fatal", "error"}:
                        ev = HallucinationEvent(
                            category=HallucinationCategory.FHIR_VALIDATION_ERROR,
                            stage="STAGE_5_VALIDATION",
                            detail=f"{issue.location}: {issue.diagnostics}",
                            rejected_value=issue.code,
                        )
                        events.append(ev)
                        if telemetry:
                            telemetry.record_hallucination(ev)
            return bundle_dict, report, events

        # Targeted single repair pass
        if telemetry:
            telemetry.increment("validation.repair_attempts")
        repaired_bundle = self._repair_once(bundle_dict)
        valid_after, report_after = run_checks(repaired_bundle)
        report_after.repair_attempted = True
        report_after.repair_succeeded = valid_after

        if not valid_after:
            for issue in report_after.issues:
                if issue.severity in {"fatal", "error"}:
                    ev = HallucinationEvent(
                        category=HallucinationCategory.FHIR_VALIDATION_ERROR,
                        stage="STAGE_5_VALIDATION",
                        detail=f"Post-repair failure at {issue.location}: {issue.diagnostics}",
                        rejected_value=issue.code,
                    )
                    events.append(ev)
                    if telemetry:
                        telemetry.record_hallucination(ev)

        return repaired_bundle, report_after, events
