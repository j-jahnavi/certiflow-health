"""Stage 4 Schema-Constrained FHIR R4 Bundle Mapper (FR-4.1, FR-4.2, FR-5.3)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fhir.resources.R4B.annotation import Annotation
from fhir.resources.R4B.bundle import Bundle, BundleEntry
from fhir.resources.R4B.codeableconcept import CodeableConcept
from fhir.resources.R4B.coding import Coding
from fhir.resources.R4B.composition import Composition, CompositionSection
from fhir.resources.R4B.condition import Condition
from fhir.resources.R4B.dosage import Dosage
from fhir.resources.R4B.encounter import Encounter, EncounterHospitalization
from fhir.resources.R4B.extension import Extension
from fhir.resources.R4B.familymemberhistory import (
    FamilyMemberHistory,
    FamilyMemberHistoryCondition,
)
from fhir.resources.R4B.identifier import Identifier
from fhir.resources.R4B.medicationrequest import MedicationRequest
from fhir.resources.R4B.meta import Meta
from fhir.resources.R4B.narrative import Narrative
from fhir.resources.R4B.observation import Observation, ObservationComponent
from fhir.resources.R4B.patient import Patient
from fhir.resources.R4B.period import Period
from fhir.resources.R4B.practitioner import Practitioner
from fhir.resources.R4B.procedure import Procedure
from fhir.resources.R4B.provenance import Provenance, ProvenanceAgent
from fhir.resources.R4B.quantity import Quantity
from fhir.resources.R4B.reference import Reference
from fhir.resources.R4B.servicerequest import ServiceRequest

from certiflow.models import (
    AssertionStatus,
    DocumentType,
    EncounterMetadata,
    EntityCategory,
    GroundedEntity,
    ImmutableSourceDocument,
    MedicationAction,
    ProvenanceLink,
    Temporality,
)

PROVENANCE_EXT_BASE = "https://certiflowhealth.in/fhir/StructureDefinition"
FHIR_BUNDLE_BASE = "https://certiflowhealth.in/fhir"

_UCUM_UNIT_MAP: dict[str, tuple[str, str]] = {
    "mmhg": ("mmHg", "mm[Hg]"),
    "bpm": ("/min", "/min"),
    "/min": ("/min", "/min"),
    "breaths/min": ("/min", "/min"),
    "%": ("%", "%"),
    "f": ("degF", "[degF]"),
    "°f": ("degF", "[degF]"),
    "c": ("Cel", "Cel"),
    "°c": ("Cel", "Cel"),
    "ng/ml": ("ng/mL", "ng/mL"),
    "pg/ml": ("pg/mL", "pg/mL"),
    "g/dl": ("g/dL", "g/dL"),
    "meq/l": ("mEq/L", "meq/L"),
    "mg/dl": ("mg/dL", "mg/dL"),
    "k/ul": ("10*3/uL", "10*3/uL"),
    "mmol/l": ("mmol/L", "mmol/L"),
    "ml/min": ("mL/min", "mL/min"),
}


def _build_quantity(num_val: float, unit_text: str | None) -> Quantity:
    """Build a FHIR R4 Quantity with UCUM coding when known and no empty unit strings."""
    cleaned = (unit_text or "").strip()
    if not cleaned:
        return Quantity(value=num_val)
    mapped = _UCUM_UNIT_MAP.get(cleaned.lower())
    if mapped:
        unit_display, ucum_code = mapped
        return Quantity(
            value=num_val,
            unit=unit_display,
            system="http://unitsofmeasure.org",
            code=ucum_code,
        )
    return Quantity(value=num_val, unit=cleaned)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:10]}"


def _build_provenance_resource(
    *,
    target_reference: str,
    grounded: GroundedEntity,
    source_sha256: str,
    practitioner_ref: str,
    recorded_iso: str,
) -> tuple[Provenance, str]:
    ent = grounded.entity
    prov_id = _make_id("prov")
    extensions: list[Extension] = [
        Extension(url=f"{PROVENANCE_EXT_BASE}/source-char-start", valueInteger=ent.char_start),
        Extension(url=f"{PROVENANCE_EXT_BASE}/source-char-end", valueInteger=ent.char_end),
        Extension(
            url=f"{PROVENANCE_EXT_BASE}/confidence-score",
            valueDecimal=round(grounded.grounding_confidence, 4),
        ),
        Extension(url=f"{PROVENANCE_EXT_BASE}/source-document-sha256", valueString=source_sha256),
    ]
    if ent.audio_timestamp_start is not None:
        extensions.append(
            Extension(
                url=f"{PROVENANCE_EXT_BASE}/audio-timestamp-start",
                valueDecimal=ent.audio_timestamp_start,
            )
        )
    if ent.audio_timestamp_end is not None:
        extensions.append(
            Extension(
                url=f"{PROVENANCE_EXT_BASE}/audio-timestamp-end",
                valueDecimal=ent.audio_timestamp_end,
            )
        )

    prov = Provenance(
        id=prov_id,
        target=[Reference(reference=target_reference)],
        recorded=recorded_iso,
        agent=[
            ProvenanceAgent(
                type=CodeableConcept(
                    coding=[
                        Coding(
                            system="http://terminology.hl7.org/CodeSystem/provenance-participant-type",
                            code="assembler",
                            display="Assembler",
                        )
                    ]
                ),
                who=Reference(reference=practitioner_ref),
            )
        ],
        extension=extensions,
    )
    return prov, prov_id


def _condition_statuses(assertion: AssertionStatus, temporality: Temporality) -> tuple[str, str]:
    """Return (clinicalStatus_code, verificationStatus_code) respecting HL7 R4 invariant con-4."""
    if assertion == AssertionStatus.ABSENT:
        return "inactive", "refuted"
    if assertion == AssertionStatus.DIFFERENTIAL:
        return "active", "unconfirmed"
    if assertion == AssertionStatus.CONDITIONAL:
        return "inactive", "provisional"
    if temporality == Temporality.HISTORICAL:
        return "resolved", "confirmed"
    return "active", "confirmed"


def _medication_status(grounded: GroundedEntity) -> str:
    """Guarantee stopped/discontinued/absent meds NEVER output as 'active' (MVP DoD)."""
    action = grounded.entity.medication_action
    if grounded.entity.assertion == AssertionStatus.ABSENT or action == MedicationAction.STOPPED:
        return "stopped"
    if action == MedicationAction.HOLD:
        return "on-hold"
    if action == MedicationAction.HISTORICAL:
        return "completed"
    return "active"


def _build_observation(
    grounded: GroundedEntity,
    *,
    patient_ref: str,
    encounter_ref: str,
    recorded_iso: str,
) -> Observation:
    ent = grounded.entity
    concept = grounded.selected_concept
    obs_id = _make_id("obs")
    is_vital = ent.category == EntityCategory.VITAL
    cat_code = "vital-signs" if is_vital else "laboratory"
    cat_display = "Vital Signs" if is_vital else "Laboratory"

    coding = (
        [Coding(system=concept.system.value, code=concept.code, display=concept.display)]
        if concept
        else []
    )
    code_cc = CodeableConcept(coding=coding or None, text=ent.verbatim_text)

    kwargs: dict[str, Any] = {
        "id": obs_id,
        "meta": Meta(
            profile=[
                "http://hl7.org/fhir/us/core/StructureDefinition/us-core-vital-signs"
                if is_vital
                else "http://hl7.org/fhir/us/core/StructureDefinition/us-core-observation-lab"
            ]
        ),
        "status": "final",
        "category": [
            CodeableConcept(
                coding=[
                    Coding(
                        system="http://terminology.hl7.org/CodeSystem/observation-category",
                        code=cat_code,
                        display=cat_display,
                    )
                ]
            )
        ],
        "code": code_cc,
        "subject": Reference(reference=patient_ref),
        "encounter": Reference(reference=encounter_ref),
        "effectiveDateTime": recorded_iso,
    }

    # Parse BP systolic/diastolic vs scalar numeric value
    if ent.value_text and "/" in ent.value_text:
        parts = ent.value_text.split("/", 1)
        try:
            sys_val = float(parts[0])
            dia_val = float(parts[1])
            kwargs["component"] = [
                ObservationComponent(
                    code=CodeableConcept(
                        coding=[Coding(system="http://loinc.org", code="8480-6", display="Systolic blood pressure")]
                    ),
                    valueQuantity=Quantity(value=sys_val, unit="mmHg", system="http://unitsofmeasure.org", code="mm[Hg]"),
                ),
                ObservationComponent(
                    code=CodeableConcept(
                        coding=[Coding(system="http://loinc.org", code="8462-4", display="Diastolic blood pressure")]
                    ),
                    valueQuantity=Quantity(value=dia_val, unit="mmHg", system="http://unitsofmeasure.org", code="mm[Hg]"),
                ),
            ]
        except ValueError:
            kwargs["valueString"] = ent.verbatim_text
    elif ent.value_text:
        try:
            num_val = float(ent.value_text)
            kwargs["valueQuantity"] = _build_quantity(num_val, ent.unit_text)
        except ValueError:
            kwargs["valueString"] = ent.verbatim_text
    else:
        kwargs["valueString"] = ent.verbatim_text

    if ent.assertion == AssertionStatus.ABSENT:
        kwargs["interpretation"] = [
            CodeableConcept(
                coding=[
                    Coding(
                        system="http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                        code="NEG",
                        display="Negative",
                    )
                ]
            )
        ]

    return Observation(**kwargs)


def map_to_fhir_bundle(
    document: ImmutableSourceDocument,
    grounded_entities: list[GroundedEntity],
    encounter_meta: EncounterMetadata | None = None,
) -> tuple[dict[str, Any], list[ProvenanceLink]]:
    """Map grounded clinical entities into a schema-validated FHIR R4 document Bundle (FR-4.1, FR-4.2)."""
    meta = encounter_meta or EncounterMetadata()
    now_iso = _now_iso()
    enc_id = meta.encounter_id or _make_id("enc")
    comp_id = _make_id("comp")
    bundle_id = _make_id("bundle")

    patient_ref = f"Patient/{meta.patient_id}"
    practitioner_ref = f"Practitioner/{meta.practitioner_id}"
    encounter_ref = f"Encounter/{enc_id}"

    patient_parts = [p for p in meta.patient_display.strip().split() if p]
    patient_family = patient_parts[-1] if patient_parts else "ZeroPHI"
    patient_given = patient_parts[:-1] if len(patient_parts) > 1 else ["De-identified"]
    patient = Patient(
        id=meta.patient_id,
        meta=Meta(profile=["http://hl7.org/fhir/us/core/StructureDefinition/us-core-patient"]),
        identifier=[Identifier(system="https://certiflowhealth.in/ids/zero-phi", value=meta.patient_id)],
        name=[{"text": meta.patient_display, "family": patient_family, "given": patient_given}],
        gender="unknown",
    )
    pract_parts = [p for p in meta.practitioner_display.strip().split() if p]
    pract_family = pract_parts[-1] if pract_parts else "Clinician"
    pract_given = pract_parts[:-1] if len(pract_parts) > 1 else ["Attending"]
    practitioner = Practitioner(
        id=meta.practitioner_id,
        meta=Meta(profile=["http://hl7.org/fhir/us/core/StructureDefinition/us-core-practitioner"]),
        identifier=[Identifier(system="http://hl7.org/fhir/sid/us-npi", value="1234567893")],
        name=[{"text": meta.practitioner_display, "family": pract_family, "given": pract_given}],
    )

    if document.document_type == DocumentType.DISCHARGE_SUMMARY:
        admit_iso = (meta.admission_datetime or document.created_at).isoformat()
        disch_iso = (meta.discharge_datetime or datetime.now(timezone.utc)).isoformat()
        encounter = Encounter(
            id=enc_id,
            meta=Meta(profile=["http://hl7.org/fhir/us/core/StructureDefinition/us-core-encounter"]),
            status="finished",
            class_fhir=Coding(
                system="http://terminology.hl7.org/CodeSystem/v3-ActCode",
                code="IMP",
                display="inpatient encounter",
            ),
            type=[
                CodeableConcept(
                    coding=[
                        Coding(
                            system="http://snomed.info/sct",
                            code="32485007",
                            display="Hospital admission",
                        )
                    ]
                )
            ],
            subject=Reference(reference=patient_ref),
            period=Period(start=admit_iso, end=disch_iso),
            hospitalization=EncounterHospitalization(
                dischargeDisposition=CodeableConcept(
                    coding=[
                        Coding(
                            system="http://terminology.hl7.org/CodeSystem/discharge-disposition",
                            code=meta.discharge_disposition_code,
                            display=meta.discharge_disposition_display,
                        )
                    ],
                    text=meta.discharge_disposition_display,
                )
            ),
        )
        comp_type = CodeableConcept(
            coding=[Coding(system="http://loinc.org", code="18842-5", display="Discharge summary")]
        )
        comp_title = "Inpatient Discharge Summary"
    else:
        encounter = Encounter(
            id=enc_id,
            meta=Meta(profile=["http://hl7.org/fhir/us/core/StructureDefinition/us-core-encounter"]),
            status="finished",
            class_fhir=Coding(
                system="http://terminology.hl7.org/CodeSystem/v3-ActCode",
                code="AMB",
                display="ambulatory",
            ),
            type=[
                CodeableConcept(
                    coding=[
                        Coding(
                            system="http://snomed.info/sct",
                            code="185349003",
                            display="Encounter for check up",
                        )
                    ]
                )
            ],
            subject=Reference(reference=patient_ref),
            period=Period(start=now_iso, end=now_iso),
        )
        comp_type = CodeableConcept(
            coding=[Coding(system="http://loinc.org", code="11506-3", display="Progress note")]
        )
        comp_title = "Outpatient SOAP Progress Note"

    clinical_entries: list[BundleEntry] = []
    provenance_entries: list[BundleEntry] = []
    provenance_links: list[ProvenanceLink] = []

    section_refs: dict[str, list[Reference]] = {
        "Problems and Diagnoses": [],
        "Medications": [],
        "Vital Signs and Laboratory Results": [],
        "Procedures and Plan": [],
        "Family History": [],
    }

    for g in grounded_entities:
        # Only ground entities into FHIR clinical resources when mapped to closed-world terminology
        # or explicitly retained with verbatim text when UNMAPPED? Wait: MVP DoD says
        # 0% of output FHIR resources contain facts not traceable via exact substring match;
        # unmapped items remain in ClinicianReviewPayload.unmapped_entities and/or mapped when code exists.
        if g.status == "UNMAPPED" or g.selected_concept is None:
            continue

        ent = g.entity
        concept = g.selected_concept
        coding = Coding(system=concept.system.value, code=concept.code, display=concept.display)

        res_obj: Any = None
        res_type = ""
        res_id = ""
        section_name = "Problems and Diagnoses"

        if ent.category in {EntityCategory.CONDITION, EntityCategory.SYMPTOM}:
            if ent.assertion == AssertionStatus.FAMILY_HISTORY:
                res_id = _make_id("fmh")
                res_type = "FamilyMemberHistory"
                section_name = "Family History"
                res_obj = FamilyMemberHistory(
                    id=res_id,
                    status="completed",
                    patient=Reference(reference=patient_ref),
                    relationship=CodeableConcept(
                        coding=[
                            Coding(
                                system="http://terminology.hl7.org/CodeSystem/v3-RoleCode",
                                code="FAMMEMB",
                                display="family member",
                            )
                        ]
                    ),
                    condition=[
                        FamilyMemberHistoryCondition(
                            code=CodeableConcept(coding=[coding], text=ent.verbatim_text)
                        )
                    ],
                )
            else:
                res_id = _make_id("cond")
                res_type = "Condition"
                section_name = "Problems and Diagnoses"
                clin_code, ver_code = _condition_statuses(ent.assertion, ent.temporality)
                res_obj = Condition(
                    id=res_id,
                    meta=Meta(
                        profile=[
                            "http://hl7.org/fhir/us/core/StructureDefinition/us-core-condition-problems-health-concerns"
                        ]
                    ),
                    clinicalStatus=CodeableConcept(
                        coding=[
                            Coding(
                                system="http://terminology.hl7.org/CodeSystem/condition-clinical",
                                code=clin_code,
                            )
                        ]
                    ),
                    verificationStatus=CodeableConcept(
                        coding=[
                            Coding(
                                system="http://terminology.hl7.org/CodeSystem/condition-ver-status",
                                code=ver_code,
                            )
                        ]
                    ),
                    category=[
                        CodeableConcept(
                            coding=[
                                Coding(
                                    system="http://terminology.hl7.org/CodeSystem/condition-category",
                                    code="problem-list-item",
                                    display="Problem List Item",
                                )
                            ]
                        )
                    ],
                    code=CodeableConcept(coding=[coding], text=ent.verbatim_text),
                    subject=Reference(reference=patient_ref),
                    encounter=Reference(reference=encounter_ref),
                    recordedDate=now_iso,
                )

        elif ent.category == EntityCategory.MEDICATION:
            res_id = _make_id("medreq")
            res_type = "MedicationRequest"
            section_name = "Medications"
            med_status = _medication_status(g)
            dosage_list = [Dosage(text=ent.verbatim_text)]
            notes = (
                [Annotation(text=f"Medication reconciliation status: {ent.medication_action.value}")]
                if ent.medication_action
                else None
            )
            kwargs_med: dict[str, Any] = {
                "id": res_id,
                "meta": Meta(
                    profile=[
                        "http://hl7.org/fhir/us/core/StructureDefinition/us-core-medicationrequest"
                    ]
                ),
                "status": med_status,
                "intent": "order",
                "medicationCodeableConcept": CodeableConcept(coding=[coding], text=ent.verbatim_text),
                "subject": Reference(reference=patient_ref),
                "encounter": Reference(reference=encounter_ref),
                "authoredOn": now_iso,
                "requester": Reference(reference=practitioner_ref),
                "dosageInstruction": dosage_list,
            }
            if med_status == "stopped":
                kwargs_med["statusReason"] = CodeableConcept(
                    coding=[
                        Coding(
                            system="http://terminology.hl7.org/CodeSystem/medicationrequest-status-reason",
                            code="altchoice",
                            display="Discontinued or replaced in clinical note",
                        )
                    ],
                    text="Stopped / Discontinued",
                )
            if notes:
                kwargs_med["note"] = notes
            res_obj = MedicationRequest(**kwargs_med)

        elif ent.category in {EntityCategory.VITAL, EntityCategory.LAB}:
            res_obj = _build_observation(
                g,
                patient_ref=patient_ref,
                encounter_ref=encounter_ref,
                recorded_iso=now_iso,
            )
            res_type = "Observation"
            res_id = res_obj.id
            section_name = "Vital Signs and Laboratory Results"

        elif ent.category == EntityCategory.PROCEDURE and ent.temporality != Temporality.PLANNED and ent.assertion == AssertionStatus.PRESENT:
            res_id = _make_id("proc")
            res_type = "Procedure"
            section_name = "Procedures and Plan"
            res_obj = Procedure(
                id=res_id,
                meta=Meta(profile=["http://hl7.org/fhir/us/core/StructureDefinition/us-core-procedure"]),
                status="completed",
                code=CodeableConcept(coding=[coding], text=ent.verbatim_text),
                subject=Reference(reference=patient_ref),
                encounter=Reference(reference=encounter_ref),
                performedDateTime=now_iso,
            )

        else:
            # Planned Procedure, Differential/Conditional Procedure, or Follow-Up -> ServiceRequest
            res_id = _make_id("sr")
            res_type = "ServiceRequest"
            section_name = "Procedures and Plan"
            res_obj = ServiceRequest(
                id=res_id,
                status="active",
                intent="plan" if ent.temporality == Temporality.PLANNED else "order",
                code=CodeableConcept(coding=[coding], text=ent.verbatim_text),
                subject=Reference(reference=patient_ref),
                encounter=Reference(reference=encounter_ref),
                authoredOn=now_iso,
                requester=Reference(reference=practitioner_ref),
                note=[Annotation(text=ent.verbatim_text)],
            )

        full_ref = f"{res_type}/{res_id}"
        section_refs[section_name].append(Reference(reference=full_ref))
        clinical_entries.append(
            BundleEntry(fullUrl=f"{FHIR_BUNDLE_BASE}/{res_type}/{res_id}", resource=res_obj)
        )

        prov, prov_id = _build_provenance_resource(
            target_reference=full_ref,
            grounded=g,
            source_sha256=document.sha256_hash,
            practitioner_ref=practitioner_ref,
            recorded_iso=now_iso,
        )
        provenance_entries.append(
            BundleEntry(fullUrl=f"{FHIR_BUNDLE_BASE}/Provenance/{prov_id}", resource=prov)
        )
        provenance_links.append(
            ProvenanceLink(
                resource_id=res_id,
                resource_type=res_type,
                provenance_id=prov_id,
                entity_id=ent.entity_id,
                verbatim_text=ent.verbatim_text,
                char_start=ent.char_start,
                char_end=ent.char_end,
                audio_timestamp_start=ent.audio_timestamp_start,
                audio_timestamp_end=ent.audio_timestamp_end,
                confidence_score=g.grounding_confidence,
                assertion=ent.assertion,
                temporality=ent.temporality,
                terminology_code=concept.code,
                terminology_system=concept.system.value,
                terminology_display=concept.display,
                lasa_alerts=g.lasa_alerts,
            )
        )

    sections = [
        CompositionSection(title=title, entry=refs)
        for title, refs in section_refs.items()
        if refs
    ]
    if not sections:
        sections = [
            CompositionSection(
                title="Clinical Note Summary",
                text=Narrative(
                    status="empty",
                    div='<div xmlns="http://www.w3.org/1999/xhtml">No grounded clinical entries mapped.</div>',
                ),
                emptyReason=CodeableConcept(
                    coding=[
                        Coding(
                            system="http://terminology.hl7.org/CodeSystem/list-empty-reason",
                            code="nilknown",
                            display="Nil Known",
                        )
                    ]
                ),
            )
        ]

    composition = Composition(
        id=comp_id,
        status="final",
        type=comp_type,
        subject=Reference(reference=patient_ref),
        encounter=Reference(reference=encounter_ref),
        date=now_iso,
        author=[Reference(reference=practitioner_ref)],
        title=comp_title,
        section=sections,
    )

    entries: list[BundleEntry] = [
        BundleEntry(fullUrl=f"{FHIR_BUNDLE_BASE}/Composition/{comp_id}", resource=composition),
        BundleEntry(fullUrl=f"{FHIR_BUNDLE_BASE}/Patient/{meta.patient_id}", resource=patient),
        BundleEntry(fullUrl=f"{FHIR_BUNDLE_BASE}/Practitioner/{meta.practitioner_id}", resource=practitioner),
        BundleEntry(fullUrl=f"{FHIR_BUNDLE_BASE}/Encounter/{enc_id}", resource=encounter),
        *clinical_entries,
        *provenance_entries,
    ]

    bundle = Bundle(
        id=bundle_id,
        identifier=Identifier(system="https://certiflowhealth.in/bundles", value=bundle_id),
        type="document",
        timestamp=now_iso,
        entry=entries,
    )
    return bundle.model_dump(mode="json", exclude_none=True), provenance_links
