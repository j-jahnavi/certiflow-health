"""Stage 2 Extractive Span & Assertion Engine (FR-2.1, FR-2.2, FR-2.3).

Supports both:
- `InstructorLLMExtractor`: `instructor` structured extraction with OpenAI/Anthropic BAA or vLLM.
- `DeterministicClinicalExtractor`: Zero-latency, high-precision rule & lexicon extractor.
"""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel, Field

from certiflow.config import Settings
from certiflow.extraction.verifier import verify_and_ground_spans
from certiflow.models import (
    AssertionStatus,
    CandidateSpan,
    EntityCategory,
    ExtractedEntity,
    HallucinationEvent,
    ImmutableSourceDocument,
    MedicationAction,
    Temporality,
)
from certiflow.security.crypto import assert_baa_zero_retention_url
from certiflow.telemetry.metrics import TelemetryCollector


class ClinicalExtractor(Protocol):
    """Protocol for Stage 2 clinical entity extractors."""

    def extract(
        self,
        document: ImmutableSourceDocument,
        telemetry: TelemetryCollector | None = None,
    ) -> tuple[list[ExtractedEntity], list[HallucinationEvent]]:
        """Extract and deterministically verify verbatim clinical entities."""


class _LLMExtractionEnvelope(BaseModel):
    """Constrained Pydantic envelope returned by `instructor` LLM structured output."""

    spans: list[CandidateSpan] = Field(default_factory=list)


class InstructorLLMExtractor:
    """Structured extractive span engine powered by `instructor` over BAA/self-hosted endpoints."""

    SYSTEM_PROMPT = (
        "You are a clinical extractive NLP engine. Extract clinical entities ONLY as exact "
        "verbatim substrings copied character-for-character from the input text. "
        "NEVER paraphrase, normalize, or generate terminology codes. "
        "Classify assertion (PRESENT, ABSENT, DIFFERENTIAL, FAMILY_HISTORY, CONDITIONAL) "
        "and temporality (ACUTE_CURRENT, HISTORICAL, PLANNED). "
        "For medications, explicitly classify medication_action (ACTIVE, NEW, STOPPED, HOLD, HISTORICAL)."
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        assert_baa_zero_retention_url(settings.llm_base_url, settings.allowed_llm_hosts)

    def _build_client(self):
        import instructor
        from openai import OpenAI

        extra_headers = {"X-Zero-Retention": "true"} if self.settings.zero_data_retention_header else {}
        if self.settings.llm_provider == "anthropic_baa":
            import anthropic  # type: ignore[import-not-found]

            return instructor.from_anthropic(
                anthropic.Anthropic(
                    api_key=self.settings.llm_api_key,
                    default_headers=extra_headers,
                    timeout=self.settings.llm_timeout_seconds,
                )
            )
        raw_client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key or "vllm-local",
            default_headers=extra_headers,
            timeout=self.settings.llm_timeout_seconds,
        )
        return instructor.from_openai(raw_client)

    def extract(
        self,
        document: ImmutableSourceDocument,
        telemetry: TelemetryCollector | None = None,
    ) -> tuple[list[ExtractedEntity], list[HallucinationEvent]]:
        client = self._build_client()
        result: _LLMExtractionEnvelope = client.chat.completions.create(
            model=self.settings.llm_model,
            response_model=_LLMExtractionEnvelope,
            temperature=0.0,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Document type: {document.document_type.value}\n\n{document.raw_text}",
                },
            ],
        )
        return verify_and_ground_spans(document, result.spans, telemetry=telemetry)


# ---------------------------------------------------------------------------
# Deterministic Clinical Extractor (high-precision baseline & offline engine)
# ---------------------------------------------------------------------------

_CONDITION_SYMPTOM_LEXICON: tuple[tuple[str, EntityCategory], ...] = (
    ("acute myocardial infarction", EntityCategory.CONDITION),
    ("myocardial infarction", EntityCategory.CONDITION),
    ("acute coronary syndrome", EntityCategory.CONDITION),
    ("non-st elevation myocardial infarction", EntityCategory.CONDITION),
    ("st-elevation myocardial infarction", EntityCategory.CONDITION),
    ("nstemi", EntityCategory.CONDITION),
    ("stemi", EntityCategory.CONDITION),
    ("pulmonary embolism", EntityCategory.CONDITION),
    ("deep vein thrombosis", EntityCategory.CONDITION),
    ("congestive heart failure", EntityCategory.CONDITION),
    ("heart failure", EntityCategory.CONDITION),
    ("atrial fibrillation", EntityCategory.CONDITION),
    ("coronary artery disease", EntityCategory.CONDITION),
    ("chronic kidney disease", EntityCategory.CONDITION),
    ("acute kidney injury", EntityCategory.CONDITION),
    ("community-acquired pneumonia", EntityCategory.CONDITION),
    ("bacterial pneumonia", EntityCategory.CONDITION),
    ("pneumonia", EntityCategory.CONDITION),
    ("hypertension", EntityCategory.CONDITION),
    ("hyperlipidemia", EntityCategory.CONDITION),
    ("type 2 diabetes mellitus", EntityCategory.CONDITION),
    ("diabetes mellitus", EntityCategory.CONDITION),
    ("diabetes", EntityCategory.CONDITION),
    ("hyperkalemia", EntityCategory.CONDITION),
    ("hypokalemia", EntityCategory.CONDITION),
    ("hyponatremia", EntityCategory.CONDITION),
    ("hypoxia", EntityCategory.CONDITION),
    ("sepsis", EntityCategory.CONDITION),
    ("copd exacerbation", EntityCategory.CONDITION),
    ("copd", EntityCategory.CONDITION),
    ("asthma", EntityCategory.CONDITION),
    ("cholecystitis", EntityCategory.CONDITION),
    ("pancreatitis", EntityCategory.CONDITION),
    ("appendicitis", EntityCategory.CONDITION),
    ("stroke", EntityCategory.CONDITION),
    ("breast cancer", EntityCategory.CONDITION),
    ("gastrointestinal bleeding", EntityCategory.CONDITION),
    ("anemia", EntityCategory.CONDITION),
    ("cellulitis", EntityCategory.CONDITION),
    ("urinary tract infection", EntityCategory.CONDITION),
    ("influenza", EntityCategory.CONDITION),
    ("pe", EntityCategory.CONDITION),
    ("dvt", EntityCategory.CONDITION),
    ("cad", EntityCategory.CONDITION),
    ("uti", EntityCategory.CONDITION),
    ("mi", EntityCategory.CONDITION),
    ("shortness of breath", EntityCategory.SYMPTOM),
    ("chest pain", EntityCategory.SYMPTOM),
    ("dyspnea", EntityCategory.SYMPTOM),
    ("orthopnea", EntityCategory.SYMPTOM),
    ("hemoptysis", EntityCategory.SYMPTOM),
    ("palpitations", EntityCategory.SYMPTOM),
    ("syncope", EntityCategory.SYMPTOM),
    ("dizziness", EntityCategory.SYMPTOM),
    ("lightheadedness", EntityCategory.SYMPTOM),
    ("abdominal pain", EntityCategory.SYMPTOM),
    ("nausea", EntityCategory.SYMPTOM),
    ("vomiting", EntityCategory.SYMPTOM),
    ("diarrhea", EntityCategory.SYMPTOM),
    ("fever", EntityCategory.SYMPTOM),
    ("chills", EntityCategory.SYMPTOM),
    ("cough", EntityCategory.SYMPTOM),
    ("productive cough", EntityCategory.SYMPTOM),
    ("calf swelling", EntityCategory.SYMPTOM),
    ("lower extremity edema", EntityCategory.SYMPTOM),
    ("headache", EntityCategory.SYMPTOM),
    ("fatigue", EntityCategory.SYMPTOM),
    ("wheezing", EntityCategory.SYMPTOM),
    ("rash", EntityCategory.SYMPTOM),
    ("hematuria", EntityCategory.SYMPTOM),
    ("dysuria", EntityCategory.SYMPTOM),
)

_PROCEDURE_TERMS: tuple[str, ...] = (
    "ct pulmonary angiography",
    "coronary angiography",
    "transthoracic echocardiogram",
    "echocardiogram",
    "chest x-ray",
    "electrocardiogram",
    "colonoscopy",
    "endoscopy",
    "appendectomy",
    "cholecystectomy",
    "percutaneous coronary intervention",
    "hemodialysis",
    "ekg",
    "ecg",
    "ctpa",
)

_MEDICATION_NAMES: tuple[str, ...] = (
    "hydralazine",
    "hydroxyzine",
    "celebrex",
    "celexa",
    "celecoxib",
    "citalopram",
    "lisinopril",
    "losartan",
    "metformin",
    "metronidazole",
    "warfarin",
    "apixaban",
    "rivaroxaban",
    "atorvastatin",
    "simvastatin",
    "rosuvastatin",
    "furosemide",
    "hydrochlorothiazide",
    "hctz",
    "spironolactone",
    "metoprolol",
    "carvedilol",
    "amlodipine",
    "aspirin",
    "clopidogrel",
    "insulin glargine",
    "insulin",
    "prednisone",
    "prednisolone",
    "amoxicillin",
    "azithromycin",
    "ceftriaxone",
    "vancomycin",
    "heparin",
    "enoxaparin",
    "omeprazole",
    "pantoprazole",
    "albuterol",
    "glipizide",
    "glyburide",
    "tramadol",
    "trazodone",
    "clonidine",
    "klonopin",
    "lorazepam",
    "alprazolam",
)

_VITAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("blood pressure", re.compile(r"\b(?:BP|blood pressure)\s*[:=]?\s*(\d{2,3}/\d{2,3})\s*(mmHg)?", re.I)),
    ("heart rate", re.compile(r"\b(?:HR|heart rate|pulse)\s*[:=]?\s*(\d{2,3})\s*(bpm)?", re.I)),
    ("oxygen saturation", re.compile(r"\b(?:SpO2|O2 sat|oxygen saturation)\s*[:=]?\s*(\d{2,3})\s*(%)?", re.I)),
    ("temperature", re.compile(r"\b(?:Temp|temperature|T)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(°?[FC])", re.I)),
    ("respiratory rate", re.compile(r"\b(?:RR|respiratory rate)\s*[:=]?\s*(\d{1,2})\s*(breaths/min|/min)?", re.I)),
)

_LAB_PATTERN = re.compile(
    r"\b(troponin\s*I?|D-dimer|BNP|NT-proBNP|hemoglobin|Hgb|potassium|K\+|creatinine|Cr|eGFR|WBC|HbA1c|A1c|INR|lactate|glucose|sodium|Na\+)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(ng/mL|pg/mL|g/dL|mEq/L|mg/dL|K/uL|%|mmol/L|mL/min)?",
    re.I,
)

_FOLLOWUP_PATTERN = re.compile(
    r"\b((?:follow[\s-]up|f/u|return to clinic|repeat\s+[A-Za-z0-9\s]+|schedule\s+[A-Za-z0-9\s]+)\s+(?:with\s+[A-Za-z\s]+\s+)?(?:in\s+\d+\s+(?:day|days|week|weeks|month|months)|within\s+\d+\s+(?:hours|days|weeks)|as outpatient))",
    re.I,
)

_PRE_NEGATION_RE = re.compile(
    r"\b(denies|denied|no\s+evidence\s+of|no\s+signs?\s+of|no\s+history\s+of|no\b|without\b|negative\s+for|absence\s+of|ruled\s+out|not\s+have|declines)\b",
    re.I,
)
_POST_NEGATION_RE = re.compile(r"\b(is\s+absent|absent|ruled\s+out|excluded|negative)\b", re.I)
_DIFFERENTIAL_RE = re.compile(
    r"\b(rule\s+out|r/o\b|possible|probable|suspected|suspicion\s+(?:of|for)|differential\s+(?:includes|diagnosis)|cannot\s+exclude|concern\s+for|evaluate\s+for|question\s+of|vs\.?)\b",
    re.I,
)
_FAMILY_RE = re.compile(
    r"\b(family\s+history|fh\s+of|fhx|mother\s+(?:had|with|has)|father\s+(?:had|with|has)|brother\s+(?:had|with)|sister\s+(?:had|with)|maternal|paternal)\b",
    re.I,
)
_CONDITIONAL_RE = re.compile(
    r"\b(if\s+[a-z\s]+develops|in\s+case\s+of|should\s+[a-z\s]+occur|as\s+needed\s+for|\bprn\b)\b",
    re.I,
)
_HISTORICAL_RE = re.compile(
    r"\b(history\s+of|hx\s+of|pmh|past\s+medical\s+history|prior\b|previous\b|previously|s/p\b|status\s+post|in\s+(?:19|20)\d{2}|years\s+ago)\b",
    re.I,
)
_PLANNED_RE = re.compile(
    r"\b(plan\s*:|schedule\b|scheduled\s+for|follow[\s-]up|f/u\b|will\s+start|to\s+undergo|pending\b|recommend\b)\b",
    re.I,
)
_MED_STOPPED_RE = re.compile(
    r"\b(discontinued|discontinue|d/c'?d|d/c\b|stopped|stop\b|cessation\s+of|terminated|off\s+of|no\s+longer\s+taking|switched\s+from|previously\s+on|prior\s+to\s+discharge.*stopped)\b",
    re.I,
)
_MED_HOLD_RE = re.compile(r"\b(hold\b|held\b|paused|temporarily\s+held)\b", re.I)
_MED_NEW_RE = re.compile(r"\b(started\s+on|start\b|initiated\s+on|new\s+prescription|prescribed|switched\s+to|discharge\s+medications?)\b", re.I)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;!?\n])\s+|,\s+(?=(?:denies|no\s+|without|history\s+of|rule\s+out|r/o|mother|father|discontinued|stop\b|hold\b|started))", re.I)


def _split_clauses(raw_text: str) -> list[tuple[int, int, str]]:
    """Split text into exact offset-preserving clauses for accurate local cue scoping."""
    clauses: list[tuple[int, int, str]] = []
    start = 0
    for match in _CLAUSE_SPLIT_RE.finditer(raw_text):
        end = match.start()
        if end > start:
            clauses.append((start, end, raw_text[start:end]))
        start = match.end()
    if start < len(raw_text):
        clauses.append((start, len(raw_text), raw_text[start:]))
    return clauses


def _is_negation_overridden_by_but(prefix: str) -> bool:
    return bool(re.search(r"\b(?:but|however|though)\b", prefix, re.I))


def _classify_assertion_and_temporality(
    clause_text: str,
    local_start: int,
    local_end: int,
    *,
    section_family: bool = False,
    section_historical: bool = False,
    section_planned: bool = False,
) -> tuple[AssertionStatus, Temporality]:
    prefix = clause_text[:local_start]
    suffix = clause_text[local_end:]

    # Trim prefix after contrastive/causal delimiters so "Rule out PE given dyspnea" or "denies chest pain, but reports dyspnea" isolates the target clause
    but_match = list(
        re.finditer(
            r"\b(?:but|however|reports|endorsed|complains\s+of|with\s+new|given|because\s+of)\b",
            prefix,
            re.I,
        )
    )
    scoped_prefix = prefix[but_match[-1].start():] if but_match else prefix

    # Family history check (overridden if the clause explicitly switches subject to the patient)
    patient_subject = bool(re.search(r"\bpatient\b", clause_text, re.I))
    if (section_family and not patient_subject) or _FAMILY_RE.search(scoped_prefix):
        return AssertionStatus.FAMILY_HISTORY, Temporality.HISTORICAL

    # Conditional check (handles both "if fever develops" and "as needed for chest pain")
    if _CONDITIONAL_RE.search(scoped_prefix) or (
        re.search(r"\bif\s+$", scoped_prefix, re.I)
        and re.search(r"^\s*(?:develops|occurs|worsens|persists)\b", suffix[:30], re.I)
    ):
        return AssertionStatus.CONDITIONAL, Temporality.PLANNED

    # Differential / uncertain check (precedes negation for "rule out PE" -> DIFFERENTIAL)
    if _DIFFERENTIAL_RE.search(scoped_prefix) or _DIFFERENTIAL_RE.search(suffix[:40]):
        # Note: "ruled out PE" (past tense) is ABSENT; "rule out PE" is DIFFERENTIAL
        if re.search(r"\bruled\s+out\b", scoped_prefix, re.I) or re.search(r"\bruled\s+out\b", suffix[:30], re.I):
            return AssertionStatus.ABSENT, Temporality.ACUTE_CURRENT
        return AssertionStatus.DIFFERENTIAL, Temporality.ACUTE_CURRENT

    # Negation check
    if _PRE_NEGATION_RE.search(scoped_prefix) or _POST_NEGATION_RE.search(suffix[:30]):
        temporality = Temporality.HISTORICAL if (_HISTORICAL_RE.search(scoped_prefix) or section_historical) else Temporality.ACUTE_CURRENT
        return AssertionStatus.ABSENT, temporality

    # Temporality
    if section_planned or _PLANNED_RE.search(scoped_prefix):
        return AssertionStatus.PRESENT, Temporality.PLANNED
    if section_historical or _HISTORICAL_RE.search(scoped_prefix) or _HISTORICAL_RE.search(suffix[:30]):
        return AssertionStatus.PRESENT, Temporality.HISTORICAL

    return AssertionStatus.PRESENT, Temporality.ACUTE_CURRENT


class DeterministicClinicalExtractor:
    """Zero-hallucination rule & lexicon extractor guaranteeing verbatim substrings."""

    def extract(
        self,
        document: ImmutableSourceDocument,
        telemetry: TelemetryCollector | None = None,
    ) -> tuple[list[ExtractedEntity], list[HallucinationEvent]]:
        raw_text = document.raw_text
        candidates: list[CandidateSpan] = []

        # Track section headers across lines
        line_sections: list[tuple[int, int, str]] = []
        current_section = ""
        cursor = 0
        for line in raw_text.splitlines(keepends=True):
            stripped = line.strip().lower()
            if re.match(r"^(?:family\s+history|fhx)\s*:", stripped):
                current_section = "FAMILY"
            elif re.match(r"^(?:past\s+medical\s+history|pmh|surgical\s+history)\s*:", stripped):
                current_section = "HISTORICAL"
            elif re.match(r"^(?:plan|discharge\s+plan|follow[\s-]?up|recommendations?)\s*:", stripped):
                current_section = "PLANNED"
            elif re.match(r"^(?:discontinued\s+medications?|stopped\s+medications?|medications?\s+discontinued)\s*:", stripped):
                current_section = "STOPPED_MEDS"
            elif re.match(r"^(?:discharge\s+medications?|active\s+medications?|current\s+medications?|assessment|impression|history\s+of\s+present\s+illness|hpi|chief\s+complaint|physical\s+exam|labs|vitals)\s*:", stripped):
                current_section = "ACTIVE"
            line_sections.append((cursor, cursor + len(line), current_section))
            cursor += len(line)

        def section_for_offset(offset: int) -> tuple[str, int]:
            for s_start, s_end, sec in line_sections:
                if s_start <= offset < s_end:
                    return sec, s_start
            return "", 0

        clauses = _split_clauses(raw_text)
        occupied_ranges: list[tuple[int, int]] = []

        def is_overlapping(s: int, e: int) -> bool:
            return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied_ranges)

        for c_start, c_end, clause in clauses:
            sec, line_start = section_for_offset(c_start)
            sec_family = sec == "FAMILY"
            if sec_family and re.search(r"\bpatient\b", raw_text[line_start:c_end], re.I):
                sec_family = False
            sec_hist = sec == "HISTORICAL"
            sec_plan = sec == "PLANNED"

            # 1. Vitals
            for _, pat in _VITAL_PATTERNS:
                for m in pat.finditer(clause):
                    abs_s = c_start + m.start()
                    abs_e = c_start + m.end()
                    if is_overlapping(abs_s, abs_e):
                        continue
                    occupied_ranges.append((abs_s, abs_e))
                    candidates.append(
                        CandidateSpan(
                            verbatim_text=raw_text[abs_s:abs_e],
                            char_start=abs_s,
                            char_end=abs_e,
                            category=EntityCategory.VITAL,
                            assertion=AssertionStatus.PRESENT,
                            temporality=Temporality.ACUTE_CURRENT,
                            value_text=m.group(1),
                            unit_text=m.group(2) if m.lastindex and m.lastindex >= 2 else None,
                            confidence=0.98,
                        )
                    )

            # 2. Labs
            for m in _LAB_PATTERN.finditer(clause):
                abs_s = c_start + m.start()
                abs_e = c_start + m.end()
                if is_overlapping(abs_s, abs_e):
                    continue
                occupied_ranges.append((abs_s, abs_e))
                candidates.append(
                    CandidateSpan(
                        verbatim_text=raw_text[abs_s:abs_e],
                        char_start=abs_s,
                        char_end=abs_e,
                        category=EntityCategory.LAB,
                        assertion=AssertionStatus.PRESENT,
                        temporality=Temporality.ACUTE_CURRENT,
                        value_text=m.group(2),
                        unit_text=m.group(3),
                        confidence=0.97,
                    )
                )

            # 3. Medications (with dose/frequency + STOPPED/HOLD/ACTIVE reconciliation)
            is_negated_question_clause = clause.rstrip().endswith("?") and bool(
                re.match(r"^\s*no\b", raw_text[c_end : c_end + 12], re.I)
            )
            med_pattern = re.compile(
                r"\b(" + "|".join(re.escape(m) for m in sorted(_MEDICATION_NAMES, key=len, reverse=True)) + r")"
                r"(?:\s+(\d+(?:\.\d+)?\s*(?:mg|mcg|g|units|mL)))?"
                r"(?:\s+(PO|IV|IM|SQ|SC|oral|intravenous))?"
                r"(?:\s+(daily|once\s+daily|BID|TID|QID|q\d+h|at\s+bedtime|qhs|PRN))?",
                re.I,
            )
            for m in ([] if is_negated_question_clause else med_pattern.finditer(clause)):
                abs_s = c_start + m.start()
                abs_e = c_start + m.end()
                if is_overlapping(abs_s, abs_e):
                    continue
                occupied_ranges.append((abs_s, abs_e))
                local_prefix = clause[: m.start()]
                # Scope past contrastive "continue" / "switched to" / "started on"
                contrast_med = list(
                    re.finditer(
                        r"\b(?:continue|continues|resume|resumed|switched\s+to|transitioned\s+to|started\s+on|initiated\s+on)\b",
                        local_prefix,
                        re.I,
                    )
                )
                scoped_med_prefix = local_prefix[contrast_med[-1].start():] if contrast_med else local_prefix
                local_suffix = clause[m.end() : m.end() + 45]

                # Handle "switched from <MedA> to <MedB>" cleanly
                action = MedicationAction.ACTIVE
                temporality = Temporality.ACUTE_CURRENT
                assertion = AssertionStatus.PRESENT

                switched_from = re.search(r"\bswitched\s+from\s+$", scoped_med_prefix, re.I)
                switched_to = re.search(r"\bswitched\s+from\s+\S+(?:\s+\d+\s*mg)?\s+to\s+$", scoped_med_prefix, re.I)

                if switched_to:
                    action = MedicationAction.NEW
                elif switched_from or _MED_STOPPED_RE.search(scoped_med_prefix) or re.search(r"^\s*(?:was\s+)?(?:stopped|discontinued|d/c)", local_suffix, re.I):
                    action = MedicationAction.STOPPED
                    temporality = Temporality.HISTORICAL
                elif _MED_HOLD_RE.search(scoped_med_prefix) or re.search(r"^\s*(?:is\s+)?(?:held|on\s+hold)", local_suffix, re.I):
                    action = MedicationAction.HOLD
                elif _PRE_NEGATION_RE.search(scoped_med_prefix):
                    assertion = AssertionStatus.ABSENT
                    action = MedicationAction.STOPPED
                elif _MED_NEW_RE.search(scoped_med_prefix):
                    action = MedicationAction.NEW
                elif re.search(r"\b(?:currently|current|active|taking|continue|continues|resume|resumed)\b", scoped_med_prefix, re.I):
                    action = MedicationAction.ACTIVE
                elif sec == "STOPPED_MEDS":
                    action = MedicationAction.STOPPED
                    temporality = Temporality.HISTORICAL
                elif sec_hist or _HISTORICAL_RE.search(scoped_med_prefix):
                    action = MedicationAction.HISTORICAL
                    temporality = Temporality.HISTORICAL

                candidates.append(
                    CandidateSpan(
                        verbatim_text=raw_text[abs_s:abs_e],
                        char_start=abs_s,
                        char_end=abs_e,
                        category=EntityCategory.MEDICATION,
                        assertion=assertion,
                        temporality=temporality,
                        medication_action=action,
                        dose_text=m.group(2),
                        route_text=m.group(3),
                        frequency_text=m.group(4),
                        confidence=0.97,
                    )
                )

            # 4. Procedures
            proc_pattern = re.compile(
                r"\b(" + "|".join(re.escape(p) for p in sorted(_PROCEDURE_TERMS, key=len, reverse=True)) + r")\b",
                re.I,
            )
            for m in proc_pattern.finditer(clause):
                abs_s = c_start + m.start()
                abs_e = c_start + m.end()
                if is_overlapping(abs_s, abs_e):
                    continue
                occupied_ranges.append((abs_s, abs_e))
                assertion, temporality = _classify_assertion_and_temporality(
                    clause,
                    m.start(),
                    m.end(),
                    section_family=sec_family,
                    section_historical=sec_hist,
                    section_planned=sec_plan,
                )
                candidates.append(
                    CandidateSpan(
                        verbatim_text=raw_text[abs_s:abs_e],
                        char_start=abs_s,
                        char_end=abs_e,
                        category=EntityCategory.PROCEDURE,
                        assertion=assertion,
                        temporality=temporality,
                        confidence=0.95,
                    )
                )

            # 5. Conditions & Symptoms
            cond_pattern = re.compile(
                r"\b("
                + "|".join(
                    re.escape(term)
                    for term, _ in sorted(_CONDITION_SYMPTOM_LEXICON, key=lambda x: len(x[0]), reverse=True)
                )
                + r")\b",
                re.I,
            )
            lex_lookup = {term.lower(): cat for term, cat in _CONDITION_SYMPTOM_LEXICON}
            for m in cond_pattern.finditer(clause):
                abs_s = c_start + m.start()
                abs_e = c_start + m.end()
                if is_overlapping(abs_s, abs_e):
                    continue
                occupied_ranges.append((abs_s, abs_e))
                matched_lower = m.group(1).lower()
                category = lex_lookup.get(matched_lower, EntityCategory.CONDITION)
                assertion, temporality = _classify_assertion_and_temporality(
                    clause,
                    m.start(),
                    m.end(),
                    section_family=sec_family,
                    section_historical=sec_hist,
                    section_planned=sec_plan,
                )
                candidates.append(
                    CandidateSpan(
                        verbatim_text=raw_text[abs_s:abs_e],
                        char_start=abs_s,
                        char_end=abs_e,
                        category=category,
                        assertion=assertion,
                        temporality=temporality,
                        confidence=0.96,
                    )
                )

            # 6. Follow-ups
            for m in _FOLLOWUP_PATTERN.finditer(clause):
                abs_s = c_start + m.start()
                abs_e = c_start + m.end()
                if is_overlapping(abs_s, abs_e):
                    continue
                occupied_ranges.append((abs_s, abs_e))
                candidates.append(
                    CandidateSpan(
                        verbatim_text=raw_text[abs_s:abs_e],
                        char_start=abs_s,
                        char_end=abs_e,
                        category=EntityCategory.FOLLOW_UP,
                        assertion=AssertionStatus.PRESENT,
                        temporality=Temporality.PLANNED,
                        confidence=0.94,
                    )
                )

        # Document-level chronological medication reconciliation:
        # If a medication is stopped/held later in the clinical narrative (e.g. discharge reconciliation),
        # propagate the latest status so stopped meds are never emitted as active prescriptions.
        latest_med_state: dict[str, tuple[int, MedicationAction, Temporality, AssertionStatus]] = {}
        for cand in candidates:
            if cand.category == EntityCategory.MEDICATION and cand.medication_action is not None:
                drug_key = cand.verbatim_text.split()[0].lower()
                pos = cand.char_start or 0
                prev = latest_med_state.get(drug_key)
                if prev is None or pos >= prev[0]:
                    latest_med_state[drug_key] = (
                        pos,
                        cand.medication_action,
                        cand.temporality,
                        cand.assertion,
                    )
        for cand in candidates:
            if cand.category == EntityCategory.MEDICATION:
                drug_key = cand.verbatim_text.split()[0].lower()
                _, final_action, final_temp, final_assert = latest_med_state[drug_key]
                if final_action in {MedicationAction.STOPPED, MedicationAction.HOLD}:
                    cand.medication_action = final_action
                    cand.temporality = final_temp
                    cand.assertion = final_assert

        return verify_and_ground_spans(document, candidates, telemetry=telemetry)


def build_extractor(settings: Settings) -> ClinicalExtractor:
    """Build Stage 2 extractor according to settings."""
    if settings.llm_provider == "deterministic":
        return DeterministicClinicalExtractor()
    return InstructorLLMExtractor(settings)
