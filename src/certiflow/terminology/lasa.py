"""Look-Alike / Sound-Alike (LASA) medication safety guardrail (FR-3.3)."""

from __future__ import annotations

import re

from certiflow.models import ExtractedEntity, LASAAlert, TerminologyConcept

# Known FDA/ISMP high-alert phonetic/orthographic LASA pairs (lowercase canonical tokens)
LASA_PAIRS: dict[str, tuple[str, ...]] = {
    "hydralazine": ("hydroxyzine",),
    "hydroxyzine": ("hydralazine",),
    "celebrex": ("celexa", "citalopram"),
    "celecoxib": ("celexa", "citalopram"),
    "celexa": ("celebrex", "celecoxib"),
    "citalopram": ("celebrex", "celecoxib"),
    "prednisone": ("prednisolone",),
    "prednisolone": ("prednisone",),
    "metformin": ("metronidazole",),
    "metronidazole": ("metformin",),
    "clonidine": ("klonopin", "clonazepam"),
    "klonopin": ("clonidine",),
    "clonazepam": ("clonidine",),
    "glipizide": ("glyburide",),
    "glyburide": ("glipizide",),
    "tramadol": ("trazodone",),
    "trazodone": ("tramadol",),
    "lorazepam": ("alprazolam",),
    "alprazolam": ("lorazepam",),
}


def _parse_dose_mg(dose_text: str | None) -> float | None:
    if not dose_text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mg|g|mcg)", dose_text, re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "g":
        return val * 1000.0
    if unit == "mcg":
        return val / 1000.0
    return val


def evaluate_lasa_guardrail(
    entity: ExtractedEntity,
    selected_concept: TerminologyConcept | None,
    *,
    low_asr_threshold: float = 0.85,
) -> list[LASAAlert]:
    """Flag LASA medication ambiguities when ASR confidence is low OR dosage mismatches RxNorm strengths."""
    if selected_concept is None:
        return []

    tokens = {
        re.sub(r"[^a-z]", "", tok.lower())
        for tok in entity.verbatim_text.split()
    }
    tokens.add(re.sub(r"[^a-z]", "", selected_concept.display.lower()))
    for syn in selected_concept.synonyms:
        tokens.add(re.sub(r"[^a-z]", "", syn.lower()))
    tokens.discard("")

    matched_lasa_keys = [tok for tok in tokens if tok in LASA_PAIRS]
    if not matched_lasa_keys:
        return []

    alerts: list[LASAAlert] = []
    drug_a = selected_concept.display
    counterparts = sorted({cp for k in matched_lasa_keys for cp in LASA_PAIRS[k]})
    drug_b = "/".join(counterparts)

    # Trigger 1: Low ASR confidence on LASA drug name
    if entity.asr_confidence is not None and entity.asr_confidence < low_asr_threshold:
        alerts.append(
            LASAAlert(
                drug_a=drug_a,
                drug_b=drug_b,
                reason=(
                    f"Low ASR word confidence ({entity.asr_confidence:.2f} < {low_asr_threshold:.2f}) "
                    f"on Look-Alike/Sound-Alike medication '{entity.verbatim_text}'."
                ),
                severity="HIGH",
                asr_confidence=entity.asr_confidence,
                observed_dose=entity.dose_text,
                expected_strengths_mg=selected_concept.standard_strengths_mg,
            )
        )

    # Trigger 2: Dosage mismatch against standard RxNorm formulations
    dose_mg = _parse_dose_mg(entity.dose_text)
    if dose_mg is not None and selected_concept.standard_strengths_mg:
        if all(abs(dose_mg - s) > 1e-6 for s in selected_concept.standard_strengths_mg):
            alerts.append(
                LASAAlert(
                    drug_a=drug_a,
                    drug_b=drug_b,
                    reason=(
                        f"Observed dose {entity.dose_text} does not match standard RxNorm strengths "
                        f"{list(selected_concept.standard_strengths_mg)} mg for {drug_a}; "
                        f"possible LASA confusion with {drug_b}."
                    ),
                    severity="HIGH",
                    asr_confidence=entity.asr_confidence,
                    observed_dose=entity.dose_text,
                    expected_strengths_mg=selected_concept.standard_strengths_mg,
                )
            )

    return alerts
