"""Deterministic verbatim quote check and character offset verifier (FR-2.2)."""

from __future__ import annotations

import re
from typing import Sequence

from certiflow.ingestion.store import ImmutableSourceStore
from certiflow.models import (
    CandidateSpan,
    ExtractedEntity,
    HallucinationCategory,
    HallucinationEvent,
    ImmutableSourceDocument,
)
from certiflow.telemetry.metrics import TelemetryCollector

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?\n])\s+")


def extract_context_sentence(raw_text: str, char_start: int, char_end: int) -> str:
    """Return the exact surrounding sentence/line containing [char_start, char_end)."""
    cursor = 0
    for part in _SENTENCE_BOUNDARY_RE.split(raw_text):
        idx = raw_text.find(part, cursor)
        if idx == -1:
            continue
        end = idx + len(part)
        if idx <= char_start and char_end <= end:
            return part.strip()
        cursor = end
    left = max(0, raw_text.rfind("\n", 0, char_start) + 1)
    right = raw_text.find("\n", char_end)
    if right == -1:
        right = len(raw_text)
    return raw_text[left:right].strip()


def verify_and_ground_spans(
    document: ImmutableSourceDocument,
    candidates: Sequence[CandidateSpan],
    telemetry: TelemetryCollector | None = None,
) -> tuple[list[ExtractedEntity], list[HallucinationEvent]]:
    """Enforce FR-2.2 deterministic quote check: `assert span.verbatim_text in raw_text`.

    Any candidate span failing exact substring matching is discarded and recorded as a
    hallucination catch in telemetry.
    """
    raw_text = document.raw_text
    verified: list[ExtractedEntity] = []
    events: list[HallucinationEvent] = []
    seen_keys: set[tuple[int, int, str]] = set()

    for cand in candidates:
        verbatim = cand.verbatim_text
        if not verbatim or verbatim not in raw_text:
            event = HallucinationEvent(
                category=HallucinationCategory.SUBSTRING_MISMATCH,
                stage="STAGE_2_EXTRACTION",
                detail=(
                    f"Discarded fabricated/non-verbatim {cand.category.value} span "
                    "not found as exact substring in raw_text."
                ),
                rejected_value=verbatim,
            )
            events.append(event)
            if telemetry is not None:
                telemetry.record_hallucination(event)
            continue

        start = cand.char_start
        end = cand.char_end
        if start is not None and end is not None:
            if start < 0 or end > len(raw_text) or raw_text[start:end] != verbatim:
                event = HallucinationEvent(
                    category=HallucinationCategory.OFFSET_MISMATCH,
                    stage="STAGE_2_EXTRACTION",
                    detail=(
                        f"Provided offsets [{start}:{end}] did not match verbatim_text; "
                        "re-anchored via exact substring search."
                    ),
                    rejected_value=verbatim,
                )
                events.append(event)
                if telemetry is not None:
                    telemetry.record_hallucination(event)
                start = raw_text.find(verbatim)
                end = start + len(verbatim)
        else:
            start = raw_text.find(verbatim)
            end = start + len(verbatim)

        # Deterministic FR-2.2 assertion invariant
        assert verbatim in raw_text, "Verbatim grounding invariant violated."
        assert raw_text[start:end] == verbatim, "Character offset invariant violated."

        dedup_key = (start, end, cand.category.value)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        audio_start, audio_end, asr_conf = ImmutableSourceStore.align_span_to_audio(
            document, start, end
        )
        context_sentence = extract_context_sentence(raw_text, start, end)

        verified.append(
            ExtractedEntity(
                verbatim_text=verbatim,
                char_start=start,
                char_end=end,
                context_sentence=context_sentence,
                category=cand.category,
                assertion=cand.assertion,
                temporality=cand.temporality,
                medication_action=cand.medication_action,
                dose_text=cand.dose_text,
                frequency_text=cand.frequency_text,
                route_text=cand.route_text,
                value_text=cand.value_text,
                unit_text=cand.unit_text,
                audio_timestamp_start=audio_start,
                audio_timestamp_end=audio_end,
                asr_confidence=asr_conf,
                extraction_confidence=cand.confidence,
            )
        )

    return verified, events
