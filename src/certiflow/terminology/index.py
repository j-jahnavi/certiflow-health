"""Stage 3 Closed-World Terminology Index & Selector (FR-3.1, FR-3.2, FR-3.3)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field

from certiflow.config import Settings
from certiflow.models import (
    EntityCategory,
    ExtractedEntity,
    GroundedEntity,
    HallucinationCategory,
    HallucinationEvent,
    TerminologyCandidate,
    TerminologyConcept,
    TerminologySystem,
)
from certiflow.security.crypto import assert_baa_zero_retention_url, normalize_psycopg_dsn
from certiflow.telemetry.metrics import TelemetryCollector
from certiflow.terminology.lasa import evaluate_lasa_guardrail
from certiflow.terminology.seed_concepts import SEED_CONCEPTS

_EMBED_DIM = 256


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s/-]", " ", text.lower())).strip()


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    norm = f"  {_normalize(text)}  "
    return {norm[i : i + n] for i in range(max(1, len(norm) - n + 1))}


def compute_dense_embedding(text: str, dim: int = _EMBED_DIM) -> np.ndarray:
    """Deterministic feature-hashed character & word n-gram L2-normalized embedding."""
    vec = np.zeros(dim, dtype=np.float32)
    norm = _normalize(text)
    tokens = norm.split()
    features: list[str] = []
    features.extend(f"w:{t}" for t in tokens)
    features.extend(f"g:{g}" for g in _char_ngrams(norm, 3))
    for feat in features:
        digest = hashlib.md5(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm_val = float(np.linalg.norm(vec))
    if norm_val > 0:
        vec /= norm_val
    return vec


def _allowed_tags_for_category(category: EntityCategory) -> set[str]:
    return {
        EntityCategory.CONDITION: {"condition"},
        EntityCategory.SYMPTOM: {"symptom", "condition"},
        EntityCategory.MEDICATION: {"medication"},
        EntityCategory.VITAL: {"vital"},
        EntityCategory.LAB: {"lab"},
        EntityCategory.PROCEDURE: {"procedure"},
        EntityCategory.FOLLOW_UP: {"follow_up", "procedure"},
    }[category]


class TerminologyIndex(Protocol):
    """Protocol for hybrid lexical + dense vector closed-world terminology search."""

    def search(
        self,
        query_text: str,
        category: EntityCategory,
        *,
        top_k: int = 5,
    ) -> list[TerminologyCandidate]:
        """Return top-k terminology candidates ranked by hybrid lexical + vector score."""


def _score_lexical(cleaned_query: str, norm_terms: tuple[str, ...]) -> float:
    """Compute normalized [0, 1] lexical overlap/trigram/substring score against concept terms."""
    q_grams = _char_ngrams(cleaned_query, 3)
    q_tokens = set(cleaned_query.split())
    best_lex = 0.0
    for term in norm_terms:
        if cleaned_query == term:
            return 1.0
        t_tokens = set(term.split())
        tok_overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens | t_tokens))
        t_grams = _char_ngrams(term, 3)
        gram_jaccard = len(q_grams & t_grams) / max(1, len(q_grams | t_grams))
        contains_bonus = 0.25 if (cleaned_query in term or term in cleaned_query) else 0.0
        score = min(1.0, 0.45 * tok_overlap + 0.45 * gram_jaccard + contains_bonus)
        if score > best_lex:
            best_lex = score
    return best_lex


class InMemoryHybridTerminologyIndex:
    """Fast hybrid BM25/trigram + dense cosine index over closed-world concepts."""

    def __init__(self, concepts: tuple[TerminologyConcept, ...] = SEED_CONCEPTS) -> None:
        self._concepts = list(concepts)
        self._vectors: list[np.ndarray] = []
        self._all_terms: list[tuple[str, ...]] = []
        for c in self._concepts:
            terms = (c.display, *c.synonyms)
            self._all_terms.append(tuple(_normalize(t) for t in terms if t))
            combined = " ".join(terms)
            self._vectors.append(compute_dense_embedding(combined))
        self._matrix = np.vstack(self._vectors) if self._vectors else np.zeros((0, _EMBED_DIM), dtype=np.float32)

    def _clean_query(self, query_text: str, category: EntityCategory) -> str:
        norm = _normalize(query_text)
        if category == EntityCategory.MEDICATION:
            # Strip dosage/route/frequency noise to isolate medication name
            norm = re.sub(
                r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|units|ml)\b|\b(?:po|iv|im|sq|sc|oral|daily|bid|tid|qid|qhs|prn)\b",
                " ",
                norm,
            )
            norm = re.sub(r"\s+", " ", norm).strip()
        elif category in {EntityCategory.VITAL, EntityCategory.LAB}:
            norm = re.sub(
                r"\b\d+(?:[./]\d+)?\s*(?:mmhg|bpm|breaths/min|/min|ng/ml|pg/ml|g/dl|meq/l|mg/dl|k/ul|mmol/l|ml/min|f|c|%)?\b",
                " ",
                norm,
            )
            norm = re.sub(r"\b(?:breaths/min|/min)\b", " ", norm)
            norm = re.sub(r"\s+", " ", norm).strip()
        elif category == EntityCategory.FOLLOW_UP:
            return "follow up"
        return norm or _normalize(query_text)

    def search(
        self,
        query_text: str,
        category: EntityCategory,
        *,
        top_k: int = 5,
    ) -> list[TerminologyCandidate]:
        cleaned = self._clean_query(query_text, category)
        q_vec = compute_dense_embedding(cleaned)
        allowed_tags = _allowed_tags_for_category(category)

        scored: list[TerminologyCandidate] = []
        cosine_sims = self._matrix @ q_vec if len(self._concepts) else np.array([])

        for idx, concept in enumerate(self._concepts):
            if concept.semantic_tag not in allowed_tags:
                continue

            best_lex = _score_lexical(cleaned, self._all_terms[idx])
            vec_score = max(0.0, min(1.0, float(cosine_sims[idx])))
            hybrid = round(0.65 * best_lex + 0.35 * vec_score, 4)
            scored.append(
                TerminologyCandidate(
                    concept=concept,
                    lexical_score=round(best_lex, 4),
                    vector_score=round(vec_score, 4),
                    hybrid_score=hybrid,
                )
            )

        scored.sort(key=lambda c: c.hybrid_score, reverse=True)
        return scored[:top_k]


class PgVectorTerminologyIndex:
    """PostgreSQL + pgvector hybrid lexical (ts_rank_cd) + dense (<=>) terminology index."""

    def __init__(self, dsn: str, fallback: InMemoryHybridTerminologyIndex | None = None) -> None:
        self.dsn = normalize_psycopg_dsn(dsn)
        self._fallback = fallback or InMemoryHybridTerminologyIndex()

    def search(
        self,
        query_text: str,
        category: EntityCategory,
        *,
        top_k: int = 5,
    ) -> list[TerminologyCandidate]:
        import psycopg

        cleaned = self._fallback._clean_query(query_text, category)
        q_vec = compute_dense_embedding(cleaned).tolist()
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
        tags = sorted(_allowed_tags_for_category(category))
        fetch_limit = max(top_k * 4, 20)

        sql = """
            SELECT code, display, system, semantic_tag, synonyms, standard_strengths_mg, standard_forms,
                   GREATEST(0.0, LEAST(1.0, ts_rank_cd(search_tsv, plainto_tsquery('english', %(q)s)))) AS lex_score,
                   GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> %(vec)s::vector))) AS vec_score
            FROM terminology_concepts
            WHERE semantic_tag = ANY(%(tags)s)
            ORDER BY (
                CASE
                    WHEN lower(display) = %(q)s OR %(q)s = ANY(SELECT lower(s) FROM unnest(synonyms) AS s) THEN 2.0
                    ELSE 0.0
                END
                + 0.65 * ts_rank_cd(search_tsv, plainto_tsquery('english', %(q)s))
                + 0.35 * (1.0 - (embedding <=> %(vec)s::vector))
            ) DESC
            LIMIT %(limit)s
        """
        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {"q": cleaned, "vec": vec_literal, "tags": tags, "limit": fetch_limit})
                rows = cur.fetchall()

        results: list[TerminologyCandidate] = []
        for row in rows:
            code, display, system_uri, sem_tag, synonyms, strengths, forms, lex_s, vec_s = row
            concept = TerminologyConcept(
                code=code,
                display=display,
                system=TerminologySystem(system_uri),
                semantic_tag=sem_tag,
                synonyms=tuple(synonyms or ()),
                standard_strengths_mg=tuple(float(x) for x in (strengths or ())),
                standard_forms=tuple(forms or ()),
            )
            norm_terms = tuple(_normalize(t) for t in (display, *(synonyms or ())) if t)
            lex_score = max(float(lex_s), _score_lexical(cleaned, norm_terms))
            vec_score = max(0.0, min(1.0, float(vec_s)))
            hybrid = round(0.65 * lex_score + 0.35 * vec_score, 4)
            results.append(
                TerminologyCandidate(
                    concept=concept,
                    lexical_score=round(lex_score, 4),
                    vector_score=round(vec_score, 4),
                    hybrid_score=hybrid,
                )
            )
        results.sort(key=lambda c: c.hybrid_score, reverse=True)
        return results[:top_k]


class _ClosedWorldSelectionSchema(BaseModel):
    """Constrained schema: LLM may ONLY pick candidate_index (0..4) or return UNMAPPED (FR-3.1)."""

    decision: str = Field(pattern="^(SELECT|UNMAPPED)$")
    candidate_index: int | None = Field(default=None, ge=0, le=4)
    proposed_code: str | None = Field(
        default=None,
        description="Leave null; any ungrounded code not matching candidate[candidate_index] is rejected.",
    )
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class ClosedWorldTerminologyEngine:
    """FR-3.1, FR-3.2, FR-3.3 closed-world grounding engine with LASA safety guardrail."""

    def __init__(self, settings: Settings, index: TerminologyIndex | None = None) -> None:
        self.settings = settings
        if index is not None:
            self.index = index
        elif settings.terminology_backend == "postgres":
            self.index = PgVectorTerminologyIndex(settings.postgres_dsn)
        else:
            self.index = InMemoryHybridTerminologyIndex()

    def _select_with_llm(
        self,
        entity: ExtractedEntity,
        candidates: list[TerminologyCandidate],
    ) -> _ClosedWorldSelectionSchema:
        import instructor
        from openai import OpenAI

        assert_baa_zero_retention_url(self.settings.llm_base_url, self.settings.allowed_llm_hosts)
        extra_headers = (
            {"X-Zero-Retention": "true"} if self.settings.zero_data_retention_header else {}
        )
        client = instructor.from_openai(
            OpenAI(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key or "vllm-local",
                default_headers=extra_headers,
                timeout=self.settings.llm_timeout_seconds,
            )
        )
        cand_lines = "\n".join(
            f"[{i}] {c.concept.system.value} | {c.concept.code} | {c.concept.display} (score={c.hybrid_score})"
            for i, c in enumerate(candidates)
        )
        return client.chat.completions.create(
            model=self.settings.llm_model,
            response_model=_ClosedWorldSelectionSchema,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Select the best matching concept index (0..4) ONLY from the provided candidates, "
                        "or return decision='UNMAPPED'. Never invent or alter codes."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Span: '{entity.verbatim_text}' ({entity.category.value})\n"
                        f"Context: '{entity.context_sentence}'\nCandidates:\n{cand_lines}"
                    ),
                },
            ],
        )

    def ground_entity(
        self,
        entity: ExtractedEntity,
        telemetry: TelemetryCollector | None = None,
        *,
        override_selection: _ClosedWorldSelectionSchema | None = None,
    ) -> tuple[GroundedEntity, list[HallucinationEvent]]:
        """Retrieve top-5 closed-world candidates and ground without allowing LLM code generation."""
        candidates = self.index.search(
            entity.verbatim_text,
            entity.category,
            top_k=self.settings.terminology_top_k,
        )
        events: list[HallucinationEvent] = []

        if not candidates:
            event = HallucinationEvent(
                category=HallucinationCategory.LOW_CONFIDENCE_UNMAPPED,
                stage="STAGE_3_TERMINOLOGY",
                detail=f"No closed-world terminology candidates found for '{entity.verbatim_text}'.",
                rejected_value=entity.verbatim_text,
            )
            events.append(event)
            if telemetry:
                telemetry.record_hallucination(event)
            return (
                GroundedEntity(
                    entity=entity,
                    status="UNMAPPED",
                    selected_concept=None,
                    candidates=[],
                    grounding_confidence=0.0,
                    needs_review=True,
                ),
                events,
            )

        selected: TerminologyConcept | None = None
        confidence = candidates[0].hybrid_score

        if override_selection is not None or self.settings.llm_provider != "deterministic":
            sel = override_selection or self._select_with_llm(entity, candidates)
            # FR-3.1 Guardrail: Reject any code not in the closed-world top-k set
            if sel.proposed_code is not None and sel.proposed_code not in {
                c.concept.code for c in candidates
            }:
                event = HallucinationEvent(
                    category=HallucinationCategory.UNGROUNDED_CODE,
                    stage="STAGE_3_TERMINOLOGY",
                    detail=(
                        f"Blocked LLM-generated code '{sel.proposed_code}' not in closed-world "
                        f"candidate set for '{entity.verbatim_text}'."
                    ),
                    rejected_value=sel.proposed_code,
                )
                events.append(event)
                if telemetry:
                    telemetry.record_hallucination(event)
                return (
                    GroundedEntity(
                        entity=entity,
                        status="UNMAPPED",
                        selected_concept=None,
                        candidates=candidates,
                        grounding_confidence=0.0,
                        needs_review=True,
                    ),
                    events,
                )
            if (
                sel.decision == "SELECT"
                and sel.candidate_index is not None
                and 0 <= sel.candidate_index < len(candidates)
                and sel.confidence >= self.settings.terminology_min_confidence
            ):
                selected = candidates[sel.candidate_index].concept
                confidence = sel.confidence
        else:
            if candidates[0].hybrid_score >= self.settings.terminology_min_confidence:
                selected = candidates[0].concept
                confidence = candidates[0].hybrid_score

        if selected is None:
            event = HallucinationEvent(
                category=HallucinationCategory.LOW_CONFIDENCE_UNMAPPED,
                stage="STAGE_3_TERMINOLOGY",
                detail=(
                    f"Best candidate score {confidence:.3f} below threshold "
                    f"{self.settings.terminology_min_confidence:.2f}; marked UNMAPPED."
                ),
                rejected_value=entity.verbatim_text,
            )
            events.append(event)
            if telemetry:
                telemetry.record_hallucination(event)
            return (
                GroundedEntity(
                    entity=entity,
                    status="UNMAPPED",
                    selected_concept=None,
                    candidates=candidates,
                    grounding_confidence=confidence,
                    needs_review=True,
                ),
                events,
            )

        lasa_alerts = []
        if entity.category == EntityCategory.MEDICATION:
            lasa_alerts = evaluate_lasa_guardrail(
                entity,
                selected,
                low_asr_threshold=self.settings.asr_low_confidence_threshold,
            )
            for alert in lasa_alerts:
                event = HallucinationEvent(
                    category=HallucinationCategory.LASA_CONFLICT,
                    stage="STAGE_3_TERMINOLOGY",
                    detail=alert.reason,
                    rejected_value=entity.verbatim_text,
                )
                events.append(event)
                if telemetry:
                    telemetry.record_hallucination(event)

        return (
            GroundedEntity(
                entity=entity,
                status="MAPPED",
                selected_concept=selected,
                candidates=candidates,
                grounding_confidence=confidence,
                lasa_alerts=lasa_alerts,
                needs_review=bool(lasa_alerts),
            ),
            events,
        )

    def ground_all(
        self,
        entities: list[ExtractedEntity],
        telemetry: TelemetryCollector | None = None,
    ) -> tuple[list[GroundedEntity], list[HallucinationEvent]]:
        grounded: list[GroundedEntity] = []
        all_events: list[HallucinationEvent] = []
        for ent in entities:
            g, evs = self.ground_entity(ent, telemetry=telemetry)
            grounded.append(g)
            all_events.extend(evs)
        return grounded, all_events
