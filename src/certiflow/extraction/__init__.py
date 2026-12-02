"""Stage 2: Extractive Span & Assertion Engine (Anti-Hallucination Layer 1)."""

from certiflow.extraction.extractor import (
    ClinicalExtractor,
    DeterministicClinicalExtractor,
    InstructorLLMExtractor,
    build_extractor,
)
from certiflow.extraction.verifier import extract_context_sentence, verify_and_ground_spans

__all__ = [
    "ClinicalExtractor",
    "DeterministicClinicalExtractor",
    "InstructorLLMExtractor",
    "build_extractor",
    "extract_context_sentence",
    "verify_and_ground_spans",
]
