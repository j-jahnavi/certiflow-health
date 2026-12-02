"""Stage 1: Ingestion, medical ASR, and immutable character-indexed source store."""

from certiflow.ingestion.asr import (
    DEFAULT_MEDICAL_VOCABULARY,
    ASRProvider,
    ASRTranscript,
    DeepgramNova2MedicalASRProvider,
    FasterWhisperMedicalASRProvider,
    MockMedicalASRProvider,
    build_asr_provider,
)
from certiflow.ingestion.store import SUPPORTED_AUDIO_EXTENSIONS, ImmutableSourceStore

__all__ = [
    "ASRProvider",
    "ASRTranscript",
    "DEFAULT_MEDICAL_VOCABULARY",
    "DeepgramNova2MedicalASRProvider",
    "FasterWhisperMedicalASRProvider",
    "ImmutableSourceStore",
    "MockMedicalASRProvider",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "build_asr_provider",
]
