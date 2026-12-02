"""Stage 1 ASR adapters with medical vocabulary boosting and word-level timestamps (FR-1.2)."""

from __future__ import annotations

import io
import os
import re
import tempfile
import wave
from dataclasses import dataclass
from typing import Protocol

import httpx

from certiflow.config import Settings
from certiflow.models import WordTimestamp

DEFAULT_MEDICAL_VOCABULARY: tuple[str, ...] = (
    "hydralazine",
    "hydroxyzine",
    "Celebrex",
    "Celexa",
    "lisinopril",
    "metformin",
    "warfarin",
    "apixaban",
    "atorvastatin",
    "furosemide",
    "pneumonia",
    "pulmonary embolism",
    "deep vein thrombosis",
    "myocardial infarction",
    "hyperkalemia",
    "troponin",
    "echocardiogram",
)


@dataclass(frozen=True)
class ASRTranscript:
    """Normalized ASR output retaining raw text and character-aligned word timestamps."""

    raw_text: str
    word_timestamps: tuple[WordTimestamp, ...]
    provider_name: str


class ASRProvider(Protocol):
    """Protocol for medical ASR backends."""

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        medical_vocab: tuple[str, ...] = DEFAULT_MEDICAL_VOCABULARY,
    ) -> ASRTranscript:
        """Transcribe audio bytes into verbatim text + word-level timestamps."""


def _build_word_timestamps_from_text(
    text: str,
    *,
    seconds_per_word: float = 0.42,
    default_confidence: float = 0.96,
    word_confidences: dict[str, float] | None = None,
) -> tuple[WordTimestamp, ...]:
    """Generate strict character-aligned WordTimestamp entries for a transcript."""
    conf_map = {k.lower(): v for k, v in (word_confidences or {}).items()}
    tokens: list[WordTimestamp] = []
    cursor_time = 0.0
    for match in re.finditer(r"\S+", text):
        word = match.group(0)
        clean = re.sub(r"[^a-zA-Z0-9-]", "", word).lower()
        conf = conf_map.get(clean, default_confidence)
        end_time = round(cursor_time + seconds_per_word, 3)
        tokens.append(
            WordTimestamp(
                word=word,
                start_sec=round(cursor_time, 3),
                end_sec=end_time,
                confidence=conf,
                char_start=match.start(),
                char_end=match.end(),
            )
        )
        cursor_time = end_time
    return tuple(tokens)


class MockMedicalASRProvider:
    """Deterministic medical ASR adapter for local dev, WAV verification, and tests."""

    def __init__(
        self,
        override_text: str | None = None,
        word_confidences: dict[str, float] | None = None,
    ) -> None:
        self.override_text = override_text
        self.word_confidences = word_confidences or {}

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        medical_vocab: tuple[str, ...] = DEFAULT_MEDICAL_VOCABULARY,
    ) -> ASRTranscript:
        if not audio_bytes:
            raise ValueError("Uploaded audio payload is empty.")

        duration_hint = 0.42
        if filename.lower().endswith(".wav") and audio_bytes[:4] == b"RIFF":
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                    frames = wav_file.getnframes()
                    rate = wav_file.getframerate() or 16000
                    total_sec = frames / float(rate)
                    if total_sec > 0 and self.override_text:
                        word_count = max(1, len(self.override_text.split()))
                        duration_hint = max(0.15, total_sec / word_count)
            except wave.Error:
                pass

        transcript_text = self.override_text or (
            "Patient presents with acute chest pain and shortness of breath. "
            "Denies fever or chills. History of hypertension, currently on lisinopril 10 mg daily. "
            "Blood pressure 138/86 mmHg, heart rate 88 bpm."
        )
        timestamps = _build_word_timestamps_from_text(
            transcript_text,
            seconds_per_word=duration_hint,
            word_confidences=self.word_confidences,
        )
        return ASRTranscript(
            raw_text=transcript_text,
            word_timestamps=timestamps,
            provider_name="mock-medical-asr",
        )


class FasterWhisperMedicalASRProvider:
    """Self-hosted Whisper-large-v3 medical ASR via faster-whisper (zero external PHI)."""

    def __init__(self, model_name: str = "Systran/faster-whisper-large-v3") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel(self.model_name, device="auto", compute_type="float16")
        return self._model

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        medical_vocab: tuple[str, ...] = DEFAULT_MEDICAL_VOCABULARY,
    ) -> ASRTranscript:
        suffix = os.path.splitext(filename)[1] or ".wav"
        prompt = "Clinical dictation terminology: " + ", ".join(medical_vocab)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            model = self._get_model()
            segments, _ = model.transcribe(
                tmp_path,
                word_timestamps=True,
                initial_prompt=prompt,
                vad_filter=True,
            )
            pieces: list[str] = []
            raw_words: list[tuple[str, float, float, float]] = []
            for seg in segments:
                if seg.words:
                    for w in seg.words:
                        tok = w.word.strip()
                        if tok:
                            raw_words.append((tok, float(w.start), float(w.end), float(w.probability)))
                            pieces.append(tok)
                elif seg.text.strip():
                    pieces.append(seg.text.strip())
            raw_text = " ".join(pieces).strip()
            timestamps: list[WordTimestamp] = []
            cursor = 0
            for tok, start_s, end_s, prob in raw_words:
                idx = raw_text.find(tok, cursor)
                if idx == -1:
                    continue
                timestamps.append(
                    WordTimestamp(
                        word=tok,
                        start_sec=round(start_s, 3),
                        end_sec=round(end_s, 3),
                        confidence=min(1.0, max(0.0, prob)),
                        char_start=idx,
                        char_end=idx + len(tok),
                    )
                )
                cursor = idx + len(tok)
            return ASRTranscript(
                raw_text=raw_text,
                word_timestamps=tuple(timestamps),
                provider_name=f"faster-whisper:{self.model_name}",
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class DeepgramNova2MedicalASRProvider:
    """Deepgram Nova-2 Medical ASR client with keyword vocabulary boosting (FR-1.2)."""

    ENDPOINT = "https://api.deepgram.com/v1/listen"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("Deepgram API key is required for DeepgramNova2MedicalASRProvider.")
        self.api_key = api_key

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        medical_vocab: tuple[str, ...] = DEFAULT_MEDICAL_VOCABULARY,
    ) -> ASRTranscript:
        ext = os.path.splitext(filename)[1].lower()
        content_type = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
        }.get(ext, "application/octet-stream")

        params: list[tuple[str, str]] = [
            ("model", "nova-2-medical"),
            ("smart_format", "true"),
            ("punctuate", "true"),
        ]
        for term in medical_vocab[:50]:
            params.append(("keywords", f"{term}:2"))

        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": content_type,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(self.ENDPOINT, params=params, headers=headers, content=audio_bytes)
            resp.raise_for_status()
            payload = resp.json()

        alt = payload["results"]["channels"][0]["alternatives"][0]
        raw_text: str = alt.get("transcript", "").strip()
        words_data = alt.get("words", [])
        timestamps: list[WordTimestamp] = []
        cursor = 0
        for item in words_data:
            tok = item.get("punctuated_word") or item.get("word") or ""
            idx = raw_text.find(tok, cursor)
            if idx == -1:
                continue
            timestamps.append(
                WordTimestamp(
                    word=tok,
                    start_sec=float(item.get("start", 0.0)),
                    end_sec=float(item.get("end", 0.0)),
                    confidence=float(item.get("confidence", 0.9)),
                    char_start=idx,
                    char_end=idx + len(tok),
                )
            )
            cursor = idx + len(tok)

        return ASRTranscript(
            raw_text=raw_text,
            word_timestamps=tuple(timestamps),
            provider_name="deepgram-nova-2-medical",
        )


def build_asr_provider(settings: Settings) -> ASRProvider:
    """Factory returning the configured ASR backend."""
    if settings.asr_provider == "faster_whisper":
        return FasterWhisperMedicalASRProvider(model_name=settings.asr_model)
    if settings.asr_provider == "deepgram_medical":
        return DeepgramNova2MedicalASRProvider(api_key=settings.deepgram_api_key)
    return MockMedicalASRProvider()
