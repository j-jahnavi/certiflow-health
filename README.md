# CertiFlow Health | Zero-PHI Clinical AI & Ambient Scribe Certification

Reference implementation of the 5-stage **CertiFlow Health** certification pipeline turning raw clinical audio/text into verified **FHIR R4 Bundles** (with US Core & IPS profiles) and **Clinician Review Payloads** with zero fabricated clinical entities.

## Architecture

1. **Stage 1 — Ingestion & Immutable Source Store** (`src/certiflow/ingestion/`)
   - Accepts raw text (`SOAP_NOTE`, `DISCHARGE_SUMMARY`) and audio (`.wav`, `.mp3`, `.m4a`).
   - Medical ASR adapters (`FasterWhisperMedicalASRProvider` for Whisper-large-v3, `DeepgramNova2MedicalASRProvider` for Nova-2 Medical, plus `MockMedicalASRProvider` for offline tests) with medical vocabulary boosting and word-level timestamps.
   - AES-256-GCM at-rest encryption, SHA-256 content hashes, strict `[char_start, char_end)` indexing, and hash-chained PHI access audit logging.
2. **Stage 2 — Extractive Span & Assertion Engine** (`src/certiflow/extraction/`)
   - Anti-Hallucination Layer 1: Extracts clinical entities only as exact verbatim substrings.
   - Deterministic quote check (`assert span.verbatim_text in raw_text`) discarding any non-verbatim spans and logging structured hallucination catches.
   - Tags `AssertionStatus` (`PRESENT`, `ABSENT`, `DIFFERENTIAL`, `FAMILY_HISTORY`, `CONDITIONAL`), `Temporality` (`ACUTE_CURRENT`, `HISTORICAL`, `PLANNED`), and medication reconciliation actions (`ACTIVE`, `NEW`, `STOPPED`, `HOLD`, `HISTORICAL`).
3. **Stage 3 — Closed-World Terminology Grounding & LASA Guardrail** (`src/certiflow/terminology/`)
   - Anti-Hallucination Layer 2: Zero LLM code generation. Hybrid lexical + dense vector search over **SNOMED CT**, **RxNorm**, and **LOINC** (in-memory or PostgreSQL + `pgvector`) returns top-5 candidates; LLM/selector can only pick a candidate index or return `UNMAPPED`.
   - Look-Alike/Sound-Alike (LASA) guardrail flags phonetic pairs (e.g., `hydralazine`/`hydroxyzine`, `Celebrex`/`Celexa`) on low ASR confidence or RxNorm dosage mismatch.
4. **Stage 4 — Schema-Constrained FHIR R4 Mapping** (`src/certiflow/fhir/`)
   - Built with `fhir.resources` Pydantic models.
   - Outpatient SOAP Note (`Composition` LOINC `11506-3` + `AMB` `Encounter`) and Inpatient Discharge Summary (`Composition` LOINC `18842-5` + `IMP` `Encounter` with admission/discharge timestamps and discharge disposition).
   - Stopped/discontinued medications always map to `MedicationRequest.status = "stopped"` (never `"active"`).
5. **Stage 5 — Deterministic Validation & Provenance** (`src/certiflow/validation/`)
   - Anti-Hallucination Layer 3: Validates against local HAPI FHIR R4 `$validate` (with US Core & IPS packages) and deterministic US Core structural rules.
   - Executes at most 1 targeted repair pass before routing uncertified payloads to `NEEDS_CLINICIAN_REVIEW`.
   - Emits a FHIR `Provenance` resource per clinical resource carrying `char_start`, `char_end`, audio timestamps, confidence score, and source SHA-256.

## Quickstart

### Local Python (3.11+)
```bash
python -m venv .venv
.venv/Scripts/activate  # or source .venv/bin/activate
pip install -e ".[dev]"
pytest
uvicorn certiflow.api.app:app --reload
```

### Full Docker Stack (PostgreSQL + pgvector + HAPI FHIR R4 + API)
```bash
docker compose -f docker/docker-compose.yml up -d
python scripts/seed_terminology_db.py
```
