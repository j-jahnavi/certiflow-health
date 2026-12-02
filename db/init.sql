CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS terminology_concepts (
    id BIGSERIAL PRIMARY KEY,
    code TEXT NOT NULL,
    display TEXT NOT NULL,
    system TEXT NOT NULL,
    semantic_tag TEXT NOT NULL,
    synonyms TEXT[] NOT NULL DEFAULT '{}',
    standard_strengths_mg DOUBLE PRECISION[] NOT NULL DEFAULT '{}',
    standard_forms TEXT[] NOT NULL DEFAULT '{}',
    search_tsv TSVECTOR,
    embedding VECTOR(256) NOT NULL,
    UNIQUE (system, code)
);

CREATE OR REPLACE FUNCTION terminology_concepts_update_tsv()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_tsv := to_tsvector(
        'english',
        coalesce(NEW.display, '') || ' ' || coalesce(array_to_string(NEW.synonyms, ' '), '')
    );
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_terminology_concepts_tsv ON terminology_concepts;
CREATE TRIGGER trg_terminology_concepts_tsv
    BEFORE INSERT OR UPDATE OF display, synonyms ON terminology_concepts
    FOR EACH ROW
    EXECUTE FUNCTION terminology_concepts_update_tsv();

CREATE INDEX IF NOT EXISTS idx_terminology_tsv
    ON terminology_concepts USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_terminology_embedding
    ON terminology_concepts USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_terminology_semantic_tag
    ON terminology_concepts (semantic_tag);

-- Dedicated views for source vocabulary governance (RxNorm / SNOMED CT / LOINC)
CREATE OR REPLACE VIEW rxnorm_concepts AS
SELECT * FROM terminology_concepts
WHERE system = 'http://www.nlm.nih.gov/research/umls/rxnorm';

CREATE OR REPLACE VIEW snomed_concepts AS
SELECT * FROM terminology_concepts
WHERE system = 'http://snomed.info/sct';

CREATE OR REPLACE VIEW loinc_concepts AS
SELECT * FROM terminology_concepts
WHERE system = 'http://loinc.org';

-- Stage 1 encrypted immutable source documents (zero plaintext PHI at rest)
CREATE TABLE IF NOT EXISTS source_documents (
    document_id TEXT PRIMARY KEY,
    document_type TEXT NOT NULL,
    modality TEXT NOT NULL,
    encrypted_payload_b64 TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    word_timestamps_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    asr_provider TEXT,
    created_at TIMESTAMPTZ NOT NULL
);

-- Tamper-evident hash-chained PHI access audit log
CREATE TABLE IF NOT EXISTS phi_audit_log (
    sequence BIGINT PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    document_id TEXT NOT NULL,
    resource_hash TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    prev_entry_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_phi_audit_document_id
    ON phi_audit_log (document_id);
