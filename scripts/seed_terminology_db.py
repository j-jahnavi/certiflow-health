"""Seed PostgreSQL + pgvector with CertiFlow closed-world clinical terminology concepts."""

from __future__ import annotations

import psycopg

from certiflow.config import get_settings
from certiflow.security.crypto import normalize_psycopg_dsn
from certiflow.terminology.index import compute_dense_embedding
from certiflow.terminology.seed_concepts import SEED_CONCEPTS


def main() -> None:
    settings = get_settings()
    dsn = normalize_psycopg_dsn(settings.postgres_dsn)
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            for concept in SEED_CONCEPTS:
                combined = " ".join((concept.display, *concept.synonyms))
                vec = compute_dense_embedding(combined).tolist()
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                cur.execute(
                    """
                    INSERT INTO terminology_concepts
                        (code, display, system, semantic_tag, synonyms, standard_strengths_mg, standard_forms, embedding)
                    VALUES
                        (%(code)s, %(display)s, %(system)s, %(semantic_tag)s, %(synonyms)s, %(strengths)s, %(forms)s, %(embedding)s::vector)
                    ON CONFLICT (system, code) DO UPDATE SET
                        display = EXCLUDED.display,
                        semantic_tag = EXCLUDED.semantic_tag,
                        synonyms = EXCLUDED.synonyms,
                        standard_strengths_mg = EXCLUDED.standard_strengths_mg,
                        standard_forms = EXCLUDED.standard_forms,
                        embedding = EXCLUDED.embedding
                    """,
                    {
                        "code": concept.code,
                        "display": concept.display,
                        "system": concept.system.value,
                        "semantic_tag": concept.semantic_tag,
                        "synonyms": list(concept.synonyms),
                        "strengths": list(concept.standard_strengths_mg),
                        "forms": list(concept.standard_forms),
                        "embedding": vec_literal,
                    },
                )
        conn.commit()
    print(f"Seeded {len(SEED_CONCEPTS)} closed-world concepts into PostgreSQL + pgvector.")


if __name__ == "__main__":
    main()
