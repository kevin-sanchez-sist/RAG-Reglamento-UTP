-- Esquema de la base de datos vectorial.
-- Se ejecuta automáticamente la primera vez que arranca el contenedor
-- (docker-entrypoint-initdb.d) y también con `python -m rag init-db`.
-- Es idempotente: se puede ejecutar varias veces sin error.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS fragmentos (
    id              BIGSERIAL PRIMARY KEY,
    -- Metadatos para citar la fuente
    documento       TEXT        NOT NULL,   -- 'Reglamento Estudiantil UTP (Acuerdo 28 de 2003)'
    titulo          TEXT        NOT NULL,   -- 'TÍTULO SEGUNDO: DE LOS ESTUDIANTES DE PREGRADO'
    capitulo        TEXT        NOT NULL,   -- 'Capítulo XI - DEL RÉGIMEN DISCIPLINARIO'
    articulo        TEXT        NOT NULL,   -- '45', '135A'
    parte           INT         NOT NULL,   -- n.º de parte si el artículo se partió
    total_partes    INT         NOT NULL,
    url             TEXT        NOT NULL,   -- enlace directo al artículo
    notas_vigencia  TEXT,                   -- acuerdos que modificaron/derogaron el artículo
    -- Contenido
    contenido       TEXT        NOT NULL,   -- texto del fragmento (se muestra y va al prompt)
    texto_embebido  TEXT        NOT NULL,   -- encabezado jerárquico + contenido (lo vectorizado)
    embedding       vector(768) NOT NULL,   -- gemini-embedding-001 truncado a 768 y normalizado
    creado_en       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (articulo, parte)
);

-- Índice HNSW con distancia coseno (operador <=>).
--   m = 16              -> vecinos por nodo del grafo (valor por defecto de pgvector)
--   ef_construction = 64 -> tamaño de la lista de candidatos al construir (por defecto)
-- En consulta se ajusta hnsw.ef_search (ver rag/recuperacion.py).
CREATE INDEX IF NOT EXISTS fragmentos_embedding_hnsw
    ON fragmentos USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
