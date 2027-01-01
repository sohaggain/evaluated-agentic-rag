CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS settings (key text PRIMARY KEY, value text NOT NULL);

CREATE TABLE IF NOT EXISTS documents (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    collection  text NOT NULL,
    source      text NOT NULL,
    title       text NOT NULL,
    body_hash   text NOT NULL,
    updated_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (collection, source)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    collection  text NOT NULL,
    position    int NOT NULL,
    heading     text NOT NULL,
    body        text NOT NULL,
    words       int NOT NULL,
    embedding   vector({dimensions}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_collection ON chunks (collection) INCLUDE (words);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

-- One row for each word of each chunk. This is all BM25 needs.
CREATE TABLE IF NOT EXISTS terms (
    lexeme      text NOT NULL,
    chunk_id    bigint NOT NULL REFERENCES chunks ON DELETE CASCADE,
    uses        int NOT NULL,
    PRIMARY KEY (lexeme, chunk_id)
);
CREATE INDEX IF NOT EXISTS terms_chunk ON terms (chunk_id);
