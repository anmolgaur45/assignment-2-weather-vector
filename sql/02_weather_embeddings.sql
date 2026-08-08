-- Chunk embeddings over weather_documents.narrative_text.
--
-- 384 dimensions because all-MiniLM-L6-v2 emits 384. The pgvector column width
-- must match the model exactly, so changing the model means changing this file.
--
-- ON DELETE CASCADE means re-syncing a document that disappears upstream takes
-- its chunks with it rather than leaving orphaned vectors that still match.

create extension if not exists vector;

create table if not exists weather_embeddings (
    id          text primary key,
    document_id text not null references weather_documents(id) on delete cascade,
    chunk_index int not null,
    chunk_text  text not null,
    embedding   vector(384) not null,
    model_name  text not null,
    created_at  timestamptz not null default now()
);

create index if not exists weather_embeddings_document_idx
    on weather_embeddings (document_id);

-- Cosine distance, matching the <=> operator the search endpoint uses. An HNSW
-- index built for a different operator class is silently ignored by the planner.
create index if not exists weather_embeddings_embedding_hnsw_idx
    on weather_embeddings using hnsw (embedding vector_cosine_ops);
