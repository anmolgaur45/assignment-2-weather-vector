# Databricks notebook source
# MAGIC %md
# MAGIC # Chunk and embed weather narratives into pgvector
# MAGIC
# MAGIC Reads `weather_documents` rows that have no chunks yet, splits
# MAGIC `narrative_text` into overlapping windows, embeds each with
# MAGIC sentence-transformers, and writes them into `weather_embeddings` through
# MAGIC psycopg2. No Spark on the write path.
# MAGIC
# MAGIC Uses the same secret as `lakebase.py` (scope `database`, key
# MAGIC `lakebase-url`), so no extra secret is needed.
# MAGIC
# MAGIC Run `sql/01_weather_documents.sql` and `POST /weather/sync` first, or
# MAGIC there is nothing to embed.
# MAGIC
# MAGIC psycopg2-binary is installed below rather than uninstalled, which is what
# MAGIC the day-2 reference notebook does before importing it. protobuf is pinned
# MAGIC under 5 because sentence-transformers pulls 5.29.3 and the runtime's
# MAGIC mlflow-skinny requires protobuf<5.

# COMMAND ----------

# MAGIC %pip install -q "psycopg2-binary>=2.9.9" "sentence-transformers" "protobuf>=3.12.0,<5"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("documents_table", "weather_documents", "Source table")
dbutils.widgets.text("embeddings_table", "weather_embeddings", "Destination table")
dbutils.widgets.text("embedding_model", "sentence-transformers/all-MiniLM-L6-v2", "Embedding model")
dbutils.widgets.text("chunk_size", "800", "Chunk size (chars)")
dbutils.widgets.text("chunk_overlap", "100", "Chunk overlap (chars)")
dbutils.widgets.text("reembed_all", "false", "Re-embed documents that already have chunks")

DOCUMENTS_TABLE = dbutils.widgets.get("documents_table")
EMBEDDINGS_TABLE = dbutils.widgets.get("embeddings_table")
EMBEDDING_MODEL_NAME = dbutils.widgets.get("embedding_model")
CHUNK_SIZE = int(dbutils.widgets.get("chunk_size"))
CHUNK_OVERLAP = int(dbutils.widgets.get("chunk_overlap"))
REEMBED_ALL = dbutils.widgets.get("reembed_all").strip().lower() == "true"

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        f"chunk_overlap {CHUNK_OVERLAP} must be smaller than chunk_size {CHUNK_SIZE}, "
        "otherwise the sliding window never advances"
    )

# all-MiniLM-L6-v2 emits 384. The vector column width is fixed in
# sql/02_weather_embeddings.sql, so a different model needs that file changed
# too rather than silently failing on insert.
EMBEDDING_DIM = 384

print(f"model      {EMBEDDING_MODEL_NAME} -> {EMBEDDING_DIM} dims")
print(f"chunking   size={CHUNK_SIZE} overlap={CHUNK_OVERLAP} step={CHUNK_SIZE - CHUNK_OVERLAP}")
print(f"reembed    {REEMBED_ALL}")

# COMMAND ----------

import base64
from contextlib import contextmanager

import psycopg2
from databricks.sdk import WorkspaceClient
from psycopg2.extras import RealDictCursor, execute_values

_w = WorkspaceClient()


def _lakebase_url() -> str:
    """Fetch and decode the Lakebase connection URL from the Databricks secret scope."""
    secret = _w.secrets.get_secret(scope="database", key="lakebase-url")
    return base64.b64decode(secret.value).decode("utf-8")


@contextmanager
def get_connection():
    """Yield a raw psycopg2 connection with a RealDictCursor factory."""
    conn = psycopg2.connect(_lakebase_url(), cursor_factory=RealDictCursor)
    try:
        yield conn
    finally:
        conn.close()


with get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("select current_user, version()")
        row = cur.fetchone()
        print("connected as", row["current_user"])

# COMMAND ----------

with get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("create extension if not exists vector")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {EMBEDDINGS_TABLE} (
                id          TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES {DOCUMENTS_TABLE}(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                chunk_text  TEXT NOT NULL,
                embedding   VECTOR({EMBEDDING_DIM}) NOT NULL,
                model_name  TEXT NOT NULL,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS {EMBEDDINGS_TABLE}_document_idx "
            f"ON {EMBEDDINGS_TABLE} (document_id)"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS {EMBEDDINGS_TABLE}_embedding_hnsw_idx "
            f"ON {EMBEDDINGS_TABLE} USING hnsw (embedding vector_cosine_ops)"
        )
        conn.commit()

print(f"{EMBEDDINGS_TABLE} ready")

# COMMAND ----------

sql = f"""
    SELECT d.id, d.location, d.source_type, d.headline, d.narrative_text
    FROM {DOCUMENTS_TABLE} d
    WHERE d.narrative_text <> ''
"""
if not REEMBED_ALL:
    sql += f"""
      AND NOT EXISTS (
          SELECT 1 FROM {EMBEDDINGS_TABLE} e WHERE e.document_id = d.id
      )
    """
sql += " ORDER BY d.id"

with get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute(sql)
        documents = [dict(r) for r in cur.fetchall()]

print(f"documents to embed: {len(documents)}")

# COMMAND ----------


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Fixed-width sliding window over a string.

    NWS narratives have no headings or paragraph structure to split on, so a
    window is the honest tool. Most forecast periods are well under one window
    and come back as a single chunk.
    """
    step = size - overlap
    chunks = []
    for start in range(0, max(len(text), 1), step):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


pending = []
for doc in documents:
    for index, piece in enumerate(chunk_text(doc["narrative_text"], CHUNK_SIZE, CHUNK_OVERLAP)):
        pending.append(
            {
                "id": f"{doc['id']}_{index}",
                "document_id": doc["id"],
                "chunk_index": index,
                "chunk_text": piece,
            }
        )

per_doc = {}
for row in pending:
    per_doc[row["document_id"]] = per_doc.get(row["document_id"], 0) + 1

print(f"chunks: {len(pending)} from {len(documents)} documents")
if per_doc:
    counts = sorted(per_doc.values())
    single = sum(1 for c in counts if c == 1)
    print(f"  documents producing exactly one chunk: {single} of {len(counts)}")
    print(f"  chunks per document: min={counts[0]} max={counts[-1]}")

# COMMAND ----------

import os

os.environ["HF_HOME"] = "/tmp/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/tmp/.cache/huggingface"

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder="/tmp/.cache/huggingface")

vectors = []
if pending:
    vectors = model.encode(
        [row["chunk_text"] for row in pending],
        batch_size=32,
        show_progress_bar=False,
    ).tolist()

    if len(vectors[0]) != EMBEDDING_DIM:
        raise ValueError(
            f"model returned {len(vectors[0])} dims, table expects {EMBEDDING_DIM}"
        )

print(f"embedded {len(vectors)} chunks")

# COMMAND ----------

written = 0
if pending:
    rows = [
        (
            row["id"],
            row["document_id"],
            row["chunk_index"],
            row["chunk_text"],
            vector,
            EMBEDDING_MODEL_NAME,
        )
        for row, vector in zip(pending, vectors)
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(
                cur,
                f"""
                INSERT INTO {EMBEDDINGS_TABLE} (
                    id, document_id, chunk_index, chunk_text, embedding, model_name
                )
                VALUES %s
                ON CONFLICT (id) DO UPDATE
                    SET chunk_text = EXCLUDED.chunk_text,
                        embedding = EXCLUDED.embedding,
                        model_name = EXCLUDED.model_name,
                        created_at = now()
                """,
                rows,
                template="(%s, %s, %s, %s, %s::vector, %s)",
                page_size=100,
            )
            conn.commit()
    written = len(rows)

print(f"wrote {written} chunk embeddings")

# COMMAND ----------

with get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute(f"select count(*) as n from {EMBEDDINGS_TABLE}")
        print("rows in", EMBEDDINGS_TABLE, cur.fetchone()["n"])

        cur.execute(f"select vector_dims(embedding) as d from {EMBEDDINGS_TABLE} limit 1")
        row = cur.fetchone()
        print("stored vector dims", row["d"] if row else "(empty)")

        cur.execute(
            f"""
            select d.source_type, count(*) as chunks, count(distinct e.document_id) as documents
            from {EMBEDDINGS_TABLE} e
            join {DOCUMENTS_TABLE} d on d.id = e.document_id
            group by d.source_type order by d.source_type
            """
        )
        for r in cur.fetchall():
            print(f"  {r['source_type']:8} chunks={r['chunks']:5} documents={r['documents']:5}")

        cur.execute(
            f"""
            select count(*) as n from {DOCUMENTS_TABLE} d
            where not exists (select 1 from {EMBEDDINGS_TABLE} e where e.document_id = d.id)
            """
        )
        print("documents still unembedded:", cur.fetchone()["n"])

        cur.execute(
            f"""
            select indexname from pg_indexes
            where schemaname = 'public' and tablename = '{EMBEDDINGS_TABLE}'
            order by indexname
            """
        )
        print("indexes:", [r["indexname"] for r in cur.fetchall()])
