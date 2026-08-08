# Weather vector retrieval

A Flask app on Databricks Apps that pulls National Weather Service forecasts and
active alerts into Lakebase, embeds the narrative text with
`all-MiniLM-L6-v2`, and serves cosine similarity search over pgvector.

Built on the day-2 reference app. The Massive news and watchlist routes are
still in `app.py` because they're the shape this mirrors. They don't work in
this workspace: the only secret scope that exists is `database`, so
`MassiveClient.__init__` fails with "Scope massive does not exist!" before it
makes a request. The stock watchlist panel at the bottom of the page is that
code, kept and labelled.

## Which source, and why forecasts as well as alerts

api.weather.gov, no API key. It wants a `User-Agent` that identifies your
application instead.

I ingest forecast periods and active alerts together. The obvious version of
this assignment is alerts only, and it has a failure mode that looks exactly
like a broken client: `GET /alerts/active?area=IL` returns an empty array when
nothing is happening, so on a calm day you get an empty table, nothing to
embed, and no way to tell that apart from a bug. Forecasts don't have that
problem. Every location returns exactly 14 periods every single time, which I
checked across all eight.

Alerts were plentiful the day I built this, 59 across eight states, so the
empty-array case never fired. That's luck, and it's the reason forecasts are in
there.

Carrying both also gets the multi-source filtering goal for free, since
`source_type` is a column and `/weather/search` accepts it as a filter.

Eight locations, hardcoded with coordinates because NWS resolves a point to a
forecast grid and has no place-name lookup:

    Chicago IL, Austin TX, Miami FL, Denver CO,
    Seattle WA, Phoenix AZ, New Orleans LA, Buffalo NY

### Two things about the API that cost me time

The `User-Agent` requirement is real but narrower than I expected. I tested it
directly against `/points/41.88,-87.63`:

    default python-requests UA    200
    empty User-Agent              403
    descriptive UA                200

An empty header is rejected. The library default is accepted today. The
descriptive header stays, because NWS documents it as required and can start
enforcing it, and "it worked without one" isn't evidence you can drop it.

The forecast response has no `updated` field. It has `updateTime` and
`generatedAt`, and the difference decides whether sync is idempotent.
`generatedAt` is when the response was built, so it changes on every request.
Hashing it into document ids would make every sync insert a fresh copy of the
same forecast, and the duplication would be silent. `updateTime` is the
issuance time and holds steady between issuances, so that's what the id hash
uses.

## Schema

### weather_documents

One row per forecast period or active alert, both normalized to the same shape.

    id             text primary key
    location       text not null
    source_type    text not null check (source_type in ('alert','forecast'))
    headline       text
    narrative_text text not null
    issued_at      timestamptz
    effective_at   timestamptz
    payload        jsonb not null
    synced_at      timestamptz not null default now()

    index on (location, source_type)

`id` is the NWS alert id for alerts, and `sha256(location|updateTime|period
name)` for forecast periods. That's what makes `POST /weather/sync` idempotent.
Syncing twice in a row writes the same 170-odd rows and adds zero, which I
verified against the table rather than by comparing hashes in memory.

`payload` keeps the raw JSON so nothing is lost in normalization. It's where
`areaDesc` lives, which matters for the alert attribution limitation below.

### weather_embeddings

    id          text primary key
    document_id text not null references weather_documents(id) on delete cascade
    chunk_index int not null
    chunk_text  text not null
    embedding   vector(384) not null
    model_name  text not null
    created_at  timestamptz not null default now()

    index using hnsw (embedding vector_cosine_ops)

384 dimensions because `all-MiniLM-L6-v2` emits 384. The pgvector column width
has to match the model exactly, so swapping models means editing
`sql/02_weather_embeddings.sql` too.

The HNSW index uses `vector_cosine_ops` to match the `<=>` operator the search
query orders by. An index built for a different operator class gets silently
ignored by the planner, which is a quiet way to lose an index you think you
have.

`ON DELETE CASCADE` means a document that disappears takes its chunks with it.
Without it you get orphaned vectors that still match queries and return rows
whose source is gone.

### Chunking, and why a sliding window is enough

`CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 100`, so the window advances 700
characters at a time.

NWS text is short. Here's what a run over 172 documents actually produced:

    forecast   112 documents -> 112 chunks, every one a single chunk
    alert       60 documents -> 110 chunks, 1.83 average, 3 at most

    documents fitting in one chunk: 129 of 172

    narrative length, forecast   median 102 chars, max 333
    narrative length, alert      median 992 chars, max 1553

Three quarters of the corpus never splits, and no document reaches four chunks.
A section-aware splitter would be machinery for a problem this text doesn't
have, because the text has no sections. There are no headings and no paragraph
structure to split on, so a fixed window is the honest tool. Only alerts split
at all, and never far.

## Running it end to end

Everything below assumes the `database` secret scope holds a base64 Postgres
URL under `lakebase-url`, which `lakebase.py` reads.

### 1. Create the tables

Run `sql/01_weather_documents.sql` and then
`sql/02_weather_embeddings.sql` against Lakebase. The second one enables the
`vector` extension itself. `POST /weather/sync` also creates
`weather_documents` if it's missing, so the app is self-sufficient on a cold
database, but the SQL files are the copies meant to be read.

### 2. Sync

Use the Sync panel on the app's home page, or:

    POST /weather/sync
    {}                                            all eight locations
    {"locations": ["Chicago, IL"], "limit": 5}    one location, 5 documents

Returns a total and a per-location breakdown. A full sync makes 24 requests to
api.weather.gov and takes about 2.5 seconds from the app. Expect roughly 170 to
180 documents, depending on how many alerts happen to be active.

### 3. Embed

Run `notebooks/ingest_weather_embeddings.py` on serverless. It reads documents
that have no chunk rows yet, chunks them, embeds them, and writes through
`execute_values` with a `%s::vector` cast so the column is a real vector on
insert.

First run took 150 seconds, most of it downloading the 90MB model. Re-running
after a later sync embedded only the 37 new chunks rather than redoing all 259,
so the incremental filter works.

Set the `reembed_all` widget to `true` to rebuild every vector, which you'd want
after changing the model or the chunk size.

### 4. Search

Use the Semantic search panel, or:

    POST /weather/search
    {"query": "flash flooding and heavy rain overnight", "top_k": 5}
    {"query": "hot weather", "top_k": 3, "source_type": "forecast"}

`top_k` is clamped to 1..20. `source_type` is optional and accepts `alert` or
`forecast`. The model is loaded once when the app imports, so a search doesn't
pay to read it from disk.

Results come back ranked, joined to the document each chunk came from:

    "flash flooding and heavy rain overnight"
      0.6696  alert  Austin, TX    Flash Flood Warning
      0.6244  alert  Buffalo, NY   Special Weather Statement
      0.5962  alert  Buffalo, NY   Flash Flood Warning

    "dangerously hot temperatures and heat index"
      0.5632  alert  Phoenix, AZ   Extreme Heat Warning
      0.5292  alert  Buffalo, NY   Heat Advisory

## Known limitations

**Cosine search always returns something.** Ask for `snow and freezing
conditions` in August and you get Denver forecasts at 0.376, against 0.67 for a
query the corpus can actually answer. Nothing in the data is about snow. A low
top score is the only signal that no relevant document exists, and a caller
reading the ranking alone would think Denver was about to get snow. There's no
similarity floor in the endpoint.

**Forecast narratives are formulaic, so they cluster tightly.** "Sunny, with a
high near 79. East northeast wind 5 to 10 mph." differs from the next period
mostly in numbers, which sentence embeddings barely distinguish. Alerts have
much more distinctive language and dominate the top of most result sets.

**Alerts only exist when the weather is bad.** On a calm day there are none for
a state, and the corpus is forecasts alone. This is why forecasts are ingested,
and it's still a limitation for anything alert-shaped.

**The corpus grows and nothing expires.** Hashing `updateTime` makes a repeated
sync idempotent, and it also means a re-issued forecast produces a fresh set of
14 rows while the old set stays. I watched Miami go to 2 issuances and 28
forecast documents while the other seven locations sat at 1 and 14. Expired
alerts are never deleted either, so alert rows went from 60 to 77 across a few
syncs. There's no retention policy and no cleanup job.

**Alerts are attributed to the wrong place.** They're fetched per state and
labelled with the city whose state was queried, so a row saying "Austin, TX" can
describe counties hundreds of miles away. The true area stays in
`payload -> areaDesc`. Related: one alert spanning the Texas and Louisiana
border came back from both state queries with the same NWS id, and since `id` is
the primary key, whichever location syncs last wins. That's one row out of 171.

**The HNSW index isn't being used.** I checked with `EXPLAIN` rather than
assuming, and the planner picks `Seq Scan` plus `Sort` at 222 rows, because at
that size a scan beats descending an HNSW graph. The operator class matches, so
this is about corpus size. The index is there for when the table grows, and
right now it earns nothing.

**No scheduled refresh.** Sync and embed are both manual. Data is as old as the
last time someone pressed the button, and the app gives no indication of that
beyond `synced_at`.

**US only.** NWS covers the United States, so the eight locations are as
international as this gets.
