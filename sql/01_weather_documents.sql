-- Raw NWS documents. One row per forecast period or active alert, normalized
-- to a single shape by weather_client.normalize_forecast / normalize_alerts.
--
-- id is the NWS alert id for alerts, or sha256(location|updateTime|period name)
-- for forecasts. Hashing the forecast issuance time rather than the response
-- generation time is what makes a repeated sync upsert instead of duplicate.

create table if not exists weather_documents (
    id             text primary key,
    location       text not null,
    source_type    text not null check (source_type in ('alert', 'forecast')),
    headline       text,
    narrative_text text not null,
    issued_at      timestamptz,
    effective_at   timestamptz,
    payload        jsonb not null,
    synced_at      timestamptz not null default now()
);

create index if not exists weather_documents_location_source_idx
    on weather_documents (location, source_type);
