"""
Client for the National Weather Service API.

Mirrors massive_client.py in shape, with one difference that matters: NWS has
no API key and no secret scope. It instead requires a User-Agent identifying
the application on every request, and returns 403 without one, which reads like
a firewall block rather than a client error.
"""

import hashlib
import json
import os
import time
from typing import Any

import requests

_BASE_URL = os.environ.get("NWS_API_BASE_URL", "https://api.weather.gov")
_USER_AGENT = os.environ.get(
    "NWS_USER_AGENT",
    "databricks-bootcamp (30744879+anmolgaur45@users.noreply.github.com)",
)

_DEFAULT_TIMEOUT = 30
_MAX_ATTEMPTS = 4
_BACKOFF_SECONDS = 1.5

# Coordinates are fixed here because NWS resolves a point to a forecast grid
# and has no place-name lookup. The eight are spread across climates so the
# embedded narratives are not eight variations on the same weather.
LOCATIONS: dict[str, tuple[float, float, str]] = {
    "Chicago, IL": (41.88, -87.63, "IL"),
    "Austin, TX": (30.27, -97.74, "TX"),
    "Miami, FL": (25.77, -80.19, "FL"),
    "Denver, CO": (39.74, -104.98, "CO"),
    "Seattle, WA": (47.61, -122.33, "WA"),
    "Phoenix, AZ": (33.45, -112.07, "AZ"),
    "New Orleans, LA": (29.95, -90.07, "LA"),
    "Buffalo, NY": (42.89, -78.88, "NY"),
}


class NwsClient:
    """Thin wrapper around api.weather.gov with the required User-Agent and retries."""

    def __init__(self, base_url: str | None = None, timeout: int = _DEFAULT_TIMEOUT):
        self.base_url = (base_url or _BASE_URL).rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": _USER_AGENT,
                "Accept": "application/geo+json",
            }
        )

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """
        GET with retries on 429, 5xx and connection errors.

        api.weather.gov rate limits without publishing a limit and returns 500s
        under load, both of which clear on their own. 4xx other than 429 is a
        real client error and is raised on the first attempt.
        """
        last_error: Exception = RuntimeError(f"no attempt made for {path}")

        for attempt in range(_MAX_ATTEMPTS):
            try:
                resp = self._session.get(
                    f"{self.base_url}{path}", params=params, timeout=self.timeout
                )
            except requests.RequestException as err:
                last_error = err
            else:
                if resp.status_code != 429 and resp.status_code < 500:
                    resp.raise_for_status()
                    return resp.json()
                last_error = requests.HTTPError(
                    f"{resp.status_code} from {path}", response=resp
                )

            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_BACKOFF_SECONDS * (2**attempt))

        raise last_error

    def resolve_point(self, lat: float, lon: float) -> dict:
        """Resolve coordinates to the NWS forecast grid covering them."""
        props = self.get(f"/points/{lat},{lon}").get("properties", {})
        return {
            "grid_id": props.get("gridId"),
            "grid_x": props.get("gridX"),
            "grid_y": props.get("gridY"),
            "forecast_url": props.get("forecast"),
        }

    def get_forecast(self, lat: float, lon: float) -> dict:
        """
        Two-step lookup: coordinates to grid, then grid to forecast periods.

        Returns `updateTime` alongside the periods, not `generatedAt`.
        generatedAt is the moment the response was built and changes on every
        request, so building document ids from it would make every sync insert
        a fresh copy of the same forecast.
        """
        point = self.resolve_point(lat, lon)
        data = self.get(
            f"/gridpoints/{point['grid_id']}/{point['grid_x']},{point['grid_y']}/forecast"
        )
        props = data.get("properties", {})
        return {
            "issued_at": props.get("updateTime"),
            "periods": props.get("periods", []),
        }

    def get_active_alerts(self, state: str) -> list[dict]:
        """
        Active alerts for a state.

        An empty features array is the normal response on a calm day, not an
        error. Treating it as one is why this pipeline ingests forecasts too.
        """
        data = self.get("/alerts/active", params={"area": state})
        return data.get("features", [])


def _forecast_document_id(location: str, issued_at: str, period_name: str) -> str:
    """Stable id for a forecast period, so re-syncing the same issuance upserts."""
    raw = f"{location}|{issued_at}|{period_name}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_forecast(location: str, forecast: dict) -> list[dict]:
    """Turn one forecast response into one document per period."""
    issued_at = forecast.get("issued_at")
    documents = []

    for period in forecast.get("periods", []):
        narrative = (period.get("detailedForecast") or "").strip()
        if not narrative:
            continue
        documents.append(
            {
                "id": _forecast_document_id(location, issued_at, period.get("name", "")),
                "location": location,
                "source_type": "forecast",
                "headline": period.get("name"),
                "narrative_text": narrative,
                "issued_at": issued_at,
                "effective_at": period.get("startTime"),
                "payload": json.dumps(period),
            }
        )

    return documents


def normalize_alerts(location: str, features: list[dict]) -> list[dict]:
    """Turn active alert features into documents sharing the forecast shape."""
    documents = []

    for feature in features:
        props = feature.get("properties", {})
        parts = [props.get("description"), props.get("instruction")]
        narrative = "\n\n".join(p.strip() for p in parts if p and p.strip())
        if not narrative:
            continue
        documents.append(
            {
                "id": props.get("id") or feature.get("id"),
                "location": location,
                "source_type": "alert",
                "headline": props.get("event"),
                "narrative_text": narrative,
                "issued_at": props.get("sent"),
                "effective_at": props.get("effective"),
                "payload": json.dumps(feature),
            }
        )

    return documents


def fetch_documents(location: str, client: NwsClient | None = None) -> list[dict]:
    """
    Every document for one location: forecast periods plus active state alerts.

    Alerts are scoped to a state and are attributed to the location whose state
    was queried, so a document labelled "Austin, TX" may describe a county
    hundreds of miles away. The true area stays in the payload under areaDesc.
    """
    if location not in LOCATIONS:
        raise KeyError(f"unknown location {location!r}, expected one of {sorted(LOCATIONS)}")

    lat, lon, state = LOCATIONS[location]
    client = client or NwsClient()

    documents = normalize_forecast(location, client.get_forecast(lat, lon))
    documents.extend(normalize_alerts(location, client.get_active_alerts(state)))
    return documents
