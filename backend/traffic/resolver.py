"""Unified traffic provider resolver (Google Routes API primary, TomTom Orbis fallback)."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from backend.config import TOMTOM_API_KEY
from backend.models import Crossing, CrossingState, RoadTrafficStatus, TrafficLevel
from backend.traffic.google_routes_client import GoogleRoutesTrafficProvider
from backend.traffic.tomtom_client import TomTomTrafficProvider, build_simulated_traffic_status


def fetch_fatak_traffic(
    crossing: Crossing,
    mode: str,
    now: datetime,
    crossing_state: CrossingState,
    google_provider: GoogleRoutesTrafficProvider,
    tomtom_provider: TomTomTrafficProvider,
    google_api_key: Optional[str] = None,
    tomtom_api_key: Optional[str] = None,
    traffic_provider: str = "auto",
    force_refresh: bool = False,
) -> RoadTrafficStatus:
    """Resolve Latifpur Tibra Road traffic using Google Routes API primary and TomTom fallback."""
    if mode != "live_api":
        return build_simulated_traffic_status(
            crossing=crossing,
            crossing_state=crossing_state,
            now=now,
        )

    pref = (traffic_provider or "auto").strip().lower()
    if pref == "tomtom":
        return tomtom_provider.get_fatak_traffic(
            crossing=crossing,
            now=now,
            api_key=tomtom_api_key,
            force_refresh=force_refresh,
        )

    if pref == "google":
        return google_provider.get_fatak_traffic(
            crossing=crossing,
            now=now,
            crossing_state=crossing_state,
            api_key=google_api_key,
            force_refresh=force_refresh,
        )

    # Auto mode: prefer Google Routes API when key is configured, fall back to TomTom
    if google_provider.has_api_key(google_api_key):
        google_res = google_provider.get_fatak_traffic(
            crossing=crossing,
            now=now,
            crossing_state=crossing_state,
            api_key=google_api_key,
            force_refresh=force_refresh,
        )
        if google_res.status != TrafficLevel.UNKNOWN:
            return google_res

        has_tomtom = bool((tomtom_api_key or tomtom_provider._default_api_key or TOMTOM_API_KEY or "").strip())
        if has_tomtom:
            fallback_res = tomtom_provider.get_fatak_traffic(
                crossing=crossing,
                now=now,
                api_key=tomtom_api_key,
                force_refresh=force_refresh,
            )
            if fallback_res.status != TrafficLevel.UNKNOWN:
                fallback_res.source = f"{fallback_res.source} (Google fallback)"
                return fallback_res
        return google_res

    return tomtom_provider.get_fatak_traffic(
        crossing=crossing,
        now=now,
        api_key=tomtom_api_key,
        force_refresh=force_refresh,
    )
