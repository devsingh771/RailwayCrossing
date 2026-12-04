"""Shared singleton provider instances with disk-backed caches across FastAPI & Streamlit."""

from __future__ import annotations

from backend.config import TOMTOM_CACHE_PATH, TRACKER_CACHE_PATH, TRAFFIC_CACHE_PATH
from backend.telemetry.live_api import LiveApiTelemetryProvider
from backend.telemetry.simulator import SimulatorTelemetryProvider
from backend.traffic.google_routes_client import GoogleRoutesTrafficProvider
from backend.traffic.tomtom_client import TomTomTrafficProvider

simulator_provider = SimulatorTelemetryProvider()
live_provider = LiveApiTelemetryProvider(persist_path=TRACKER_CACHE_PATH)
google_traffic_provider = GoogleRoutesTrafficProvider(persist_path=TRAFFIC_CACHE_PATH)
tomtom_traffic_provider = TomTomTrafficProvider(persist_path=TOMTOM_CACHE_PATH)
