"""FastAPI backend for the Modinagar Railway Crossing (28.830938, 77.574246) prediction engine."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query

from backend.config import (
    CLOSING_SOON_WINDOW_SEC,
    IST,
    LOOKAHEAD_HOURS,
    MERGE_GAP_SEC,
    TELEMETRY_MODE,
)
from backend.data_loader import get_primary_crossing, load_corridor, load_crossings, load_train_chart
from backend.engine.state_machine import evaluate_crossing_state
from backend.models import (
    Corridor,
    Crossing,
    CrossingState,
    CrossingStatusResponse,
    DashboardResponse,
    RoadTrafficStatus,
    TrainRun,
    TrainSchedule,
)
from backend.runtime import (
    google_traffic_provider as _google_traffic_provider,
    live_provider as _live_provider,
    simulator_provider as _simulator_provider,
    tomtom_traffic_provider as _traffic_provider,
)
from backend.traffic.resolver import fetch_fatak_traffic

app = FastAPI(
    title="Modinagar Railway Crossing Prediction API",
    version="1.0.0",
    description="Method 1 (Live Train Tracking + Geofence Math + Interval Merging) for fatak (28.830938, 77.574246).",
)


def _resolve_now(sim_time: Optional[str]) -> datetime:
    if not sim_time:
        return datetime.now(IST)
    parsed = datetime.fromisoformat(sim_time)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=IST)
    return parsed.astimezone(IST)


def _parse_delays(delay_json: Optional[str]) -> dict[str, int]:
    if not delay_json:
        return {}
    try:
        raw = json.loads(delay_json)
        return {str(k): int(v) for k, v in raw.items()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid delay_json: {exc}") from exc


def _fetch_runs(
    mode: str,
    now: datetime,
    delays: dict[str, int],
    ignore_day_filter: bool,
    api_key: Optional[str],
    force_refresh: bool = False,
    startup_scan: bool = False,
):
    if mode == "live_api":
        return _live_provider.get_corridor_trains(
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
            api_key=api_key,
            force_refresh=force_refresh,
            startup_scan=startup_scan,
        )
    return _simulator_provider.get_corridor_trains(
        now=now,
        delays=delays,
        ignore_day_filter=ignore_day_filter,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/corridor", response_model=Corridor)
def get_corridor() -> Corridor:
    return load_corridor()


@app.get("/api/crossings", response_model=list[Crossing])
def get_crossings() -> list[Crossing]:
    return [c for c in load_crossings() if c.is_active]


@app.get("/api/schedule", response_model=list[TrainSchedule])
def get_schedule() -> list[TrainSchedule]:
    return load_train_chart()


@app.get("/api/trains/corridor", response_model=list[TrainRun])
def get_corridor_trains(
    sim_time: Optional[str] = Query(default=None, description="ISO timestamp in IST for simulation"),
    delay_json: Optional[str] = Query(default=None, description="JSON map of train_no -> delay_min"),
    ignore_day_filter: bool = Query(default=False),
    mode: str = Query(default=TELEMETRY_MODE, pattern="^(simulator|live_api)$"),
    force_refresh: bool = Query(default=False),
    startup_scan: bool = Query(default=False),
    x_irctc_api_key: Optional[str] = Header(default=None),
) -> list[TrainRun]:
    now = _resolve_now(sim_time)
    delays = _parse_delays(delay_json)
    runs, _, _ = _fetch_runs(
        mode,
        now,
        delays,
        ignore_day_filter,
        x_irctc_api_key,
        force_refresh=force_refresh,
        startup_scan=startup_scan,
    )
    return runs


def _resolve_crossing(crossing_id: str) -> Crossing:
    crossing = next((c for c in load_crossings() if c.id == crossing_id and c.is_active), None)
    if crossing is not None:
        return crossing
    if crossing_id == "default":
        return get_primary_crossing()
    raise HTTPException(status_code=404, detail=f"Crossing '{crossing_id}' not found")


def _fetch_road_traffic(
    crossing: Crossing,
    mode: str,
    now: datetime,
    crossing_state: CrossingState,
    google_api_key: Optional[str],
    tomtom_api_key: Optional[str],
    traffic_provider: str = "auto",
    force_refresh: bool = False,
) -> RoadTrafficStatus:
    return fetch_fatak_traffic(
        crossing=crossing,
        mode=mode,
        now=now,
        crossing_state=crossing_state,
        google_provider=_google_traffic_provider,
        tomtom_provider=_traffic_provider,
        google_api_key=google_api_key,
        tomtom_api_key=tomtom_api_key,
        traffic_provider=traffic_provider,
        force_refresh=force_refresh,
    )


@app.get("/api/crossings/{crossing_id}/status", response_model=CrossingStatusResponse)
def get_crossing_status(
    crossing_id: str,
    sim_time: Optional[str] = Query(default=None, description="ISO timestamp in IST for simulation"),
    delay_json: Optional[str] = Query(default=None, description="JSON map of train_no -> delay_min"),
    ignore_day_filter: bool = Query(default=False),
    closing_soon_window_sec: int = Query(default=CLOSING_SOON_WINDOW_SEC, ge=60, le=900),
    merge_gap_sec: int = Query(default=MERGE_GAP_SEC, ge=0, le=600),
    lookahead_hours: int = Query(default=LOOKAHEAD_HOURS, ge=1, le=12),
    mode: str = Query(default=TELEMETRY_MODE, pattern="^(simulator|live_api)$"),
    force_refresh: bool = Query(default=False),
    startup_scan: bool = Query(default=False),
    x_irctc_api_key: Optional[str] = Header(default=None),
) -> CrossingStatusResponse:
    crossing = _resolve_crossing(crossing_id)

    now = _resolve_now(sim_time)
    delays = _parse_delays(delay_json)
    runs, source_label, age_sec = _fetch_runs(
        mode,
        now,
        delays,
        ignore_day_filter,
        x_irctc_api_key,
        force_refresh=force_refresh,
        startup_scan=startup_scan,
    )
    return evaluate_crossing_state(
        crossing=crossing,
        trains=runs,
        now=now,
        telemetry_source=source_label,
        telemetry_age_sec=age_sec,
        closing_soon_window_sec=closing_soon_window_sec,
        merge_gap_sec=merge_gap_sec,
        lookahead_hours=lookahead_hours,
    )


@app.get("/api/crossings/{crossing_id}/traffic", response_model=RoadTrafficStatus)
def get_crossing_traffic(
    crossing_id: str,
    sim_time: Optional[str] = Query(default=None, description="ISO timestamp in IST for simulation"),
    delay_json: Optional[str] = Query(default=None, description="JSON map of train_no -> delay_min"),
    ignore_day_filter: bool = Query(default=False),
    mode: str = Query(default="live_api", pattern="^(simulator|live_api)$"),
    traffic_provider: str = Query(default="auto", pattern="^(auto|google|tomtom)$"),
    force_refresh: bool = Query(default=False),
    x_google_maps_api_key: Optional[str] = Header(default=None),
    x_tomtom_api_key: Optional[str] = Header(default=None),
    x_irctc_api_key: Optional[str] = Header(default=None),
) -> RoadTrafficStatus:
    """Evaluate Latifpur Tibra Road traffic (Green, Yellow, Red, Deep Red) without calling irctc.dev."""
    crossing = _resolve_crossing(crossing_id)
    now = _resolve_now(sim_time)
    delays = _parse_delays(delay_json)
    if mode == "simulator":
        runs, source_label, age_sec = _simulator_provider.get_corridor_trains(
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
        )
        crossing_state = evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source=source_label,
            telemetry_age_sec=age_sec,
        ).state
    else:
        crossing_state = _live_provider.peek_crossing_state(
            crossing=crossing,
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
            api_key=x_irctc_api_key,
        )
    return _fetch_road_traffic(
        crossing=crossing,
        mode=mode,
        now=now,
        crossing_state=crossing_state,
        google_api_key=x_google_maps_api_key,
        tomtom_api_key=x_tomtom_api_key,
        traffic_provider=traffic_provider,
        force_refresh=force_refresh,
    )


@app.get("/api/crossings/{crossing_id}/dashboard", response_model=DashboardResponse)
def get_crossing_dashboard(
    crossing_id: str,
    sim_time: Optional[str] = Query(default=None, description="ISO timestamp in IST for simulation"),
    delay_json: Optional[str] = Query(default=None, description="JSON map of train_no -> delay_min"),
    ignore_day_filter: bool = Query(default=False),
    closing_soon_window_sec: int = Query(default=CLOSING_SOON_WINDOW_SEC, ge=60, le=900),
    merge_gap_sec: int = Query(default=MERGE_GAP_SEC, ge=0, le=600),
    lookahead_hours: int = Query(default=LOOKAHEAD_HOURS, ge=1, le=12),
    mode: str = Query(default=TELEMETRY_MODE, pattern="^(simulator|live_api)$"),
    traffic_provider: str = Query(default="auto", pattern="^(auto|google|tomtom)$"),
    force_refresh: bool = Query(default=False),
    force_traffic_refresh: bool = Query(default=False),
    startup_scan: bool = Query(default=False),
    x_irctc_api_key: Optional[str] = Header(default=None),
    x_google_maps_api_key: Optional[str] = Header(default=None),
    x_tomtom_api_key: Optional[str] = Header(default=None),
) -> DashboardResponse:
    """Single-snapshot endpoint returning corridor, crossing status, trains, and Fatak Road traffic."""
    crossing = _resolve_crossing(crossing_id)

    now = _resolve_now(sim_time)
    delays = _parse_delays(delay_json)

    if mode == "live_api":
        approx_state = _live_provider.peek_crossing_state(
            crossing=crossing,
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
            api_key=x_irctc_api_key,
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs_fut = pool.submit(
                _fetch_runs,
                mode,
                now,
                delays,
                ignore_day_filter,
                x_irctc_api_key,
                force_refresh,
                startup_scan,
            )
            traffic_fut = pool.submit(
                _fetch_road_traffic,
                crossing,
                mode,
                now,
                approx_state,
                x_google_maps_api_key,
                x_tomtom_api_key,
                traffic_provider,
                force_traffic_refresh,
            )
            runs, source_label, age_sec = runs_fut.result()
            road_traffic = traffic_fut.result()
        status = evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source=source_label,
            telemetry_age_sec=age_sec,
            closing_soon_window_sec=closing_soon_window_sec,
            merge_gap_sec=merge_gap_sec,
            lookahead_hours=lookahead_hours,
        )
    else:
        runs, source_label, age_sec = _fetch_runs(
            mode,
            now,
            delays,
            ignore_day_filter,
            x_irctc_api_key,
            force_refresh=force_refresh,
            startup_scan=startup_scan,
        )
        status = evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source=source_label,
            telemetry_age_sec=age_sec,
            closing_soon_window_sec=closing_soon_window_sec,
            merge_gap_sec=merge_gap_sec,
            lookahead_hours=lookahead_hours,
        )
        road_traffic = _fetch_road_traffic(
            crossing=crossing,
            mode=mode,
            now=now,
            crossing_state=status.state,
            google_api_key=x_google_maps_api_key,
            tomtom_api_key=x_tomtom_api_key,
            traffic_provider=traffic_provider,
            force_refresh=force_traffic_refresh,
        )
    return DashboardResponse(
        corridor=load_corridor(),
        status=status,
        corridor_trains=runs,
        road_traffic=road_traffic,
    )
