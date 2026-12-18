"""Pydantic data models for corridor topology, train runs, closure windows, and crossing state."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Direction(str, Enum):
    NORTH = "NORTH"  # GZB -> MTC
    SOUTH = "SOUTH"  # MTC -> GZB


class CrossingState(str, Enum):
    CLEAR_OPEN = "CLEAR_OPEN"
    OPENED_RECENTLY = "OPENED_RECENTLY"
    CLOSING_SOON = "CLOSING_SOON"
    CLOSED = "CLOSED"
    UNKNOWN = "UNKNOWN"


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class TrafficLevel(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"
    DEEP_RED = "DEEP_RED"
    UNKNOWN = "UNKNOWN"


class Station(BaseModel):
    code: str
    name: str
    lat: float
    lon: float
    km_from_gzb: float
    role: str


class Corridor(BaseModel):
    corridor_id: str
    name: str
    total_distance_km: float
    stations: list[Station]
    excluded_routes: dict


class Crossing(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    km_from_gzb: float
    alpha_gzb_to_mtc: float
    nearest_station: str
    offset_from_mdnr_km: float
    t_pre_sec: int = 210
    t_post_sec: int = 35
    is_active: bool = True
    notes: str = ""


class StationStopSchedule(BaseModel):
    arr: Optional[str] = None
    dep: Optional[str] = None


class TrainSchedule(BaseModel):
    train_no: str
    name: str
    category: str
    direction: Direction
    halts_at_mdnr: bool
    days: list[str]
    origin_days: Optional[list[str]] = None
    journey_day: int = 1
    frequency_note: Optional[str] = None
    schedule: dict[str, StationStopSchedule]


class TrainRun(BaseModel):
    """Live or simulated running instance of a train on the GZB <-> MTC corridor."""

    train_no: str
    name: str
    category: str
    direction: Direction
    halts_at_mdnr: bool
    journey_day: int = 1
    service_date: Optional[str] = None
    origin_date: Optional[str] = None
    delay_min: int = 0
    # Actual/expected station event times (timezone-aware IST datetimes)
    station_times: dict[str, dict[str, datetime]] = Field(default_factory=dict)
    # Current estimated corridor position (for map/UI)
    current_km_from_gzb: Optional[float] = None
    current_lat: Optional[float] = None
    current_lon: Optional[float] = None
    corridor_status: str = "SCHEDULED"  # SCHEDULED, APPROACHING, ON_CORRIDOR, CLEARED
    has_live_anchor: bool = False
    eta_crossing_override: Optional[datetime] = None
    api_updated_at: Optional[datetime] = None
    ntes_last_updated: Optional[datetime] = None
    last_checked_at: Optional[datetime] = None
    last_web_checked_at: Optional[datetime] = None
    current_location_label: Optional[str] = None
    suppress_closure: bool = False
    stale_web_exhausted: bool = False


class ClosureWindow(BaseModel):
    train_no: str
    train_name: str
    category: str
    direction: Direction
    halts_at_mdnr: bool
    delay_min: int
    eta_crossing: datetime
    close_start: datetime
    close_end: datetime
    tier: str  # "TIER_1_FLANKING" or "TIER_2_ANCHOR"
    confidence: ConfidenceLevel
    has_live_anchor: bool = False
    api_updated_at: Optional[datetime] = None
    ntes_last_updated: Optional[datetime] = None
    last_checked_at: Optional[datetime] = None
    last_web_checked_at: Optional[datetime] = None
    current_location_label: Optional[str] = None
    suppress_closure: bool = False
    stale_web_exhausted: bool = False


class MergedClosureBlock(BaseModel):
    start: datetime
    end: datetime
    duration_sec: int
    train_count: int
    trains: list[ClosureWindow]
    is_merged_cluster: bool


class CrossingStatusResponse(BaseModel):
    crossing: Crossing
    state: CrossingState
    confidence: ConfidenceLevel
    evaluated_at: datetime
    telemetry_source: str
    countdown_sec: Optional[int] = None
    next_change_at: Optional[datetime] = None
    active_block: Optional[MergedClosureBlock] = None
    next_block: Optional[MergedClosureBlock] = None
    upcoming_blocks: list[MergedClosureBlock] = Field(default_factory=list)
    summary: str
    disclaimer: str = (
        "Road traffic & wait-time estimate only. Never rely on this app for physical rail safety."
    )


class TrafficSegment(BaseModel):
    coordinates: list[list[float]]
    relative_speed: Optional[float] = None
    absolute_speed_kmh: Optional[float] = None
    road_category: Optional[str] = None
    road_subcategory: Optional[str] = None
    road_closure: bool = False
    distance_m: float
    status: TrafficLevel


class RoadTrafficStatus(BaseModel):
    status: TrafficLevel
    label: str
    color_hex: str
    relative_speed: Optional[float] = None
    min_relative_speed: Optional[float] = None
    absolute_speed_kmh: Optional[float] = None
    duration_sec: Optional[int] = None
    static_duration_sec: Optional[int] = None
    delay_ratio: Optional[float] = None
    distance_meters: Optional[int] = None
    road_closure: bool = False
    segment_count: int = 0
    tile_z: int = 14
    tile_x: int = 0
    tile_y: int = 0
    source: str
    evaluated_at: datetime
    last_updated_at: Optional[datetime] = None
    summary: str
    segments: list[TrafficSegment] = Field(default_factory=list)


class DashboardResponse(BaseModel):
    corridor: Corridor
    status: CrossingStatusResponse
    corridor_trains: list[TrainRun] = Field(default_factory=list)
    road_traffic: Optional[RoadTrafficStatus] = None
