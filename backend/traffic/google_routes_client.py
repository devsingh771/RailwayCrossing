"""Google Maps Routes API v2 (computeRoutes) client for Latifpur Tibra Road traffic."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

from backend.config import (
    GOOGLE_FATAK_DEST_LAT,
    GOOGLE_FATAK_DEST_LON,
    GOOGLE_FATAK_ORIGIN_LAT,
    GOOGLE_FATAK_ORIGIN_LON,
    GOOGLE_MAPS_API_KEY,
    GOOGLE_MAX_FATAK_OFFSET_M,
    GOOGLE_MAX_ROUTE_DISTANCE_M,
    GOOGLE_ROUTES_API_URL,
    GOOGLE_TRAFFIC_ACTIVE_TTL_SEC,
    GOOGLE_TRAFFIC_BIDIRECTIONAL,
    GOOGLE_TRAFFIC_CLEAR_OPEN_RECHECK_SEC,
    GOOGLE_TRAFFIC_DEEP_RED_RATIO,
    GOOGLE_TRAFFIC_IDLE_TTL_SEC,
    GOOGLE_TRAFFIC_JAM_DEEP_RED_RATIO,
    GOOGLE_TRAFFIC_JAM_RED_RATIO,
    GOOGLE_TRAFFIC_JAM_YELLOW_RATIO,
    GOOGLE_TRAFFIC_MIN_DEEP_RED_EXTRA_SEC,
    GOOGLE_TRAFFIC_MIN_RED_EXTRA_SEC,
    GOOGLE_TRAFFIC_MIN_YELLOW_EXTRA_SEC,
    GOOGLE_TRAFFIC_RED_RATIO,
    GOOGLE_TRAFFIC_SLOW_RATIO,
    TOMTOM_TRAFFIC_ZOOM,
)
from backend.models import (
    Crossing,
    CrossingState,
    RoadTrafficStatus,
    TrafficLevel,
    TrafficSegment,
)
from backend.traffic.mvt_decoder import lat_lon_to_tile, point_to_polyline_distance_m
from backend.traffic.tomtom_client import TRAFFIC_META

_ACTIVE_GATE_STATES = {
    CrossingState.CLOSED,
    CrossingState.CLOSING_SOON,
    CrossingState.OPENED_RECENTLY,
}

_FIELD_MASK = (
    "routes.duration,"
    "routes.staticDuration,"
    "routes.distanceMeters,"
    "routes.travelAdvisory.speedReadingIntervals,"
    "routes.polyline.encodedPolyline"
)

_GOOGLE_INTERVAL_LEVEL: dict[str, TrafficLevel] = {
    "NORMAL": TrafficLevel.GREEN,
    "SLOW": TrafficLevel.GREEN,
    "TRAFFIC_JAM": TrafficLevel.YELLOW,
}

_SEVERITY_ORDER: dict[TrafficLevel, int] = {
    TrafficLevel.UNKNOWN: 0,
    TrafficLevel.GREEN: 1,
    TrafficLevel.YELLOW: 2,
    TrafficLevel.RED: 3,
    TrafficLevel.DEEP_RED: 4,
}


def decode_encoded_polyline(encoded: str) -> list[tuple[float, float]]:
    """Decode a Google Encoded Polyline string (1e5 precision) into (lat, lon) pairs."""
    if not encoded:
        return []
    coords: list[tuple[float, float]] = []
    idx = 0
    lat = 0
    lon = 0
    n = len(encoded)

    while idx < n:
        for is_lon in (False, True):
            shift = 0
            result = 0
            while idx < n:
                b = ord(encoded[idx]) - 63
                idx += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if (result & 1) else (result >> 1)
            if is_lon:
                lon += delta
            else:
                lat += delta
        coords.append((lat / 1e5, lon / 1e5))
    return coords


def _parse_duration_sec(raw: object) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return max(0, int(round(float(raw))))
    text = str(raw).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        return max(0, int(round(float(text))))
    except ValueError:
        return None


def classify_google_route_traffic(
    intervals: list[dict],
    duration_sec: Optional[int],
    static_duration_sec: Optional[int],
) -> tuple[TrafficLevel, Optional[float], Optional[float]]:
    """Classify route into Green/Yellow/Red/Deep Red using speedReadingIntervals & duration ratio."""
    delay_ratio: Optional[float] = None
    rel_speed: Optional[float] = None
    if duration_sec is not None and static_duration_sec is not None and static_duration_sec > 0:
        eff_dur = max(1, duration_sec)
        delay_ratio = round(eff_dur / static_duration_sec, 2)
        rel_speed = round(min(1.0, static_duration_sec / eff_dur), 3)

    speeds = {str(iv.get("speed", "")).upper() for iv in intervals}
    has_jam = "TRAFFIC_JAM" in speeds
    has_slow = "SLOW" in speeds

    if delay_ratio is not None:
        extra_sec = max(0, (duration_sec or 0) - (static_duration_sec or 0))
        if extra_sec >= GOOGLE_TRAFFIC_MIN_DEEP_RED_EXTRA_SEC and (
            delay_ratio >= GOOGLE_TRAFFIC_DEEP_RED_RATIO
            or (has_jam and delay_ratio >= GOOGLE_TRAFFIC_JAM_DEEP_RED_RATIO)
        ):
            return TrafficLevel.DEEP_RED, delay_ratio, rel_speed
        if extra_sec >= GOOGLE_TRAFFIC_MIN_RED_EXTRA_SEC and (
            delay_ratio >= GOOGLE_TRAFFIC_RED_RATIO
            or (has_jam and delay_ratio >= GOOGLE_TRAFFIC_JAM_RED_RATIO)
        ):
            return TrafficLevel.RED, delay_ratio, rel_speed
        if extra_sec >= GOOGLE_TRAFFIC_MIN_YELLOW_EXTRA_SEC and (
            delay_ratio >= GOOGLE_TRAFFIC_SLOW_RATIO
            or (has_jam and delay_ratio >= GOOGLE_TRAFFIC_JAM_YELLOW_RATIO)
        ):
            return TrafficLevel.YELLOW, delay_ratio, rel_speed
        return TrafficLevel.GREEN, delay_ratio, rel_speed

    if has_jam:
        return TrafficLevel.YELLOW, None, 0.55
    if has_slow:
        return TrafficLevel.GREEN, None, 0.80
    if intervals:
        return TrafficLevel.GREEN, None, 0.90
    return TrafficLevel.UNKNOWN, None, None


@dataclass
class _RouteCacheEntry:
    fetched_epoch: float
    directions: dict[str, dict]
    fetched_for_state: Optional[str] = None
    clear_open_stage: int = 0


@dataclass
class _DirectionEval:
    label: str
    level: TrafficLevel
    dur_sec: Optional[int]
    static_sec: Optional[int]
    delay_ratio: Optional[float]
    rel_speed: Optional[float]
    distance_m: Optional[int]
    detour_detected: bool
    segments: list[TrafficSegment]


def _format_traffic_updated_label(age_sec: int, last_updated_at: datetime) -> str:
    """Format concise relative + IST timestamp for when traffic was last fetched."""
    if age_sec < 60:
        ago = "just now"
    elif age_sec < 3600:
        ago = f"{age_sec // 60}m ago"
    else:
        ago = f"{age_sec // 3600}h {(age_sec % 3600) // 60}m ago"
    return f"Updated {ago} ({last_updated_at.strftime('%H:%M IST')})"


class GoogleRoutesTrafficProvider:
    """Queries Google Maps Routes API (computeRoutes) across Latifpur Tibra Road fatak."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: str = GOOGLE_ROUTES_API_URL,
        origin: tuple[float, float] = (GOOGLE_FATAK_ORIGIN_LAT, GOOGLE_FATAK_ORIGIN_LON),
        destination: tuple[float, float] = (GOOGLE_FATAK_DEST_LAT, GOOGLE_FATAK_DEST_LON),
        active_ttl_sec: int = GOOGLE_TRAFFIC_ACTIVE_TTL_SEC,
        idle_ttl_sec: int = GOOGLE_TRAFFIC_IDLE_TTL_SEC,
        clear_open_recheck_sec: int = GOOGLE_TRAFFIC_CLEAR_OPEN_RECHECK_SEC,
        bidirectional: bool = GOOGLE_TRAFFIC_BIDIRECTIONAL,
        max_route_distance_m: int = GOOGLE_MAX_ROUTE_DISTANCE_M,
        max_fatak_offset_m: float = GOOGLE_MAX_FATAK_OFFSET_M,
        persist_path: Optional[Path] = None,
    ) -> None:
        self._default_api_key = api_key if api_key is not None else GOOGLE_MAPS_API_KEY
        self.api_url = api_url
        self.origin = origin
        self.destination = destination
        self.active_ttl_sec = max(30, int(active_ttl_sec))
        self.idle_ttl_sec = max(0, int(idle_ttl_sec))
        self.clear_open_recheck_sec = max(0, int(clear_open_recheck_sec))
        self.bidirectional = bidirectional
        self.max_route_distance_m = max_route_distance_m
        self.max_fatak_offset_m = max_fatak_offset_m
        self.persist_path = persist_path
        self._persist_mtime: float = 0.0
        self._lock = threading.Lock()
        self._cached: Optional[_RouteCacheEntry] = None
        self._load_persisted()

    def _direction_specs(self) -> list[tuple[str, tuple[float, float], tuple[float, float]]]:
        specs = [("W→E", self.origin, self.destination)]
        if self.bidirectional:
            specs.append(("E→W", self.destination, self.origin))
        return specs

    def _load_persisted(self) -> None:
        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("fetched_epoch"), (int, float)):
                if raw.get("_schema") == 2 and isinstance(raw.get("directions"), dict):
                    self._cached = _RouteCacheEntry(
                        fetched_epoch=float(raw["fetched_epoch"]),
                        directions=raw["directions"],
                        fetched_for_state=raw.get("fetched_for_state"),
                        clear_open_stage=int(raw.get("clear_open_stage", 0) or 0),
                    )
                elif raw.get("_schema") == 1 and isinstance(raw.get("payload"), dict):
                    self._cached = _RouteCacheEntry(
                        fetched_epoch=float(raw["fetched_epoch"]),
                        directions={"W→E": raw["payload"]},
                        fetched_for_state=raw.get("fetched_for_state"),
                    )
            self._persist_mtime = mtime
        except Exception:
            pass

    def _sync_persisted_if_newer(self) -> None:
        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            if mtime > self._persist_mtime:
                self._load_persisted()
        except Exception:
            pass

    def _save_persisted(self, entry: _RouteCacheEntry) -> None:
        if not self.persist_path:
            return
        tmp_path = self.persist_path.with_suffix(".tmp")
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(
                json.dumps(
                    {
                        "_schema": 2,
                        "fetched_epoch": entry.fetched_epoch,
                        "fetched_for_state": entry.fetched_for_state,
                        "clear_open_stage": entry.clear_open_stage,
                        "directions": entry.directions,
                    }
                ),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.persist_path)
            self._persist_mtime = self.persist_path.stat().st_mtime
        except Exception:
            pass

    def has_api_key(self, api_key: Optional[str] = None) -> bool:
        return bool((api_key or self._default_api_key or "").strip())

    def _ttl_for_state(self, crossing_state: CrossingState) -> int:
        if crossing_state in _ACTIVE_GATE_STATES:
            return self.active_ttl_sec
        return self.idle_ttl_sec

    def _post_single_route(
        self,
        api_key: str,
        origin: tuple[float, float],
        destination: tuple[float, float],
    ) -> dict:
        body = {
            "origin": {
                "location": {
                    "latLng": {
                        "latitude": origin[0],
                        "longitude": origin[1],
                    }
                }
            },
            "destination": {
                "location": {
                    "latLng": {
                        "latitude": destination[0],
                        "longitude": destination[1],
                    }
                }
            },
            "travelMode": "DRIVE",
            "routingPreference": "TRAFFIC_AWARE",
            "extraComputations": ["TRAFFIC_ON_POLYLINE"],
        }
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": _FIELD_MASK,
        }
        resp = requests.post(self.api_url, json=body, headers=headers, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def _is_cache_valid(
        self,
        entry: Optional[_RouteCacheEntry],
        crossing_state: CrossingState,
        needed_labels: set[str],
        now_epoch: float,
    ) -> bool:
        if entry is None or not needed_labels.issubset(entry.directions.keys()):
            return False
        if crossing_state == CrossingState.CLEAR_OPEN:
            if entry.fetched_for_state != CrossingState.CLEAR_OPEN.value:
                return False
            if entry.clear_open_stage < 2 and self.clear_open_recheck_sec > 0:
                return 0 <= (now_epoch - entry.fetched_epoch) < self.clear_open_recheck_sec
            if self.idle_ttl_sec <= 0:
                return True
            return 0 <= (now_epoch - entry.fetched_epoch) < self.idle_ttl_sec
        if crossing_state not in _ACTIVE_GATE_STATES:
            if self.idle_ttl_sec <= 0:
                return entry.fetched_for_state == crossing_state.value
            return 0 <= (now_epoch - entry.fetched_epoch) < self.idle_ttl_sec
        return 0 <= (now_epoch - entry.fetched_epoch) < self.active_ttl_sec

    def _fetch_routes(
        self,
        api_key: str,
        crossing_state: CrossingState,
        force_refresh: bool = False,
    ) -> tuple[dict[str, dict], bool, int]:
        specs = self._direction_specs()
        needed_labels = {lbl for lbl, _, _ in specs}
        now_epoch = time.time()

        with self._lock:
            self._sync_persisted_if_newer()
            prev_entry = self._cached
            if not force_refresh and self._is_cache_valid(
                prev_entry, crossing_state, needed_labels, now_epoch
            ):
                assert prev_entry is not None
                age_sec = max(0, int(round(now_epoch - prev_entry.fetched_epoch)))
                return {lbl: prev_entry.directions[lbl] for lbl in needed_labels}, True, age_sec

        directions: dict[str, dict] = {}
        if len(specs) == 1:
            lbl, orig, dest = specs[0]
            directions[lbl] = self._post_single_route(api_key, orig, dest)
        else:
            with ThreadPoolExecutor(max_workers=len(specs)) as pool:
                futs = [
                    (lbl, pool.submit(self._post_single_route, api_key, orig, dest))
                    for lbl, orig, dest in specs
                ]
                for lbl, fut in futs:
                    directions[lbl] = fut.result()

        next_stage = 0
        if crossing_state == CrossingState.CLEAR_OPEN:
            if prev_entry is not None and prev_entry.fetched_for_state == CrossingState.CLEAR_OPEN.value:
                next_stage = 2 if (not force_refresh or prev_entry.clear_open_stage >= 2) else 1
            else:
                next_stage = 1

        entry = _RouteCacheEntry(
            fetched_epoch=time.time(),
            directions=directions,
            fetched_for_state=crossing_state.value,
            clear_open_stage=next_stage,
        )
        with self._lock:
            self._cached = entry
            self._save_persisted(entry)
        return directions, False, 0

    def _build_segments(
        self,
        dir_label: str,
        coords: list[tuple[float, float]],
        intervals: list[dict],
        crossing: Crossing,
        dir_level: TrafficLevel,
        dir_rel_speed: Optional[float],
        is_detour: bool = False,
    ) -> list[TrafficSegment]:
        if len(coords) < 2:
            return []

        segments: list[TrafficSegment] = []
        single_interval = len(intervals) <= 1
        if intervals and not is_detour:
            for iv in intervals:
                start_idx = max(0, int(iv.get("startPolylinePointIndex", 0)))
                end_idx = min(len(coords) - 1, int(iv.get("endPolylinePointIndex", len(coords) - 1)))
                if end_idx <= start_idx:
                    continue
                sub_pts = coords[start_idx : end_idx + 1]
                speed_tag = str(iv.get("speed", "NORMAL")).upper()
                seg_level = _GOOGLE_INTERVAL_LEVEL.get(speed_tag, dir_level)
                if dir_level == TrafficLevel.GREEN:
                    seg_level = TrafficLevel.GREEN
                elif single_interval or (
                    dir_level in (TrafficLevel.RED, TrafficLevel.DEEP_RED) and speed_tag == "TRAFFIC_JAM"
                ):
                    if _SEVERITY_ORDER[dir_level] > _SEVERITY_ORDER[seg_level]:
                        seg_level = dir_level
                seg_rel = (
                    dir_rel_speed if (single_interval and dir_rel_speed is not None)
                    else 0.95 if seg_level == TrafficLevel.GREEN
                    else 0.60 if seg_level == TrafficLevel.YELLOW
                    else 0.35 if seg_level == TrafficLevel.RED
                    else 0.15
                )
                dist_m = point_to_polyline_distance_m(crossing.lat, crossing.lon, sub_pts)
                segments.append(
                    TrafficSegment(
                        coordinates=[[round(p[0], 6), round(p[1], 6)] for p in sub_pts],
                        relative_speed=seg_rel,
                        road_category=f"Latifpur Tibra Rd ({dir_label})",
                        road_subcategory=speed_tag,
                        road_closure=False,
                        distance_m=round(dist_m, 1),
                        status=seg_level,
                    )
                )

        if not segments:
            dist_m = point_to_polyline_distance_m(crossing.lat, crossing.lon, coords)
            segments.append(
                TrafficSegment(
                    coordinates=[[round(p[0], 6), round(p[1], 6)] for p in coords],
                    relative_speed=dir_rel_speed,
                    road_category=f"Latifpur Tibra Rd ({dir_label})",
                    road_subcategory="DETOUR_BLOCKED" if is_detour else None,
                    road_closure=is_detour,
                    distance_m=round(dist_m, 1),
                    status=dir_level,
                )
            )
        return segments

    def _evaluate_direction(
        self,
        dir_label: str,
        payload: dict,
        crossing: Crossing,
    ) -> Optional[_DirectionEval]:
        routes = payload.get("routes") or []
        if not routes:
            return None
        route = routes[0]
        dur_sec = _parse_duration_sec(route.get("duration"))
        static_sec = _parse_duration_sec(route.get("staticDuration"))
        distance_m = _parse_duration_sec(route.get("distanceMeters"))
        intervals = (route.get("travelAdvisory") or {}).get("speedReadingIntervals") or []
        encoded_poly = (route.get("polyline") or {}).get("encodedPolyline", "")
        coords = decode_encoded_polyline(encoded_poly)

        fatak_dist_m = point_to_polyline_distance_m(crossing.lat, crossing.lon, coords) if coords else 0.0
        is_detour = (
            (distance_m is not None and distance_m > self.max_route_distance_m)
            or (bool(coords) and fatak_dist_m > self.max_fatak_offset_m)
        )

        if is_detour:
            dir_level = TrafficLevel.DEEP_RED
            delay_ratio = round(dur_sec / max(1, static_sec), 2) if (dur_sec and static_sec) else None
            rel_speed = 0.05
        else:
            dir_level, delay_ratio, rel_speed = classify_google_route_traffic(
                intervals=intervals,
                duration_sec=dur_sec,
                static_duration_sec=static_sec,
            )

        segments = self._build_segments(
            dir_label=dir_label,
            coords=coords,
            intervals=intervals,
            crossing=crossing,
            dir_level=dir_level,
            dir_rel_speed=rel_speed,
            is_detour=is_detour,
        )
        return _DirectionEval(
            label=dir_label,
            level=dir_level,
            dur_sec=dur_sec,
            static_sec=static_sec,
            delay_ratio=delay_ratio,
            rel_speed=rel_speed,
            distance_m=distance_m,
            detour_detected=is_detour,
            segments=segments,
        )

    def get_fatak_traffic(
        self,
        crossing: Crossing,
        now: datetime,
        crossing_state: CrossingState = CrossingState.CLEAR_OPEN,
        api_key: Optional[str] = None,
        force_refresh: bool = False,
    ) -> RoadTrafficStatus:
        """Fetch live Latifpur Tibra Road traffic across the fatak via Google Routes API."""
        resolved_key = (api_key or self._default_api_key or "").strip()
        tile_x, tile_y = lat_lon_to_tile(crossing.lat, crossing.lon, TOMTOM_TRAFFIC_ZOOM)

        if not resolved_key:
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=TOMTOM_TRAFFIC_ZOOM,
                tile_x=tile_x,
                tile_y=tile_y,
                source="Google Routes API Key Missing",
                evaluated_at=now,
                summary="Set GOOGLE_MAPS_API_KEY in .env to fetch Google Maps traffic.",
            )

        try:
            directions_payloads, from_cache, age_sec = self._fetch_routes(
                api_key=resolved_key,
                crossing_state=crossing_state,
                force_refresh=force_refresh,
            )
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else "HTTP"
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=TOMTOM_TRAFFIC_ZOOM,
                tile_x=tile_x,
                tile_y=tile_y,
                source=f"Google Routes API Error ({code})",
                evaluated_at=now,
                summary=f"Google Routes API request failed ({code}).",
            )
        except Exception as exc:
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=TOMTOM_TRAFFIC_ZOOM,
                tile_x=tile_x,
                tile_y=tile_y,
                source="Google Routes API Unavailable",
                evaluated_at=now,
                summary=f"Unable to reach Google Routes API: {exc}",
            )

        dir_evals: list[_DirectionEval] = []
        for lbl, _, _ in self._direction_specs():
            payload = directions_payloads.get(lbl)
            if payload:
                ev = self._evaluate_direction(lbl, payload, crossing)
                if ev is not None:
                    dir_evals.append(ev)

        if not dir_evals:
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=TOMTOM_TRAFFIC_ZOOM,
                tile_x=tile_x,
                tile_y=tile_y,
                source="Google Routes API (Empty)",
                evaluated_at=now,
                summary="Google Routes API returned no route across Latifpur Tibra Road.",
            )

        worst = max(dir_evals, key=lambda d: (_SEVERITY_ORDER[d.level], d.delay_ratio or 0.0))
        overall_level = worst.level
        label, color_hex = TRAFFIC_META[overall_level]
        all_segments = [seg for d in dir_evals for seg in d.segments]
        any_detour = any(d.detour_detected for d in dir_evals)

        last_updated_at = now - timedelta(seconds=age_sec)
        updated_lbl = _format_traffic_updated_label(age_sec, last_updated_at)
        cache_mode = "Cached" if from_cache else "Live"
        if crossing_state in _ACTIVE_GATE_STATES:
            ttl_min = round(self.active_ttl_sec / 60)
            source_label = f"Google Routes API ({cache_mode} {ttl_min}m active · {updated_lbl})"
        else:
            source_label = f"Google Routes API ({cache_mode} · {updated_lbl})"

        dir_parts: list[str] = []
        for d in dir_evals:
            if d.detour_detected:
                dir_parts.append(f"{d.label} detour ({d.distance_m}m — fatak likely blocked)")
            elif d.dur_sec is not None and d.static_sec is not None and d.delay_ratio is not None:
                dir_parts.append(f"{d.label} {d.dur_sec}s/{d.static_sec}s ({d.delay_ratio:.2f}x)")
        summary = f"{label} · " + (" | ".join(dir_parts) if dir_parts else "Latifpur Tibra Road")

        return RoadTrafficStatus(
            status=overall_level,
            label=label,
            color_hex=color_hex,
            relative_speed=worst.rel_speed,
            min_relative_speed=min(
                (s.relative_speed for s in all_segments if s.relative_speed is not None),
                default=worst.rel_speed,
            ),
            duration_sec=worst.dur_sec,
            static_duration_sec=worst.static_sec,
            delay_ratio=worst.delay_ratio,
            distance_meters=worst.distance_m,
            road_closure=any_detour,
            segment_count=len(all_segments),
            tile_z=TOMTOM_TRAFFIC_ZOOM,
            tile_x=tile_x,
            tile_y=tile_y,
            source=source_label,
            evaluated_at=now,
            last_updated_at=last_updated_at,
            summary=summary,
            segments=all_segments,
        )
