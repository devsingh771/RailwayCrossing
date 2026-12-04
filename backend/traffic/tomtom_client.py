"""TomTom Orbis Traffic Flow Vector Tile (apiVersion=2) client & Fatak Road classifier."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from backend.config import (
    TOMTOM_API_BASE_URL,
    TOMTOM_API_KEY,
    TOMTOM_FATAK_RADIUS_M,
    TOMTOM_TRAFFIC_CACHE_TTL_SEC,
    TOMTOM_TRAFFIC_ZOOM,
    TRAFFIC_GREEN_MIN_REL_SPEED,
    TRAFFIC_RED_MIN_REL_SPEED,
    TRAFFIC_YELLOW_MIN_REL_SPEED,
)
from backend.models import (
    Crossing,
    CrossingState,
    RoadTrafficStatus,
    TrafficLevel,
    TrafficSegment,
)
from backend.traffic.mvt_decoder import (
    DecodedLayer,
    GEOM_LINESTRING,
    decode_mvt_tile,
    lat_lon_to_tile,
    point_to_polyline_distance_m,
)

TRAFFIC_META: dict[TrafficLevel, tuple[str, str]] = {
    TrafficLevel.GREEN: ("Green Traffic", "#198754"),
    TrafficLevel.YELLOW: ("Yellow Traffic", "#ffc107"),
    TrafficLevel.RED: ("Red Traffic", "#dc3545"),
    TrafficLevel.DEEP_RED: ("Deep Red Traffic", "#7f0000"),
    TrafficLevel.UNKNOWN: ("Unknown Traffic", "#6c757d"),
}


def classify_traffic_status(
    relative_speed: Optional[float],
    road_closure: bool = False,
) -> TrafficLevel:
    """Categorize traffic flow into Green, Yellow, Red, or Deep Red Traffic."""
    if road_closure:
        return TrafficLevel.DEEP_RED
    if relative_speed is None:
        return TrafficLevel.UNKNOWN
    ratio = max(0.0, min(1.0, float(relative_speed)))
    if ratio >= TRAFFIC_GREEN_MIN_REL_SPEED:
        return TrafficLevel.GREEN
    if ratio >= TRAFFIC_YELLOW_MIN_REL_SPEED:
        return TrafficLevel.YELLOW
    if ratio >= TRAFFIC_RED_MIN_REL_SPEED:
        return TrafficLevel.RED
    return TrafficLevel.DEEP_RED


def build_simulated_traffic_status(
    crossing: Crossing,
    crossing_state: CrossingState,
    now: datetime,
    zoom: int = TOMTOM_TRAFFIC_ZOOM,
) -> RoadTrafficStatus:
    """Offline simulated Fatak Road traffic status aligned with crossing gate state."""
    tile_x, tile_y = lat_lon_to_tile(crossing.lat, crossing.lon, zoom)
    state_map: dict[CrossingState, tuple[TrafficLevel, Optional[float], bool, str]] = {
        CrossingState.CLEAR_OPEN: (
            TrafficLevel.GREEN,
            0.90,
            False,
            "Simulated free-flowing traffic on Fatak Road (gate clear).",
        ),
        CrossingState.OPENED_RECENTLY: (
            TrafficLevel.YELLOW,
            0.58,
            False,
            "Simulated post-closure queue clearing on Fatak Road.",
        ),
        CrossingState.CLOSING_SOON: (
            TrafficLevel.RED,
            0.38,
            False,
            "Simulated heavy build-up on Fatak Road ahead of gate closure.",
        ),
        CrossingState.CLOSED: (
            TrafficLevel.DEEP_RED,
            0.12,
            True,
            "Simulated standstill / gate closed on Fatak Road.",
        ),
        CrossingState.UNKNOWN: (
            TrafficLevel.UNKNOWN,
            None,
            False,
            "Traffic condition unavailable in simulated unknown state.",
        ),
    }
    level, rel_speed, closed, summary = state_map.get(
        crossing_state,
        (TrafficLevel.UNKNOWN, None, False, "Traffic condition unavailable."),
    )
    label, color_hex = TRAFFIC_META[level]
    return RoadTrafficStatus(
        status=level,
        label=label,
        color_hex=color_hex,
        relative_speed=rel_speed,
        min_relative_speed=rel_speed,
        road_closure=closed,
        segment_count=0,
        tile_z=zoom,
        tile_x=tile_x,
        tile_y=tile_y,
        source="Simulator (Derived)",
        evaluated_at=now,
        summary=summary,
        segments=[],
    )


@dataclass
class _TileCacheEntry:
    fetched_epoch: float
    payload: bytes


class TomTomTrafficProvider:
    """Fetches TomTom Orbis Traffic Flow Vector Tiles and evaluates Fatak Road traffic."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = TOMTOM_API_BASE_URL,
        zoom: int = TOMTOM_TRAFFIC_ZOOM,
        cache_ttl_sec: int = TOMTOM_TRAFFIC_CACHE_TTL_SEC,
        radius_m: float = TOMTOM_FATAK_RADIUS_M,
        persist_path: Optional[Path] = None,
    ) -> None:
        self._default_api_key = api_key if api_key is not None else TOMTOM_API_KEY
        self.base_url = base_url.rstrip("/")
        self.zoom = zoom
        self.cache_ttl_sec = cache_ttl_sec
        self.radius_m = radius_m
        self.persist_path = persist_path
        self._persist_mtime: float = 0.0
        self._lock = threading.Lock()
        self._tile_cache: dict[tuple[int, int, int], _TileCacheEntry] = {}
        self._load_persisted()

    def _load_persisted(self) -> None:
        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("_schema") == 1:
                loaded: dict[tuple[int, int, int], _TileCacheEntry] = {}
                for key_str, entry_dict in (raw.get("tiles") or {}).items():
                    z, x, y = map(int, key_str.split("/"))
                    loaded[(z, x, y)] = _TileCacheEntry(
                        fetched_epoch=float(entry_dict["fetched_epoch"]),
                        payload=base64.b64decode(entry_dict["payload_b64"]),
                    )
                self._tile_cache = loaded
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

    def _save_persisted(self) -> None:
        if not self.persist_path:
            return
        tmp_path = self.persist_path.with_suffix(".tmp")
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            tiles_out = {
                f"{z}/{x}/{y}": {
                    "fetched_epoch": entry.fetched_epoch,
                    "payload_b64": base64.b64encode(entry.payload).decode("ascii"),
                }
                for (z, x, y), entry in self._tile_cache.items()
            }
            tmp_path.write_text(
                json.dumps({"_schema": 1, "tiles": tiles_out}),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.persist_path)
            self._persist_mtime = self.persist_path.stat().st_mtime
        except Exception:
            pass

    def _tile_url(self, zoom: int, tile_x: int, tile_y: int) -> str:
        return f"{self.base_url}/maps/orbis/traffic/flow/vector/tile/{zoom}/{tile_x}/{tile_y}"

    def _fetch_tile_bytes(
        self,
        zoom: int,
        tile_x: int,
        tile_y: int,
        api_key: str,
        force_refresh: bool = False,
    ) -> tuple[bytes, bool]:
        cache_key = (zoom, tile_x, tile_y)
        now_epoch = time.time()
        with self._lock:
            self._sync_persisted_if_newer()
            cached = self._tile_cache.get(cache_key)
            if (
                not force_refresh
                and cached is not None
                and 0 <= (now_epoch - cached.fetched_epoch) < self.cache_ttl_sec
            ):
                return cached.payload, True

        url = self._tile_url(zoom, tile_x, tile_y)
        resp = requests.get(
            url,
            params={"apiVersion": "2", "key": api_key},
            timeout=10,
        )
        resp.raise_for_status()
        payload = resp.content
        with self._lock:
            self._tile_cache[cache_key] = _TileCacheEntry(
                fetched_epoch=time.time(),
                payload=payload,
            )
            self._save_persisted()
        return payload, False

    @staticmethod
    def _pick_traffic_layer(layers: list[DecodedLayer]) -> Optional[DecodedLayer]:
        for layer in layers:
            if layer.name.strip().lower() == "traffic flow":
                return layer
        for layer in layers:
            if "traffic" in layer.name.strip().lower():
                return layer
        return layers[0] if layers else None

    @staticmethod
    def _extract_float(val: object) -> Optional[float]:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        try:
            return float(str(val))
        except (TypeError, ValueError):
            return None

    def _extract_nearby_segments(
        self,
        layer: DecodedLayer,
        crossing: Crossing,
    ) -> list[TrafficSegment]:
        matched: list[TrafficSegment] = []
        for feat in layer.features:
            if feat.geom_type != GEOM_LINESTRING or not feat.lines:
                continue

            rel_speed = self._extract_float(feat.tags.get("relative_speed"))
            if rel_speed is None:
                legacy_lvl = self._extract_float(feat.tags.get("traffic_level"))
                if legacy_lvl is not None and 0.0 <= legacy_lvl <= 1.0:
                    rel_speed = legacy_lvl

            abs_speed = self._extract_float(feat.tags.get("absolute_speed"))
            road_closure = bool(feat.tags.get("road_closure", False))
            road_cat = feat.tags.get("road_category")
            road_sub = feat.tags.get("road_subcategory")
            seg_status = classify_traffic_status(rel_speed, road_closure=road_closure)

            for line in feat.lines:
                dist_m = point_to_polyline_distance_m(crossing.lat, crossing.lon, line)
                if dist_m > self.radius_m:
                    continue
                matched.append(
                    TrafficSegment(
                        coordinates=[[round(pt[0], 6), round(pt[1], 6)] for pt in line],
                        relative_speed=round(rel_speed, 3) if rel_speed is not None else None,
                        absolute_speed_kmh=round(abs_speed, 1) if abs_speed is not None else None,
                        road_category=str(road_cat) if road_cat is not None else None,
                        road_subcategory=str(road_sub) if road_sub is not None else None,
                        road_closure=road_closure,
                        distance_m=round(dist_m, 1),
                        status=seg_status,
                    )
                )

        matched.sort(key=lambda s: s.distance_m)
        # Prefer the crossing road category (Latifpur Tibra Road = tertiary) if present directly at the fatak
        tertiary_on_crossing = [s for s in matched if s.road_category == "tertiary" and s.distance_m <= 25.0]
        if tertiary_on_crossing:
            return tertiary_on_crossing
        return matched

    def get_fatak_traffic(
        self,
        crossing: Crossing,
        now: datetime,
        api_key: Optional[str] = None,
        force_refresh: bool = False,
    ) -> RoadTrafficStatus:
        """Query TomTom Orbis vector flow tile around the crossing and classify Fatak Road traffic."""
        resolved_key = (api_key or self._default_api_key or "").strip()
        tile_x, tile_y = lat_lon_to_tile(crossing.lat, crossing.lon, self.zoom)

        if not resolved_key:
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=self.zoom,
                tile_x=tile_x,
                tile_y=tile_y,
                source="TomTom API Key Missing",
                evaluated_at=now,
                summary="Set TOMTOM_API_KEY in .env or sidebar to fetch live Fatak Road traffic.",
            )

        try:
            payload, from_cache = self._fetch_tile_bytes(
                zoom=self.zoom,
                tile_x=tile_x,
                tile_y=tile_y,
                api_key=resolved_key,
                force_refresh=force_refresh,
            )
            layers = decode_mvt_tile(payload, self.zoom, tile_x, tile_y)
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else "HTTP"
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=self.zoom,
                tile_x=tile_x,
                tile_y=tile_y,
                source=f"TomTom API Error ({code})",
                evaluated_at=now,
                summary=f"TomTom traffic request failed ({code}) for tile {self.zoom}/{tile_x}/{tile_y}.",
            )
        except Exception as exc:
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=self.zoom,
                tile_x=tile_x,
                tile_y=tile_y,
                source="TomTom API Unavailable",
                evaluated_at=now,
                summary=f"Unable to fetch/decode TomTom traffic tile: {exc}",
            )

        traffic_layer = self._pick_traffic_layer(layers)
        segments = self._extract_nearby_segments(traffic_layer, crossing) if traffic_layer else []
        source_label = "TomTom Orbis Traffic v2 (Cached)" if from_cache else "TomTom Orbis Traffic v2 (Live)"

        if not segments:
            label, color_hex = TRAFFIC_META[TrafficLevel.UNKNOWN]
            return RoadTrafficStatus(
                status=TrafficLevel.UNKNOWN,
                label=label,
                color_hex=color_hex,
                tile_z=self.zoom,
                tile_x=tile_x,
                tile_y=tile_y,
                source=source_label,
                evaluated_at=now,
                summary=f"No live traffic flow segments reported on Latifpur Tibra Road in tile {self.zoom}/{tile_x}/{tile_y}.",
            )

        any_closure = any(s.road_closure for s in segments)
        speeds = [s.relative_speed for s in segments if s.relative_speed is not None]
        abs_speeds = [s.absolute_speed_kmh for s in segments if s.absolute_speed_kmh is not None]

        # Use bottleneck (minimum) relative speed across directional segments of Latifpur Tibra Road
        rep_rel_speed = min(speeds) if speeds else None
        min_rel_speed = rep_rel_speed
        rep_abs_speed = round(min(abs_speeds), 1) if abs_speeds else None

        overall_level = classify_traffic_status(rep_rel_speed, road_closure=any_closure)
        label, color_hex = TRAFFIC_META[overall_level]

        pct_str = f"{round(rep_rel_speed * 100)}% of free-flow speed" if rep_rel_speed is not None else "speed n/a"
        closest_m = round(segments[0].distance_m, 1)
        if any_closure:
            summary = f"{label} · Road closure active on Latifpur Tibra Road ({closest_m}m from crossing)"
        else:
            summary = f"{label} ({pct_str}) · Latifpur Tibra Road ({len(segments)} directional segment(s), {closest_m}m from fatak)"

        return RoadTrafficStatus(
            status=overall_level,
            label=label,
            color_hex=color_hex,
            relative_speed=round(rep_rel_speed, 3) if rep_rel_speed is not None else None,
            min_relative_speed=round(min_rel_speed, 3) if min_rel_speed is not None else None,
            absolute_speed_kmh=rep_abs_speed,
            road_closure=any_closure,
            segment_count=len(segments),
            tile_z=self.zoom,
            tile_x=tile_x,
            tile_y=tile_y,
            source=source_label,
            evaluated_at=now,
            summary=summary,
            segments=segments,
        )
