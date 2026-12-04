"""Pure-Python Mapbox Vector Tile (MVT v2 / .pbf) decoder and tile geo utilities."""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass
from typing import Any

GEOM_UNKNOWN = 0
GEOM_POINT = 1
GEOM_LINESTRING = 2
GEOM_POLYGON = 3

_EARTH_RADIUS_M = 6_371_000.0


@dataclass
class DecodedFeature:
    feature_id: int | None
    geom_type: int
    tags: dict[str, Any]
    lines: list[list[tuple[float, float]]]  # Each line is list of (lat, lon)


@dataclass
class DecodedLayer:
    name: str
    extent: int
    features: list[DecodedFeature]


def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 (lat, lon) to Slippy Map tile (x, y) at the given zoom level."""
    n = 1 << zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(max(-85.05112878, min(85.05112878, lat)))
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_pixel_to_lat_lon(
    tx: float,
    ty: float,
    zoom: int,
    tile_x: int,
    tile_y: int,
    extent: int = 4096,
) -> tuple[float, float]:
    """Convert tile-local (tx, ty) coordinates in [0, extent] to WGS84 (lat, lon)."""
    n = 1 << zoom
    lon = ((tile_x + tx / extent) / n) * 360.0 - 180.0
    merc_y = math.pi * (1.0 - 2.0 * (tile_y + ty / extent) / n)
    lat = math.degrees(math.atan(math.sinh(merc_y)))
    return lat, lon


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def point_to_polyline_distance_m(
    lat: float,
    lon: float,
    polyline: list[tuple[float, float]],
) -> float:
    """Minimum distance in meters from (lat, lon) to any segment of a lat/lon polyline."""
    if not polyline:
        return float("inf")
    if len(polyline) == 1:
        return haversine_distance_m(lat, lon, polyline[0][0], polyline[0][1])

    cos_lat = math.cos(math.radians(lat))
    m_per_deg_lat = (_EARTH_RADIUS_M * math.pi) / 180.0
    m_per_deg_lon = m_per_deg_lat * cos_lat

    best_sq = float("inf")
    for idx in range(len(polyline) - 1):
        lat1, lon1 = polyline[idx]
        lat2, lon2 = polyline[idx + 1]
        ax = (lon1 - lon) * m_per_deg_lon
        ay = (lat1 - lat) * m_per_deg_lat
        bx = (lon2 - lon) * m_per_deg_lon
        by = (lat2 - lat) * m_per_deg_lat
        dx = bx - ax
        dy = by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= 1e-9:
            dist_sq = ax * ax + ay * ay
        else:
            t = max(0.0, min(1.0, -(ax * dx + ay * dy) / seg_len_sq))
            px = ax + t * dx
            py = ay + t * dy
            dist_sq = px * px + py * py
        if dist_sq < best_sq:
            best_sq = dist_sq
    return math.sqrt(best_sq)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Malformed protobuf varint")
    raise ValueError("Unexpected EOF while reading varint")


def _zigzag_decode(val: int) -> int:
    return (val >> 1) ^ -(val & 1)


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _read_packed_varints(chunk: bytes) -> list[int]:
    out: list[int] = []
    pos = 0
    while pos < len(chunk):
        val, pos = _read_varint(chunk, pos)
        out.append(val)
    return out


def _decode_value(buf: bytes) -> Any:
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 0x7
        if field_no == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            return buf[pos : pos + length].decode("utf-8", errors="replace")
        if field_no == 2 and wire_type == 5:
            return struct.unpack("<f", buf[pos : pos + 4])[0]
        if field_no == 3 and wire_type == 1:
            return struct.unpack("<d", buf[pos : pos + 8])[0]
        if field_no == 4 and wire_type == 0:
            raw, _ = _read_varint(buf, pos)
            return raw - (1 << 64) if raw >= (1 << 63) else raw
        if field_no == 5 and wire_type == 0:
            raw, _ = _read_varint(buf, pos)
            return raw
        if field_no == 6 and wire_type == 0:
            raw, _ = _read_varint(buf, pos)
            return _zigzag_decode(raw)
        if field_no == 7 and wire_type == 0:
            raw, _ = _read_varint(buf, pos)
            return bool(raw)
        pos = _skip_field(buf, pos, wire_type)
    return None


def _decode_linestring_coords(
    geometry: list[int],
    zoom: int,
    tile_x: int,
    tile_y: int,
    extent: int,
) -> list[list[tuple[float, float]]]:
    lines: list[list[tuple[float, float]]] = []
    current_line: list[tuple[float, float]] = []
    cx = 0
    cy = 0
    idx = 0
    n = len(geometry)

    while idx < n:
        cmd_int = geometry[idx]
        idx += 1
        cmd_id = cmd_int & 0x7
        count = cmd_int >> 3

        if cmd_id == 1:  # MoveTo
            for _ in range(count):
                if idx + 1 >= n:
                    break
                cx += _zigzag_decode(geometry[idx])
                cy += _zigzag_decode(geometry[idx + 1])
                idx += 2
                if len(current_line) >= 2:
                    lines.append(current_line)
                current_line = [tile_pixel_to_lat_lon(cx, cy, zoom, tile_x, tile_y, extent)]
        elif cmd_id == 2:  # LineTo
            for _ in range(count):
                if idx + 1 >= n:
                    break
                cx += _zigzag_decode(geometry[idx])
                cy += _zigzag_decode(geometry[idx + 1])
                idx += 2
                current_line.append(tile_pixel_to_lat_lon(cx, cy, zoom, tile_x, tile_y, extent))
        elif cmd_id == 7:  # ClosePath
            if current_line:
                current_line.append(current_line[0])
        else:
            break

    if len(current_line) >= 2:
        lines.append(current_line)
    return lines


def _decode_raw_feature(buf: bytes) -> tuple[int | None, list[int], int, list[int]]:
    feature_id: int | None = None
    tags: list[int] = []
    geom_type = GEOM_UNKNOWN
    geometry: list[int] = []
    pos = 0

    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 0x7

        if field_no == 1 and wire_type == 0:
            feature_id, pos = _read_varint(buf, pos)
        elif field_no == 2:
            if wire_type == 2:
                length, pos = _read_varint(buf, pos)
                tags.extend(_read_packed_varints(buf[pos : pos + length]))
                pos += length
            elif wire_type == 0:
                val, pos = _read_varint(buf, pos)
                tags.append(val)
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_no == 3 and wire_type == 0:
            geom_type, pos = _read_varint(buf, pos)
        elif field_no == 4:
            if wire_type == 2:
                length, pos = _read_varint(buf, pos)
                geometry.extend(_read_packed_varints(buf[pos : pos + length]))
                pos += length
            elif wire_type == 0:
                val, pos = _read_varint(buf, pos)
                geometry.append(val)
            else:
                pos = _skip_field(buf, pos, wire_type)
        else:
            pos = _skip_field(buf, pos, wire_type)

    return feature_id, tags, geom_type, geometry


def _decode_layer(
    buf: bytes,
    zoom: int,
    tile_x: int,
    tile_y: int,
) -> DecodedLayer:
    name = ""
    extent = 4096
    keys: list[str] = []
    values: list[Any] = []
    raw_features: list[bytes] = []
    pos = 0

    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 0x7

        if field_no == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            name = buf[pos : pos + length].decode("utf-8", errors="replace")
            pos += length
        elif field_no == 2 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            raw_features.append(buf[pos : pos + length])
            pos += length
        elif field_no == 3 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            keys.append(buf[pos : pos + length].decode("utf-8", errors="replace"))
            pos += length
        elif field_no == 4 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            values.append(_decode_value(buf[pos : pos + length]))
            pos += length
        elif field_no == 5 and wire_type == 0:
            extent, pos = _read_varint(buf, pos)
        else:
            pos = _skip_field(buf, pos, wire_type)

    if extent <= 0:
        extent = 4096

    features: list[DecodedFeature] = []
    for raw_feat in raw_features:
        feature_id, tag_indices, geom_type, geom_cmds = _decode_raw_feature(raw_feat)
        prop_map: dict[str, Any] = {}
        for idx in range(0, len(tag_indices) - 1, 2):
            k_idx = tag_indices[idx]
            v_idx = tag_indices[idx + 1]
            if 0 <= k_idx < len(keys) and 0 <= v_idx < len(values):
                prop_map[keys[k_idx]] = values[v_idx]

        lines: list[list[tuple[float, float]]] = []
        if geom_type == GEOM_LINESTRING and geom_cmds:
            lines = _decode_linestring_coords(geom_cmds, zoom, tile_x, tile_y, extent)

        features.append(
            DecodedFeature(
                feature_id=feature_id,
                geom_type=geom_type,
                tags=prop_map,
                lines=lines,
            )
        )

    return DecodedLayer(name=name, extent=extent, features=features)


def decode_mvt_tile(
    payload: bytes,
    zoom: int,
    tile_x: int,
    tile_y: int,
) -> list[DecodedLayer]:
    """Decode a binary Mapbox Vector Tile (.pbf) into layers with lat/lon linestrings."""
    if not payload:
        return []
    if payload[:2] == b"\x1f\x8b":
        payload = gzip.decompress(payload)

    layers: list[DecodedLayer] = []
    pos = 0
    while pos < len(payload):
        tag, pos = _read_varint(payload, pos)
        field_no = tag >> 3
        wire_type = tag & 0x7
        if field_no == 3 and wire_type == 2:
            length, pos = _read_varint(payload, pos)
            layers.append(_decode_layer(payload[pos : pos + length], zoom, tile_x, tile_y))
            pos += length
        else:
            pos = _skip_field(payload, pos, wire_type)
    return layers
