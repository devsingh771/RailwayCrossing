"""Tests for MVT vector tile decoding and TomTom Orbis Fatak Road traffic classification."""

from __future__ import annotations

import math
import struct
from datetime import datetime
from unittest.mock import MagicMock, patch

from backend.config import IST
from backend.data_loader import get_primary_crossing
from backend.models import CrossingState, TrafficLevel
from backend.traffic.mvt_decoder import (
    GEOM_LINESTRING,
    decode_mvt_tile,
    lat_lon_to_tile,
    point_to_polyline_distance_m,
    tile_pixel_to_lat_lon,
)
from backend.traffic.google_routes_client import (
    GoogleRoutesTrafficProvider,
    classify_google_route_traffic,
    decode_encoded_polyline,
)
from backend.traffic.resolver import fetch_fatak_traffic
from backend.traffic.tomtom_client import (
    TomTomTrafficProvider,
    build_simulated_traffic_status,
    classify_traffic_status,
)


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _zigzag_encode(val: int) -> int:
    return (val << 1) ^ (val >> 31)


def _field_varint(field_no: int, val: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(val)


def _field_bytes(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _encode_value(val: object) -> bytes:
    if isinstance(val, bool):
        return _field_varint(7, 1 if val else 0)
    if isinstance(val, str):
        return _field_bytes(1, val.encode("utf-8"))
    if isinstance(val, float):
        return _encode_varint((3 << 3) | 1) + struct.pack("<d", val)
    if isinstance(val, int):
        return _field_varint(4, val)
    raise TypeError(f"Unsupported test value: {type(val)}")


def _lat_lon_to_tile_pixel(
    lat: float,
    lon: float,
    zoom: int,
    tile_x: int,
    tile_y: int,
    extent: int = 4096,
) -> tuple[int, int]:
    n = 1 << zoom
    xf = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    yf = (1.0 - math.asinh(math.tan(lr)) / math.pi) / 2.0 * n
    return int(round((xf - tile_x) * extent)), int(round((yf - tile_y) * extent))


def _build_traffic_mvt_pbf(
    zoom: int,
    tile_x: int,
    tile_y: int,
    features_spec: list[tuple[dict[str, object], list[tuple[float, float]]]],
    layer_name: str = "Traffic flow",
) -> bytes:
    keys: list[str] = []
    values: list[object] = []

    def _key_idx(k: str) -> int:
        if k not in keys:
            keys.append(k)
        return keys.index(k)

    def _val_idx(v: object) -> int:
        for i, existing in enumerate(values):
            if type(existing) is type(v) and existing == v:
                return i
        values.append(v)
        return len(values) - 1

    feature_blobs: list[bytes] = []
    for fid, (tags, coords) in enumerate(features_spec, start=1):
        tag_ints: list[int] = []
        for k, v in tags.items():
            tag_ints.append(_key_idx(k))
            tag_ints.append(_val_idx(v))

        geom_ints: list[int] = []
        cx = 0
        cy = 0
        for idx, (lat, lon) in enumerate(coords):
            px, py = _lat_lon_to_tile_pixel(lat, lon, zoom, tile_x, tile_y)
            if idx == 0:
                geom_ints.append((1 << 3) | 1)  # MoveTo(1)
            elif idx == 1:
                geom_ints.append(((len(coords) - 1) << 3) | 2)  # LineTo(n-1)
            geom_ints.append(_zigzag_encode(px - cx))
            geom_ints.append(_zigzag_encode(py - cy))
            cx, cy = px, py

        tags_packed = b"".join(_encode_varint(x) for x in tag_ints)
        geom_packed = b"".join(_encode_varint(x) for x in geom_ints)
        feat_bytes = (
            _field_varint(1, fid)
            + _field_bytes(2, tags_packed)
            + _field_varint(3, GEOM_LINESTRING)
            + _field_bytes(4, geom_packed)
        )
        feature_blobs.append(feat_bytes)

    layer_parts = [_field_bytes(1, layer_name.encode("utf-8"))]
    for fb in feature_blobs:
        layer_parts.append(_field_bytes(2, fb))
    for k in keys:
        layer_parts.append(_field_bytes(3, k.encode("utf-8")))
    for v in values:
        layer_parts.append(_field_bytes(4, _encode_value(v)))
    layer_parts.append(_field_varint(5, 4096))
    layer_parts.append(_field_varint(15, 2))
    return _field_bytes(3, b"".join(layer_parts))


def test_tile_math_for_modinagar_fatak() -> None:
    crossing = get_primary_crossing()
    assert lat_lon_to_tile(crossing.lat, crossing.lon, 12) == (2930, 1705)
    assert lat_lon_to_tile(crossing.lat, crossing.lon, 14) == (11722, 6820)
    lat, lon = tile_pixel_to_lat_lon(2007, 2925, 14, 11722, 6820, extent=4096)
    assert abs(lat - crossing.lat) < 0.002
    assert abs(lon - crossing.lon) < 0.002


def test_classify_all_four_traffic_categories() -> None:
    assert classify_traffic_status(0.92) == TrafficLevel.GREEN
    assert classify_traffic_status(0.75) == TrafficLevel.GREEN
    assert classify_traffic_status(0.60) == TrafficLevel.YELLOW
    assert classify_traffic_status(0.50) == TrafficLevel.YELLOW
    assert classify_traffic_status(0.35) == TrafficLevel.RED
    assert classify_traffic_status(0.25) == TrafficLevel.RED
    assert classify_traffic_status(0.15) == TrafficLevel.DEEP_RED
    assert classify_traffic_status(0.95, road_closure=True) == TrafficLevel.DEEP_RED
    assert classify_traffic_status(None) == TrafficLevel.UNKNOWN


def test_mvt_decoder_and_distance_filter() -> None:
    crossing = get_primary_crossing()
    tx, ty = lat_lon_to_tile(crossing.lat, crossing.lon, 14)
    pbf = _build_traffic_mvt_pbf(
        14,
        tx,
        ty,
        features_spec=[
            (
                {"relative_speed": 0.42, "road_category": "tertiary", "road_closure": False},
                [(crossing.lat, crossing.lon - 0.0005), (crossing.lat, crossing.lon + 0.0005)],
            ),
            (
                {"relative_speed": 0.95, "road_category": "primary", "road_closure": False},
                [(crossing.lat + 0.008, crossing.lon), (crossing.lat + 0.008, crossing.lon + 0.002)],
            ),
        ],
    )
    layers = decode_mvt_tile(pbf, 14, tx, ty)
    assert len(layers) == 1
    assert layers[0].name == "Traffic flow"
    assert len(layers[0].features) == 2
    d_near = point_to_polyline_distance_m(crossing.lat, crossing.lon, layers[0].features[0].lines[0])
    d_far = point_to_polyline_distance_m(crossing.lat, crossing.lon, layers[0].features[1].lines[0])
    assert d_near < 15.0
    assert d_far > 700.0


def test_tomtom_provider_fetches_orbis_tile_and_caches() -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 17, 0, tzinfo=IST)
    tx, ty = lat_lon_to_tile(crossing.lat, crossing.lon, 14)
    pbf = _build_traffic_mvt_pbf(
        14,
        tx,
        ty,
        features_spec=[
            (
                {"relative_speed": 0.18, "road_category": "street", "road_closure": False},
                [(crossing.lat, crossing.lon - 0.0004), (crossing.lat, crossing.lon + 0.0004)],
            ),
            (
                {"relative_speed": 0.95, "road_category": "primary", "road_closure": False},
                [(crossing.lat + 0.006, crossing.lon), (crossing.lat + 0.006, crossing.lon + 0.002)],
            ),
        ],
    )

    mock_resp = MagicMock()
    mock_resp.content = pbf
    mock_resp.raise_for_status = MagicMock()

    provider = TomTomTrafficProvider(api_key="test-key", zoom=14, cache_ttl_sec=120, radius_m=25.0)
    with patch("backend.traffic.tomtom_client.requests.get", return_value=mock_resp) as mock_get:
        res1 = provider.get_fatak_traffic(crossing=crossing, now=now)
        res2 = provider.get_fatak_traffic(crossing=crossing, now=now)
        res3 = provider.get_fatak_traffic(crossing=crossing, now=now, force_refresh=True)

    assert mock_get.call_count == 2
    called_url = mock_get.call_args_list[0].args[0]
    assert called_url == f"https://api.tomtom.com/maps/orbis/traffic/flow/vector/tile/14/{tx}/{ty}"
    assert mock_get.call_args_list[0].kwargs["params"] == {"apiVersion": "2", "key": "test-key"}

    assert res1.status == TrafficLevel.DEEP_RED
    assert res1.label == "Deep Red Traffic"
    assert res1.segment_count == 1  # Far primary highway filtered out
    assert res2.source == "TomTom Orbis Traffic v2 (Cached)"
    assert res3.source == "TomTom Orbis Traffic v2 (Live)"


def test_latifpur_tibra_road_only_excludes_side_street_and_highway() -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 17, 30, tzinfo=IST)
    tx, ty = lat_lon_to_tile(crossing.lat, crossing.lon, 14)
    pbf = _build_traffic_mvt_pbf(
        14,
        tx,
        ty,
        features_spec=[
            # Latifpur Tibra Road (tertiary right on the crossing ~2.8m)
            (
                {"relative_speed": 0.45, "road_category": "tertiary", "road_closure": False},
                [(crossing.lat, crossing.lon - 0.0004), (crossing.lat, crossing.lon + 0.0004)],
            ),
            # Residential side street ~35m away
            (
                {"relative_speed": 1.0, "road_category": "street", "road_closure": False},
                [(crossing.lat - 0.00032, crossing.lon - 0.0004), (crossing.lat - 0.00032, crossing.lon + 0.0004)],
            ),
            # Trunk highway ~150m away
            (
                {"relative_speed": 0.90, "road_category": "trunk", "road_closure": False},
                [(crossing.lat + 0.00135, crossing.lon - 0.0004), (crossing.lat + 0.00135, crossing.lon + 0.0004)],
            ),
        ],
    )
    mock_resp = MagicMock()
    mock_resp.content = pbf
    mock_resp.raise_for_status = MagicMock()
    provider = TomTomTrafficProvider(api_key="test-key")
    with patch("backend.traffic.tomtom_client.requests.get", return_value=mock_resp):
        res = provider.get_fatak_traffic(crossing=crossing, now=now)
    assert res.segment_count == 1
    assert res.segments[0].road_category == "tertiary"
    assert res.status == TrafficLevel.RED


def test_tomtom_missing_key_and_simulator_fallback() -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 17, 0, tzinfo=IST)

    provider = TomTomTrafficProvider(api_key="")
    res = provider.get_fatak_traffic(crossing=crossing, now=now)
    assert res.status == TrafficLevel.UNKNOWN
    assert "TOMTOM_API_KEY" in res.summary

    assert build_simulated_traffic_status(crossing, CrossingState.CLEAR_OPEN, now).status == TrafficLevel.GREEN
    assert build_simulated_traffic_status(crossing, CrossingState.OPENED_RECENTLY, now).status == TrafficLevel.YELLOW
    assert build_simulated_traffic_status(crossing, CrossingState.CLOSING_SOON, now).status == TrafficLevel.RED
    assert build_simulated_traffic_status(crossing, CrossingState.CLOSED, now).status == TrafficLevel.DEEP_RED


def _encode_polyline(coords: list[tuple[float, float]]) -> str:
    out: list[str] = []
    prev_lat = 0
    prev_lon = 0
    for lat, lon in coords:
        ilat = int(round(lat * 1e5))
        ilon = int(round(lon * 1e5))
        for diff in (ilat - prev_lat, ilon - prev_lon):
            v = ~(diff << 1) if diff < 0 else (diff << 1)
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        prev_lat, prev_lon = ilat, ilon
    return "".join(out)


def test_google_polyline_decoder_and_classification() -> None:
    pts = [(28.83160, 77.57320), (28.83094, 77.57425), (28.82970, 77.57520)]
    decoded = decode_encoded_polyline(_encode_polyline(pts))
    assert len(decoded) == 3
    assert abs(decoded[1][0] - 28.83094) < 1e-5
    assert abs(decoded[1][1] - 77.57425) < 1e-5

    # Green: NORMAL, mild SLOW, or small absolute delay (< 45s extra) even with TRAFFIC_JAM
    lvl_g, ratio_g, rel_g = classify_google_route_traffic(
        [{"speed": "NORMAL"}], duration_sec=44, static_duration_sec=40
    )
    assert lvl_g == TrafficLevel.GREEN
    assert ratio_g == 1.1
    assert rel_g == round(40 / 44, 3)

    lvl_slow_market, _, _ = classify_google_route_traffic(
        [{"speed": "SLOW"}], duration_sec=160, static_duration_sec=100
    )
    assert lvl_slow_market == TrafficLevel.GREEN

    lvl_short_hiccup, _, _ = classify_google_route_traffic(
        [{"speed": "TRAFFIC_JAM"}], duration_sec=75, static_duration_sec=40
    )
    assert lvl_short_hiccup == TrafficLevel.GREEN  # +35s extra < 45s min threshold

    # Yellow: Google Red / moderate market slowdown (TRAFFIC_JAM + >= 1.85x & >= +45s, or >= 2.00x)
    lvl_y, _, _ = classify_google_route_traffic(
        [{"speed": "TRAFFIC_JAM"}], duration_sec=195, static_duration_sec=100
    )
    assert lvl_y == TrafficLevel.YELLOW

    # Red: real fatak backup (TRAFFIC_JAM + >= 2.50x & >= +90s, or >= 3.00x)
    lvl_r, _, _ = classify_google_route_traffic(
        [{"speed": "TRAFFIC_JAM"}], duration_sec=265, static_duration_sec=100
    )
    assert lvl_r == TrafficLevel.RED

    # Deep Red: severe standstill (TRAFFIC_JAM + >= 3.30x & >= +150s, or >= 4.00x)
    lvl_dr, _, _ = classify_google_route_traffic(
        [{"speed": "TRAFFIC_JAM"}], duration_sec=340, static_duration_sec=100
    )
    assert lvl_dr == TrafficLevel.DEEP_RED


def test_google_routes_provider_smart_polling_and_fallback() -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 17, 50, tzinfo=IST)
    poly = _encode_polyline([(28.8316, 77.5732), (28.83094, 77.57425), (28.8297, 77.5752)])
    route_payload = {
        "routes": [
            {
                "duration": "260s",
                "staticDuration": "100s",
                "distanceMeters": 295,
                "polyline": {"encodedPolyline": poly},
                "travelAdvisory": {
                    "speedReadingIntervals": [
                        {"startPolylinePointIndex": 0, "endPolylinePointIndex": 1, "speed": "SLOW"},
                        {"startPolylinePointIndex": 1, "endPolylinePointIndex": 2, "speed": "TRAFFIC_JAM"},
                    ]
                },
            }
        ]
    }
    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = route_payload
    mock_post_resp.raise_for_status = MagicMock()

    google_provider = GoogleRoutesTrafficProvider(
        api_key="gmaps-key", active_ttl_sec=180, idle_ttl_sec=600, bidirectional=True
    )
    with patch("backend.traffic.google_routes_client.requests.post", return_value=mock_post_resp) as mock_post:
        res1 = google_provider.get_fatak_traffic(
            crossing=crossing, now=now, crossing_state=CrossingState.CLOSED
        )
        # Second call inside 180s active TTL hits cache
        res2 = google_provider.get_fatak_traffic(
            crossing=crossing, now=now, crossing_state=CrossingState.CLOSED
        )
        # Force refresh bypasses cache
        res3 = google_provider.get_fatak_traffic(
            crossing=crossing, now=now, crossing_state=CrossingState.CLOSED, force_refresh=True
        )

    assert mock_post.call_count == 4  # 2 directions x 2 live fetches
    sent_headers = mock_post.call_args_list[0].kwargs["headers"]
    sent_body = mock_post.call_args_list[0].kwargs["json"]
    assert sent_headers["X-Goog-Api-Key"] == "gmaps-key"
    assert "routes.travelAdvisory.speedReadingIntervals" in sent_headers["X-Goog-FieldMask"]
    assert sent_body["routingPreference"] == "TRAFFIC_AWARE"
    assert sent_body["extraComputations"] == ["TRAFFIC_ON_POLYLINE"]

    assert res1.status == TrafficLevel.RED  # TRAFFIC_JAM + 260/100 = 2.60x (+160s extra) -> Red
    assert res1.duration_sec == 260
    assert res1.static_duration_sec == 100
    assert res1.delay_ratio == 2.6
    assert res1.segment_count == 4  # 2 intervals x 2 directions
    assert "Cached" in res2.source
    assert "Live" in res3.source

    # Fallback from Google error to TomTom
    tx, ty = lat_lon_to_tile(crossing.lat, crossing.lon, 14)
    pbf = _build_traffic_mvt_pbf(
        14,
        tx,
        ty,
        features_spec=[
            (
                {"relative_speed": 0.60, "road_category": "tertiary", "road_closure": False},
                [(crossing.lat, crossing.lon - 0.0003), (crossing.lat, crossing.lon + 0.0003)],
            )
        ],
    )
    mock_tt_resp = MagicMock()
    mock_tt_resp.content = pbf
    mock_tt_resp.raise_for_status = MagicMock()

    google_failing = GoogleRoutesTrafficProvider(api_key="gmaps-key")
    tomtom_backup = TomTomTrafficProvider(api_key="tt-key")
    with (
        patch("backend.traffic.google_routes_client.requests.post", side_effect=RuntimeError("network down")),
        patch("backend.traffic.tomtom_client.requests.get", return_value=mock_tt_resp),
    ):
        fb_res = fetch_fatak_traffic(
            crossing=crossing,
            mode="live_api",
            now=now,
            crossing_state=CrossingState.CLEAR_OPEN,
            google_provider=google_failing,
            tomtom_provider=tomtom_backup,
        )
    assert fb_res.status == TrafficLevel.YELLOW
    assert "Google fallback" in fb_res.source


def test_google_traffic_cache_persists_across_processes(tmp_path) -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 18, 0, tzinfo=IST)
    cache_file = tmp_path / ".traffic_cache.json"
    poly = _encode_polyline([(28.8316, 77.5732), (28.83094, 77.57425), (28.8297, 77.5752)])
    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {
        "routes": [
            {
                "duration": "44s",
                "staticDuration": "40s",
                "distanceMeters": 292,
                "polyline": {"encodedPolyline": poly},
                "travelAdvisory": {
                    "speedReadingIntervals": [
                        {"startPolylinePointIndex": 0, "endPolylinePointIndex": 2, "speed": "NORMAL"}
                    ]
                },
            }
        ]
    }
    mock_post_resp.raise_for_status = MagicMock()

    p1 = GoogleRoutesTrafficProvider(api_key="gmaps-key", persist_path=cache_file, bidirectional=True)
    with patch("backend.traffic.google_routes_client.requests.post", return_value=mock_post_resp) as m1:
        r1 = p1.get_fatak_traffic(crossing=crossing, now=now, crossing_state=CrossingState.CLEAR_OPEN)
    assert m1.call_count == 2
    assert r1.status == TrafficLevel.GREEN
    assert cache_file.is_file()

    # Second provider instance (simulating separate Streamlit/FastAPI process) reads from disk
    p2 = GoogleRoutesTrafficProvider(api_key="gmaps-key", persist_path=cache_file, bidirectional=True)
    with patch("backend.traffic.google_routes_client.requests.post", return_value=mock_post_resp) as m2:
        r2 = p2.get_fatak_traffic(crossing=crossing, now=now, crossing_state=CrossingState.CLEAR_OPEN)
    assert m2.call_count == 0
    assert r2.status == TrafficLevel.GREEN
    assert "Cached" in r2.source


def test_google_bidirectional_picks_worst_and_detour_triggers_deep_red() -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 18, 10, tzinfo=IST)
    poly_direct = _encode_polyline([(28.8316, 77.5732), (28.83094, 77.57425), (28.8297, 77.5752)])
    poly_detour = _encode_polyline([(28.8316, 77.5732), (28.8340, 77.5780), (28.8297, 77.5752)])

    # 1) W->E is Green, E->W is Red -> overall must be Red Traffic
    def _bidir_side_effect(url, json=None, headers=None, timeout=10):
        orig_lat = json["origin"]["location"]["latLng"]["latitude"]
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if abs(orig_lat - 28.8316) < 1e-4:
            # W->E clear
            resp.json.return_value = {
                "routes": [{
                    "duration": "42s",
                    "staticDuration": "40s",
                    "distanceMeters": 292,
                    "polyline": {"encodedPolyline": poly_direct},
                    "travelAdvisory": {"speedReadingIntervals": [{"speed": "NORMAL"}]},
                }]
            }
        else:
            # E->W moderately busy
            resp.json.return_value = {
                "routes": [{
                    "duration": "200s",
                    "staticDuration": "100s",
                    "distanceMeters": 292,
                    "polyline": {"encodedPolyline": poly_direct},
                    "travelAdvisory": {"speedReadingIntervals": [{"speed": "TRAFFIC_JAM"}]},
                }]
            }
        return resp

    gp = GoogleRoutesTrafficProvider(api_key="gmaps-key", bidirectional=True)
    with patch("backend.traffic.google_routes_client.requests.post", side_effect=_bidir_side_effect):
        res_bi = gp.get_fatak_traffic(crossing=crossing, now=now)
    assert res_bi.status == TrafficLevel.YELLOW  # 200/100=2.00x (+100s) + TRAFFIC_JAM -> Yellow on market road
    assert "W→E" in res_bi.summary and "E→W" in res_bi.summary

    # 2) Detour guard: Google detours > 550m around blocked fatak -> DEEP_RED + road_closure=True
    detour_resp = MagicMock()
    detour_resp.raise_for_status = MagicMock()
    detour_resp.json.return_value = {
        "routes": [{
            "duration": "180s",
            "staticDuration": "170s",
            "distanceMeters": 1450,
            "polyline": {"encodedPolyline": poly_detour},
            "travelAdvisory": {"speedReadingIntervals": [{"speed": "NORMAL"}]},
        }]
    }
    gp_detour = GoogleRoutesTrafficProvider(api_key="gmaps-key", bidirectional=False)
    with patch("backend.traffic.google_routes_client.requests.post", return_value=detour_resp):
        res_detour = gp_detour.get_fatak_traffic(crossing=crossing, now=now)
    assert res_detour.status == TrafficLevel.DEEP_RED
    assert res_detour.road_closure is True
    assert "detour" in res_detour.summary.lower()


def test_google_clear_open_once_and_active_10m_polling(tmp_path) -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 4, 18, 20, tzinfo=IST)
    poly = _encode_polyline([(28.8316, 77.5732), (28.83094, 77.57425), (28.8297, 77.5752)])
    ok_resp = MagicMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json.return_value = {
        "routes": [{
            "duration": "44s",
            "staticDuration": "40s",
            "distanceMeters": 292,
            "polyline": {"encodedPolyline": poly},
            "travelAdvisory": {"speedReadingIntervals": [{"speed": "NORMAL"}]},
        }]
    }

    gp = GoogleRoutesTrafficProvider(
        api_key="gmaps-key",
        active_ttl_sec=300,
        idle_ttl_sec=0,
        clear_open_recheck_sec=600,
        bidirectional=False,
        persist_path=tmp_path / "clear_once.json",
    )

    fake_clock = [10_000.0]
    with (
        patch("backend.traffic.google_routes_client.time.time", side_effect=lambda: fake_clock[0]),
        patch("backend.traffic.google_routes_client.requests.post", return_value=ok_resp) as mock_post,
    ):
        # 1) Gate closes -> 1st active check
        r1 = gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLOSED)
        assert mock_post.call_count == 1
        assert "5m active" in r1.source

        # 2) 3 minutes later (180s < 300s) still CLOSED -> cached
        fake_clock[0] += 180.0
        gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLOSED)
        assert mock_post.call_count == 1

        # 3) 5+ minutes later (301s >= 300s) still active -> refreshes
        fake_clock[0] += 121.0
        gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.OPENED_RECENTLY)
        assert mock_post.call_count == 2

        # 4) Transitions to CLEAR_OPEN -> Check #1 immediately
        r_clear_1 = gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLEAR_OPEN)
        assert mock_post.call_count == 3
        assert "follow-up pending" not in r_clear_1.source
        assert "Live · Updated just now" in r_clear_1.source

        # 5) 5 minutes later (< 600s) still CLEAR_OPEN -> cached
        fake_clock[0] += 300.0
        r_clear_mid = gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLEAR_OPEN)
        assert mock_post.call_count == 3
        assert "Cached · Updated 5m ago" in r_clear_mid.source

        # 6) 10+ minutes after entering CLEAR_OPEN -> Check #2 (once)
        fake_clock[0] += 301.0
        r_clear_2 = gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLEAR_OPEN)
        assert mock_post.call_count == 4
        assert "Live · Updated just now" in r_clear_2.source

        # 7) 3 hours later (10800s) still CLEAR_OPEN -> NEVER re-checks on interval
        fake_clock[0] += 10800.0
        r_clear_later = gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLEAR_OPEN)
        assert mock_post.call_count == 4
        assert "Cached · Updated 3h 0m ago" in r_clear_later.source

        # 8) Explicit Refresh Now (force_refresh=True) -> refreshes immediately
        gp.get_fatak_traffic(crossing, now, crossing_state=CrossingState.CLEAR_OPEN, force_refresh=True)
        assert mock_post.call_count == 5
