"""End-to-end tests for FastAPI endpoints (confirming single fatak & no vote endpoint)."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_and_single_crossing_endpoint() -> None:
    assert client.get("/health").status_code == 200
    crossings = client.get("/api/crossings").json()
    assert len(crossings) == 1
    assert crossings[0]["id"] == "modinagar-fatak-main"
    assert abs(crossings[0]["lat"] - 28.830938) < 1e-6
    assert abs(crossings[0]["lon"] - 77.574246) < 1e-6


def test_status_endpoint_with_simulation_and_delay() -> None:
    resp = client.get(
        "/api/crossings/modinagar-fatak-main/status",
        params={"sim_time": "2026-12-03T09:18:00+05:30"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "CLOSED"
    assert body["active_block"] is not None

    # Inject +20 min delay on 14662 -> at 09:18 gate should now be CLEAR_OPEN
    resp_delayed = client.get(
        "/api/crossings/modinagar-fatak-main/status",
        params={
            "sim_time": "2026-12-03T09:18:00+05:30",
            "delay_json": '{"14662": 20}',
        },
    )
    assert resp_delayed.status_code == 200
    assert resp_delayed.json()["state"] == "CLEAR_OPEN"


def test_no_vote_route_exists() -> None:
    resp = client.post("/api/crossings/modinagar-fatak-main/vote", json={"vote": "CLOSED"})
    assert resp.status_code == 404


def test_dashboard_single_snapshot_endpoint() -> None:
    resp = client.get(
        "/api/crossings/modinagar-fatak-main/dashboard",
        params={"sim_time": "2026-12-03T09:18:00+05:30"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["corridor"]["corridor_id"] == "GZB-MTC"
    assert body["status"]["state"] == "CLOSED"
    assert len(body["corridor_trains"]) > 0
    assert body["road_traffic"]["status"] == "DEEP_RED"
    assert body["road_traffic"]["label"] == "Deep Red Traffic"


def test_traffic_endpoint_simulator_and_live_header() -> None:
    sim_resp = client.get(
        "/api/crossings/modinagar-fatak-main/traffic",
        params={"sim_time": "2026-12-03T09:00:00+05:30", "mode": "simulator"},
    )
    assert sim_resp.status_code == 200
    assert sim_resp.json()["status"] == "GREEN"
    assert sim_resp.json()["label"] == "Green Traffic"

    from unittest.mock import MagicMock, patch
    from tests.test_traffic import _build_traffic_mvt_pbf
    from backend.data_loader import get_primary_crossing
    from backend.traffic.mvt_decoder import lat_lon_to_tile

    crossing = get_primary_crossing()
    tx, ty = lat_lon_to_tile(crossing.lat, crossing.lon, 14)
    pbf = _build_traffic_mvt_pbf(
        14,
        tx,
        ty,
        features_spec=[
            (
                {"relative_speed": 0.62, "road_category": "tertiary", "road_closure": False},
                [(crossing.lat, crossing.lon - 0.0003), (crossing.lat, crossing.lon + 0.0003)],
            )
        ],
    )
    mock_resp = MagicMock()
    mock_resp.content = pbf
    mock_resp.raise_for_status = MagicMock()
    with patch("backend.traffic.tomtom_client.requests.get", return_value=mock_resp) as mock_get:
        live_resp = client.get(
            "/api/crossings/modinagar-fatak-main/traffic",
            params={"mode": "live_api", "traffic_provider": "tomtom", "force_refresh": "true"},
            headers={"X-TomTom-API-Key": "header-tomtom-key"},
        )
    assert live_resp.status_code == 200
    body = live_resp.json()
    assert body["status"] == "YELLOW"
    assert body["label"] == "Yellow Traffic"
    assert mock_get.call_args.kwargs["params"]["key"] == "header-tomtom-key"

    from tests.test_traffic import _encode_polyline

    poly = _encode_polyline([(28.8316, 77.5732), (28.83094, 77.57425), (28.8297, 77.5752)])
    g_resp = MagicMock()
    g_resp.json.return_value = {
        "routes": [
            {
                "duration": "200s",
                "staticDuration": "100s",
                "distanceMeters": 295,
                "polyline": {"encodedPolyline": poly},
                "travelAdvisory": {
                    "speedReadingIntervals": [
                        {"startPolylinePointIndex": 0, "endPolylinePointIndex": 2, "speed": "TRAFFIC_JAM"}
                    ]
                },
            }
        ]
    }
    g_resp.raise_for_status = MagicMock()
    with patch("backend.traffic.google_routes_client.requests.post", return_value=g_resp) as mock_post:
        google_api_resp = client.get(
            "/api/crossings/modinagar-fatak-main/traffic",
            params={"mode": "live_api", "traffic_provider": "google", "force_refresh": "true"},
            headers={"X-Google-Maps-API-Key": "header-google-key"},
        )
    assert google_api_resp.status_code == 200
    g_body = google_api_resp.json()
    assert g_body["status"] == "YELLOW"
    assert g_body["duration_sec"] == 200
    assert g_body["static_duration_sec"] == 100
    assert mock_post.call_args.kwargs["headers"]["X-Goog-Api-Key"] == "header-google-key"


def test_traffic_endpoint_never_calls_irctc_and_dashboard_force_refresh_respects_traffic_cache(
    tmp_path,
) -> None:
    from unittest.mock import MagicMock, patch
    from tests.test_traffic import _encode_polyline
    from backend.upstash_store import UpstashJsonStore
    import backend.main as main_mod
    import frontend.app as app_mod

    # 1. Verify FastAPI and Streamlit share the exact same singleton providers
    assert app_mod._LIVE_PROVIDER is main_mod._live_provider
    assert app_mod._GOOGLE_TRAFFIC_PROVIDER is main_mod._google_traffic_provider
    assert app_mod._TRAFFIC_PROVIDER is main_mod._traffic_provider

    poly = _encode_polyline([(28.8316, 77.5732), (28.83094, 77.57425), (28.8297, 77.5752)])
    g_resp = MagicMock()
    g_resp.json.return_value = {
        "routes": [
            {
                "duration": "50s",
                "staticDuration": "40s",
                "distanceMeters": 292,
                "polyline": {"encodedPolyline": poly},
                "travelAdvisory": {
                    "speedReadingIntervals": [
                        {"startPolylinePointIndex": 0, "endPolylinePointIndex": 2, "speed": "SLOW"}
                    ]
                },
            }
        ]
    }
    g_resp.raise_for_status = MagicMock()

    orig_persist = main_mod._google_traffic_provider.persist_path
    orig_cached = main_mod._google_traffic_provider._cached
    orig_live_persist = main_mod._live_provider.persist_path
    orig_live_remote = main_mod._live_provider._remote_store
    orig_live_trackers = dict(main_mod._live_provider._trackers)
    orig_live_scan_at = main_mod._live_provider._last_startup_scan_at
    main_mod._google_traffic_provider.persist_path = tmp_path / "traffic_cache.json"
    main_mod._google_traffic_provider._cached = None
    main_mod._google_traffic_provider._persist_mtime = 0.0
    main_mod._live_provider.persist_path = tmp_path / "tracker_cache.json"
    main_mod._live_provider._remote_store = UpstashJsonStore("", "", "")
    main_mod._live_provider._trackers = {}
    main_mod._live_provider._last_startup_scan_at = None
    try:
        # 2. /traffic in live_api mode must NEVER trigger irctc.dev requests
        with (
            patch("backend.telemetry.live_api.requests.get") as mock_irctc_get,
            patch("backend.traffic.google_routes_client.requests.post", return_value=g_resp) as mock_google_post,
        ):
            t_resp = client.get(
                "/api/crossings/modinagar-fatak-main/traffic",
                params={"mode": "live_api", "traffic_provider": "google", "sim_time": "2026-12-03T11:00:00+05:30"},
                headers={"X-Google-Maps-API-Key": "header-google-key"},
            )
        assert t_resp.status_code == 200
        assert mock_irctc_get.call_count == 0
        assert mock_google_post.call_count == 2  # Bidirectional W->E and E->W

        # 3. /dashboard?force_refresh=true without force_traffic_refresh respects traffic cache
        irctc_resp = MagicMock()
        irctc_resp.status_code = 200
        irctc_resp.json.return_value = {
            "success": True,
            "data": {"trainNumber": "14682", "delay": {"currentDelayMin": 5}},
        }
        with (
            patch("backend.telemetry.live_api.requests.get", return_value=irctc_resp),
            patch("backend.traffic.google_routes_client.requests.post", return_value=g_resp) as mock_google_post_2,
        ):
            d_resp = client.get(
                "/api/crossings/modinagar-fatak-main/dashboard",
                params={
                    "mode": "live_api",
                    "traffic_provider": "google",
                    "sim_time": "2026-12-03T11:00:00+05:30",
                    "force_refresh": "true",
                },
                headers={
                    "X-IRCTC-API-Key": "test-irctc-key",
                    "X-Google-Maps-API-Key": "header-google-key",
                },
            )
        assert d_resp.status_code == 200
        assert mock_google_post_2.call_count == 0
        assert "Cached" in d_resp.json()["road_traffic"]["source"]

        # 4. /dashboard?force_refresh=true&force_traffic_refresh=true (Refresh Now button) refreshes Google too
        with (
            patch("backend.telemetry.live_api.requests.get", return_value=irctc_resp),
            patch("backend.traffic.google_routes_client.requests.post", return_value=g_resp) as mock_google_post_3,
        ):
            d_resp_2 = client.get(
                "/api/crossings/modinagar-fatak-main/dashboard",
                params={
                    "mode": "live_api",
                    "traffic_provider": "google",
                    "sim_time": "2026-12-03T11:00:00+05:30",
                    "force_refresh": "true",
                    "force_traffic_refresh": "true",
                },
                headers={
                    "X-IRCTC-API-Key": "test-irctc-key",
                    "X-Google-Maps-API-Key": "header-google-key",
                },
            )
        assert d_resp_2.status_code == 200
        assert mock_google_post_3.call_count == 2
        assert "Live" in d_resp_2.json()["road_traffic"]["source"]
    finally:
        main_mod._google_traffic_provider.persist_path = orig_persist
        main_mod._google_traffic_provider._cached = orig_cached
        main_mod._live_provider.persist_path = orig_live_persist
        main_mod._live_provider._remote_store = orig_live_remote
        main_mod._live_provider._trackers = orig_live_trackers
        main_mod._live_provider._last_startup_scan_at = orig_live_scan_at


def test_next_state_transition_dt_covers_all_states() -> None:
    from datetime import datetime, timedelta
    from backend.config import CLOSING_SOON_WINDOW_SEC, IST
    from backend.data_loader import get_primary_crossing
    from backend.engine.state_machine import evaluate_crossing_state
    from backend.telemetry.simulator import SimulatorTelemetryProvider
    from frontend.app import _next_state_transition_dt

    crossing = get_primary_crossing()
    sim = SimulatorTelemetryProvider()

    # 1. CLEAR_OPEN (09:00 on Thu before 14662 closes ~09:09:30) -> wakes 1s after T_close - 5m (CLOSING_SOON)
    now_clear = datetime(2026, 12, 3, 9, 0, tzinfo=IST)
    runs, src, age = sim.get_corridor_trains(now=now_clear)
    st_clear = evaluate_crossing_state(crossing, runs, now_clear, src, age)
    assert st_clear.state.value == "CLEAR_OPEN"
    wake_clear = _next_state_transition_dt(st_clear)
    assert wake_clear == st_clear.next_block.start - timedelta(seconds=CLOSING_SOON_WINDOW_SEC - 1)

    # 2. CLOSING_SOON (09:06 on Thu) -> wakes 1s after close_start (CLOSED)
    now_soon = datetime(2026, 12, 3, 9, 6, tzinfo=IST)
    runs_s, src_s, age_s = sim.get_corridor_trains(now=now_soon)
    st_soon = evaluate_crossing_state(crossing, runs_s, now_soon, src_s, age_s)
    assert st_soon.state.value == "CLOSING_SOON"
    wake_soon = _next_state_transition_dt(st_soon)
    assert wake_soon == st_soon.next_change_at + timedelta(seconds=1)
    # Evaluating backend at wake_soon must actually yield CLOSED
    runs_c, src_c, age_c = sim.get_corridor_trains(now=wake_soon)
    st_closed = evaluate_crossing_state(crossing, runs_c, wake_soon, src_c, age_c)
    assert st_closed.state.value == "CLOSED"

    # 3. CLOSED -> wakes 1s after active_block.end (OPENED_RECENTLY)
    wake_open = _next_state_transition_dt(st_closed)
    assert wake_open == st_closed.active_block.end + timedelta(seconds=1)
    runs_o, src_o, age_o = sim.get_corridor_trains(now=wake_open)
    st_opened = evaluate_crossing_state(crossing, runs_o, wake_open, src_o, age_o)
    assert st_opened.state.value == "OPENED_RECENTLY"


def test_watcher_wake_dt_polls_approaching_and_closed_trains() -> None:
    from datetime import datetime, timedelta
    from backend.config import IST
    from backend.data_loader import get_primary_crossing
    from backend.engine.state_machine import evaluate_crossing_state
    from backend.telemetry.simulator import SimulatorTelemetryProvider
    from frontend.app import _next_live_poll_dt, _next_watcher_wake_dt

    crossing = get_primary_crossing()
    sim = SimulatorTelemetryProvider()

    # 1. CLEAR_OPEN with 14522 at 10:33:30 (33.5m away at 10:00) -> wakes in 60s (10:01), NOT 10:20
    now_approach = datetime(2026, 12, 17, 10, 0, tzinfo=IST)
    runs_a, _, age_a = sim.get_corridor_trains(now=now_approach)
    st_approach = evaluate_crossing_state(
        crossing, runs_a, now_approach, "irctc.dev direction-aware (0 new calls; 0 tracked)", age_a
    )
    assert st_approach.state.value == "CLEAR_OPEN"
    assert _next_live_poll_dt(st_approach) == now_approach + timedelta(seconds=60)
    assert _next_watcher_wake_dt(st_approach) == now_approach + timedelta(seconds=60)

    # 2. CLOSED (10:26 for 14522's 10:25:30-10:34:40 block) -> still wakes in 60s (10:27), NOT 10:34:41
    now_closed = datetime(2026, 12, 17, 10, 26, tzinfo=IST)
    runs_c, _, age_c = sim.get_corridor_trains(now=now_closed)
    st_closed = evaluate_crossing_state(
        crossing, runs_c, now_closed, "irctc.dev direction-aware (0 new calls; 0 tracked)", age_c
    )
    assert st_closed.state.value == "CLOSED"
    assert _next_watcher_wake_dt(st_closed) == now_closed + timedelta(seconds=60)

    # 3. Quiet gap > 40m out (04:30 before 54474 at 06:12:30) -> sleeps until eta - 40m (05:32:30)
    now_quiet = datetime(2026, 12, 17, 4, 30, tzinfo=IST)
    runs_q, _, age_q = sim.get_corridor_trains(now=now_quiet)
    st_quiet = evaluate_crossing_state(
        crossing, runs_q, now_quiet, "irctc.dev direction-aware (0 new calls; 0 tracked)", age_q
    )
    expected_watch = st_quiet.next_block.trains[0].eta_crossing - timedelta(minutes=40)
    assert _next_live_poll_dt(st_quiet) == expected_watch
    assert _next_watcher_wake_dt(st_quiet) == expected_watch

    # 4. Missing API key -> live polling disabled (_next_live_poll_dt returns None)
    st_nokey = evaluate_crossing_state(
        crossing, runs_a, now_approach, "live_api (irctc.dev API key not set - scheduled fallback)", 999
    )
    assert _next_live_poll_dt(st_nokey) is None


def test_mobile_table_html_scroll_and_escaping() -> None:
    from frontend.app import _build_mobile_table_html, _get_master_chart_df

    assert _build_mobile_table_html([]) == ""

    short_html = _build_mobile_table_html(
        [{"Train No": "14682", "Name": "Superfast <Test>", "Delay": None}],
        max_height_px=420,
    )
    assert 'class="fatak-table-wrap"' in short_html
    assert "overflow-y:visible;" in short_html
    assert "Superfast &lt;Test&gt;" in short_html
    assert "<td>—</td>" in short_html

    master_html = _build_mobile_table_html(_get_master_chart_df(), max_height_px=440)
    assert "max-height:440px; overflow-y:auto;" in master_html
    assert "<table class=\"fatak-table\">" in master_html


def test_ui_traffic_color_remapping() -> None:
    from datetime import datetime
    from backend.config import IST
    from backend.models import RoadTrafficStatus, TrafficLevel
    from frontend.app import _format_traffic_source_html, _format_traffic_ui_summary, _get_traffic_style

    assert _get_traffic_style(TrafficLevel.GREEN)["badge"] == "GREEN TRAFFIC"
    assert _get_traffic_style(TrafficLevel.YELLOW)["badge"] == "GREEN TRAFFIC"
    assert _get_traffic_style(TrafficLevel.RED)["badge"] == "YELLOW TRAFFIC"
    assert _get_traffic_style(TrafficLevel.DEEP_RED)["badge"] == "RED TRAFFIC"
    assert _get_traffic_style(TrafficLevel.UNKNOWN)["badge"] == "UNKNOWN TRAFFIC"

    now = datetime(2026, 12, 7, 12, 45, tzinfo=IST)
    sample_yellow = RoadTrafficStatus(
        status=TrafficLevel.YELLOW,
        label="Yellow Traffic",
        color_hex="#ffc107",
        tile_z=14,
        tile_x=11722,
        tile_y=6811,
        source="Google Routes API",
        evaluated_at=now,
        summary="Yellow Traffic · W→E 90s/60s (1.50x)",
    )
    sample_deep_red = RoadTrafficStatus(
        status=TrafficLevel.DEEP_RED,
        label="Deep Red Traffic",
        color_hex="#7f0000",
        tile_z=14,
        tile_x=11722,
        tile_y=6811,
        source="Google Routes API",
        evaluated_at=now,
        summary="Deep Red Traffic · W→E 250s/60s (4.17x)",
    )
    assert _format_traffic_ui_summary(sample_yellow).startswith("Green Traffic ·")
    assert _format_traffic_ui_summary(sample_deep_red).startswith("Red Traffic ·")

    src_html = _format_traffic_source_html("Google Routes API (Cached · Updated 2m ago (16:54 IST))")
    assert "#ffc107" in src_html
    assert ">Updated 2m ago (16:54 IST)</span>)" in src_html


def test_ui_stale_ntes_warning_rendering() -> None:
    from datetime import datetime, timedelta
    from backend.config import IST
    from backend.models import ClosureWindow, ConfidenceLevel, Direction
    from frontend.app import (
        _format_eta_range_cell,
        _format_freshness_summary,
        _format_ntes_updated_cell,
        _format_summary_html,
        _stale_ntes_age_min,
    )

    now = datetime(2026, 12, 7, 16, 35, tzinfo=IST)
    summary = (
        "Clear Open · Next closure at 16:50 (single closure, ~9 min closure (till 16:59): "
        "14682 Test Exp (N)) · could close from ~16:38 if late train recovers slack "
        "· ⚠️ NTES 26m old — train position may be delayed further"
    )
    rendered = _format_summary_html(summary)
    assert "background:#dc3545;" in rendered and ">16:50</span>" in rendered
    assert "in ~" not in rendered
    assert "background:#2563eb;" in rendered and ">single closure</span>" in rendered
    assert "background:#ffc107;" in rendered and ">~9 min closure (till 16:59)</span>" in rendered
    assert "background:#ea580c;" in rendered and "could close from ~16:38 if late train recovers slack" in rendered
    assert "#d97706" in rendered and "⚠️ NTES 26m old" in rendered

    assert _format_eta_range_cell(datetime(2026, 12, 7, 16, 50, tzinfo=IST), 15) == "~16:35–16:50:00"
    assert _format_eta_range_cell(datetime(2026, 12, 7, 16, 50, tzinfo=IST), None) == "16:50:00"

    two_closure_summary = (
        "Clear Open · Next closure at 16:50 (single closure, ~9 min closure (till 16:59): "
        "14682 Test Exp (N)) · Second next closure at 17:25 (in ~50 min · single closure, "
        "~9 min closure (till 17:34): 14332 Second Exp (N))"
    )
    rendered_two = _format_summary_html(two_closure_summary)
    assert "background:#0d9488;" in rendered_two and ">17:25 (in ~50 min</span>" in rendered_two
    assert "• 14332 Second Exp (N)" in rendered_two

    win = ClosureWindow(
        train_no="14682",
        train_name="Test Exp",
        category="EXPRESS",
        direction=Direction.NORTH,
        halts_at_mdnr=True,
        delay_min=0,
        eta_crossing=now + timedelta(minutes=20),
        close_start=now + timedelta(minutes=12),
        close_end=now + timedelta(minutes=21),
        tier="TIER_1_FLANKING",
        confidence=ConfidenceLevel.MEDIUM,
        has_live_anchor=True,
        ntes_last_updated=now - timedelta(minutes=26),
    )
    assert _stale_ntes_age_min(win, now) == 26
    freshness = _format_freshness_summary(win, now)
    assert "⚠️ NTES updated 26m ago" in freshness
    assert "(stale)" in freshness

    ntes_cell_stale = _format_ntes_updated_cell(win, now)
    assert ntes_cell_stale.startswith("⚠️ 26m ago")
    assert "(stale)" in ntes_cell_stale
    assert "API updated" not in ntes_cell_stale
    assert "Polled" not in ntes_cell_stale

    win.ntes_last_updated = now - timedelta(minutes=5)
    ntes_cell_fresh = _format_ntes_updated_cell(win, now)
    assert ntes_cell_fresh.startswith("5m ago")
    assert "⚠️" not in ntes_cell_fresh

    win.ntes_last_updated = None
    assert _format_ntes_updated_cell(win, now) == "—"

    closing_single = (
        "Closing in ~4 min (at 15:25, single closure, ~9 min closure (till 15:34)) "
        "· Approaching: 14682 Test Exp (N)"
    )
    rendered_cs = _format_summary_html(closing_single)
    assert "background:#dc3545;" in rendered_cs and ">at 15:25</span>" in rendered_cs
    assert "background:#2563eb;" in rendered_cs and ">single closure</span>" in rendered_cs
    assert "background:#ffc107;" in rendered_cs and ">~9 min closure (till 15:34)</span>" in rendered_cs

    closing_merged = (
        "Closing in ~3 min (at 15:25, merged closure (2 trains), ~15 min closure (till 15:40)) "
        "· Approaching: 14682 Test Exp (N), 14522 Int (S) "
        "· Next closure at 16:05 (in ~43 min · single closure, ~9 min closure (till 16:14): 64555 MEMU (N)) "
        "· ⚠️ NTES 24m old — train position may be delayed further"
    )
    rendered_cm = _format_summary_html(closing_merged)
    assert "background:#dc3545;" in rendered_cm and ">at 15:25</span>" in rendered_cm
    assert "background:#0d9488;" in rendered_cm and ">16:05 (in ~43 min</span>" in rendered_cm
    assert "background:#7c3aed;" in rendered_cm and ">merged closure (2 trains)</span>" in rendered_cm
    assert "background:#ffc107;" in rendered_cm and ">~15 min closure (till 15:40)</span>" in rendered_cm
    assert "background:#d97706;" in rendered_cm and "⚠️ NTES 24m old" in rendered_cm

    closed_summary = (
        "Gate likely CLOSED (single closure) · Opens in ~10 min "
        "(till 15:37, ~10 min total) · Trains: 14682 Test Exp (N) "
        "· Next closure at 16:05 (in ~35 min · single closure, ~9 min closure (till 16:14): 14522 Int (S))"
    )
    rendered_closed = _format_summary_html(closed_summary)
    assert 'id="opens-in-live"' in rendered_closed
    assert "background:#ffc107;" in rendered_closed and ">Opens in ~10 min</span>" in rendered_closed
    assert "background:#0d9488;" in rendered_closed and ">16:05 (in ~35 min</span>" in rendered_closed
    assert "background:#2563eb;" in rendered_closed and ">single closure</span>" in rendered_closed
    assert ">~9 min closure (till 16:14)</span>" in rendered_closed

    import re as _re
    # Each top-level information segment renders on its own line, and each closure train gets its own line
    assert len(_re.findall(r'class="fatak-summary-line"', rendered)) == 4
    assert len(_re.findall(r'class="fatak-summary-line"', rendered_cm)) == 4
    assert len(_re.findall(r'class="fatak-summary-line"', rendered_closed)) == 4
    assert len(_re.findall(r'class="fatak-summary-train"', rendered)) == 1
    assert len(_re.findall(r'class="fatak-summary-train"', rendered_cm)) == 3  # 2 approaching + 1 next closure
    assert len(_re.findall(r'class="fatak-summary-train"', rendered_closed)) == 2  # 1 active + 1 next closure
    assert "• 14682 Test Exp (N)" in rendered_cm
    assert "• 14522 Int (S)" in rendered_cm
    assert "• 64555 MEMU (N)" in rendered_cm


def test_closing_train_tracker_links() -> None:
    from datetime import datetime, timedelta
    from unittest.mock import MagicMock, patch
    from backend.config import IST
    from backend.data_loader import get_primary_crossing
    from backend.models import (
        ClosureWindow,
        ConfidenceLevel,
        CrossingState,
        CrossingStatusResponse,
        Direction,
        MergedClosureBlock,
    )
    import frontend.app as app_mod

    assert app_mod._build_whereismytrain_url("64560") == "https://whereismytrain.org.in/status/64560"
    assert app_mod._build_whereismytrain_url(" 64560 ") == "https://whereismytrain.org.in/status/64560"
    assert app_mod._build_whereismytrain_url("   ") == ""

    now = datetime(2026, 12, 18, 9, 0, tzinfo=IST)
    crossing = get_primary_crossing()

    def _win(train_no: str, name: str, offset_min: int) -> ClosureWindow:
        eta = now + timedelta(minutes=offset_min)
        return ClosureWindow(
            train_no=train_no,
            train_name=name,
            category="MEMU",
            direction=Direction.NORTH,
            halts_at_mdnr=True,
            delay_min=0,
            eta_crossing=eta,
            close_start=eta - timedelta(minutes=3),
            close_end=eta + timedelta(minutes=2),
            tier="TIER_1_FLANKING",
            confidence=ConfidenceLevel.HIGH,
        )

    w_active = _win("64560", "Saharanpur - Delhi MEMU", 1)
    w_next = _win("14682", "Jalandhar - New Delhi Intercity", 25)
    active_blk = MergedClosureBlock(
        start=w_active.close_start,
        end=w_active.close_end,
        duration_sec=300,
        train_count=2,
        trains=[w_active, w_active],
        is_merged_cluster=True,
    )
    next_blk = MergedClosureBlock(
        start=w_next.close_start,
        end=w_next.close_end,
        duration_sec=300,
        train_count=1,
        trains=[w_next],
        is_merged_cluster=False,
    )

    closed_status = CrossingStatusResponse(
        crossing=crossing,
        state=CrossingState.CLOSED,
        confidence=ConfidenceLevel.HIGH,
        evaluated_at=now,
        telemetry_source="Test",
        active_block=active_blk,
        next_block=next_blk,
        upcoming_blocks=[next_blk],
        summary="Gate likely CLOSED",
    )
    label, trains = app_mod._get_closing_trains_for_tracking(closed_status)
    assert label == "Closing Fatak Now"
    assert [t.train_no for t in trains] == ["64560"]

    closing_soon_status = CrossingStatusResponse(
        crossing=crossing,
        state=CrossingState.CLOSING_SOON,
        confidence=ConfidenceLevel.HIGH,
        evaluated_at=now,
        telemetry_source="Test",
        next_block=next_blk,
        upcoming_blocks=[next_blk],
        summary="Closing soon",
    )
    label, trains = app_mod._get_closing_trains_for_tracking(closing_soon_status)
    assert label == "Closing Soon"
    assert [t.train_no for t in trains] == ["14682"]

    clear_status = CrossingStatusResponse(
        crossing=crossing,
        state=CrossingState.CLEAR_OPEN,
        confidence=ConfidenceLevel.HIGH,
        evaluated_at=now,
        telemetry_source="Test",
        next_block=next_blk,
        upcoming_blocks=[next_blk],
        summary="Clear Open",
    )
    label, trains = app_mod._get_closing_trains_for_tracking(clear_status)
    assert label == "Next Closing Train"
    assert [t.train_no for t in trains] == ["14682"]

    empty_status = CrossingStatusResponse(
        crossing=crossing,
        state=CrossingState.CLEAR_OPEN,
        confidence=ConfidenceLevel.MEDIUM,
        evaluated_at=now,
        telemetry_source="Test",
        summary="Clear Open",
    )
    assert app_mod._get_closing_trains_for_tracking(empty_status) == ("", [])

    # Verify the embedded iframe does NOT open unless clicked, and opens on click.
    fake_container = MagicMock()
    fake_container.__enter__ = MagicMock(return_value=fake_container)
    fake_container.__exit__ = MagicMock(return_value=False)

    with (
        patch.object(app_mod.st, "container", return_value=fake_container),
        patch.object(app_mod.st, "markdown"),
        patch.object(app_mod.st, "button", return_value=False) as mock_btn,
        patch.object(app_mod, "_show_live_train_tracker_dialog") as mock_dialog,
    ):
        app_mod._render_closing_train_tracker_links(closed_status)
        mock_btn.assert_called_once()
        assert "64560" in mock_btn.call_args.args[0]
        mock_dialog.assert_not_called()

    iframe_target = (app_mod.st, "iframe") if hasattr(app_mod.st, "iframe") else (app_mod.components, "iframe")
    with (
        patch.object(app_mod.st, "container", return_value=fake_container),
        patch.object(app_mod.st, "markdown"),
        patch.object(app_mod.st, "button", return_value=True),
        patch.object(iframe_target[0], iframe_target[1]) as mock_iframe,
    ):
        app_mod._render_closing_train_tracker_links(closed_status)
        # Note: @st.dialog wraps the function; verify dialog body loads the iframe with the expected URL.
        app_mod._show_live_train_tracker_dialog.__wrapped__(
            "64560", "Saharanpur - Delhi MEMU", "https://whereismytrain.org.in/status/64560"
        )
        if hasattr(app_mod.st, "iframe"):
            mock_iframe.assert_called_once_with(
                "https://whereismytrain.org.in/status/64560", height=540
            )
        else:
            mock_iframe.assert_called_once_with(
                "https://whereismytrain.org.in/status/64560", height=540, scrolling=True
            )


def test_clear_open_to_closing_soon_refreshes_next_closure_once(tmp_path) -> None:
    """Transitioning CLEAR_OPEN -> CLOSING_SOON hits the API once for next closure trains and updates ETA."""
    from datetime import datetime
    from unittest.mock import MagicMock, patch
    from backend.models import CrossingState, CrossingStatusResponse
    from backend.upstash_store import UpstashJsonStore
    import backend.main as main_mod
    import frontend.app as app_mod

    orig_persist = main_mod._live_provider.persist_path
    orig_remote = main_mod._live_provider._remote_store
    orig_trackers = dict(main_mod._live_provider._trackers)
    orig_closing_keys = list(main_mod._live_provider._closing_soon_refresh_keys)
    orig_scan_at = main_mod._live_provider._last_startup_scan_at
    orig_snapshot = dict(main_mod._LAST_CROSSING_SNAPSHOT)

    main_mod._live_provider.persist_path = tmp_path / "tracker_cache.json"
    main_mod._live_provider._remote_store = UpstashJsonStore("", "", "")
    main_mod._live_provider._trackers = {}
    main_mod._live_provider._closing_soon_refresh_keys = []
    main_mod._live_provider._last_startup_scan_at = None
    main_mod._LAST_CROSSING_SNAPSHOT.clear()

    called_trains: list[str] = []
    delay_by_train = {"14304": 0, "14332": 0}

    def _irctc_side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_trains.append(t_no)
        delay = delay_by_train.get(t_no, 0)
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "success": True,
            "data": {"trainNumber": t_no, "delay": {"currentDelayMin": delay}},
        }
        return resp

    try:
        with patch("backend.telemetry.live_api.requests.get", side_effect=_irctc_side_effect):
            # 1. At 12:39 on Thu 2026-12-03, 14304 (~12:50:30 close) is checked in T-20m lead with 0m delay (CLEAR_OPEN).
            r0 = client.get(
                "/api/crossings/modinagar-fatak-main/status",
                params={"sim_time": "2026-12-03T12:39:00+05:30", "mode": "live_api"},
                headers={"X-IRCTC-API-Key": "test-irctc-key"},
            )
            assert r0.status_code == 200
            assert r0.json()["state"] == "CLEAR_OPEN"
            assert "14304" in called_trains
            called_trains.clear()

            # 2. At 12:45:00, still CLEAR_OPEN (closes 12:50:30, 5.5m away) -> 0 new calls.
            r1 = client.get(
                "/api/crossings/modinagar-fatak-main/status",
                params={"sim_time": "2026-12-03T12:45:00+05:30", "mode": "live_api"},
                headers={"X-IRCTC-API-Key": "test-irctc-key"},
            )
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["state"] == "CLEAR_OPEN"
            initial_next_start = datetime.fromisoformat(b1["next_block"]["start"])
            initial_second_start = datetime.fromisoformat(b1["upcoming_blocks"][1]["start"])
            assert "Second next closure at 13:23" in b1["summary"]
            assert called_trains == []

            # 3. At 12:46:00 (CLEAR_OPEN -> CLOSING_SOON): API is hit once for BOTH 14304 (+15m) & 14332 (+10m)
            delay_by_train["14304"] = 15
            delay_by_train["14332"] = 10
            r2 = client.get(
                "/api/crossings/modinagar-fatak-main/status",
                params={"sim_time": "2026-12-03T12:46:00+05:30", "mode": "live_api"},
                headers={"X-IRCTC-API-Key": "test-irctc-key"},
            )
            assert r2.status_code == 200
            b2 = r2.json()
            assert called_trains == ["14304", "14332"]
            assert "closing-soon check" in b2["telemetry_source"]
            assert b2["state"] == "CLEAR_OPEN"
            updated_next_start = datetime.fromisoformat(b2["next_block"]["start"])
            updated_second_start = datetime.fromisoformat(b2["upcoming_blocks"][1]["start"])
            assert int((updated_next_start - initial_next_start).total_seconds()) == 15 * 60
            assert int((updated_second_start - initial_second_start).total_seconds()) == 10 * 60
            called_trains.clear()

            # 4. Repeating at 12:46:20 does not re-hit API.
            r3 = client.get(
                "/api/crossings/modinagar-fatak-main/status",
                params={"sim_time": "2026-12-03T12:46:20+05:30", "mode": "live_api"},
                headers={"X-IRCTC-API-Key": "test-irctc-key"},
            )
            assert r3.status_code == 200
            assert called_trains == []

        # 5. Frontend helper also triggers once on CLEAR_OPEN -> CLOSING_SOON when backend hasn't already
        corridor = main_mod.load_corridor()
        st_clear = CrossingStatusResponse(**b1)
        st_closing_soon_raw = CrossingStatusResponse(
            **{
                **b1,
                "state": "CLOSING_SOON",
                "telemetry_source": "irctc.dev direction-aware (0 new calls)",
            }
        )
        st_closing_soon_checked = CrossingStatusResponse(
            **{
                **b1,
                "state": "CLOSING_SOON",
                "telemetry_source": "irctc.dev closing-soon check -> checked 14304 (1 ok; 1 tracked)",
            }
        )

        session_state: dict = {}
        fetch_calls: list[dict] = []

        def _fake_fetch(**kwargs):
            fetch_calls.append(kwargs)
            return corridor, st_closing_soon_checked, [], None, "Direct"

        # Turn 1: CLEAR_OPEN records prior state and next_block start
        app_mod._maybe_refresh_on_clear_to_closing_soon(
            session_state=session_state,
            corridor=corridor,
            status=st_clear,
            runs=[],
            road_traffic=None,
            runtime_mode="Direct",
            mode="live_api",
            use_api=False,
            sim_time_iso=None,
            closing_soon_sec=300,
            merge_gap_sec=90,
            lookahead_hours=4,
            fetch_fn=_fake_fetch,
        )
        assert fetch_calls == []

        # Turn 2: CLOSING_SOON triggers single fetch for next_block train(s)
        _, res_status, _, _, _ = app_mod._maybe_refresh_on_clear_to_closing_soon(
            session_state=session_state,
            corridor=corridor,
            status=st_closing_soon_raw,
            runs=[],
            road_traffic=None,
            runtime_mode="Direct",
            mode="live_api",
            use_api=False,
            sim_time_iso=None,
            closing_soon_sec=300,
            merge_gap_sec=90,
            lookahead_hours=4,
            fetch_fn=_fake_fetch,
        )
        assert len(fetch_calls) == 1
        expected_force = list(
            dict.fromkeys(
                [t.train_no for t in st_closing_soon_raw.next_block.trains]
                + [t.train_no for t in st_closing_soon_raw.upcoming_blocks[1].trains]
            )
        )
        assert fetch_calls[0]["force_train_nos"] == expected_force
        assert res_status.state == CrossingState.CLOSING_SOON

        # Turn 3: subsequent rerun while still CLOSING_SOON does NOT re-fetch
        app_mod._maybe_refresh_on_clear_to_closing_soon(
            session_state=session_state,
            corridor=corridor,
            status=st_closing_soon_raw,
            runs=[],
            road_traffic=None,
            runtime_mode="Direct",
            mode="live_api",
            use_api=False,
            sim_time_iso=None,
            closing_soon_sec=300,
            merge_gap_sec=90,
            lookahead_hours=4,
            fetch_fn=_fake_fetch,
        )
        assert len(fetch_calls) == 1
    finally:
        main_mod._live_provider.persist_path = orig_persist
        main_mod._live_provider._remote_store = orig_remote
        main_mod._live_provider._trackers = orig_trackers
        main_mod._live_provider._closing_soon_refresh_keys = orig_closing_keys
        main_mod._live_provider._last_startup_scan_at = orig_scan_at
        main_mod._LAST_CROSSING_SNAPSHOT.clear()
        main_mod._LAST_CROSSING_SNAPSHOT.update(orig_snapshot)
