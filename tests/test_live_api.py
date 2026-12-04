"""Tests for dynamic direction-aware irctc.dev /api/v1/live/{trainNo} rules."""

from datetime import datetime
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.config import IST
from backend.data_loader import get_primary_crossing
from backend.engine.state_machine import evaluate_crossing_state
from backend.main import app
from backend.models import CrossingState, Direction
from backend.telemetry.live_api import (
    LiveApiTelemetryProvider,
    _coerce_int,
    _compute_yet_to_start_delay,
    _extract_train_delay_and_route,
)


def _mock_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    return resp


def test_irctc_dev_missing_key_returns_stale_fallback() -> None:
    provider = LiveApiTelemetryProvider(api_key="")
    now = datetime(2026, 12, 3, 9, 18, tzinfo=IST)
    runs, src, age = provider.get_corridor_trains(now=now, api_key="")
    assert age == 999
    assert "not set" in src
    assert len(runs) > 0
    status = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
    assert status.state == CrossingState.UNKNOWN


def test_zero_calls_outside_direction_lead_windows() -> None:
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    # At 04:50 IST no train is within 20m/15m lead before ETA
    now = datetime(2026, 12, 3, 4, 50, tzinfo=IST)
    with patch("backend.telemetry.live_api.requests.get") as mock_get:
        _, _, age = provider.get_corridor_trains(now=now)
        assert mock_get.call_count == 0
        assert age == 0


def test_southbound_15m_lead_with_final_6m_check_and_stop() -> None:
    """Rule 3: Southbound halting 14662 (ETA ~09:17:30) triggers at T-15m (09:03),
    waits when on-time (<3m diff), runs one final check at T-6m (09:12), then stops calling."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123", api_delay_lag_min=0)
    called_trains: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_trains.append(t_no)
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 09:00 -> >15m before 14662 (09:17:30) -> 0 calls for 14662
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 0, tzinfo=IST))
        assert "14662" not in called_trains

        # 09:03 -> within 15m lead for 14662 -> Check 1 fires (delay=0 < 3m -> locked until T-6m)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 3, tzinfo=IST))
        assert called_trains.count("14662") == 1

        # 09:08 -> waiting for T-6m -> still only 1 call
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 8, tzinfo=IST))
        assert called_trains.count("14662") == 1

        # 09:12 -> T-6m final confirmation check fires (Call #2)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 12, tzinfo=IST))
        assert called_trains.count("14662") == 2

        # 09:15 & 09:20 -> stopped hitting API for 14662 forever after
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 15, tzinfo=IST))
        runs, src, age = provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 20, tzinfo=IST))
        assert called_trains.count("14662") == 2

        # At 09:20 (shortly after 14662 closes ~09:18:40) fatak should be OPENED_RECENTLY
        status = evaluate_crossing_state(get_primary_crossing(), runs, datetime(2026, 12, 3, 9, 20, tzinfo=IST), src, age)
        assert status.state == CrossingState.OPENED_RECENTLY


def test_nonstop_20m_lead_delayed_rechecks_at_updated_eta_minus_20m() -> None:
    """Rule 1: Non-stopping Shatabdi 12017 (scheduled pass ~07:47) delayed +25m -> 08:12:
    Check 1 at 07:28 (+25m) -> waits until 07:53 (08:12 - 20m) -> Check 2 (+26m, diff=1m<3m) ->
    final check at 08:08 (T-6m) -> stops calling, and remembers +26m delay through closure & OPENED_RECENTLY."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123", api_delay_lag_min=0)
    delay_by_call = [25, 26, 26]
    calls_12017: list[datetime] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "12017":
            d = delay_by_call[min(len(calls_12017), len(delay_by_call) - 1)]
            calls_12017.append(datetime.now())
            return _mock_response({"success": True, "data": {"trainNo": "12017", "delay": {"currentDelayMin": d}}})
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 07:28 (20m before ~07:47) -> Call #1 returns +25m -> new ETA ~08:12
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 28, tzinfo=IST))
        assert len(calls_12017) == 1

        # 07:45 -> before updated_ETA - 20m (07:52) -> 0 new calls
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 45, tzinfo=IST))
        assert len(calls_12017) == 1

        # 07:53 -> updated_ETA - 20m reached -> Call #2 returns +26m (diff=1m < 3m -> stable!)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 53, tzinfo=IST))
        assert len(calls_12017) == 2

        # 08:08 -> T-6m final check fires (Call #3)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 8, tzinfo=IST))
        assert len(calls_12017) == 3

        # 08:13 -> 0 new calls, and +26m delay still keeps gate CLOSED right now!
        t_closed = datetime(2026, 12, 3, 8, 13, tzinfo=IST)
        runs, src, age = provider.get_corridor_trains(now=t_closed)
        assert len(calls_12017) == 3
        st_closed = evaluate_crossing_state(get_primary_crossing(), runs, t_closed, src, age)
        assert st_closed.state == CrossingState.CLOSED

        # 08:16 -> gate cleared (~08:14) -> OPENED_RECENTLY
        t_recent = datetime(2026, 12, 3, 8, 16, tzinfo=IST)
        runs_r, src_r, age_r = provider.get_corridor_trains(now=t_recent)
        assert len(calls_12017) == 3
        st_recent = evaluate_crossing_state(get_primary_crossing(), runs_r, t_recent, src_r, age_r)
        assert st_recent.state == CrossingState.OPENED_RECENTLY


def test_fastapi_forwards_irctc_header() -> None:
    client = TestClient(app)

    def _side_effect(url: str, **kwargs):
        assert kwargs["headers"]["x-api-key"] == "header-key-xyz"
        assert "/api/v1/live/" in url
        t_no = url.rsplit("/", 1)[-1]
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        resp = client.get(
            "/api/crossings/modinagar-fatak-main/status",
            params={"sim_time": "2026-12-03T09:18:00+05:30", "mode": "live_api"},
            headers={"X-IRCTC-API-Key": "header-key-xyz"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == "CLOSED"
        assert "irctc.dev" in body["telemetry_source"]


def test_force_refresh_checks_single_closest_train_only() -> None:
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    called_urls: list[str] = []

    def _side_effect(url: str, **kwargs):
        called_urls.append(url)
        t_no = url.rsplit("/", 1)[-1]
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 5}}})

    # At 11:27 IST on Thu Dec 3, closest upcoming train is 14682 (11:39 MDNR)
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        runs, src, age = provider.get_corridor_trains(
            now=datetime(2026, 12, 3, 11, 27, tzinfo=IST),
            force_refresh=True,
        )
        assert len(called_urls) == 1
        assert called_urls[0].endswith("/14682")
        assert age == 0
        assert "14682" in src
        t14682 = next(r for r in runs if r.train_no == "14682")
        assert t14682.delay_min == 11  # 5 min API delay + 6 min API update lag offset


def test_no_live_data_404_does_not_mark_feed_unknown() -> None:
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    calls: list[str] = []

    def _side_effect(url: str, **kwargs):
        calls.append(url)
        return _mock_response(
            {"success": False, "code": "NO_LIVE_DATA", "error": "No live running data available."},
            status_code=404,
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        now = datetime(2026, 12, 4, 11, 42, tzinfo=IST)
        runs, src, age = provider.get_corridor_trains(now=now, force_refresh=True)
        assert len(calls) == 1
        first_url = calls[0]
        assert age == 0
        assert "no live run" in src
        status = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
        assert status.state != CrossingState.UNKNOWN

        # Subsequent normal check must NOT retry the NO_LIVE_DATA train
        provider.get_corridor_trains(now=now)
        assert first_url not in calls[1:]
        count_after_second = len(calls)

        # Third call at same timestamp makes 0 new calls (all NO_LIVE_DATA trains are skipped)
        provider.get_corridor_trains(now=now)
        assert len(calls) == count_after_second


def test_origin_date_query_param_uses_journey_day() -> None:
    """Day 2 / Day 3 trains pass origin start date (?date=YYYY-MM-DD) to /api/v1/live/{trainNo}."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    seen_params: list[tuple[str, str | None]] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        date_param = (kwargs.get("params") or {}).get("date")
        seen_params.append((t_no, date_param))
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 18477 (Day 3 at MDNR ~14:34) on Fri 2026-12-04 -> origin date must be 2026-12-02
        provider.get_corridor_trains(now=datetime(2026, 12, 4, 14, 30, tzinfo=IST), force_refresh=True)
        assert ("18477", "2026-12-02") in seen_params

        # 19565 (Day 2 at MDNR ~11:40, runs Sat at MDNR after Fri origin):
        # On Fri 2026-12-04 -> NOT scheduled at MDNR; on Sat 2026-12-05 -> origin date 2026-12-04
        seen_params.clear()
        provider.get_corridor_trains(now=datetime(2026, 12, 5, 11, 25, tzinfo=IST))
        assert ("19565", "2026-12-04") in seen_params


def test_startup_2h_scan_includes_very_late_train_in_breakdown_and_corridor() -> None:
    """On first open/reload (startup_scan=True), trains with scheduled ETA in [now - 2h, now]
    are checked; if live ETA > now, the late train appears in closure breakdown & active corridor."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    now = datetime(2026, 12, 4, 12, 45, tzinfo=IST)  # Fri: 14309 (~10:50) is 1h55m prior
    called_trains: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_trains.append(t_no)
        # 14309 scheduled ~10:50 at MDNR, running +160m late -> new ETA ~13:30 (T-20m = 13:10)
        delay = 160 if t_no == "14309" else 0
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": delay}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        runs, src, age = provider.get_corridor_trains(now=now, startup_scan=True)
        assert "14309" in called_trains
        assert "startup 2h scan" in src

        # Appears in Active Corridor Trains (ON_CORRIDOR or APPROACHING)
        active_14309 = next((r for r in runs if r.train_no == "14309"), None)
        assert active_14309 is not None
        assert active_14309.delay_min == 160  # Non-stop train: 160m API delay + 0m API update lag offset
        assert active_14309.corridor_status in ("ON_CORRIDOR", "APPROACHING")

        # Appears in Per-Train Closure Breakdown (upcoming_blocks / active_block)
        status = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
        all_trains = [
            tr.train_no
            for blk in ([status.active_block] if status.active_block else []) + status.upcoming_blocks
            for tr in blk.trains
        ]
        assert "14309" in all_trains

        # Subsequent normal call (startup_scan=False) must still retain 14309 (+160m)
        runs2, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 4, 12, 47, tzinfo=IST))
        assert any(r.train_no == "14309" and r.delay_min == 160 for r in runs2)

        # Reloading (startup_scan=True again) must NOT re-query already-checked 14309 before T-20m (13:10)
        called_trains.clear()
        provider.get_corridor_trains(now=datetime(2026, 12, 4, 12, 50, tzinfo=IST), startup_scan=True)
        assert "14309" not in called_trains


def test_coerce_int_and_direction_delay_extraction() -> None:
    assert _coerce_int("1 hr 15 min") == 75
    assert _coerce_int("20 min (est 25)") == 20
    assert _coerce_int("-3") == 0
    assert _coerce_int("+33 min") == 33

    # Northbound non-stop: downstream MTC=0 must NOT override train-level currentDelayMin=25
    payload = {
        "data": {
            "trainNo": "12017",
            "delay": {"currentDelayMin": 25},
            "route": [
                {"stationCode": "GZB", "delayMin": 25},
                {"stationCode": "MTC", "delayMin": 0},
            ],
        }
    }
    delay, _, passed_mdnr, reached_downstream = _extract_train_delay_and_route(payload, direction=Direction.NORTH)
    assert delay == 25
    assert passed_mdnr is False
    assert reached_downstream is False


def test_refresh_now_near_scheduled_eta_does_not_lock_out_late_train() -> None:
    """Clicking Refresh Now at T-4m when train turns out to be +30m late must NOT mark final_check_done."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    calls: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        calls.append(t_no)
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 30}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 11:35 -> 14682 scheduled 11:39; Refresh Now learns it's +30m late (new ETA ~12:08:30)
        provider.get_corridor_trains(now=datetime(2026, 12, 4, 11, 35, tzinfo=IST), force_refresh=True)
        assert calls.count("14682") == 1

        # At 12:03 (T-6m of new ETA 12:08:30), final check for 14682 MUST still fire!
        provider.get_corridor_trains(now=datetime(2026, 12, 4, 12, 3, tzinfo=IST))
        assert calls.count("14682") == 2


def test_date_scoped_delay_and_persistence(tmp_path) -> None:
    cache_file = tmp_path / "tracker_cache.json"
    p1 = LiveApiTelemetryProvider(api_key="test-key-123", persist_path=cache_file)

    with patch(
        "backend.telemetry.live_api.requests.get",
        return_value=_mock_response({"success": True, "data": {"trainNo": "18237", "delay": {"currentDelayMin": 90}}}),
    ):
        # 18237 (21:15) on 2026-12-03 gets +90m delay + 6m API lag offset -> 96m
        runs, _, _ = p1.get_corridor_trains(now=datetime(2026, 12, 3, 21, 0, tzinfo=IST))
        r_dec3 = next(r for r in runs if r.train_no == "18237" and r.service_date == "2026-12-03")
        assert r_dec3.delay_min == 96

    # New provider instance loads persisted state and keeps +96m delay for 2026-12-03 with 0 HTTP calls,
    # while 2026-12-04's 18237 remains at 0m delay!
    p2 = LiveApiTelemetryProvider(api_key="test-key-123", persist_path=cache_file)
    with patch(
        "backend.telemetry.live_api.requests.get",
        return_value=_mock_response({"success": True, "data": {"trainNo": "12018", "delay": {"currentDelayMin": 0}}}),
    ) as mock_get:
        runs2, _, _ = p2.get_corridor_trains(now=datetime(2026, 12, 3, 22, 10, tzinfo=IST))
        called_urls = [c.args[0] for c in mock_get.call_args_list]
        assert all(not u.endswith("/18237") for u in called_urls)
        r_dec3_loaded = next(r for r in runs2 if r.train_no == "18237" and r.service_date == "2026-12-03")
        assert r_dec3_loaded.delay_min == 96

        runs_next_day, _, _ = p2.get_corridor_trains(now=datetime(2026, 12, 4, 20, 30, tzinfo=IST))
        r_dec4 = next(r for r in runs_next_day if r.train_no == "18237" and r.service_date == "2026-12-04")
        assert r_dec4.delay_min == 0


def test_downstream_station_and_passed_mdnr_prevents_false_recently_opened() -> None:
    """14332 scenario: scheduled MDNR 13:32, actually passed MDNR ~23m late (13:55) and reached MUD by 14:06
    with currentDelayMin=32. Both MDNR passed stop and currentStation=MUD must yield CLEAR_OPEN at 14:06."""
    now = datetime(2026, 12, 4, 14, 6, tzinfo=IST)

    # Case A: MDNR route stop explicitly has status='passed' and delayMin=23 while currentDelayMin=32
    p1 = LiveApiTelemetryProvider(api_key="test-key-123")
    payload_mdnr_passed = {
        "success": True,
        "data": {
            "trainNo": "14332",
            "currentStation": {"stationCode": "MUD", "locationStatus": "arrived at"},
            "delay": {"currentDelayMin": 32},
            "route": [
                {"stationCode": "MDNR", "delayMin": 23, "status": "passed"},
                {"stationCode": "MUD", "delayMin": 32, "status": "current"},
            ],
        },
    }
    with patch("backend.telemetry.live_api.requests.get", return_value=_mock_response(payload_mdnr_passed)):
        runs1, src1, age1 = p1.get_corridor_trains(now=now, startup_scan=True)
        st1 = evaluate_crossing_state(get_primary_crossing(), runs1, now, src1, age1)
        assert st1.state == CrossingState.CLEAR_OPEN

    # Case B: No per-stop delay at MDNR, only currentDelayMin=32 and currentStation='MUD'
    p2 = LiveApiTelemetryProvider(api_key="test-key-123")
    payload_mud_only = {
        "success": True,
        "data": {
            "trainNo": "14332",
            "currentStation": {"stationCode": "MUD", "locationStatus": "at"},
            "delay": {"currentDelayMin": 32},
            "route": [],
        },
    }
    with patch("backend.telemetry.live_api.requests.get", return_value=_mock_response(payload_mud_only)) as mock_get:
        runs2, src2, age2 = p2.get_corridor_trains(now=now, startup_scan=True)
        st2 = evaluate_crossing_state(get_primary_crossing(), runs2, now, src2, age2)
        assert st2.state == CrossingState.CLEAR_OPEN

        # Already passed MDNR -> must not re-poll 14332 again
        calls_before = mock_get.call_count
        p2.get_corridor_trains(now=datetime(2026, 12, 4, 14, 10, tzinfo=IST))
        assert mock_get.call_count == calls_before


def test_upstream_only_fallback_ignores_downstream_stations() -> None:
    # Southbound train (coming from MTC/MUZ): downstream MUD delay must NEVER be used
    south_payload = {
        "data": {
            "trainNo": "14332",
            "route": [
                {"stationCode": "MTC", "delayMin": 12, "status": "passed"},
                {"stationCode": "MUD", "delayMin": 45, "status": "upcoming"},
            ],
        }
    }
    delay_s, _, _, _ = _extract_train_delay_and_route(south_payload, direction=Direction.SOUTH)
    assert delay_s == 12

    # Northbound train (coming from GZB/MUD): downstream MUZ/MTC delay must NEVER be used
    north_payload = {
        "data": {
            "trainNo": "14521",
            "route": [
                {"stationCode": "GZB", "delayMin": 10, "status": "passed"},
                {"stationCode": "MUZ", "delayMin": 40, "status": "upcoming"},
            ],
        }
    }
    delay_n, _, _, _ = _extract_train_delay_and_route(north_payload, direction=Direction.NORTH)
    assert delay_n == 10


def test_yet_to_start_origin_delay_helper_cases() -> None:
    now = datetime(2026, 12, 4, 14, 37, tzinfo=IST)

    overdue_payload = {
        "data": {
            "trainNo": "14521",
            "status": "Yet to start",
            "delay": {"currentDelayMin": 0},
            "route": [
                {"stationCode": "DLI", "departs": "13:10", "status": "upcoming"},
                {"stationCode": "GZB", "arrives": "13:55", "status": "upcoming"},
                {"stationCode": "MDNR", "arrives": "14:21", "status": "upcoming"},
            ],
        }
    }
    assert _compute_yet_to_start_delay(overdue_payload, "2026-12-04", now) == 87

    future_payload = {
        "data": {
            "trainNo": "14521",
            "status": "Yet to start",
            "route": [{"stationCode": "DLI", "departs": "15:00", "status": "upcoming"}],
        }
    }
    assert _compute_yet_to_start_delay(future_payload, "2026-12-04", now) == 0

    started_payload = {
        "data": {
            "trainNo": "14521",
            "route": [
                {"stationCode": "DLI", "departs": "13:10", "status": "passed", "delayMin": 5},
                {"stationCode": "GZB", "arrives": "13:55", "status": "upcoming"},
            ],
        }
    }
    assert _compute_yet_to_start_delay(started_payload, "2026-12-04", now) is None


def test_yet_to_start_overrides_api_and_adds_to_breakdown(tmp_path) -> None:
    now = datetime(2026, 12, 4, 14, 37, tzinfo=IST)

    def _fake_get(url: str, headers: dict, params: dict, timeout: int):
        if "/14521" in url:
            return _mock_response(
                {
                    "data": {
                        "trainNo": "14521",
                        "delay": {"currentDelayMin": 0},
                        "currentStation": {"stationCode": "DLI", "locationStatus": "Yet to start"},
                        "route": [
                            {"stationCode": "DLI", "scheduledDeparture": "13:10", "status": "upcoming"},
                            {"stationCode": "GZB", "arrives": "13:55", "status": "upcoming"},
                            {"stationCode": "MDNR", "arrives": "14:21", "status": "upcoming"},
                        ],
                    }
                }
            )
        return _mock_response({"data": {"delay": {"currentDelayMin": 0}, "route": []}})

    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "cache.json")
    with patch("backend.telemetry.live_api.requests.get", side_effect=_fake_get):
        runs, src, age = provider.get_corridor_trains(now=now, startup_scan=True)

    run_14521 = next((r for r in runs if r.train_no == "14521"), None)
    assert run_14521 is not None
    assert run_14521.delay_min == 87

    status = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
    breakdown_trains = [
        t
        for blk in status.upcoming_blocks
        for t in blk.trains
        if t.train_no == "14521"
    ]
    assert len(breakdown_trains) == 1
    assert breakdown_trains[0].delay_min == 87


def test_real_irctc_dev_64559_yet_to_start_stops_and_empty_stops_fallback(tmp_path) -> None:
    now = datetime(2026, 12, 4, 14, 46, 25, tzinfo=IST)

    # Case 1: real irctc.dev payload using `stops` + top-level `locationStatus: "yet to start"` + `arrives`
    def _fake_with_stops(url: str, headers: dict, params: dict, timeout: int):
        if "/64559" in url:
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "64559",
                        "trainName": "Delhi - Saharanpur Memu",
                        "currentLocation": "Old Delhi",
                        "locationStatus": "yet to start",
                        "currentDelayMin": None,
                        "currentDelayStr": None,
                        "lastUpdated": "04 Dec 2026 14:33",
                        "stops": [
                            {"stationName": "Old Delhi", "day": 1, "arrives": "13:55", "status": "upcoming"},
                            {"stationName": "Ghaziabad Junction", "day": 1, "arrives": "14:30", "status": "upcoming"},
                            {"stationName": "Modinagar", "day": 1, "arrives": "14:59", "status": "upcoming"},
                        ],
                    },
                }
            )
        return _mock_response({"success": True, "data": {"delay": {"currentDelayMin": 0}, "stops": []}})

    p1 = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "c1.json")
    with patch("backend.telemetry.live_api.requests.get", side_effect=_fake_with_stops):
        runs, src, age = p1.get_corridor_trains(now=now)

    r64559 = next(r for r in runs if r.train_no == "64559")
    assert r64559.delay_min == 51  # 14:46:25 - 13:55 = 51 min overdue
    st1 = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
    b64559 = next(t for blk in st1.upcoming_blocks for t in blk.trains if t.train_no == "64559")
    assert b64559.delay_min == 51
    assert st1.upcoming_blocks[0].start.strftime("%H:%M") != "14:55"
    assert "64559" not in {t.train_no for t in st1.upcoming_blocks[0].trains}

    # Case 2: even if `stops` is missing/empty in a minimal response, Day-1 GZB fallback prevents 14:55
    def _fake_without_stops(url: str, headers: dict, params: dict, timeout: int):
        if "/64559" in url:
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "64559",
                        "trainName": "Delhi - Saharanpur Memu",
                        "currentLocation": "Old Delhi",
                        "locationStatus": "yet to start",
                        "currentDelayMin": None,
                        "currentDelayStr": None,
                        "lastUpdated": "04 Dec 2026 14:33",
                    },
                }
            )
        return _mock_response({"success": True, "data": {"currentDelayMin": 0, "stops": []}})

    p2 = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "c2.json")
    with patch("backend.telemetry.live_api.requests.get", side_effect=_fake_without_stops):
        runs2, src2, age2 = p2.get_corridor_trains(now=now)

    r2 = next(r for r in runs2 if r.train_no == "64559")
    assert r2.delay_min == 16  # 14:46:25 - 14:30 (GZB) = 16 min
    st2 = evaluate_crossing_state(get_primary_crossing(), runs2, now, src2, age2)
    assert any(t.train_no == "64559" and t.delay_min == 16 for blk in st2.upcoming_blocks for t in blk.trains)


def test_force_refresh_skips_finished_train_and_picks_next_upcoming() -> None:
    provider = LiveApiTelemetryProvider(api_key="test-key")
    # At 14:46 on Fri: 64559 (~14:59) is upcoming; suppose an earlier train 18477 (~14:34) passed MDNR
    calls: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        calls.append(t_no)
        if t_no == "18477":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "18477",
                        "delay": {"currentDelayMin": 0},
                        "stops": [{"stationName": "Modinagar", "delayMin": 0, "status": "passed"}],
                    },
                }
            )
        return _mock_response({"success": True, "data": {"trainNumber": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # Startup check at 14:46 marks 18477 as final_check_done=True (passed MDNR)
        provider.get_corridor_trains(now=datetime(2026, 12, 4, 14, 46, tzinfo=IST), startup_scan=True)
        calls.clear()
        # Next Refresh Now must NOT re-check finished 18477
        provider.get_corridor_trains(now=datetime(2026, 12, 4, 14, 46, 30, tzinfo=IST), force_refresh=True)
        assert len(calls) == 1
        assert calls[0] != "18477"


def test_cancelled_and_not_running_trains_removed_from_breakdown() -> None:
    provider = LiveApiTelemetryProvider(api_key="test-key")
    now = datetime(2026, 12, 4, 14, 46, tzinfo=IST)

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "64559":
            return _mock_response(
                {"success": False, "code": "TRAIN_NOT_RUNNING", "error": "Train cancelled"},
                status_code=404,
            )
        return _mock_response({"success": True, "data": {"trainNumber": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        runs, src, age = provider.get_corridor_trains(now=now, force_refresh=True)
        assert age == 0
        assert all(r.train_no != "64559" for r in runs)
        st = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
        assert st.state != CrossingState.UNKNOWN
        assert all(
            t.train_no != "64559"
            for blk in ([st.active_block] if st.active_block else []) + st.upcoming_blocks
            for t in blk.trains
        )


def test_startup_scan_cooldown_and_rate_limit_backoff() -> None:
    # 1. Successful startup_scan cools down duplicate scans within 120s
    p1 = LiveApiTelemetryProvider(api_key="test-key")
    now = datetime(2026, 12, 4, 12, 45, tzinfo=IST)
    calls1: list[str] = []

    def _ok_side_effect(url: str, **kwargs):
        calls1.append(url)
        return _mock_response({"success": True, "data": {"delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_ok_side_effect):
        p1.get_corridor_trains(now=now, startup_scan=True)
        count_first = len(calls1)
        assert count_first >= 1
        # Simulate new tab / F5 reload 15s later -> startup_scan cooldown prevents re-burst
        p1.get_corridor_trains(now=datetime(2026, 12, 4, 12, 45, 15, tzinfo=IST), startup_scan=True)
        assert len(calls1) == count_first

    # 2. HTTP 429 triggers error cooldown so failed trains are not immediately retried
    p2 = LiveApiTelemetryProvider(api_key="test-key")
    calls2: list[str] = []

    def _rate_limit_effect(url: str, **kwargs):
        calls2.append(url)
        resp = _mock_response({"success": False, "error": "rate limit"}, status_code=429)
        resp.text = "rate limit"
        return resp

    with patch("backend.telemetry.live_api.requests.get", side_effect=_rate_limit_effect):
        _, src2, age2 = p2.get_corridor_trains(now=now, startup_scan=True)
        assert age2 == 999
        assert "429" in src2
        count_after_429 = len(calls2)
        assert count_after_429 >= 1
        # Reload 10s later -> backed off (0 extra calls during cooldown)
        p2.get_corridor_trains(now=datetime(2026, 12, 4, 12, 45, 10, tzinfo=IST), startup_scan=True)
        assert len(calls2) == count_after_429


def test_api_delay_lag_applies_only_to_approaching_trains(tmp_path) -> None:
    """Default +6m API lag shifts approaching live trains later, while skipping
    yet-to-start and already-passed MDNR trains."""
    now = datetime(2026, 12, 4, 14, 46, 25, tzinfo=IST)

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "18477":
            # Already passed MDNR -> stays at exact MDNR delay (10m), NO +6m lag
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "18477",
                        "delay": {"currentDelayMin": 10},
                        "stops": [{"stationName": "Modinagar", "delayMin": 10, "status": "passed"}],
                    },
                }
            )
        if t_no == "64559":
            # Yet to start -> uses exact overdue (51m), NO extra +6m
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "64559",
                        "locationStatus": "yet to start",
                        "currentDelayMin": None,
                        "stops": [{"stationName": "Old Delhi", "day": 1, "arrives": "13:55", "status": "upcoming"}],
                    },
                }
            )
        # Approaching moving train (14682 is SOUTH: MTC -> MUZ -> MDNR)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "trainNumber": t_no,
                    "locationStatus": "departed from",
                    "currentDelayMin": 10,
                    "stops": [{"stationName": "Meerut City Junction", "delayMin": 10, "status": "passed"}],
                },
            }
        )

    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "lag.json")
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 1) Approaching halting train (14682) gets 10 + 6 = 16m delay
        runs_app, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 11, 27, tzinfo=IST), force_refresh=True)
        r_14682 = next(r for r in runs_app if r.train_no == "14682")
        assert r_14682.delay_min == 16

        # 2) Approaching non-stop SOUTH train (12018 Shatabdi ~21:41) gets 10 + 0 = 10m delay
        runs_ns, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 21, 25, tzinfo=IST))
        r_12018 = next(r for r in runs_ns if r.train_no == "12018")
        assert r_12018.has_live_anchor is True
        assert r_12018.delay_min == 10

        # 3) Startup scan at 14:46:25 checks 18477 (passed MDNR -> 10m) & 64559 (yet to start -> 51m)
        runs_2, _, _ = provider.get_corridor_trains(now=now, startup_scan=True)
        r_18477 = next(r for r in runs_2 if r.train_no == "18477")
        r_64559 = next(r for r in runs_2 if r.train_no == "64559")
        assert r_18477.delay_min == 10
        assert r_64559.delay_min == 51


def test_single_failed_poll_preserves_existing_live_trains_without_unknown(tmp_path) -> None:
    """When live trains are already tracked, a later timeout on another train must NOT flip state to UNKNOWN."""
    from datetime import timedelta

    # At 11:27 on Thu, 14682 (~11:36) is tracked live, while 12056 / another train can fail later
    now_ok = datetime(2026, 12, 3, 11, 27, tzinfo=IST)
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "partial.json")

    ok_resp = _mock_response(
        {
            "success": True,
            "data": {
                "trainNumber": "14682",
                "locationStatus": "departed from",
                "currentDelayMin": 5,
                "stops": [{"stationName": "Meerut City Junction", "delayMin": 5, "status": "passed"}],
            },
        }
    )
    with patch("backend.telemetry.live_api.requests.get", return_value=ok_resp):
        runs1, _, age1 = provider.get_corridor_trains(now=now_ok, force_refresh=True)
    assert age1 == 0
    assert any(r.train_no == "14682" and r.has_live_anchor for r in runs1)

    # Next check fails (network timeout) while 14682 is still tracked live -> age stays 0 (not 999/UNKNOWN)
    with patch("backend.telemetry.live_api.requests.get", side_effect=RuntimeError("timeout")):
        runs2, src2, age2 = provider.get_corridor_trains(
            now=now_ok + timedelta(minutes=2),
            force_refresh=True,
        )
    assert age2 == 0
    assert "partial" in src2
    st = evaluate_crossing_state(get_primary_crossing(), runs2, now_ok + timedelta(minutes=2), src2, age2)
    assert st.state.value != "UNKNOWN"
    assert st.countdown_sec is not None
