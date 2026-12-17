"""Tests for dynamic direction-aware irctc.dev /api/v1/live/{trainNo} rules."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.config import IST
from backend.data_loader import get_primary_crossing
from backend.engine.eta import compute_closure_window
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


def test_southbound_20m_lead_with_final_11m_check_and_stop() -> None:
    """Rule 3 + Option 2: Southbound halting 14662 (ETA ~09:17:30) triggers at T-20m (08:58),
    runs pre-closure check at T-11m (09:07), waits silently until T-5m (09:12:30) for 1 MUZ/MUD
    confirmation check (at 09:15), then stops calling."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123", api_delay_lag_min=0)
    called_trains: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_trains.append(t_no)
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 08:55 -> >20m before 14662 (09:17:30) -> 0 calls for 14662
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 55, tzinfo=IST))
        assert "14662" not in called_trains

        # 08:58 -> within 20m lead for 14662 -> Check 1 fires (delay=0 <= 3m -> locked until T-11m)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 58, tzinfo=IST))
        assert called_trains.count("14662") == 1

        # 09:05 -> waiting for T-11m (09:06:30) -> still only 1 call
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 5, tzinfo=IST))
        assert called_trains.count("14662") == 1

        # 09:07 -> T-11m final confirmation check fires (Call #2, before T-8m gate close!)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 7, tzinfo=IST))
        assert called_trains.count("14662") == 2

        # 09:12 (T - 5.5m, before T-5m flanking window 09:12:30) -> still 2 calls
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 12, tzinfo=IST))
        assert called_trains.count("14662") == 2

        # 09:15 (within T-5m flanking confirmation window) -> Call #3 fires and locks
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 15, tzinfo=IST))
        assert called_trains.count("14662") == 3

        # 09:20 -> stopped hitting API for 14662 forever after
        runs, src, age = provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 20, tzinfo=IST))
        assert called_trains.count("14662") == 3

        # At 09:20 (shortly after 14662 closes ~09:18:40) fatak should be OPENED_RECENTLY
        status = evaluate_crossing_state(get_primary_crossing(), runs, datetime(2026, 12, 3, 9, 20, tzinfo=IST), src, age)
        assert status.state == CrossingState.OPENED_RECENTLY


def test_nonstop_20m_lead_delayed_rechecks_at_updated_eta_minus_20m() -> None:
    """Rule 1 + Option 2: Non-stopping Shatabdi 12017 (scheduled pass ~07:47) delayed +25m -> 08:12:
    Check 1 at 07:28 (+25m) -> rechecks at 07:40 (sched-10m) -> rechecks at 07:53 (updated_ETA - 20m, +26m)
    -> T-11m pre-closure check at 08:03 -> 1 T-5m flanking confirmation check at 08:13 -> stops."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123", api_delay_lag_min=0)
    delay_by_call = [25, 25, 26, 26]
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

        # 07:35 -> before scheduled_ETA - 10m (07:37) and before updated_ETA - 20m -> 0 new calls
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 35, tzinfo=IST))
        assert len(calls_12017) == 1

        # 07:40 -> scheduled_ETA - 10m reached (late train delay>3m) -> Call #2 fires to check catch-up
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 40, tzinfo=IST))
        assert len(calls_12017) == 2

        # 07:45 -> already checked past scheduled_ETA - 10m, before updated_ETA - 20m (07:52) -> 0 new calls
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 45, tzinfo=IST))
        assert len(calls_12017) == 2

        # 07:53 -> updated_ETA - 20m reached -> Call #3 returns +26m
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 53, tzinfo=IST))
        assert len(calls_12017) == 3

        # 08:03 -> T-11m final check fires (Call #4, 08:13:13 - 11m = 08:02:13)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 3, tzinfo=IST))
        assert len(calls_12017) == 4

        # 08:13 -> within T-5m flanking window -> Call #5 confirmation fires and locks, keeping gate CLOSED right now!
        t_closed = datetime(2026, 12, 3, 8, 13, tzinfo=IST)
        runs, src, age = provider.get_corridor_trains(now=t_closed)
        assert len(calls_12017) == 5
        st_closed = evaluate_crossing_state(get_primary_crossing(), runs, t_closed, src, age)
        assert st_closed.state == CrossingState.CLOSED

        # 08:16 -> final_check_done=True -> 0 new calls, gate cleared (~08:14) -> OPENED_RECENTLY
        t_recent = datetime(2026, 12, 3, 8, 16, tzinfo=IST)
        runs_r, src_r, age_r = provider.get_corridor_trains(now=t_recent)
        assert len(calls_12017) == 5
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


def test_force_refresh_checks_closest_and_all_due_trains() -> None:
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    called_urls: list[str] = []

    def _side_effect(url: str, **kwargs):
        called_urls.append(url)
        t_no = url.rsplit("/", 1)[-1]
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 5}}})

    # At 11:27 IST on Thu Dec 3, closest upcoming train is 14682 (11:39 MDNR),
    # and all other trains due in their lead/cold-start window are also checked.
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        runs, src, age = provider.get_corridor_trains(
            now=datetime(2026, 12, 3, 11, 27, tzinfo=IST),
            force_refresh=True,
        )
        assert any(u.endswith("/14682") for u in called_urls)
        assert {"14682", "14522", "20411", "14309"}.issubset(
            {u.rsplit("/", 1)[-1] for u in called_urls}
        )
        assert age == 0
        assert "14682" in src
        t14682 = next(r for r in runs if r.train_no == "14682")
        assert t14682.delay_min == 5  # Zero default API update lag offset

        # When no trains are in a lead window (e.g. 04:50), Refresh Now checks only the 1 closest upcoming train.
        called_urls.clear()
        _, src_single, _ = provider.get_corridor_trains(
            now=datetime(2026, 12, 3, 4, 50, tzinfo=IST),
            force_refresh=True,
        )
        assert len(called_urls) == 1
        assert "(1 call)" in src_single


def test_morning_cluster_checks_all_trains_in_20m_lead_on_open_and_refresh(tmp_path) -> None:
    """At 10:24 on Thu, 18478 (10:22), 14522 (10:33), and 20411 (10:39) are all within 20m of ETA.
    Both initial open (even during 60m startup cooldown) and Refresh Now must check all of them.
    """
    t_open = datetime(2026, 12, 17, 10, 24, tzinfo=IST)
    p1 = LiveApiTelemetryProvider(api_key="test-key-123", persist_path=tmp_path / "open.json")
    # Simulate an earlier startup scan 30m ago (inside 60m cooldown)
    p1._last_startup_scan_at = t_open - timedelta(minutes=30)
    called_open: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_open.append(t_no)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "trainNo": t_no,
                    "lastUpdated": "17 Dec 2026 10:22",
                    "delay": {"currentDelayMin": 25},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 1. initial_open pattern from frontend: force_refresh=False, startup_scan=True
        runs, _, _ = p1.get_corridor_trains(now=t_open, force_refresh=False, startup_scan=True)
        for train_no in ("18478", "14522", "20411"):
            assert train_no in called_open
            r = next(run for run in runs if run.train_no == train_no)
            assert r.delay_min == 25
            assert r.ntes_last_updated is not None

    # 2. Refresh Now pattern: force_refresh=True also checks all due trains in the 20m window
    p2 = LiveApiTelemetryProvider(api_key="test-key-123", persist_path=tmp_path / "refresh.json")
    called_open.clear()
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        runs2, _, _ = p2.get_corridor_trains(now=t_open, force_refresh=True, startup_scan=False)
        for train_no in ("18478", "14522", "20411"):
            assert train_no in called_open
            r = next(run for run in runs2 if run.train_no == train_no)
            assert r.delay_min == 25
            assert r.ntes_last_updated is not None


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
        assert len(calls) >= 1
        checked_urls = set(calls)
        assert age == 0
        assert "no live run" in src
        status = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
        assert status.state != CrossingState.UNKNOWN

        # Subsequent normal check must NOT retry any NO_LIVE_DATA train
        provider.get_corridor_trains(now=now)
        assert not (checked_urls & set(calls[len(checked_urls):]))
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
        # 18237 (21:15) on 2026-12-03 gets exact +90m delay (0m API lag offset)
        runs, _, _ = p1.get_corridor_trains(now=datetime(2026, 12, 3, 21, 0, tzinfo=IST))
        r_dec3 = next(r for r in runs if r.train_no == "18237" and r.service_date == "2026-12-03")
        assert r_dec3.delay_min == 90

    # New provider instance loads persisted state and keeps +90m delay for 2026-12-03 with 0 HTTP calls,
    # while 2026-12-04's 18237 remains at 0m delay!
    p2 = LiveApiTelemetryProvider(api_key="test-key-123", persist_path=cache_file)
    with patch(
        "backend.telemetry.live_api.requests.get",
        return_value=_mock_response({"success": True, "data": {"trainNo": "12018", "delay": {"currentDelayMin": 0}}}),
    ) as mock_get:
        runs2, _, _ = p2.get_corridor_trains(now=datetime(2026, 12, 3, 21, 4, tzinfo=IST))
        called_urls = [c.args[0] for c in mock_get.call_args_list]
        assert all(not u.endswith("/18237") for u in called_urls)
        r_dec3_loaded = next(r for r in runs2 if r.train_no == "18237" and r.service_date == "2026-12-03")
        assert r_dec3_loaded.delay_min == 90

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


def test_startup_scan_cooldown_and_rate_limit_backoff(tmp_path) -> None:
    # 1. Successful startup_scan persists cooldown across restarts (60 min default = 3600s)
    cache_file = tmp_path / "startup_cooldown.json"
    p1 = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_file)
    assert p1.startup_scan_cooldown_sec == 3600
    now = datetime(2026, 12, 4, 12, 45, tzinfo=IST)
    calls1: list[str] = []

    def _ok_side_effect(url: str, **kwargs):
        calls1.append(url)
        return _mock_response({"success": True, "data": {"delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_ok_side_effect):
        p1.get_corridor_trains(now=now, startup_scan=True)
        count_first = len(calls1)
        assert count_first >= 1

        # Simulate Chrome reload / reopen 2 min later (fresh provider instance loading disk cache)
        # -> persisted 60m cooldown blocks another -2h startup scan!
        p1_reopened = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_file)
        assert p1_reopened._last_startup_scan_at == now
        p1_reopened.get_corridor_trains(now=datetime(2026, 12, 4, 12, 47, tzinfo=IST), startup_scan=True)
        assert len(calls1) == count_first

        # Normal T-11m final check (14304) and Refresh Now still work during the 60m startup cooldown,
        # while _last_startup_scan_at stays at 12:45 (startup_scan remains blocked)
        p1_reopened.get_corridor_trains(now=datetime(2026, 12, 4, 12, 55, tzinfo=IST), startup_scan=True)
        assert p1_reopened._last_startup_scan_at == now
        assert len(calls1) == count_first + 1
        assert calls1[-1].endswith("/14304")

        p1_reopened.get_corridor_trains(now=datetime(2026, 12, 4, 12, 55, 10, tzinfo=IST), force_refresh=True)
        assert len(calls1) == count_first + 2

        # 35 min later (still within 60m cooldown) -> _last_startup_scan_at remains unchanged
        p1_reopened.get_corridor_trains(now=datetime(2026, 12, 4, 13, 20, tzinfo=IST), startup_scan=True)
        assert p1_reopened._last_startup_scan_at == now

        # 61 min later (>= 3600s) -> cooldown expires cleanly and updates _last_startup_scan_at
        t_after = datetime(2026, 12, 4, 13, 46, tzinfo=IST)
        p1_reopened.get_corridor_trains(now=t_after, startup_scan=True)
        assert p1_reopened._last_startup_scan_at == t_after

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


def test_api_delay_lag_defaults_to_zero_for_all_trains(tmp_path) -> None:
    """Default API lag is 0m for both halting and non-stopping trains (and explicit lag still works)."""
    now = datetime(2026, 12, 4, 14, 46, 25, tzinfo=IST)

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "18477":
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
        # 1) Approaching halting train (14682) gets exact 10 + 0 = 10m delay
        runs_app, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 11, 27, tzinfo=IST), force_refresh=True)
        r_14682 = next(r for r in runs_app if r.train_no == "14682")
        assert r_14682.delay_min == 10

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


def test_flanking_mud_muz_actual_departure_computes_eta_for_stopping_and_nonstop(tmp_path) -> None:
    """Once MUD (North) or MUZ (South) is passed, compute ETA Fatak from actual departure + fixed travel min."""
    crossing = get_primary_crossing()
    cache_file = tmp_path / "flanking_cache.json"

    # 1) Southbound halting (14682) passed MUZ at 11:38 (currentDelayMin=10) -> ETA = 11:38 + 8m = 11:46
    # 2) Southbound non-stop (14310, padded GZB schedule!) departed MUZ at 11:45 via currentLocation -> ETA = 11:45 + 7m = 11:52
    # 3) Northbound halting (14521) passed MUD at 14:32 -> ETA = 14:32 + 10m = 14:42
    # 4) Northbound non-stop (18477) passed MUD at 14:30 -> ETA = 14:30 + 7m = 14:37
    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14682":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "14682",
                        "currentDelayMin": 10,
                        "stops": [
                            {"stationName": "Mohiuddinpur", "date": "03-Dec", "departs": "11:38", "delayMin": 10, "status": "passed"},
                            {"stationName": "Modinagar", "status": "upcoming"},
                        ],
                    },
                }
            )
        if t_no == "14310":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "14310",
                        "currentLocation": "Mohiuddinpur",
                        "locationStatus": "departed from",
                        "lastUpdated": "02 Dec 2026 11:45",
                        "currentDelayMin": 5,
                        "stops": [
                            {"stationName": "Meerut City", "date": "02-Dec", "departs": "11:35", "delayMin": 5, "status": "passed"},
                            {"stationName": "Mohiuddinpur", "date": "02-Dec", "departs": "11:45", "status": "current"},
                        ],
                    },
                }
            )
        if t_no == "14521":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "14521",
                        "currentDelayMin": 20,
                        "stops": [
                            {"stationName": "Muradnagar", "date": "03-Dec", "departs": "14:32", "delayMin": 20, "status": "passed"},
                            {"stationName": "Modinagar", "status": "upcoming"},
                        ],
                    },
                }
            )
        if t_no == "18477":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "18477",
                        "currentLocation": "Muradnagar",
                        "locationStatus": "departed from",
                        "lastUpdated": "03 Dec 2026 14:30",
                        "currentDelayMin": 5,
                        "stops": [],
                    },
                }
            )
        return _mock_response({"success": True, "data": {"trainNumber": t_no, "currentDelayMin": 0}})

    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_file)
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # Southbound halting 14682
        runs_s, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 11, 39, tzinfo=IST), force_refresh=True)
        r_14682 = next(r for r in runs_s if r.train_no == "14682")
        w_14682 = compute_closure_window(r_14682, crossing)
        assert w_14682 is not None
        assert w_14682.eta_crossing == datetime(2026, 12, 3, 11, 46, tzinfo=IST)

        # Southbound non-stop 14310 on Wed Dec 2 (must be 11:45 + 7m = 11:52, NOT padded ~12:07!)
        runs_ns_s, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 2, 11, 46, tzinfo=IST))
        r_14310 = next(r for r in runs_ns_s if r.train_no == "14310")
        w_14310 = compute_closure_window(r_14310, crossing)
        assert w_14310 is not None
        assert w_14310.eta_crossing == datetime(2026, 12, 2, 11, 52, tzinfo=IST)

        # Northbound halting 14521 (MUD 14:32 + 10m = 14:42) and non-stop 18477 (MUD 14:30 + 7m = 14:37)
        runs_n, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 14, 33, tzinfo=IST), startup_scan=True)
        r_14521 = next(r for r in runs_n if r.train_no == "14521")
        r_18477 = next(r for r in runs_n if r.train_no == "18477")
        w_14521 = compute_closure_window(r_14521, crossing)
        w_18477 = compute_closure_window(r_18477, crossing)
        assert w_14521 is not None and w_14521.eta_crossing == datetime(2026, 12, 3, 14, 42, tzinfo=IST)
        assert w_18477 is not None and w_18477.eta_crossing == datetime(2026, 12, 3, 14, 37, tzinfo=IST)

    # Verify eta_override persists across provider reload with 0 HTTP calls
    provider2 = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_file)
    with patch("backend.telemetry.live_api.requests.get") as mock_get:
        runs_cached, _, _ = provider2.get_corridor_trains(now=datetime(2026, 12, 3, 14, 34, tzinfo=IST))
        assert mock_get.call_count == 0
        r_14521_c = next(r for r in runs_cached if r.train_no == "14521")
        w_14521_c = compute_closure_window(r_14521_c, crossing)
        assert w_14521_c is not None and w_14521_c.eta_crossing == datetime(2026, 12, 3, 14, 42, tzinfo=IST)


def test_late_train_not_locked_early_and_rechecks_near_scheduled_eta_minus_10m() -> None:
    """Late trains (delay > 3m) are not locked early even if two polls differ by < 3m,
    re-check at scheduled_eta - 10m, and catch speedups before T-8m gate closure via T-11m check."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123")
    # 14662 scheduled ETA ~09:17:30 -> T-15m = 09:02:30, sched-10m = 09:07:30
    # Call 1 (09:03): +15m -> 09:32:30; Call 2 (09:08 at sched-10m): caught up to +4m -> 09:21:30
    # Call 3 (09:11 at 09:21:30 - 11m): final check fires BEFORE 09:13:30 gate closure!
    delays_14662 = [15, 4, 4]
    calls_14662: list[datetime] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14662":
            d = delays_14662[min(len(calls_14662), len(delays_14662) - 1)]
            calls_14662.append(datetime.now())
            return _mock_response({"success": True, "data": {"trainNo": "14662", "delay": {"currentDelayMin": d}}})
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 09:03 -> Call 1 (+15m -> 09:32:30); delay > 3m so NOT locked
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 3, tzinfo=IST))
        assert len(calls_14662) == 1

        # 09:08 -> scheduled_eta - 10m (09:07:30) reached -> Call 2 catches speedup (+4m -> 09:21:30)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 8, tzinfo=IST))
        assert len(calls_14662) == 2

        # 09:11 -> T-11m of updated ETA (09:21:30 - 11m = 09:10:30) -> Call 3 final check fires before gate close!
        runs, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 11, tzinfo=IST))
        assert len(calls_14662) == 3
        r_14662 = next(r for r in runs if r.train_no == "14662")
        assert r_14662.delay_min == 4

        # 09:15 -> final_check_done=True -> 0 extra calls
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 15, tzinfo=IST))
        assert len(calls_14662) == 3


def test_late_train_5m_cooldown_and_reserved_18m_preclosure_check_catches_recovery() -> None:
    """Late trains use a 5m cooldown while > 18m out and still get a separate reserved check at
    T-18m (10m before gate close) even after hitting the 5-check limit, catching 10m speedups on time."""
    # Part A: Verify 5m (300s) cooldown while > 18m before latest_eta
    p_cd = LiveApiTelemetryProvider(api_key="test-key-123", south_halt_lead_min=30)
    cd_calls: list[datetime] = []

    def _cd_side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14662":
            cd_calls.append(datetime.now())
            return _mock_response({"success": True, "data": {"trainNo": "14662", "delay": {"currentDelayMin": 20}}})
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_cd_side_effect):
        # 09:08 -> Call 1 (+20m -> 09:37:30; T-18m = 09:19:30)
        p_cd.get_corridor_trains(now=datetime(2026, 12, 3, 9, 8, tzinfo=IST))
        assert len(cd_calls) == 1
        # 09:11 (+3m, still < 09:19:30) -> skipped by 5m cooldown!
        p_cd.get_corridor_trains(now=datetime(2026, 12, 3, 9, 11, tzinfo=IST))
        assert len(cd_calls) == 1
        # 09:13 (+5m, still < 09:19:30) -> 5m cooldown satisfied -> Call 2 fires!
        p_cd.get_corridor_trains(now=datetime(2026, 12, 3, 9, 13, tzinfo=IST))
        assert len(cd_calls) == 2

    # Part B: Hits 5-check limit -> locked_until_final=True -> reserved T-18m check STILL fires outside limit!
    provider = LiveApiTelemetryProvider(api_key="test-key-123", max_checks_per_train=5)
    delays_14662 = [10, 20, 30, 40, 40, 30, 30]
    calls_14662: list[datetime] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14662":
            d = delays_14662[min(len(calls_14662), len(delays_14662) - 1)]
            calls_14662.append(datetime.now())
            return _mock_response({"success": True, "data": {"trainNo": "14662", "delay": {"currentDelayMin": d}}})
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # Call 1 at 08:58 (T-20m of 09:17:30) -> +10m (09:27:30)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 58, tzinfo=IST))
        assert len(calls_14662) == 1

        # Call 2 at 09:08 (sched-10m) -> +20m (09:37:30)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 8, tzinfo=IST))
        assert len(calls_14662) == 2

        # Call 3 at 09:18 (09:37:30 - 20m = 09:17:30) -> +30m (09:47:30)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 18, tzinfo=IST))
        assert len(calls_14662) == 3

        # Call 4 at 09:28 (09:47:30 - 20m = 09:27:30) -> +40m (09:57:30)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 28, tzinfo=IST))
        assert len(calls_14662) == 4

        # Call 5 at 09:38 (09:57:30 - 20m = 09:37:30) -> +40m -> hits max_checks=5 -> locked_until_final=True
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 38, tzinfo=IST))
        assert len(calls_14662) == 5

        # Call 6 at 09:40 (>= 09:57:30 - 18m = 09:39:30): dedicated T-18m check fires outside 5-call limit!
        runs, src, age = provider.get_corridor_trains(now=datetime(2026, 12, 3, 9, 40, tzinfo=IST))
        assert len(calls_14662) == 6
        r_14662 = next(r for r in runs if r.train_no == "14662")
        assert r_14662.delay_min == 30
        st = evaluate_crossing_state(get_primary_crossing(), runs, datetime(2026, 12, 3, 9, 40, tzinfo=IST), src, age)
        assert st.state == CrossingState.CLOSED


def test_nonstop_anchors_to_gzb_or_mtc_departure_when_mud_muz_omitted(tmp_path) -> None:
    """When irctc.dev omits MUD/MUZ for non-stop trains, anchor to GZB (North) or MTC (South)
    actual departure + category run time (~19-24m / ~15-18m), and refine if MUZ/MUD later passes."""
    crossing = get_primary_crossing()

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14310":
            # Southbound Express (no MUZ stop in payload): departed MTC at 11:35 -> 11:35 + 18m = 11:53
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "14310",
                        "currentLocation": "Partapur",
                        "locationStatus": "departed from",
                        "currentDelayMin": 5,
                        "stops": [
                            {"stationName": "Meerut City", "date": "02-Dec", "departs": "11:35", "status": "passed"},
                            {"stationName": "Ghaziabad", "date": "02-Dec", "arrives": "12:51", "status": "upcoming"},
                        ],
                    },
                }
            )
        if t_no == "12017":
            # Northbound Shatabdi (no MUD stop in payload): departed GZB at 07:35 -> 07:35 + 19m = 07:54
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "12017",
                        "currentLocation": "Guldhar",
                        "locationStatus": "crossed",
                        "currentDelayMin": 6,
                        "stops": [
                            {"stationName": "Ghaziabad", "date": "03-Dec", "departs": "07:35", "status": "passed"},
                            {"stationName": "Meerut City", "date": "03-Dec", "arrives": "08:07", "status": "upcoming"},
                        ],
                    },
                }
            )
        return _mock_response({"success": True, "data": {"trainNumber": t_no, "currentDelayMin": 0}})

    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "anchor.json")
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 14310 on Wed Dec 2: MTC 11:35 + 18m = 11:53:00
        runs_s, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 2, 11, 36, tzinfo=IST))
        r_14310 = next(r for r in runs_s if r.train_no == "14310")
        w_14310 = compute_closure_window(r_14310, crossing)
        assert w_14310 is not None
        assert w_14310.eta_crossing == datetime(2026, 12, 2, 11, 53, tzinfo=IST)

        # 12017 on Thu Dec 3: GZB 07:35 + 19m = 07:54:00
        runs_n, _, _ = provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 36, tzinfo=IST))
        r_12017 = next(r for r in runs_n if r.train_no == "12017")
        w_12017 = compute_closure_window(r_12017, crossing)
        assert w_12017 is not None
        assert w_12017.eta_crossing == datetime(2026, 12, 3, 7, 54, tzinfo=IST)


def test_irctc_upstream_freshness_metadata_extracted_persisted_and_formatted(tmp_path) -> None:
    """data.updatedAt (UTC -> IST) and data.lastUpdated (IST) + currentLocation are preserved and surfaced."""
    import frontend.app as app_ui

    cache_file = tmp_path / "freshness.json"
    now = datetime(2026, 12, 6, 2, 25, tzinfo=IST)
    payload = {
        "success": True,
        "data": {
            "trainNumber": "18238",
            "currentLocation": "Barara",
            "locationStatus": "departed from",
            "currentDelayMin": 29,
            # 20:48:50 UTC == 02:18:50 IST (6m before 02:25 IST)
            "updatedAt": "2026-12-05T20:48:50.391Z",
            "lastUpdated": "06 Dec 2026 02:10",
            "stops": [],
        },
    }
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_file)
    with patch("backend.telemetry.live_api.requests.get", return_value=_mock_response(payload)):
        runs, src, age = provider.get_corridor_trains(now=now)

    r_18238 = next(r for r in runs if r.train_no == "18238")
    assert r_18238.api_updated_at == datetime(2026, 12, 6, 2, 18, 50, 391000, tzinfo=IST)
    assert r_18238.ntes_last_updated == datetime(2026, 12, 6, 2, 10, tzinfo=IST)
    assert r_18238.current_location_label == "departed from Barara"
    assert r_18238.last_checked_at == now

    # Persists across provider reload and formats cleanly for the UI banner
    provider2 = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_file)
    with patch("backend.telemetry.live_api.requests.get") as mock_get:
        runs2, src2, age2 = provider2.get_corridor_trains(now=now)
        assert mock_get.call_count == 0
    r_cached = next(r for r in runs2 if r.train_no == "18238")
    assert r_cached.api_updated_at == datetime(2026, 12, 6, 2, 18, 50, 391000, tzinfo=IST)
    assert r_cached.ntes_last_updated == datetime(2026, 12, 6, 2, 10, tzinfo=IST)

    status = evaluate_crossing_state(get_primary_crossing(), runs2, now, src2, age2)
    banner_txt = app_ui._pick_banner_freshness(status, runs2)
    assert "API updated 6m ago (02:18 IST)" in banner_txt
    assert "NTES updated 15m ago (02:10 IST)" in banner_txt
    assert "departed from Barara" in banner_txt


def test_upstash_redis_persists_trackers_and_cooldown_across_disk_wipe(tmp_path) -> None:
    """When local disk cache is wiped (Streamlit Cloud sleep/restart), Upstash Redis REST
    restores _trackers and last_startup_scan_at so reopening makes 0 redundant -2h calls."""
    remote_kv: dict[str, str] = {}

    def _upstash_get(url: str, headers=None, timeout=4.0):
        assert headers == {"Authorization": "Bearer up-tok"}
        key = url.rsplit("/get/", 1)[-1]
        return _mock_response({"result": remote_kv.get(key)})

    def _upstash_post(url: str, headers=None, json=None, timeout=4.0):
        assert headers == {"Authorization": "Bearer up-tok"}
        assert json[0] == "SET"
        remote_kv[json[1]] = json[2]
        return _mock_response({"result": "OK"})

    now = datetime(2026, 12, 4, 12, 45, tzinfo=IST)
    disk_file_1 = tmp_path / "disk1.json"
    disk_file_2 = tmp_path / "disk2_wiped.json"  # brand-new empty path simulating container wipe

    with (
        patch("backend.upstash_store.requests.Session.get", side_effect=_upstash_get),
        patch("backend.upstash_store.requests.Session.post", side_effect=_upstash_post),
    ):
        p1 = LiveApiTelemetryProvider(
            api_key="test-key",
            persist_path=disk_file_1,
            upstash_url="https://demo.upstash.io",
            upstash_token="up-tok",
            upstash_key="tracker_test",
        )
        irctc_calls: list[str] = []

        def _irctc_effect(url: str, **kwargs):
            irctc_calls.append(url)
            return _mock_response({"success": True, "data": {"delay": {"currentDelayMin": 0}}})

        with patch("backend.telemetry.live_api.requests.get", side_effect=_irctc_effect):
            p1.get_corridor_trains(now=now, startup_scan=True)
            assert len(irctc_calls) >= 1
            assert "tracker_test" in remote_kv

        # Simulate Streamlit Cloud sleep/reboot: local disk wiped (disk_file_2 does not exist)
        p2 = LiveApiTelemetryProvider(
            api_key="test-key",
            persist_path=disk_file_2,
            upstash_url="https://demo.upstash.io",
            upstash_token="up-tok",
            upstash_key="tracker_test",
        )
        assert p2._last_startup_scan_at == now
        before = len(irctc_calls)
        with patch("backend.telemetry.live_api.requests.get", side_effect=_irctc_effect):
            p2.get_corridor_trains(now=datetime(2026, 12, 4, 12, 47, tzinfo=IST), startup_scan=True)
        assert len(irctc_calls) == before


def test_stale_ntes_unlocks_and_retries_every_8m_up_to_cap() -> None:
    """When ntes_last_updated is > 17m old and train has not passed MDNR/MUD/MUZ:
    - Do not set locked_until_final=True before T - 11m
    - Do not permanently set final_check_done=True at T - 11m
    - Retry every 8m up to +4 extra checks, and extend post_eta_cutoff to 40m
    - Fresh NTES (<= 17m) stops normally at T - 11m with 0 extra calls.
    """
    # 1. Stale NTES (>17m old): retries at 8m intervals past T - 11m and beyond +15m (up to +40m / +4 cap)
    provider = LiveApiTelemetryProvider(api_key="test-key")
    stale_time = datetime(2026, 12, 3, 12, 40, tzinfo=IST)  # >30m old during 13:12-14:05 window
    calls_14332: list[datetime] = []
    cur_now = datetime(2026, 12, 3, 13, 12, tzinfo=IST)

    def _stale_effect(url: str, **kwargs):
        if "/live/14332" in url:
            calls_14332.append(cur_now)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": stale_time.strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_stale_effect):
        # 13:12 (~19.5m before 13:31:30 ETA): initial check sees stale NTES -> must NOT lock early
        cur_now = datetime(2026, 12, 3, 13, 12, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":14332"))
        assert tr.locked_until_final is False
        assert tr.final_check_done is False
        assert len(calls_14332) == 1

        # 13:17 (only 5m later < 8m cooldown) -> skipped
        cur_now = datetime(2026, 12, 3, 13, 17, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 1

        # 13:20:30 (T - 11m, >= 8m later) -> checked, still stale -> stays unlocked, final_check_done=False
        cur_now = datetime(2026, 12, 3, 13, 20, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        assert tr.final_check_done is False
        assert tr.locked_until_final is False

        # +8m -> 13:28:30 (stale retry #1)
        cur_now = datetime(2026, 12, 3, 13, 28, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 3 and tr.stale_extra_checks == 1 and tr.final_check_done is False

        # +8m -> 13:36:30 (stale retry #2)
        cur_now = datetime(2026, 12, 3, 13, 36, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 4 and tr.stale_extra_checks == 2 and tr.final_check_done is False

        # +11m -> 13:47:30 (beyond normal +15m cutoff, within +40m extended cutoff! -> stale retry #3)
        cur_now = datetime(2026, 12, 3, 13, 47, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 5 and tr.stale_extra_checks == 3 and tr.final_check_done is False

        # +8m -> 13:55:30 (stale retry #4 -> hits +4 cap -> stops)
        cur_now = datetime(2026, 12, 3, 13, 55, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 6 and tr.stale_extra_checks == 4 and tr.final_check_done is True

        # +8m -> 14:03:30 (no further calls)
        cur_now = datetime(2026, 12, 3, 14, 3, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 6

    # 2. Fresh NTES (<=17m old): runs T - 11m check, 1 flanking check at T - 5m, then stops
    fresh_provider = LiveApiTelemetryProvider(api_key="test-key")
    fresh_calls: list[datetime] = []

    def _fresh_effect(url: str, **kwargs):
        if "/live/14332" in url:
            fresh_calls.append(cur_now)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": (cur_now - timedelta(minutes=5)).strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_fresh_effect):
        cur_now = datetime(2026, 12, 3, 13, 12, tzinfo=IST)
        fresh_provider.get_corridor_trains(now=cur_now)
        tr_fresh = next(v for (k, v) in fresh_provider._trackers.items() if k[1].endswith(":14332"))
        assert tr_fresh.locked_until_final is True
        assert len(fresh_calls) == 1

        cur_now = datetime(2026, 12, 3, 13, 21, tzinfo=IST)  # T - 10.5m -> pre-closure check waits for T-5m
        fresh_provider.get_corridor_trains(now=cur_now)
        assert len(fresh_calls) == 2
        assert tr_fresh.final_window_check_done is True
        assert tr_fresh.final_check_done is False

        cur_now = datetime(2026, 12, 3, 13, 29, tzinfo=IST)  # T - 2.5m (past T-5m) -> 1 follow-up then stops
        fresh_provider.get_corridor_trains(now=cur_now)
        assert len(fresh_calls) == 3
        assert tr_fresh.final_check_done is True

        cur_now = datetime(2026, 12, 3, 13, 33, tzinfo=IST)
        fresh_provider.get_corridor_trains(now=cur_now)
        assert len(fresh_calls) == 3


def test_stale_ntes_stops_immediately_once_train_passes_flanking_mud_or_muz() -> None:
    """Even if lastUpdated looks >17m old, once train passed MUD/MUZ/MDNR, stop retrying after T - 11m."""
    provider = LiveApiTelemetryProvider(api_key="test-key")
    stale_time = datetime(2026, 12, 3, 12, 40, tzinfo=IST)
    calls: list[str] = []

    def _passed_muz_effect(url: str, **kwargs):
        if "/live/14332" in url:
            calls.append(url)
        # 14332 is Southbound; MUZ passed at 13:14 -> ETA fatak ~13:22 -> at 13:15 in final 11m window
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": stale_time.strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                    "stations": [
                        {"stationCode": "MUZ", "status": "passed", "actualDeparture": "13:14"},
                        {"stationCode": "MDNR", "status": "upcoming"},
                    ],
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_passed_muz_effect):
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 13, 15, tzinfo=IST))
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":14332"))
        assert len(calls) == 1
        assert tr.passed_anchor is True
        assert tr.final_check_done is True

        provider.get_corridor_trains(now=datetime(2026, 12, 3, 13, 24, tzinfo=IST))
        assert len(calls) == 1


def test_very_late_stale_ntes_starts_retries_at_35m_before_eta_and_catches_recovery() -> None:
    """When delay > 20m AND NTES > 17m stale, begin retries at updated_ETA - 35m (vs 20m) so
    unexpected recovery is caught before gate closure, while fresh >20m late trains still wait for T - 20m.
    """
    # 1. Stale + very late (18477 scheduled ETA ~14:33:55, +86m -> 15:59:55; NTES updated 14:31)
    p_stale = LiveApiTelemetryProvider(api_key="test-key")
    stale_calls: list[datetime] = []
    stage = {"recovered": False}
    cur_now = datetime(2026, 12, 3, 15, 22, tzinfo=IST)

    def _stale_late_effect(url: str, **kwargs):
        if "/live/18477" in url:
            stale_calls.append(cur_now)
            if stage["recovered"]:
                # Fresh recovery update: departed GZB at 15:21 -> Express ETA 15:45 (closes 15:37)
                return _mock_response(
                    {
                        "success": True,
                        "data": {
                            "lastUpdated": (cur_now - timedelta(minutes=2)).strftime("%d %b %Y %H:%M"),
                            "delay": {"currentDelayMin": 71},
                            "stations": [
                                {"stationCode": "GZB", "status": "passed", "actualDeparture": "15:21"},
                            ],
                        },
                    }
                )
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": "03 Dec 2026 14:31",
                    "delay": {"currentDelayMin": 86},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_stale_late_effect):
        # 15:22 startup scan catches 18477 -> ETA ~15:59:55 (38m out > 35m early lead)
        cur_now = datetime(2026, 12, 3, 15, 22, tzinfo=IST)
        p_stale.get_corridor_trains(now=cur_now, startup_scan=True)
        assert len(stale_calls) == 1

        # 15:24 (36m out > 35m) -> still waiting
        cur_now = datetime(2026, 12, 3, 15, 24, tzinfo=IST)
        p_stale.get_corridor_trains(now=cur_now)
        assert len(stale_calls) == 1

        # 15:31 (29m before 15:59:55, inside [T-35m, T-20m] and >= 8m since 15:22!) -> catches recovery!
        stage["recovered"] = True
        cur_now = datetime(2026, 12, 3, 15, 31, tzinfo=IST)
        runs, _, _ = p_stale.get_corridor_trains(now=cur_now)
        assert len(stale_calls) == 2
        r_18477 = next(r for r in runs if r.train_no == "18477")
        assert r_18477.eta_crossing_override == datetime(2026, 12, 3, 15, 45, tzinfo=IST)

    # 2. Fresh NTES (<=17m) + >20m late still waits until updated_ETA - 20m (0 extra calls at T - 29m)
    p_fresh = LiveApiTelemetryProvider(api_key="test-key")
    fresh_calls: list[datetime] = []

    def _fresh_late_effect(url: str, **kwargs):
        if "/live/18477" in url:
            fresh_calls.append(cur_now)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": (cur_now - timedelta(minutes=3)).strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 86},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_fresh_late_effect):
        cur_now = datetime(2026, 12, 3, 15, 22, tzinfo=IST)
        p_fresh.get_corridor_trains(now=cur_now, startup_scan=True)
        assert len(fresh_calls) == 1

        # 15:31 (29m out, 9m after 15:22) -> fresh NTES waits until T - 20m (15:39:55)
        cur_now = datetime(2026, 12, 3, 15, 31, tzinfo=IST)
        p_fresh.get_corridor_trains(now=cur_now)
        assert len(fresh_calls) == 1

        # 15:40 (inside T - 20m) -> rechecks cleanly
        cur_now = datetime(2026, 12, 3, 15, 40, tzinfo=IST)
        p_fresh.get_corridor_trains(now=cur_now)
        assert len(fresh_calls) == 2


def test_reopen_hits_single_closest_train_even_within_18m_startup_cooldown() -> None:
    """When website reopens (force_refresh=True, startup_scan=True):
    - Within the 18m startup cooldown, skips redundant -2h scans and makes 1 call for closest upcoming train.
    - Outside the 18m cooldown, runs unseen -2h startup scan + closest train without duplicate calls.
    """
    provider = LiveApiTelemetryProvider(api_key="test-key", startup_scan_cooldown_sec=1080)
    called_urls: list[str] = []

    def _ok_effect(url: str, **kwargs):
        called_urls.append(url)
        return _mock_response({"success": True, "data": {"delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_ok_effect):
        # 1. First open at 12:45 -> sets _last_startup_scan_at and checks unseen -2h + closest
        t0 = datetime(2026, 12, 4, 12, 45, tzinfo=IST)
        provider.get_corridor_trains(now=t0, force_refresh=True, startup_scan=True)
        assert provider._last_startup_scan_at == t0
        first_count = len(called_urls)
        assert first_count >= 1
        assert len(called_urls) == len(set(called_urls))  # no duplicate train calls

        # 2. Reopen 3 min later (inside 18m cooldown) -> strictly 1 call for closest upcoming train
        called_urls.clear()
        t1 = datetime(2026, 12, 4, 12, 48, tzinfo=IST)
        _, src_reopen, _ = provider.get_corridor_trains(now=t1, force_refresh=True, startup_scan=True)
        assert len(called_urls) == 1
        assert "(1 call)" in src_reopen
        assert "Refresh Now -> checked train" in src_reopen


def test_earliest_possible_eta_from_corridor_and_adjacent_stations() -> None:
    """Compute earliest_possible_eta (min_eta) from GZB/MUD (North) and MTC/MUZ (South):
    - Uses passed-by time for non-stopping trains and departure time for stopping trains.
    - Poll trigger uses min(updated_ETA - 35m, earliest_possible_eta - 20m) so corridor departures
      catch recovery earlier even when global delay/NTES lags far behind.
    """
    from backend.telemetry.live_api import _compute_earliest_possible_eta

    now = datetime(2026, 12, 3, 14, 40, tzinfo=IST)

    # 1. Non-stop Northbound passing MUD ('passed by' status without departure field) -> +7m = 14:42
    payload_mud_pass = {
        "success": True,
        "data": {
            "stops": [
                {"stationCode": "GZB", "status": "departed", "actualDeparture": "14:15"},
                {"stationCode": "MUD", "status": "passed by", "passedAt": "14:35"},
            ]
        },
    }
    assert _compute_earliest_possible_eta(payload_mud_pass, Direction.NORTH, now) == datetime(
        2026, 12, 3, 14, 42, tzinfo=IST
    )

    # 2. Stopping Southbound departing MUZ ('departed' + actualDeparture) -> +7m = 14:45
    payload_muz_dep = {
        "success": True,
        "data": {
            "stops": [
                {"stationCode": "MTC", "status": "departed", "actualDeparture": "14:22"},
                {"stationCode": "MUZ", "status": "departed", "actualDeparture": "14:38"},
            ]
        },
    }
    assert _compute_earliest_possible_eta(payload_muz_dep, Direction.SOUTH, now) == datetime(
        2026, 12, 3, 14, 45, tzinfo=IST
    )

    # 3. Poll trigger uses min(updated_ETA - 35m, earliest_possible_eta - 20m):
    # Train 14332 (Southbound stopping; scheduled ETA 13:31:30).
    # At 14:30 startup scan, global delay says +90m (updated_ETA = 15:01:30 -> -35m = 14:26:30? wait pick 15:30).
    # Say global delay=+120m -> updated_ETA = 15:31:30 (-35m = 14:56:30), stale NTES (14:05),
    # BUT MTC actualDeparture = 14:25 -> earliest_eta = 14:25 + 15m = 14:40 (-20m = 14:20).
    # At 14:40 (only 8m after 14:32 check, and well before updated_ETA - 35m = 14:56:30!), poll triggers!
    provider = LiveApiTelemetryProvider(api_key="test-key")
    calls_14332: list[datetime] = []
    cur_now = datetime(2026, 12, 3, 14, 32, tzinfo=IST)
    recovered = {"flag": False}

    def _corridor_effect(url: str, **kwargs):
        if "/live/14332" in url:
            calls_14332.append(cur_now)
            if recovered["flag"]:
                return _mock_response(
                    {
                        "success": True,
                        "data": {
                            "lastUpdated": (cur_now - timedelta(minutes=1)).strftime("%d %b %Y %H:%M"),
                            "delay": {"currentDelayMin": 72},
                            "stops": [
                                {"stationCode": "MTC", "status": "departed", "actualDeparture": "14:25"},
                                {"stationCode": "MUZ", "status": "departed", "actualDeparture": "14:39"},
                            ],
                        },
                    }
                )
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": "03 Dec 2026 14:05",
                    "delay": {"currentDelayMin": 120},
                    "stops": [
                        {"stationCode": "MTC", "status": "departed", "actualDeparture": "14:25"},
                    ],
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_corridor_effect):
        cur_now = datetime(2026, 12, 3, 14, 32, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now, startup_scan=True)
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":14332"))
        assert tr.earliest_eta == datetime(2026, 12, 3, 14, 40, tzinfo=IST)
        assert len(calls_14332) == 1

        # 14:41 is 15.5m BEFORE updated_ETA - 35m (14:56:30), yet triggers via earliest_eta - 20m (14:20)!
        recovered["flag"] = True
        cur_now = datetime(2026, 12, 3, 14, 41, tzinfo=IST)
        runs, _, _ = provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        r_14332 = next(r for r in runs if r.train_no == "14332")
        assert r_14332.eta_crossing_override == datetime(2026, 12, 3, 14, 47, tzinfo=IST)


def test_proportional_early_lead_and_far_heartbeat_for_big_delays() -> None:
    """When delay is large AND NTES is stale (>17m):
    - early_lead scales as max(35, min(60, delay // 2)): e.g., +90m -> T - 45m, +140m -> capped T - 60m.
    - Outside 35m (between T - 60m and T - 35m), uses 15m (900s) slow heartbeat cooldown.
    - Inside 35m, returns to 8m (480s) stale-retry cooldown.
    """
    # 1. +90m delayed train (18477 scheduled ETA ~14:33:55 -> updated_ETA = 16:03:55; early_lead = 45m -> 15:18:55)
    provider = LiveApiTelemetryProvider(api_key="test-key")
    calls_18477: list[datetime] = []
    cur_now = datetime(2026, 12, 3, 15, 5, tzinfo=IST)

    def _big_delay_effect(url: str, **kwargs):
        if "/live/18477" in url:
            calls_18477.append(cur_now)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": "03 Dec 2026 14:25",
                    "delay": {"currentDelayMin": 90},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_big_delay_effect):
        # 15:05 startup scan sets updated_ETA = 16:03:55 (59m out > 45m proportional lead)
        cur_now = datetime(2026, 12, 3, 15, 5, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now, startup_scan=True)
        assert len(calls_18477) == 1

        # 15:15 (49m out > 45m lead) -> still waiting
        cur_now = datetime(2026, 12, 3, 15, 15, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_18477) == 1

        # 15:20 (44m out <= 45m lead, and 15m >= 900s since 15:05) -> heartbeat check #1!
        cur_now = datetime(2026, 12, 3, 15, 20, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_18477) == 2

        # 15:28 (36m out > 35m, 8m later < 15m heartbeat) -> skipped!
        cur_now = datetime(2026, 12, 3, 15, 28, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_18477) == 2

        # 15:35 (29m out < 35m, 15m since 15:20) -> fires inside 35m window
        cur_now = datetime(2026, 12, 3, 15, 35, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_18477) == 3

        # 15:43 (21m out < 35m, 8m since 15:35 -> 8m cooldown applies inside 35m!)
        cur_now = datetime(2026, 12, 3, 15, 43, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_18477) == 4

    # 2. +140m delayed train caps proportional early lead at 60m (updated_ETA = 16:53:55 -> T - 60m = 15:53:55)
    p_cap = LiveApiTelemetryProvider(api_key="test-key")
    cap_calls: list[datetime] = []

    def _cap_effect(url: str, **kwargs):
        if "/live/18477" in url:
            cap_calls.append(cur_now)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": "03 Dec 2026 14:25",
                    "delay": {"currentDelayMin": 140},
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_cap_effect):
        cur_now = datetime(2026, 12, 3, 15, 30, tzinfo=IST)
        p_cap.get_corridor_trains(now=cur_now, startup_scan=True)
        assert len(cap_calls) == 1

        # 15:48 (66m out > 60m cap) -> still waiting despite 18m elapsed
        cur_now = datetime(2026, 12, 3, 15, 48, tzinfo=IST)
        p_cap.get_corridor_trains(now=cur_now)
        assert len(cap_calls) == 1

        # 15:54 (59m55s out <= 60m cap) -> fires!
        cur_now = datetime(2026, 12, 3, 15, 54, tzinfo=IST)
        p_cap.get_corridor_trains(now=cur_now)
        assert len(cap_calls) == 2


def test_option2_flanking_confirmation_at_t_minus_5m_after_t_minus_11m() -> None:
    """Option 2:
    1. Keep T - 11m check; if fresh NTES has not yet confirmed MUD/MUZ pass-by, hold polling
       until T - 5m (no calls in between), then make 1 confirmation call that anchors ETA to MUD/MUZ.
    2. If MUD/MUZ is already passed at T - 11m, stop immediately with 0 extra calls.
    """
    provider = LiveApiTelemetryProvider(api_key="test-key")
    cur_now = datetime(2026, 12, 3, 13, 12, tzinfo=IST)
    calls_14332: list[datetime] = []
    muz_passed = False

    def _side_effect(url: str, **kwargs):
        if "/live/14332" in url:
            calls_14332.append(cur_now)
        stations = [{"stationCode": "MTC", "status": "passed", "actualDeparture": "13:05"}]
        if muz_passed:
            # 14332 halted/departed MUZ 2m late at 13:25 -> new Fatak ETA 13:33 (+8m)
            stations.append({"stationCode": "MUZ", "status": "passed", "actualDeparture": "13:25"})
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": (cur_now - timedelta(minutes=3)).strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                    "stations": stations,
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 13:12 (T - 19.5m before 13:31:30) -> Call #1
        provider.get_corridor_trains(now=cur_now)
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":14332"))
        assert len(calls_14332) == 1

        # 13:21 (T - 10.5m) -> T - 11m check fires (Call #2); MUZ not passed yet -> final_check_done stays False
        cur_now = datetime(2026, 12, 3, 13, 21, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        assert tr.final_window_check_done is True
        assert tr.final_check_done is False
        assert tr.passed_anchor is False

        # 13:24 (T - 7.5m, before T - 5m = 13:26:30) -> silently waits, 0 calls
        cur_now = datetime(2026, 12, 3, 13, 24, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2

        # 13:27 (T - 4.5m >= T - 5m) -> MUZ pass-by confirmed (13:25 -> Fatak 13:33), Call #3 locks!
        muz_passed = True
        cur_now = datetime(2026, 12, 3, 13, 27, tzinfo=IST)
        runs, _, _ = provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 3
        assert tr.passed_anchor is True
        assert tr.final_check_done is True
        r_14332 = next(r for r in runs if r.train_no == "14332")
        assert r_14332.eta_crossing_override == datetime(2026, 12, 3, 13, 33, tzinfo=IST)

        # 13:30 -> stays locked (0 further calls)
        cur_now = datetime(2026, 12, 3, 13, 30, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 3

    # Part 2: When MUZ is already passed at the T - 11m check, stop immediately with 0 extra calls
    p2 = LiveApiTelemetryProvider(api_key="test-key")
    early_calls: list[datetime] = []

    def _early_muz_effect(url: str, **kwargs):
        if "/live/14332" in url:
            early_calls.append(cur_now)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": (cur_now - timedelta(minutes=2)).strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                    "stations": [
                        {"stationCode": "MUZ", "status": "passed", "actualDeparture": "13:21"},
                    ],
                },
            }
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_early_muz_effect):
        cur_now = datetime(2026, 12, 3, 13, 22, tzinfo=IST)
        p2.get_corridor_trains(now=cur_now)
        tr2 = next(v for (k, v) in p2._trackers.items() if k[1].endswith(":14332"))
        assert len(early_calls) == 1
        assert tr2.passed_anchor is True
        assert tr2.final_check_done is True

        cur_now = datetime(2026, 12, 3, 13, 27, tzinfo=IST)
        p2.get_corridor_trains(now=cur_now)
        assert len(early_calls) == 1


def test_golden_temple_mail_stuck_at_gzb_with_stale_ntes_tracks_until_1630(tmp_path) -> None:
    """Reproduces 12903 Golden Temple Mail (non-stop GZB -> MTC) stuck after GZB with stale NTES:
    - GZB departed 15:32 (+47m) -> initial anchor ETA 15:55.
    - While still stuck at GZB past 15:55 with stale NTES, ETA slides forward (now + 7m) instead of
      falsely flipping OPEN, and 8m polling continues past 4 stale checks until MUD passes at 16:23 (ETA 16:30).
    """
    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "gt12903.json")
    calls_12903: list[datetime] = []
    stage = {"mode": "stuck_gzb"}

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "12903":
            calls_12903.append(cur_now)
            if stage["mode"] == "stuck_gzb":
                return _mock_response(
                    {
                        "success": True,
                        "data": {
                            "trainNumber": "12903",
                            "currentLocation": "Ghaziabad",
                            "locationStatus": "departed from",
                            "lastUpdated": "03 Dec 2026 15:32",
                            "currentDelayMin": 47,
                            "stops": [
                                {"stationCode": "GZB", "date": "03-Dec", "actualDeparture": "15:32", "status": "departed"},
                                {"stationCode": "MTC", "status": "upcoming"},
                            ],
                        },
                    }
                )
            if stage["mode"] == "passed_mud":
                return _mock_response(
                    {
                        "success": True,
                        "data": {
                            "trainNumber": "12903",
                            "currentLocation": "Muradnagar",
                            "locationStatus": "passed",
                            "lastUpdated": "03 Dec 2026 16:24",
                            "currentDelayMin": 82,
                            "stops": [
                                {"stationCode": "GZB", "date": "03-Dec", "actualDeparture": "15:32", "status": "departed"},
                                {"stationCode": "MUD", "date": "03-Dec", "passedAt": "16:23", "status": "passed"},
                                {"stationCode": "MTC", "status": "upcoming"},
                            ],
                        },
                    }
                )
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "12903",
                        "currentLocation": "Mohiuddinpur",
                        "locationStatus": "passed",
                        "lastUpdated": "03 Dec 2026 16:33",
                        "currentDelayMin": 82,
                        "stops": [
                            {"stationCode": "GZB", "date": "03-Dec", "actualDeparture": "15:32", "status": "departed"},
                            {"stationCode": "MDNR", "date": "03-Dec", "passedAt": "16:30", "status": "passed"},
                            {"stationCode": "MUZ", "date": "03-Dec", "passedAt": "16:33", "status": "passed"},
                        ],
                    },
                }
            )
        return _mock_response({"success": True, "data": {"trainNumber": t_no, "currentDelayMin": 0}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 15:35 -> GZB dep 15:32 + 23m = 15:55
        cur_now = datetime(2026, 12, 3, 15, 35, tzinfo=IST)
        runs, _, _ = provider.get_corridor_trains(now=cur_now)
        r0 = next(r for r in runs if r.train_no == "12903")
        assert compute_closure_window(r0, crossing).eta_crossing == datetime(2026, 12, 3, 15, 55, tzinfo=IST)

        # 15:44 (T-11m) and 15:50 (T-5m, NTES 18m old -> stale)
        cur_now = datetime(2026, 12, 3, 15, 44, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        cur_now = datetime(2026, 12, 3, 15, 50, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)

        # 15:58, 16:06, 16:14, 16:22 (past 15:55 and past 4 stale checks!) -> keeps sliding forward and polling!
        for hh, mm in ((15, 58), (16, 6), (16, 14), (16, 22)):
            cur_now = datetime(2026, 12, 3, hh, mm, tzinfo=IST)
            runs_s, src_s, age_s = provider.get_corridor_trains(now=cur_now)
            r_s = next(r for r in runs_s if r.train_no == "12903")
            w_s = compute_closure_window(r_s, crossing, now=cur_now)
            assert w_s.eta_crossing == cur_now + timedelta(minutes=7)
            st_s = evaluate_crossing_state(crossing, runs_s, cur_now, src_s, age_s)
            assert st_s.state != CrossingState.OPENED_RECENTLY

        # At 16:30, polling is STILL active (was NOT killed at 16:16!) and catches MUD passed at 16:23 -> ETA 16:30
        stage["mode"] = "passed_mud"
        cur_now = datetime(2026, 12, 3, 16, 30, tzinfo=IST)
        runs_m, src_m, age_m = provider.get_corridor_trains(now=cur_now)
        r_m = next(r for r in runs_m if r.train_no == "12903")
        w_m = compute_closure_window(r_m, crossing, now=cur_now)
        assert w_m.eta_crossing == datetime(2026, 12, 3, 16, 30, tzinfo=IST)
        st_m = evaluate_crossing_state(crossing, runs_m, cur_now, src_m, age_m)
        assert st_m.state == CrossingState.CLOSED

        # 16:34 -> reaches downstream MUZ -> locks final_check_done
        stage["mode"] = "passed_downstream"
        cur_now = datetime(2026, 12, 3, 16, 34, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now, force_refresh=True)
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":12903"))
        assert tr.final_check_done is True


def test_gzb_anchor_respects_growing_delay_min_above_anchor_eta(tmp_path) -> None:
    """If GZB departed at 15:32 (anchor ETA 15:55) but later currentDelayMin grows to +75m (16:22),
    live delay must push ETA forward to ~16:22 rather than staying frozen at 15:55."""
    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "gt_delay.json")
    cur_now = datetime(2026, 12, 3, 15, 58, tzinfo=IST)

    def _side_effect(url: str, **kwargs):
        if "/live/12903" in url:
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "12903",
                        "currentLocation": "Ghaziabad",
                        "locationStatus": "departed from",
                        "lastUpdated": "03 Dec 2026 15:57",
                        "currentDelayMin": 75,
                        "stops": [
                            {"stationCode": "GZB", "date": "03-Dec", "actualDeparture": "15:32", "status": "departed"},
                        ],
                    },
                }
            )
        return _mock_response({"success": True, "data": {"currentDelayMin": 0}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        runs, src, age = provider.get_corridor_trains(now=cur_now, force_refresh=True)
        r_12903 = next(r for r in runs if r.train_no == "12903")
        w_12903 = compute_closure_window(r_12903, crossing, now=cur_now)
        assert w_12903.eta_crossing > datetime(2026, 12, 3, 16, 20, tzinfo=IST)
        st = evaluate_crossing_state(crossing, runs, cur_now, src, age)
        assert st.state == CrossingState.CLEAR_OPEN
