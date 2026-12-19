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
    """Rule 3 + Option 2: Southbound halting 14662 (ETA ~09:17:30) triggers API at T-20m (08:58),
    runs pre-closure check at T-11m (09:07), waits silently until T-5m (09:12:30) for 1 MUZ/MUD
    confirmation check (at 09:15), then stops calling."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123", api_delay_lag_min=0)
    called_trains: list[str] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_trains.append(t_no)
        return _mock_response({"success": True, "data": {"trainNo": t_no, "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 08:45 -> >30m before 14662 (09:17:30) -> 0 calls for 14662
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 45, tzinfo=IST))
        assert "14662" not in called_trains

        # 08:55 -> T-30m is web-only -> 0 API calls for 14662
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 55, tzinfo=IST))
        assert called_trains.count("14662") == 0

        # 08:58 -> within 20m lead for 14662 -> Check 1 fires (delay=0 <= 3m -> locked until T-11m)
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 8, 58, tzinfo=IST))
        assert called_trains.count("14662") == 1

        # 09:05 -> waiting for T-11m (09:06:30) -> still 1 call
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
    Check 1 at 07:28 (+25m) -> rechecks at 07:40 (sched-10m) -> T-30m is web-only (0 API calls)
    -> rechecks at 07:53 (updated_ETA - 20m, +26m) -> T-11m check at 08:03 -> T-5m check at 08:13 -> stops."""
    provider = LiveApiTelemetryProvider(api_key="test-key-123", api_delay_lag_min=0)
    delay_by_call = [25, 25, 25, 26, 26]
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

        # 07:35 -> before scheduled_ETA - 10m (07:37) -> 0 new calls
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 35, tzinfo=IST))
        assert len(calls_12017) == 1

        # 07:40 -> scheduled_ETA - 10m reached (late train delay>3m) -> Call #2 fires to check catch-up
        provider.get_corridor_trains(now=datetime(2026, 12, 3, 7, 40, tzinfo=IST))
        assert len(calls_12017) == 2

        # 07:45 -> updated_ETA - 30m (07:42) is web-only -> 0 new API calls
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


def test_yet_to_start_overrides_api_and_suppresses_until_started(tmp_path) -> None:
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
    assert run_14521.suppress_closure is True

    status = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
    breakdown_trains = [
        t
        for blk in ([status.active_block] if status.active_block else []) + status.upcoming_blocks
        for t in blk.trains
        if t.train_no == "14521"
    ]
    assert breakdown_trains == []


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
    assert r64559.suppress_closure is True
    st1 = evaluate_crossing_state(get_primary_crossing(), runs, now, src, age)
    assert "64559" not in {
        t.train_no
        for blk in ([st1.active_block] if st1.active_block else []) + st1.upcoming_blocks
        for t in blk.trains
    }

    # Case 2: even if `stops` is missing/empty, Day-1 GZB fallback computes delay and suppresses closure until started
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
    assert r2.suppress_closure is True
    st2 = evaluate_crossing_state(get_primary_crossing(), runs2, now, src2, age2)
    assert "64559" not in {
        t.train_no
        for blk in ([st2.active_block] if st2.active_block else []) + st2.upcoming_blocks
        for t in blk.trains
    }


def test_old_yesterday_ntes_and_yet_to_start_suppressed_until_ntes_updates(tmp_path) -> None:
    """Trains with yet-to-start or yesterday's NTES are hidden from closures until NTES updates today."""
    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "suppress.json")
    stage = {"mode": "yesterday_unstarted"}

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "64555":
            if stage["mode"] == "yesterday_unstarted":
                return _mock_response(
                    {
                        "success": True,
                        "data": {
                            "trainNumber": "64555",
                            "currentLocation": "Ghaziabad",
                            "locationStatus": "yet to start",
                            "lastUpdated": "17 Dec 2026 00:05",
                            "currentDelayMin": 0,
                        },
                    }
                )
            if stage["mode"] == "yesterday_only":
                return _mock_response(
                    {
                        "success": True,
                        "data": {
                            "trainNumber": "64555",
                            "currentLocation": "Ghaziabad",
                            "locationStatus": "arrived",
                            "lastUpdated": "17 Dec 2026 15:00",
                            "currentDelayMin": 0,
                        },
                    }
                )
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "64555",
                        "currentLocation": "Ghaziabad",
                        "locationStatus": "departed from",
                        "lastUpdated": "18 Dec 2026 10:15",
                        "currentDelayMin": 75,
                    },
                }
            )
        return _mock_response({"success": True, "data": {"lastUpdated": "18 Dec 2026 10:14", "delay": {"currentDelayMin": 0}}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 1. At 10:15 with yesterday's NTES + yet to start -> suppressed from Modinagar Fatak status
        t1 = datetime(2026, 12, 18, 10, 15, tzinfo=IST)
        runs1, src1, age1 = provider.get_corridor_trains(now=t1, force_train_nos=["64555"])
        st1 = evaluate_crossing_state(crossing, runs1, t1, src1, age1)
        assert "64555" not in {
            t.train_no
            for blk in ([st1.active_block] if st1.active_block else []) + st1.upcoming_blocks
            for t in blk.trains
        }

        # 2. At 10:23 still showing yesterday's NTES (17 Dec 15:00) -> still suppressed (0 extra API polls)
        stage["mode"] = "yesterday_only"
        t2 = datetime(2026, 12, 18, 10, 23, 30, tzinfo=IST)
        runs2, src2, age2 = provider.get_corridor_trains(now=t2)
        st2 = evaluate_crossing_state(crossing, runs2, t2, src2, age2)
        assert "64555" not in {
            t.train_no
            for blk in ([st2.active_block] if st2.active_block else []) + st2.upcoming_blocks
            for t in blk.trains
        }

        # 3. At 10:32 when explicitly refreshed and NTES updates to 18 Dec 10:15 (departed GZB +75m) -> reappears!
        stage["mode"] = "started_today"
        t3 = datetime(2026, 12, 18, 10, 32, tzinfo=IST)
        runs3, src3, age3 = provider.get_corridor_trains(now=t3, force_train_nos=["64555"])
        st3 = evaluate_crossing_state(crossing, runs3, t3, src3, age3)
        assert "64555" in {
            t.train_no
            for blk in ([st3.active_block] if st3.active_block else []) + st3.upcoming_blocks
            for t in blk.trains
        }


def test_unstarted_train_30min_webpage_polling_and_cancel_after_10_checks(tmp_path) -> None:
    """Unstarted train checks webpage every 30m up to 10 times with 0 extra API calls, then cancels/removes it."""
    crossing = get_primary_crossing()

    # Part 1: 10 unstarted webpage checks at 30m intervals -> assumes cancelled and removes completely
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "unstarted_cancel.json")
    api_calls_64555: list[datetime] = []
    web_calls_64555: list[datetime] = []
    cur_now = datetime(2026, 12, 18, 9, 45, tzinfo=IST)

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "64555":
            api_calls_64555.append(cur_now)
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "64555",
                        "currentLocation": "Ghaziabad",
                        "locationStatus": "yet to start",
                        "lastUpdated": "17 Dec 2026 00:05",
                        "currentDelayMin": 0,
                    },
                }
            )
        return _mock_response(
            {"success": True, "data": {"lastUpdated": cur_now.strftime("%d %b %Y %H:%M"), "delay": {"currentDelayMin": 0}}}
        )

    def _web_effect(url: str, **kwargs):
        if "64555" in url:
            web_calls_64555.append(cur_now)
        # Page still shows morning unstarted timetable (09:36 AM not passed, or old 02:12:58 AM)
        return MagicMock(
            status_code=200,
            text="Last Updated: 02:12:58 AM " + _build_wimt_card_html("Modinagar (MDNR)", dep_exp="09:36 AM", passed=False),
        )

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # Initial check at 09:45 detects 'yet to start' -> runs web check #1 (1 API call, 1 web call)
        cur_now = datetime(2026, 12, 18, 9, 45, tzinfo=IST)
        runs, _, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["64555"])
        assert len(api_calls_64555) == 1
        assert len(web_calls_64555) == 1
        assert any(r.train_no == "64555" and r.suppress_closure is True for r in runs)

        # 15 min later (10:00) -> skipped (< 30m interval)
        cur_now = datetime(2026, 12, 18, 10, 0, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(api_calls_64555) == 1
        assert len(web_calls_64555) == 1

        # Checks #2..#9 every 30 min -> 0 extra API calls, 1 web call each
        for step in range(1, 9):
            cur_now = datetime(2026, 12, 18, 9, 45, tzinfo=IST) + timedelta(minutes=30 * step)
            runs_step, _, _ = provider.get_corridor_trains(now=cur_now)
            assert len(api_calls_64555) == 1
            assert len(web_calls_64555) == 1 + step
            assert any(r.train_no == "64555" for r in runs_step)

        # Check #10 at +270m (14:15) -> hits 10 checks -> marks cancelled and removes 64555 completely!
        cur_now = datetime(2026, 12, 18, 9, 45, tzinfo=IST) + timedelta(minutes=270)
        runs_final, src_final, age_final = provider.get_corridor_trains(now=cur_now)
        assert len(api_calls_64555) == 1
        assert len(web_calls_64555) == 10
        assert not any(r.train_no == "64555" for r in runs_final)
        st_final = evaluate_crossing_state(crossing, runs_final, cur_now, src_final, age_final)
        assert "64555" not in {
            t.train_no
            for blk in ([st_final.active_block] if st_final.active_block else []) + st_final.upcoming_blocks
            for t in blk.trains
        }

        # Further polls make 0 API or web calls for cancelled 64555
        cur_now += timedelta(minutes=30)
        runs_after, _, _ = provider.get_corridor_trains(now=cur_now)
        assert len(api_calls_64555) == 1
        assert len(web_calls_64555) == 10
        assert not any(r.train_no == "64555" for r in runs_after)

    # Part 2: When webpage updates with a valid fresh today ETA on check #2, train unsuppresses & updates ETA
    p_recover = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "unstarted_recover.json")
    rec_web_html = {"body": "Last Updated: 02:12:58 PM " + _build_wimt_card_html("Modinagar (MDNR)", dep_exp="01:36 PM", passed=True)}

    def _rec_web_effect(url: str, **kwargs):
        return MagicMock(status_code=200, text=rec_web_html["body"])

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_rec_web_effect),
    ):
        cur_now = datetime(2026, 12, 18, 9, 45, tzinfo=IST)
        p_recover.get_corridor_trains(now=cur_now, force_train_nos=["64555"])

        # 30m later (10:15): webpage now shows fresh Last Updated: 10:14 AM and MDNR dep 10:40 AM!
        cur_now = datetime(2026, 12, 18, 10, 15, tzinfo=IST)
        rec_web_html["body"] = (
            "Last Updated: 10:14:00 AM "
            + _build_wimt_card_html("Modinagar (MDNR)", arr_exp="10:39 AM", dep_exp="10:40 AM", passed=False)
        )
        runs_rec, src_rec, age_rec = p_recover.get_corridor_trains(now=cur_now)
        r_64555 = next(r for r in runs_rec if r.train_no == "64555")
        assert r_64555.suppress_closure is False
        assert r_64555.eta_crossing_override == datetime(2026, 12, 18, 10, 40, 30, tzinfo=IST)
        st_rec = evaluate_crossing_state(crossing, runs_rec, cur_now, src_rec, age_rec)
        assert "64555" in {
            t.train_no
            for blk in ([st_rec.active_block] if st_rec.active_block else []) + st_rec.upcoming_blocks
            for t in blk.trains
        }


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


def test_stale_ntes_does_not_do_extra_api_polling() -> None:
    """Stale NTES (>17m old) uses normal T-20m / T-11m / T-5m locking with 0 extra stale API retries."""
    provider = LiveApiTelemetryProvider(api_key="test-key")
    stale_time = datetime(2026, 12, 3, 12, 40, tzinfo=IST)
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
        # 13:12 (~19.5m before 13:31:30 ETA): initial check locks until T - 11m (0 extra stale retries)
        cur_now = datetime(2026, 12, 3, 13, 12, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":14332"))
        assert tr.locked_until_final is True
        assert len(calls_14332) == 1

        # 13:21 (T - 10.5m): T - 11m check fires (Call #2)
        cur_now = datetime(2026, 12, 3, 13, 21, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        assert tr.final_window_check_done is True
        assert tr.final_check_done is False

        # 13:29 (past T - 5m): flanking confirmation check fires (Call #3) and stops
        cur_now = datetime(2026, 12, 3, 13, 29, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 3
        assert tr.final_check_done is True

        # Subsequent times make 0 extra stale API calls
        for hh, mm in ((13, 36), (13, 47), (13, 55)):
            cur_now = datetime(2026, 12, 3, hh, mm, tzinfo=IST)
            provider.get_corridor_trains(now=cur_now)
            assert len(calls_14332) == 3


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


def test_very_late_stale_ntes_waits_for_normal_lead_window() -> None:
    """Even when delay > 20m AND NTES > 17m stale, wait for normal T - 20m lead (no early stale API retries)."""
    p_stale = LiveApiTelemetryProvider(api_key="test-key")
    stale_calls: list[datetime] = []
    cur_now = datetime(2026, 12, 3, 15, 22, tzinfo=IST)

    def _stale_late_effect(url: str, **kwargs):
        if "/live/18477" in url:
            stale_calls.append(cur_now)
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
        # 15:22 startup scan catches 18477 -> ETA ~15:59:55
        cur_now = datetime(2026, 12, 3, 15, 22, tzinfo=IST)
        p_stale.get_corridor_trains(now=cur_now, startup_scan=True)
        assert len(stale_calls) == 1

        # 15:25 and 15:31 (29m out, T-30m) -> 0 extra API calls (T-30m is web-only)
        cur_now = datetime(2026, 12, 3, 15, 25, tzinfo=IST)
        p_stale.get_corridor_trains(now=cur_now)
        cur_now = datetime(2026, 12, 3, 15, 31, tzinfo=IST)
        p_stale.get_corridor_trains(now=cur_now)
        assert len(stale_calls) == 1

        # 15:40 (inside T - 20m normal lead) -> rechecks cleanly
        cur_now = datetime(2026, 12, 3, 15, 40, tzinfo=IST)
        p_stale.get_corridor_trains(now=cur_now)
        assert len(stale_calls) == 2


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


def test_big_delay_stale_ntes_uses_normal_20m_lead_without_heartbeat() -> None:
    """Large delay + stale NTES still waits for normal T - 20m lead with 0 slow heartbeat API calls."""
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
        # 15:05 startup scan sets updated_ETA = 16:03:55
        cur_now = datetime(2026, 12, 3, 15, 5, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now, startup_scan=True)
        assert len(calls_18477) == 1

        # 15:15, 15:20 (T-45m), 15:26, 15:35 (T-30m) -> 0 extra API calls (T-45m/T-30m do not hit API)
        for hh, mm in ((15, 15), (15, 20), (15, 26), (15, 35)):
            cur_now = datetime(2026, 12, 3, hh, mm, tzinfo=IST)
            provider.get_corridor_trains(now=cur_now)
            assert len(calls_18477) == 1

        # 15:45 (inside T - 20m normal lead) -> rechecks cleanly
        cur_now = datetime(2026, 12, 3, 15, 45, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_18477) == 2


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


def test_golden_temple_mail_gzb_anchor_stops_after_t5_without_stale_polling(tmp_path) -> None:
    """12903 Golden Temple Mail (non-stop GZB -> MTC) computes GZB anchor ETA and stops at T-5m without extra stale polling."""
    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "gt12903.json")
    calls_12903: list[datetime] = []

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "12903":
            calls_12903.append(cur_now)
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
        return _mock_response({"success": True, "data": {"trainNumber": t_no, "currentDelayMin": 0}})

    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # 15:35 -> GZB dep 15:32 + 23m = 15:55
        cur_now = datetime(2026, 12, 3, 15, 35, tzinfo=IST)
        runs, _, _ = provider.get_corridor_trains(now=cur_now)
        r0 = next(r for r in runs if r.train_no == "12903")
        assert compute_closure_window(r0, crossing).eta_crossing == datetime(2026, 12, 3, 15, 55, tzinfo=IST)
        assert len(calls_12903) == 1

        # 15:44 (T-11m) and 15:50 (T-5m) -> completes normal checks
        cur_now = datetime(2026, 12, 3, 15, 44, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        cur_now = datetime(2026, 12, 3, 15, 50, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_12903) == 3
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":12903"))
        assert tr.final_check_done is True

        # 15:58, 16:06, 16:14 -> 0 extra stale API calls
        for hh, mm in ((15, 58), (16, 6), (16, 14)):
            cur_now = datetime(2026, 12, 3, hh, mm, tzinfo=IST)
            provider.get_corridor_trains(now=cur_now)
            assert len(calls_12903) == 3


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


def test_closing_soon_force_train_nos_checks_once_only_and_updates_eta(tmp_path) -> None:
    """force_train_nos + closing_soon_key checks closing-soon train(s) once only and updates ETA."""
    cache_path = tmp_path / "closing_soon_cache.json"
    crossing = get_primary_crossing()
    now_t20 = datetime(2026, 12, 3, 12, 39, tzinfo=IST)
    now_closing_soon = datetime(2026, 12, 3, 12, 46, tzinfo=IST)
    called_trains: list[str] = []
    delay_14304 = {"val": 0}

    def _side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        called_trains.append(t_no)
        delay = delay_14304["val"] if t_no == "14304" else 0
        return _mock_response(
            {
                "success": True,
                "data": {"trainNumber": t_no, "delay": {"currentDelayMin": delay}},
            }
        )

    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_path)
    with patch("backend.telemetry.live_api.requests.get", side_effect=_side_effect):
        # At 12:39, 14304 is checked in T-20m lead with 0m delay and locks until T-11m (12:47:30).
        provider.get_corridor_trains(now=now_t20)
        assert "14304" in called_trains
        called_trains.clear()

        # At 12:46 (before T-11m 12:47:30), closing-soon transition check queries 14304 once -> +15m delay.
        delay_14304["val"] = 15
        runs, src, age = provider.get_corridor_trains(
            now=now_closing_soon,
            force_train_nos=["14304"],
            closing_soon_key="closing_soon:modinagar-fatak-main:2026-12-03T12:50:30+05:30",
        )
        assert called_trains == ["14304"]
        assert "closing-soon check" in src
        st = evaluate_crossing_state(crossing, runs, now_closing_soon, src, age)
        assert st.state == CrossingState.CLEAR_OPEN
        assert st.next_block is not None
        assert st.next_block.trains[0].train_no == "14304"
        assert st.next_block.trains[0].delay_min == 15
        assert st.next_block.start == datetime(2026, 12, 3, 13, 5, 30, tzinfo=IST)

        # Repeating with the same closing_soon_key (even on a fresh provider loaded from disk) hits API 0 times.
        provider_reloaded = LiveApiTelemetryProvider(api_key="test-key", persist_path=cache_path)
        runs_2, _, _ = provider_reloaded.get_corridor_trains(
            now=now_closing_soon + timedelta(seconds=10),
            force_train_nos=["14304"],
            closing_soon_key="closing_soon:modinagar-fatak-main:2026-12-03T12:50:30+05:30",
        )
        assert called_trains == ["14304"]
        r_14304 = next(r for r in runs_2 if r.train_no == "14304")
        assert r_14304.delay_min == 15


def _build_wimt_card_html(
    title: str,
    arr_exp: str | None = None,
    dep_exp: str | None = None,
    passed: bool = False,
) -> str:
    bg = "bg-green-50" if passed else "bg-white"
    arr_block = (
        f'<div class="text-xs text-gray-500">ARRIVAL</div>'
        f'<div class="font-semibold text-gray-700">{arr_exp}</div>'
        if arr_exp
        else ""
    )
    dep_block = (
        f'<div class="text-xs text-gray-500">DEPARTURE</div>'
        f'<div class="font-semibold text-gray-700">{dep_exp}</div>'
        if dep_exp
        else ""
    )
    return (
        f'<div class="flex-grow p-3 mb-3 rounded-lg ml-4 shadow-sm {bg}">'
        f'<h3 class="font-medium text-sm text-gray-800">{title}</h3>'
        f'<div class="grid grid-cols-2 text-sm">{arr_block}{dep_block}</div></div>'
    )


def test_whereismytrain_web_parser_and_eta_rules() -> None:
    """Verify stopping (MDNR arr/dep) and non-stopping (MUD/GZB, MUZ/MTC) ETA rules."""
    from backend.telemetry.simulator import build_corridor_runs
    from backend.telemetry.simulator import build_corridor_runs
    from backend.telemetry.whereismytrain_web import (
        compute_web_eta_from_stations,
        parse_whereismytrain_stations,
    )

    now = datetime(2026, 12, 3, 10, 0, tzinfo=IST)
    runs = build_corridor_runs(now=now, all_live=False)

    # 1. Stopping SOUTH (Meerut -> GZB): 14522 uses Modinagar expected ARRIVAL (-30s fatak offset)
    r_south_stop = next(r for r in runs if r.train_no == "14522")
    w_south_stop = compute_closure_window(r_south_stop, get_primary_crossing())
    html_south_stop = _build_wimt_card_html(
        "Modinagar (MDNR)", arr_exp="10:50 AM", dep_exp="10:55 AM"
    )
    res_1 = compute_web_eta_from_stations(
        parse_whereismytrain_stations(html_south_stop),
        r_south_stop,
        w_south_stop.eta_crossing,
    )
    assert res_1 is not None
    assert res_1.eta == datetime(2026, 12, 3, 10, 49, 30, tzinfo=IST)

    # 2. Stopping NORTH (GZB -> Meerut): 64555 uses Modinagar expected DEPARTURE (+30s fatak offset)
    r_north_stop = next(r for r in runs if r.train_no == "64555")
    w_north_stop = compute_closure_window(r_north_stop, get_primary_crossing())
    html_north_stop = _build_wimt_card_html(
        "Modinagar (MDNR)", arr_exp="09:45 AM", dep_exp="09:50 AM"
    )
    res_2 = compute_web_eta_from_stations(
        parse_whereismytrain_stations(html_north_stop),
        r_north_stop,
        w_north_stop.eta_crossing,
    )
    assert res_2 is not None
    assert res_2.eta == datetime(2026, 12, 3, 9, 50, 30, tzinfo=IST)

    # 3. Non-stopping SOUTH (Meerut -> GZB): 12056 uses MUD arrival (-7m) or GZB arrival (-22m for JAN_SHATABDI)
    r_south_ns = next(r for r in runs if r.train_no == "12056")
    w_south_ns = compute_closure_window(r_south_ns, get_primary_crossing())
    html_mud = _build_wimt_card_html("Muradnagar (MUD)", arr_exp="10:15 AM")
    res_mud = compute_web_eta_from_stations(
        parse_whereismytrain_stations(html_mud), r_south_ns, w_south_ns.eta_crossing
    )
    assert res_mud is not None and res_mud.station_code == "MUD"
    assert res_mud.eta == datetime(2026, 12, 3, 10, 8, tzinfo=IST)

    html_gzb = _build_wimt_card_html("Ghaziabad Jn (GZB)", arr_exp="10:52 AM")
    res_gzb = compute_web_eta_from_stations(
        parse_whereismytrain_stations(html_gzb), r_south_ns, w_south_ns.eta_crossing
    )
    assert res_gzb is not None and res_gzb.station_code == "GZB"
    assert res_gzb.eta == datetime(2026, 12, 3, 10, 30, tzinfo=IST)

    # 4. Non-stopping NORTH (GZB -> Meerut): 12903 uses MUZ arrival (-7m) or MTC arrival (-17m for SF)
    now_aft = datetime(2026, 12, 3, 14, 30, tzinfo=IST)
    runs_aft = build_corridor_runs(now=now_aft, all_live=False)
    r_north_ns = next(r for r in runs_aft if r.train_no == "12903")
    w_north_ns = compute_closure_window(r_north_ns, get_primary_crossing())
    html_muz = _build_wimt_card_html("Mohiuddinpur (MUZ)", arr_exp="03:18 PM")
    res_muz = compute_web_eta_from_stations(
        parse_whereismytrain_stations(html_muz), r_north_ns, w_north_ns.eta_crossing
    )
    assert res_muz is not None and res_muz.station_code == "MUZ"
    assert res_muz.eta == datetime(2026, 12, 3, 15, 11, tzinfo=IST)

    html_mtc = _build_wimt_card_html("Meerut City Jn (MTC)", arr_exp="03:50 PM")
    res_mtc = compute_web_eta_from_stations(
        parse_whereismytrain_stations(html_mtc), r_north_ns, w_north_ns.eta_crossing
    )
    assert res_mtc is not None and res_mtc.station_code == "MTC"
    assert res_mtc.eta == datetime(2026, 12, 3, 15, 33, tzinfo=IST)


def test_stale_train_simultaneous_web_crosscheck_uses_webpage_eta(tmp_path) -> None:
    """Stale NTES trains simultaneously check whereismytrain.org.in and update ETA directly from webpage."""
    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "web_cmp.json")

    # 14332 scheduled MDNR arr ~13:32 -> scheduled_eta ~13:31:30.
    # At 13:20 with stale NTES (12:40 -> 40m old):
    # - API reports +40m delay -> api_eta = 14:11:30.
    # - Webpage reports MDNR expected arrival 01:45 PM (13:45) -> web_eta = 13:44:30.
    stale_time = datetime(2026, 12, 3, 12, 40, tzinfo=IST)
    web_calls: list[str] = []
    web_html = {"body": _build_wimt_card_html("Modinagar (MDNR)", arr_exp="01:45 PM", dep_exp="01:47 PM")}

    def _api_side_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        upd_time = stale_time if t_no == "14332" else datetime(2026, 12, 3, 13, 18, tzinfo=IST)
        return _mock_response(
            {
                "success": True,
                "data": {
                    "trainNumber": t_no,
                    "lastUpdated": upd_time.strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 40 if t_no == "14332" else 0},
                },
            }
        )

    def _web_side_effect(url: str, **kwargs):
        web_calls.append(url)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = web_html["body"]
        return resp

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_side_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_side_effect),
    ):
        cur_now = datetime(2026, 12, 3, 13, 20, tzinfo=IST)
        runs, src, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["14332"])
        assert any("14332" in u for u in web_calls)
        assert "web ETA: 14332" in src
        r_14332 = next(r for r in runs if r.train_no == "14332")
        w_14332 = compute_closure_window(r_14332, crossing, now=cur_now)
        assert w_14332.eta_crossing == datetime(2026, 12, 3, 13, 44, 30, tzinfo=IST)

        # Even if webpage ETA is LATER (02:30 PM -> 14:29:30) than API ETA (14:11:30), webpage ETA is used!
        web_calls.clear()
        web_html["body"] = _build_wimt_card_html("Modinagar (MDNR)", arr_exp="02:30 PM", dep_exp="02:32 PM")
        cur_now_2 = datetime(2026, 12, 3, 13, 29, tzinfo=IST)
        runs_2, src_2, _ = provider.get_corridor_trains(now=cur_now_2, force_train_nos=["14332"])
        assert any("14332" in u for u in web_calls)
        assert "web ETA: 14332" in src_2
        r_14332_2 = next(r for r in runs_2 if r.train_no == "14332")
        w_14332_2 = compute_closure_window(r_14332_2, crossing, now=cur_now_2)
        assert w_14332_2.eta_crossing == datetime(2026, 12, 3, 14, 29, 30, tzinfo=IST)

    # Fresh NTES (<= 17m old) also queries whereismytrain.org.in alongside the API call,
    # keeping the earlier (closest) ETA (here API 13:31:30 < webpage 14:29:30)
    fresh_provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "fresh_cmp.json")
    fresh_web_calls: list[str] = []

    def _fresh_api_effect(url: str, **kwargs):
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": "03 Dec 2026 13:15",
                    "delay": {"currentDelayMin": 0},
                },
            }
        )

    def _fresh_web_effect(url: str, **kwargs):
        fresh_web_calls.append(url)
        return MagicMock(status_code=200, text=web_html["body"])

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_fresh_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_fresh_web_effect),
    ):
        fresh_runs, fresh_src, _ = fresh_provider.get_corridor_trains(
            now=datetime(2026, 12, 3, 13, 20, tzinfo=IST),
            force_train_nos=["14332"],
        )
        assert any("14332" in u for u in fresh_web_calls)
        assert "web ETA: 14332" not in fresh_src
        r_fresh = next(r for r in fresh_runs if r.train_no == "14332")
        assert compute_closure_window(r_fresh, crossing).eta_crossing == datetime(2026, 12, 3, 13, 31, 30, tzinfo=IST)

    # Yesterday's stale webpage (e.g. Last Updated: 02:12:58 PM when now is 10:03 AM) must be ignored
    from backend.telemetry.whereismytrain_web import _is_wimt_page_fresh

    cur_1003 = datetime(2026, 12, 18, 10, 3, tzinfo=IST)
    assert _is_wimt_page_fresh("Last Updated: 02:12:58 PM", cur_1003) is False
    assert _is_wimt_page_fresh("Last Updated: 10:01:30 AM", cur_1003) is True


def test_stale_train_10min_webpage_polling_stops_on_ntes_refresh_or_10_tries(tmp_path) -> None:
    """Day-1 stale trains re-check whereismytrain.org.in every 10m (0 extra API calls) until NTES refreshes or >10 tries."""
    crossing = get_primary_crossing()

    # 1. Started Day-1 stale train 20411 (~10:39:38 sched) checked at 08:00 (way before T-20m) polls webpage every 10m up to 10 tries
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "stale_10m.json")
    api_calls_20411: list[datetime] = []
    web_calls_20411: list[datetime] = []
    cur_now = datetime(2026, 12, 18, 8, 0, tzinfo=IST)
    ntes_mode = {"stale": True}
    web_mtc_time = {"val": "01:18 PM"}  # far out (13:00 ETA) so T-20m doesn't trigger during 10m loop

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "20411":
            api_calls_20411.append(cur_now)
            upd = "18 Dec 2026 07:30" if ntes_mode["stale"] else cur_now.strftime("%d %b %Y %H:%M")
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "20411",
                        "currentLocation": "New Delhi",
                        "locationStatus": "departed from",
                        "lastUpdated": upd,
                        "currentDelayMin": 90,
                    },
                }
            )
        return _mock_response(
            {"success": True, "data": {"lastUpdated": cur_now.strftime("%d %b %Y %H:%M"), "delay": {"currentDelayMin": 0}}}
        )

    def _web_effect(url: str, **kwargs):
        if "20411" in url:
            web_calls_20411.append(cur_now)
        return MagicMock(
            status_code=200,
            text=_build_wimt_card_html("Meerut City Jn (MTC)", arr_exp=web_mtc_time["val"]),
        )

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # Try #1 (simultaneous with initial API check at 08:00, well before sched-10m & T-20m)
        cur_now = datetime(2026, 12, 18, 8, 0, tzinfo=IST)
        runs1, _, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["20411"])
        assert len(api_calls_20411) == 1
        assert len(web_calls_20411) == 1
        r1 = next(r for r in runs1 if r.train_no == "20411")
        assert compute_closure_window(r1, crossing).eta_crossing == datetime(2026, 12, 18, 13, 0, tzinfo=IST)

        # 5 min later (08:05) -> skipped (< 10m interval)
        cur_now = datetime(2026, 12, 18, 8, 5, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(web_calls_20411) == 1

        # Tries #2..#10 every 10 min (0 extra API calls!)
        web_mtc_time["val"] = "01:28 PM"  # shifted +10m -> ETA 13:10
        for step in range(1, 10):
            cur_now = datetime(2026, 12, 18, 8, 0, tzinfo=IST) + timedelta(minutes=10 * step)
            runs_step, _, _ = provider.get_corridor_trains(now=cur_now)
            assert len(api_calls_20411) == 1
            assert len(web_calls_20411) == 1 + step
            r_step = next(r for r in runs_step if r.train_no == "20411")
            assert compute_closure_window(r_step, crossing).eta_crossing == datetime(2026, 12, 18, 13, 10, tzinfo=IST)

        # Try #11 (10m later at 09:40) -> stops after 10 tries!
        cur_now = datetime(2026, 12, 18, 8, 0, tzinfo=IST) + timedelta(minutes=100)
        provider.get_corridor_trains(now=cur_now)
        assert len(web_calls_20411) == 10
        assert len(api_calls_20411) == 1

    # 2. If NTES refreshes on an API check, 10m webpage-only polling stops immediately
    p2 = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "stale_refresh_stop.json")
    api_calls_20411.clear()
    web_calls_20411.clear()
    ntes_mode["stale"] = True

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        cur_now = datetime(2026, 12, 18, 10, 0, tzinfo=IST)
        p2.get_corridor_trains(now=cur_now, force_train_nos=["20411"])
        assert len(web_calls_20411) == 1

        # Refresh NTES via API at 10:05 (parallel web fetch may run during this API call,
        # but fresh API response ignores web result and resets stale polling)
        ntes_mode["stale"] = False
        cur_now = datetime(2026, 12, 18, 10, 5, tzinfo=IST)
        p2.get_corridor_trains(now=cur_now, force_train_nos=["20411"])
        calls_after_refresh = len(web_calls_20411)

        # 10m and 15m later (10:15, 10:20): NTES is still fresh (<=17m) -> 0 further webpage calls
        cur_now = datetime(2026, 12, 18, 10, 15, tzinfo=IST)
        p2.get_corridor_trains(now=cur_now)
        cur_now = datetime(2026, 12, 18, 10, 20, tzinfo=IST)
        p2.get_corridor_trains(now=cur_now)
        assert len(web_calls_20411) == calls_after_refresh


def test_stale_web_eta_preserved_on_transient_web_failure(tmp_path) -> None:
    """Transient whereismytrain failure during an API re-poll must not revert a valid webpage ETA to stale NTES."""
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "web_preserve.json")
    stale_time = datetime(2026, 12, 3, 12, 30, tzinfo=IST)
    web_status = {"ok": True}
    api_state = {"stale": True, "delay": 45}

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14332":
            upd = stale_time if api_state["stale"] else datetime(2026, 12, 3, 13, 30, tzinfo=IST)
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "14332",
                        "lastUpdated": upd.strftime("%d %b %Y %H:%M"),
                        "delay": {"currentDelayMin": api_state["delay"]},
                    },
                }
            )
        return _mock_response(
            {"success": True, "data": {"lastUpdated": "03 Dec 2026 13:20", "delay": {"currentDelayMin": 0}}}
        )

    def _web_effect(url: str, **kwargs):
        if not web_status["ok"]:
            return MagicMock(status_code=503, text="Service Unavailable")
        return MagicMock(
            status_code=200,
            text=_build_wimt_card_html("Modinagar (MDNR)", arr_exp="01:45 PM", dep_exp="01:47 PM"),
        )

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # 1. Initial check at 13:15 -> sets webpage ETA (13:44:30)
        t1 = datetime(2026, 12, 3, 13, 15, tzinfo=IST)
        runs1, _, _ = provider.get_corridor_trains(now=t1, force_train_nos=["14332"])
        r1 = next(r for r in runs1 if r.train_no == "14332")
        assert r1.eta_crossing_override == datetime(2026, 12, 3, 13, 44, 30, tzinfo=IST)

        # 2. Next API poll at 13:25 while NTES is still stale AND webpage fails with 503 -> preserves 13:44:30
        web_status["ok"] = False
        api_state["delay"] = 60  # stale NTES would jump to ~14:31:30 if overwritten!
        t2 = datetime(2026, 12, 3, 13, 25, tzinfo=IST)
        runs2, _, _ = provider.get_corridor_trains(now=t2, force_train_nos=["14332"])
        r2 = next(r for r in runs2 if r.train_no == "14332")
        assert r2.eta_crossing_override == datetime(2026, 12, 3, 13, 44, 30, tzinfo=IST)

        # 3. Once NTES actually refreshes, fresh API ETA takes over cleanly
        api_state["stale"] = False
        api_state["delay"] = 25
        t3 = datetime(2026, 12, 3, 13, 30, tzinfo=IST)
        runs3, _, _ = provider.get_corridor_trains(now=t3, force_train_nos=["14332"])
        r3 = next(r for r in runs3 if r.train_no == "14332")
        assert r3.eta_crossing_override is None
        assert r3.delay_min == 25


def test_wimt_yesterday_date_and_nonstop_just_crossed_unstarted(tmp_path) -> None:
    """Yesterday dates / early passed cards are rejected, while just-crossed non-stopping trains unsuppress."""
    from backend.telemetry.simulator import build_corridor_runs
    from backend.telemetry.whereismytrain_web import (
        _is_wimt_page_fresh,
        compute_web_eta_from_stations,
        parse_whereismytrain_stations,
    )

    now = datetime(2026, 12, 18, 10, 20, tzinfo=IST)
    # 1. Explicit yesterday date / 'Yesterday' text in Last Updated must be rejected even at similar clock time
    assert _is_wimt_page_fresh("Last Updated: 17 Dec 2026, 10:05 AM", now) is False
    assert _is_wimt_page_fresh("Last Updated: Yesterday 10:05 AM", now) is False
    assert _is_wimt_page_fresh("Last Updated: 10:05 AM, 17 Dec", now) is False
    assert _is_wimt_page_fresh("Last Updated: 18 Dec 2026, 10:05 AM", now) is True

    # Leftover passed=True green card from yesterday morning on an afternoon train must return None (not jump +24h)
    afternoon_now = datetime(2026, 12, 18, 10, 20, tzinfo=IST)
    afternoon_run = next(
        r for r in build_corridor_runs(now=afternoon_now, all_live=False) if r.train_no == "14309"
    )
    leftover_html = _build_wimt_card_html("Meerut City Jn (MTC)", arr_exp="09:30 AM", passed=True)
    assert (
        compute_web_eta_from_stations(
            parse_whereismytrain_stations(leftover_html),
            afternoon_run,
            afternoon_run.station_times["MTC"]["arr"],
            now=afternoon_now,
        )
        is None
    )

    # 2. Non-stopping train (12056) that crossed Fatak 4m ago (MUD expected arr in +3m) unsuppresses cleanly
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "nonstop_crossed.json")
    t_now = datetime(2026, 12, 18, 10, 4, tzinfo=IST)

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "12056":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "12056",
                        "locationStatus": "yet to start",
                        "currentLocation": "Dehradun",
                        "lastUpdated": "18 Dec 2026 09:50",
                        "delay": {"currentDelayMin": 0},
                    },
                }
            )
        return _mock_response(
            {"success": True, "data": {"lastUpdated": t_now.strftime("%d %b %Y %H:%M"), "delay": {"currentDelayMin": 0}}}
        )

    def _web_effect(url: str, **kwargs):
        # MUD expected arr 10:07 AM (still +3m ahead) -> Fatak ETA = 10:00 AM (4m ago)
        return MagicMock(
            status_code=200,
            text="Last Updated: 10:03 AM " + _build_wimt_card_html("Muradnagar (MUD)", arr_exp="10:07 AM", passed=False),
        )

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        runs, _, _ = provider.get_corridor_trains(now=t_now, force_train_nos=["12056"])
        r_12056 = next(r for r in runs if r.train_no == "12056")
        assert r_12056.suppress_closure is False
        assert r_12056.has_live_anchor is True
        assert r_12056.eta_crossing_override == datetime(2026, 12, 18, 10, 0, tzinfo=IST)


def test_stale_web_exhausted_stops_60s_wakeup_and_verified_flags_consistent(tmp_path) -> None:
    """stale_web_exhausted stops frontend 60s wakeups, and web_eta_verified stays consistent with suppress_closure."""
    from backend.models import ConfidenceLevel, CrossingStatusResponse
    from backend.telemetry.simulator import build_corridor_runs
    import frontend.app as app_mod

    # 1. _next_live_poll_dt ignores stale 10m wakeup once stale_web_exhausted=True
    now = datetime(2026, 12, 18, 8, 50, tzinfo=IST)
    r_exhausted = next(
        r for r in build_corridor_runs(now=now, all_live=False) if r.train_no == "14309"
    ).model_copy(
        update={
            "ntes_last_updated": datetime(2026, 12, 18, 7, 30, tzinfo=IST),
            "last_web_checked_at": datetime(2026, 12, 18, 8, 30, tzinfo=IST),
            "stale_web_exhausted": True,
        }
    )
    st_far = CrossingStatusResponse(
        crossing=get_primary_crossing(),
        state=CrossingState.CLEAR_OPEN,
        confidence=ConfidenceLevel.MEDIUM,
        evaluated_at=now,
        telemetry_source="irctc.dev direction-aware",
        upcoming_blocks=[],
        summary="Clear Open",
    )
    assert app_mod._next_live_poll_dt(st_far, runs=[r_exhausted]) is None

    # 2. web_eta_verified with checks_done=0 still counts as has_live_anchor=True, and stays non-contradictory on laggy NTES
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "flags.json")
    t0 = datetime(2026, 12, 18, 9, 45, tzinfo=IST)
    with patch("backend.telemetry.live_api.requests.get") as mock_get:
        mock_get.return_value = _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": "18 Dec 2026 09:44",
                    "delay": {"currentDelayMin": 0},
                },
            }
        )
        runs_init, _, _ = provider.get_corridor_trains(now=t0)
    r_64555 = next(r for r in runs_init if r.train_no == "64555")
    sid_64555 = f"{r_64555.service_date}:64555"
    key_hash = next(iter(provider._trackers.keys()))[0]
    tr = provider._trackers[(key_hash, sid_64555)]
    tr.checks_done = 0
    tr.suppress_closure = False
    tr.web_eta_verified = True
    tr.eta_override = datetime(2026, 12, 18, 10, 40, 30, tzinfo=IST)
    tr.latest_eta = tr.eta_override
    tr.last_web_checked_at = t0

    # Apply laggy NTES 'yet to start' API response -> suppress_closure must stay False while web_eta_verified=True
    with provider._lock:
        provider._apply_fetch_result(
            r_64555,
            tr,
            "ok",
            {
                "success": True,
                "data": {
                    "locationStatus": "yet to start",
                    "currentLocation": "Ghaziabad",
                    "lastUpdated": "18 Dec 2026 09:30",
                    "delay": {"currentDelayMin": 0},
                },
            },
            None,
            datetime(2026, 12, 18, 10, 0, tzinfo=IST),
        )
    assert tr.web_eta_verified is True
    assert tr.suppress_closure is False
    assert tr.eta_override == datetime(2026, 12, 18, 10, 40, 30, tzinfo=IST)

    # Also verify _get_http_get uses a persistent requests.Session when requests.get is unpatched
    sess_get = provider._get_http_get()
    assert callable(sess_get)
    assert sess_get == provider._get_http_get()


def test_stale_fallback_and_expired_earliest_eta_stop_5min_api_loops(tmp_path) -> None:
    """Stale lastUpdated at GZB/MTC and expired earliest_eta must not trigger 5-minute API polling loops."""
    from backend.telemetry.live_api import _compute_earliest_possible_eta

    # 1. Stale lastUpdated (>17m old) at Ghaziabad without stop timestamps must NOT invent earliest_eta
    now = datetime(2026, 12, 18, 10, 0, tzinfo=IST)
    stale_gzb_payload = {
        "success": True,
        "data": {
            "trainNumber": "14309",
            "currentLocation": "Ghaziabad",
            "locationStatus": "departed from",
            "lastUpdated": "18 Dec 2026 09:30",  # 30m old -> stale
            "currentDelayMin": 120,
        },
    }
    assert _compute_earliest_possible_eta(stale_gzb_payload, Direction.NORTH, now) is None

    # Fresh lastUpdated (<=17m old) still computes earliest_eta, and once >15m expired after check it stops 5m loops
    fresh_gzb_payload = {
        "success": True,
        "data": {
            "trainNumber": "14309",
            "currentLocation": "Ghaziabad",
            "locationStatus": "departed from",
            "lastUpdated": "18 Dec 2026 09:50",
            "currentDelayMin": 120,
        },
    }
    assert _compute_earliest_possible_eta(fresh_gzb_payload, Direction.NORTH, now) == datetime(
        2026, 12, 18, 10, 9, tzinfo=IST
    )

    provider = LiveApiTelemetryProvider(
        api_key="test-key",
        enable_web_crosscheck=False,
        persist_path=tmp_path / "earliest_guard.json",
    )
    api_calls: list[datetime] = []
    cur_now = datetime(2026, 12, 18, 10, 10, tzinfo=IST)

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14309":
            api_calls.append(cur_now)
            return _mock_response(stale_gzb_payload)
        return _mock_response(
            {"success": True, "data": {"lastUpdated": cur_now.strftime("%d %b %Y %H:%M"), "delay": {"currentDelayMin": 0}}}
        )

    with patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect):
        provider.get_corridor_trains(now=cur_now, force_train_nos=["14309"])
        assert len(api_calls) == 1

        # Wait 5m and 10m -> must NOT poll every 5m since earliest_eta was not fabricated from stale lastUpdated
        cur_now = datetime(2026, 12, 18, 10, 15, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        cur_now = datetime(2026, 12, 18, 10, 20, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(api_calls) == 1

        # Even if tracker had an explicit earliest_eta=10:09 checked at 10:10, once >15m past (>10:24), 5m polling stops
        tr = next(v for k, v in provider._trackers.items() if k[1].endswith(":14309"))
        tr.earliest_eta = datetime(2026, 12, 18, 10, 9, tzinfo=IST)
        tr.latest_eta = datetime(2026, 12, 18, 12, 48, tzinfo=IST)
        cur_now = datetime(2026, 12, 18, 10, 26, tzinfo=IST)
        assert provider._should_query_now(tr, 20, cur_now) is False


def test_late_train_over_20m_catches_slack_recovery_at_t45m_and_t30m(tmp_path) -> None:
    """T-30m and T-45m run via web scraping ONLY (0 API calls), catching slack recovery on time."""
    # 14332 scheduled ETA ~13:31:30. Suppose +50m delay -> latest_eta ~14:21:30 -> T-45m = 13:36:30.
    # At 13:12 (T-20m) & 13:22 (sched-10m) API says +50m; by 13:37 (T-45m) web scraping sees +30m (14:01:30) with 0 API calls!
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "recovery_45_30.json")
    cur_now = datetime(2026, 12, 3, 13, 2, tzinfo=IST)
    calls_14332: list[datetime] = []
    web_calls_14332: list[datetime] = []
    delay_14332 = {"val": 50}
    web_mdnr = {"arr": "02:22 PM", "dep": "02:24 PM"}

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "14332":
            calls_14332.append(cur_now)
            d = delay_14332["val"]
        else:
            d = 0
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": cur_now.strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": d},
                },
            }
        )

    def _web_effect(url: str, **kwargs):
        if "14332" in url:
            web_calls_14332.append(cur_now)
        return MagicMock(
            status_code=200,
            text=_build_wimt_card_html("Modinagar (MDNR)", arr_exp=web_mdnr["arr"], dep_exp=web_mdnr["dep"]),
        )

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # 13:02 (T-30m of 13:31:30) -> web-only check runs (0 API calls!)
        runs_t30, _, _ = provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 0
        assert len(web_calls_14332) == 1
        r_t30 = next(r for r in runs_t30 if r.train_no == "14332")
        assert compute_closure_window(r_t30, get_primary_crossing()).eta_crossing == datetime(2026, 12, 3, 14, 21, 30, tzinfo=IST)

        # 13:12 (T-20m of 13:31:30) -> API Call #1 sees +50m (latest_eta = 14:21:30)
        cur_now = datetime(2026, 12, 3, 13, 12, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 1

        # 13:22 (sched-10m) -> API Call #2 still sees +50m (latest_eta = 14:21:30)
        cur_now = datetime(2026, 12, 3, 13, 22, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        web_count_before_t45 = len(web_calls_14332)

        # 13:28 -> before T-45m (13:36:30) -> 0 API calls and 0 web calls
        cur_now = datetime(2026, 12, 3, 13, 28, tzinfo=IST)
        provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        assert len(web_calls_14332) == web_count_before_t45

        # Train speeds up from +50m to +40m (ETA = 14:11:30) -> T-45m web-only check at 13:37 catches it with 0 API calls!
        web_mdnr["arr"] = "02:12 PM"
        web_mdnr["dep"] = "02:14 PM"
        cur_now = datetime(2026, 12, 3, 13, 37, tzinfo=IST)
        runs, src, _ = provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        assert len(web_calls_14332) == web_count_before_t45 + 1
        assert "web ETA: 14332" in src
        r_14332 = next(r for r in runs if r.train_no == "14332")
        assert r_14332.delay_min == 40
        win = compute_closure_window(r_14332, get_primary_crossing())
        assert win.eta_crossing == datetime(2026, 12, 3, 14, 11, 30, tzinfo=IST)

        # At 13:42 (T-30m = 13:41:30, still before T-20m = 13:51:30), T-30m runs via web-only too (0 new API calls)!
        web_mdnr["arr"] = "02:22 PM"
        web_mdnr["dep"] = "02:24 PM"
        cur_now = datetime(2026, 12, 3, 13, 42, tzinfo=IST)
        runs_late, _, _ = provider.get_corridor_trains(now=cur_now)
        assert len(calls_14332) == 2
        assert len(web_calls_14332) == web_count_before_t45 + 2
        r_late = next(r for r in runs_late if r.train_no == "14332")
        assert compute_closure_window(r_late, get_primary_crossing()).eta_crossing == datetime(2026, 12, 3, 14, 21, 30, tzinfo=IST)


def test_web_verified_unstarted_train_locks_and_respects_max_checks(tmp_path) -> None:
    """Once webpage confirms departure while irctc.dev remains stuck 'yet to start',
    irctc.dev polling locks until final window instead of hammering every 3-5m past max_checks_per_train."""
    provider = LiveApiTelemetryProvider(
        api_key="test-key",
        persist_path=tmp_path / "web_verified_lock.json",
    )
    api_calls_64555: list[datetime] = []
    cur_now = datetime(2026, 12, 18, 9, 45, tzinfo=IST)
    web_html = {
        "body": "Last Updated: 02:12:58 AM "
        + _build_wimt_card_html("Modinagar (MDNR)", dep_exp="09:36 AM", passed=False)
    }

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        if t_no == "64555":
            api_calls_64555.append(cur_now)
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "64555",
                        "currentLocation": "Ghaziabad",
                        "locationStatus": "yet to start",
                        "lastUpdated": "17 Dec 2026 00:05",
                        "currentDelayMin": 0,
                    },
                }
            )
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": cur_now.strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                },
            }
        )

    def _web_effect(url: str, **kwargs):
        return MagicMock(status_code=200, text=web_html["body"])

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # 09:45: Initial API check detects 'yet to start' -> suppressed (1 API call)
        provider.get_corridor_trains(now=cur_now, force_train_nos=["64555"])
        assert len(api_calls_64555) == 1

        # 10:15 (+30m): Webpage confirms train started with MDNR dep 10:54 AM (ETA 10:54:30)
        cur_now = datetime(2026, 12, 18, 10, 15, tzinfo=IST)
        web_html["body"] = (
            "Last Updated: 10:14:00 AM "
            + _build_wimt_card_html("Modinagar (MDNR)", arr_exp="10:53 AM", dep_exp="10:54 AM", passed=False)
        )
        provider.get_corridor_trains(now=cur_now)
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":64555"))
        assert tr.web_eta_verified is True
        assert tr.suppress_closure is False

        # Poll every 3m from 10:25 through 10:52:
        # Should lock on first stuck API response (T-30m) and NOT hammer every 3-5m
        for mins_after in range(10, 40, 3):
            cur_now = datetime(2026, 12, 18, 10, 15, tzinfo=IST) + timedelta(minutes=mins_after)
            provider.get_corridor_trains(now=cur_now)

        assert tr.checks_done <= provider.max_checks_per_train
        assert len(api_calls_64555) <= 5
        assert tr.latest_eta == datetime(2026, 12, 18, 10, 54, 30, tzinfo=IST)


def test_milestone_triggers_enforce_cooldown_against_60s_back_to_back_calls(tmp_path) -> None:
    """pre_closure_due (T-18m), final_at (T-11m), and flanking_at (T-5m) must not fire 60s after prior call."""
    from backend.telemetry.live_api import _TrainTrackerState

    provider = LiveApiTelemetryProvider(
        api_key="test-key",
        enable_web_crosscheck=False,
        persist_path=tmp_path / "milestone_cooldown.json",
    )
    sched = datetime(2026, 12, 18, 10, 39, 30, tzinfo=IST)
    eta = datetime(2026, 12, 18, 10, 59, 30, tzinfo=IST)

    # 1. pre_closure_due (T-18m = 10:41:30): checked 60s earlier at 10:40:30 -> must wait until >= 120s
    tr_pre = _TrainTrackerState(
        scheduled_eta=sched,
        latest_eta=eta,
        latest_delay_min=20,
        checks_done=3,
        locked_until_final=False,
        pre_closure_check_done=False,
        last_checked_at=datetime(2026, 12, 18, 10, 40, 30, tzinfo=IST),
    )
    assert provider._should_query_now(tr_pre, 20, datetime(2026, 12, 18, 10, 41, 30, tzinfo=IST)) is False
    assert provider._should_query_now(tr_pre, 20, datetime(2026, 12, 18, 10, 42, 30, tzinfo=IST)) is True

    # 2. final_at (T-11m = 10:48:30) when locked: checked 60s earlier at 10:47:30 -> waits for 180s cooldown
    tr_final = _TrainTrackerState(
        scheduled_eta=sched,
        latest_eta=eta,
        latest_delay_min=20,
        checks_done=5,
        locked_until_final=True,
        pre_closure_check_done=True,
        final_window_check_done=False,
        last_checked_at=datetime(2026, 12, 18, 10, 47, 30, tzinfo=IST),
    )
    assert provider._should_query_now(tr_final, 20, datetime(2026, 12, 18, 10, 48, 30, tzinfo=IST)) is False
    assert provider._should_query_now(tr_final, 20, datetime(2026, 12, 18, 10, 50, 30, tzinfo=IST)) is True

    # 3. flanking_at (T-5m = 10:54:30) when locked & final_window_check_done: checked 60s earlier -> waits 180s
    tr_flank = _TrainTrackerState(
        scheduled_eta=sched,
        latest_eta=eta,
        latest_delay_min=20,
        checks_done=6,
        locked_until_final=True,
        pre_closure_check_done=True,
        final_window_check_done=True,
        final_check_done=False,
        last_checked_at=datetime(2026, 12, 18, 10, 53, 30, tzinfo=IST),
    )
    assert provider._should_query_now(tr_flank, 20, datetime(2026, 12, 18, 10, 54, 30, tzinfo=IST)) is False
    assert provider._should_query_now(tr_flank, 20, datetime(2026, 12, 18, 10, 56, 30, tzinfo=IST)) is True


def test_fresh_ntes_simultaneous_web_crosscheck_picks_closest_eta_with_api_fallback(tmp_path) -> None:
    """Fresh NTES API calls run parallel web scraping, pick the earlier (closest) ETA,
    honor passed=True on webpage, and fall back to API ETA when web scraping fails."""
    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "fresh_closest.json")

    cur_now = datetime(2026, 12, 3, 13, 20, tzinfo=IST)
    api_delay = {"val": 40}  # 14332 sched ~13:31:30 -> +40m API ETA = 14:11:30
    web_state = {"status": 200, "html": _build_wimt_card_html("Modinagar (MDNR)", arr_exp="01:45 PM", dep_exp="01:47 PM")}

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        return _mock_response(
            {
                "success": True,
                "data": {
                    "trainNumber": t_no,
                    "lastUpdated": (cur_now - timedelta(minutes=2)).strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": api_delay["val"] if t_no == "14332" else 0},
                },
            }
        )

    def _web_effect(url: str, **kwargs):
        return MagicMock(status_code=web_state["status"], text=web_state["html"])

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # 1. Web ETA (13:44:30) is earlier/closer than fresh API ETA (14:11:30) -> picks web ETA
        runs1, src1, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["14332"])
        assert "web ETA: 14332" in src1
        r1 = next(r for r in runs1 if r.train_no == "14332")
        assert compute_closure_window(r1, crossing, now=cur_now).eta_crossing == datetime(2026, 12, 3, 13, 44, 30, tzinfo=IST)
        assert r1.current_location_label == "whereismytrain.org.in (MDNR arr 01:45 PM)"

        # 2. Web ETA (14:29:30) is later than fresh API ETA (13:51:30, +20m) -> keeps API ETA
        api_delay["val"] = 20
        web_state["html"] = _build_wimt_card_html("Modinagar (MDNR)", arr_exp="02:30 PM", dep_exp="02:32 PM")
        cur_now = datetime(2026, 12, 3, 13, 25, tzinfo=IST)
        runs2, src2, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["14332"])
        assert "web ETA: 14332" not in src2
        r2 = next(r for r in runs2 if r.train_no == "14332")
        assert compute_closure_window(r2, crossing, now=cur_now).eta_crossing == datetime(2026, 12, 3, 13, 51, 30, tzinfo=IST)

        # 3. Web scraping fails (HTTP 503) -> falls back to API ETA (13:51:30)
        web_state["status"] = 503
        cur_now = datetime(2026, 12, 3, 13, 30, tzinfo=IST)
        runs3, src3, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["14332"])
        assert "web ETA: 14332" not in src3
        r3 = next(r for r in runs3 if r.train_no == "14332")
        assert compute_closure_window(r3, crossing, now=cur_now).eta_crossing == datetime(2026, 12, 3, 13, 51, 30, tzinfo=IST)

        # 4. Web scraping reports MDNR already passed while API still thinks +20m -> picks web & marks passed
        web_state["status"] = 200
        web_state["html"] = _build_wimt_card_html("Modinagar (MDNR)", arr_exp="01:33 PM", dep_exp="01:34 PM", passed=True)
        cur_now = datetime(2026, 12, 3, 13, 35, tzinfo=IST)
        runs4, src4, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["14332"])
        assert "web ETA: 14332" in src4
        tr = next(v for (k, v) in provider._trackers.items() if k[1].endswith(":14332"))
        assert tr.passed_anchor is True
        assert tr.final_check_done is True


def test_day2_and_non_today_trains_never_use_webpage_eta(tmp_path) -> None:
    """Day-2/Day-3 trains and trains not originating/running today must NEVER call whereismytrain.org.in
    (even when stale, unstarted, or in T-45m/T-30m windows) and must rely exclusively on API calls."""
    from backend.models import ConfidenceLevel, CrossingStatusResponse
    from backend.telemetry.simulator import build_corridor_runs
    from backend.telemetry.whereismytrain_web import fetch_whereismytrain_eta, is_web_crosscheck_eligible
    import frontend.app as app_mod

    crossing = get_primary_crossing()
    provider = LiveApiTelemetryProvider(api_key="test-key", persist_path=tmp_path / "day2_no_web.json")
    api_calls: list[str] = []
    web_calls: list[str] = []

    # Friday 2026-12-18 10:20 IST -> 14309 (journey_day=2, origin_date=2026-12-17) and 14662 (journey_day=2)
    cur_now = datetime(2026, 12, 18, 10, 20, tzinfo=IST)

    def _api_effect(url: str, **kwargs):
        t_no = url.rsplit("/", 1)[-1]
        api_calls.append(t_no)
        if t_no == "14309":
            return _mock_response(
                {
                    "success": True,
                    "data": {
                        "trainNumber": "14309",
                        "lastUpdated": "18 Dec 2026 09:50",  # 30m stale!
                        "delay": {"currentDelayMin": 20},
                    },
                }
            )
        return _mock_response(
            {
                "success": True,
                "data": {
                    "lastUpdated": cur_now.strftime("%d %b %Y %H:%M"),
                    "delay": {"currentDelayMin": 0},
                },
            }
        )

    def _web_effect(url: str, **kwargs):
        web_calls.append(url)
        return MagicMock(
            status_code=200,
            text=_build_wimt_card_html("Meerut City Jn (MTC)", arr_exp="10:35 AM"),
        )

    with (
        patch("backend.telemetry.live_api.requests.get", side_effect=_api_effect),
        patch("backend.telemetry.whereismytrain_web._http_get", side_effect=_web_effect),
    ):
        # 1. Force check stale Day-2 train 14309 -> API called, webpage NEVER called, uses API ETA (+20m -> ~11:08:55)
        runs, src, _ = provider.get_corridor_trains(now=cur_now, force_train_nos=["14309"])
        assert "14309" in api_calls
        assert not any("14309" in u for u in web_calls)
        assert "web ETA: 14309" not in src
        r_14309 = next(r for r in runs if r.train_no == "14309")
        assert r_14309.journey_day == 2
        assert r_14309.origin_date == "2026-12-17"
        assert r_14309.eta_crossing_override is None
        assert r_14309.delay_min == 20

        # 2. Poll at T-45m / T-30m / 10m stale intervals for Day-2 14309 -> NEVER hits webpage
        for step_min in (10, 20):
            cur_now = datetime(2026, 12, 18, 10, 20, tzinfo=IST) + timedelta(minutes=step_min)
            provider.get_corridor_trains(now=cur_now)
            assert not any("14309" in u for u in web_calls)

        # 3. Direct fetch_whereismytrain_eta on Day-2 train or non-today Day-1 train returns None with 0 HTTP calls
        assert is_web_crosscheck_eligible(r_14309, cur_now) is False
        assert fetch_whereismytrain_eta(r_14309, cur_now, cur_now) is None

        # Non-today Day-1 train (e.g., yesterday's 54473 delayed past midnight into 2026-12-19 00:15)
        after_midnight = datetime(2026, 12, 19, 0, 15, tzinfo=IST)
        delayed_prev_day1 = next(
            r for r in build_corridor_runs(now=after_midnight, delays={"2026-12-18:54473": 240}, all_live=False)
            if r.train_no == "54473" and r.origin_date == "2026-12-18"
        )
        assert delayed_prev_day1.journey_day == 1
        assert is_web_crosscheck_eligible(delayed_prev_day1, after_midnight) is False
        assert fetch_whereismytrain_eta(delayed_prev_day1, after_midnight, after_midnight) is None
        assert not any(delayed_prev_day1.train_no in u for u in web_calls)

    # 4. Frontend _next_live_poll_dt ignores stale/unstarted web wakeups for Day-2 trains
    r_day2_stale = r_14309.model_copy(
        update={
            "ntes_last_updated": datetime(2026, 12, 18, 8, 30, tzinfo=IST),
            "last_checked_at": datetime(2026, 12, 18, 9, 0, tzinfo=IST),
            "suppress_closure": True,
        }
    )
    st_far = CrossingStatusResponse(
        crossing=crossing,
        state=CrossingState.CLEAR_OPEN,
        confidence=ConfidenceLevel.MEDIUM,
        evaluated_at=datetime(2026, 12, 18, 9, 30, tzinfo=IST),
        telemetry_source="irctc.dev direction-aware",
        upcoming_blocks=[],
        summary="Clear Open",
    )
    assert app_mod._next_live_poll_dt(st_far, runs=[r_day2_stale]) is None
