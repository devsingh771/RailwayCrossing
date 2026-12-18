"""Tests for double-track interval merging and peak-hour cluster handling."""

from datetime import datetime, timedelta

from backend.config import IST
from backend.data_loader import get_primary_crossing
from backend.engine.interval_merger import merge_closure_windows
from backend.engine.state_machine import evaluate_crossing_state
from backend.models import ClosureWindow, ConfidenceLevel, CrossingState, Direction
from backend.telemetry.simulator import SimulatorTelemetryProvider


def test_merge_overlapping_and_close_windows() -> None:
    t0 = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    w1 = ClosureWindow(
        train_no="14662",
        train_name="Shalimar Malani Express",
        category="EXPRESS",
        direction=Direction.SOUTH,
        halts_at_mdnr=True,
        delay_min=0,
        eta_crossing=datetime(2026, 12, 3, 9, 17, 30, tzinfo=IST),
        close_start=datetime(2026, 12, 3, 9, 14, tzinfo=IST),
        close_end=datetime(2026, 12, 3, 9, 18, 40, tzinfo=IST),
        tier="TIER_1_FLANKING",
        confidence=ConfidenceLevel.HIGH,
    )
    # Second train closes 60 seconds after w1 ends -> <= 90s gap -> should merge
    w2 = ClosureWindow(
        train_no="12056",
        train_name="Jan Shatabdi",
        category="JAN_SHATABDI",
        direction=Direction.SOUTH,
        halts_at_mdnr=False,
        delay_min=0,
        eta_crossing=datetime(2026, 12, 3, 9, 23, 10, tzinfo=IST),
        close_start=datetime(2026, 12, 3, 9, 19, 40, tzinfo=IST),
        close_end=datetime(2026, 12, 3, 9, 24, 10, tzinfo=IST),
        tier="TIER_2_ANCHOR",
        confidence=ConfidenceLevel.MEDIUM,
    )
    # Third train is 15 minutes later -> separate block
    w3 = ClosureWindow(
        train_no="64555",
        train_name="GZB-MTC MEMU",
        category="MEMU",
        direction=Direction.NORTH,
        halts_at_mdnr=True,
        delay_min=0,
        eta_crossing=datetime(2026, 12, 3, 9, 36, 30, tzinfo=IST),
        close_start=datetime(2026, 12, 3, 9, 32, 0, tzinfo=IST),
        close_end=datetime(2026, 12, 3, 9, 37, 30, tzinfo=IST),
        tier="TIER_1_FLANKING",
        confidence=ConfidenceLevel.HIGH,
    )

    blocks = merge_closure_windows([w3, w1, w2], merge_gap_sec=90)
    assert len(blocks) == 2
    assert blocks[0].is_merged_cluster is True
    assert blocks[0].train_count == 2
    assert [t.train_no for t in blocks[0].trains] == ["14662", "12056"]
    assert blocks[1].is_merged_cluster is False
    assert blocks[1].start > t0


def test_morning_peak_cluster_state_transitions() -> None:
    crossing = get_primary_crossing()
    sim = SimulatorTelemetryProvider()

    # 10:34 AM (Thursday) — 14522 halting at MDNR (10:34-10:35)
    now_closed = datetime(2026, 12, 3, 10, 34, tzinfo=IST)
    runs, src, age = sim.get_corridor_trains(now=now_closed)
    status = evaluate_crossing_state(crossing, runs, now_closed, src, age)
    assert status.state == CrossingState.CLOSED
    assert status.active_block is not None
    assert any(t.train_no == "14522" for t in status.active_block.trains)

    # 09:06 AM — 3.5 min before 14662 closes gate (~09:09:30 with 8-min lead) -> CLOSING_SOON
    now_soon = datetime(2026, 12, 3, 9, 6, tzinfo=IST)
    runs_soon, src, age = sim.get_corridor_trains(now=now_soon)
    status_soon = evaluate_crossing_state(crossing, runs_soon, now_soon, src, age)
    assert status_soon.state == CrossingState.CLOSING_SOON
    assert status_soon.countdown_sec is not None and status_soon.countdown_sec <= 300


def test_stale_telemetry_returns_unknown() -> None:
    crossing = get_primary_crossing()
    now = datetime(2026, 12, 3, 9, 18, tzinfo=IST)
    status = evaluate_crossing_state(
        crossing=crossing,
        trains=[],
        now=now,
        telemetry_source="live_api (unreachable)",
        telemetry_age_sec=999,
    )
    assert status.state == CrossingState.UNKNOWN


def test_opened_recently_then_clear_open_and_override() -> None:
    crossing = get_primary_crossing()
    sim = SimulatorTelemetryProvider()

    # 14304 (Southbound) clears fatak ~12:59:35, next train 14332 is at 13:32 ->
    # at 13:02:00 (~2.5 min after close_end) state is OPENED_RECENTLY
    now_recent = datetime(2026, 12, 3, 13, 2, tzinfo=IST)
    runs_recent, src, age = sim.get_corridor_trains(now=now_recent)
    status_recent = evaluate_crossing_state(crossing, runs_recent, now_recent, src, age)
    assert status_recent.state == CrossingState.OPENED_RECENTLY
    assert "Next closure at " in status_recent.summary
    assert "(in ~" not in status_recent.summary
    assert "14332" in status_recent.summary and "Kalka" in status_recent.summary

    # At 13:12:00 (>10 min after 14304 cleared) state transitions to CLEAR_OPEN
    now_clear = datetime(2026, 12, 3, 13, 12, tzinfo=IST)
    runs_clear, src, age = sim.get_corridor_trains(now=now_clear)
    status_clear = evaluate_crossing_state(crossing, runs_clear, now_clear, src, age)
    assert status_clear.state == CrossingState.CLEAR_OPEN

    # 19031 clears ~06:28:40, but 64558 closes at ~06:37:00 ->
    # at 06:32:00 (within 5 min of 06:37:00), CLOSING_SOON automatically overrides OPENED_RECENTLY
    now_override = datetime(2026, 12, 3, 6, 32, tzinfo=IST)
    runs_ov, src, age = sim.get_corridor_trains(now=now_override)
    status_ov = evaluate_crossing_state(crossing, runs_ov, now_override, src, age)
    assert status_ov.state == CrossingState.CLOSING_SOON


def test_clear_open_and_closing_soon_round_minutes_consistently() -> None:
    crossing = get_primary_crossing()
    sim = SimulatorTelemetryProvider()
    # 14332 closes at 13:23:30 on Thu (ETA 13:31:30 - 8m); at 13:14:35 remaining is 8m 55s -> countdown_sec=535
    now = datetime(2026, 12, 3, 13, 14, 35, tzinfo=IST)
    runs, src, age = sim.get_corridor_trains(now=now)
    st = evaluate_crossing_state(crossing, runs, now, src, age)
    assert st.state == CrossingState.CLEAR_OPEN
    assert st.countdown_sec == 535
    assert "Next closure at 13:23" in st.summary
    next_part = st.summary.split(" · ")[1]
    assert "(in ~" not in next_part
    assert len(st.upcoming_blocks) >= 2
    second_blk = st.upcoming_blocks[1]
    expected_second_min = (int((second_blk.start - now).total_seconds()) + 59) // 60
    assert (
        f"Second next closure at {second_blk.start.strftime('%H:%M')} (in ~{expected_second_min} min"
        in st.summary
    )

    # In CLOSING_SOON (13:19:35, remaining 3m 55s -> ceil = 4 min), summary matches rounded countdown
    now_soon = datetime(2026, 12, 3, 13, 19, 35, tzinfo=IST)
    runs_s, src_s, age_s = sim.get_corridor_trains(now=now_soon)
    st_soon = evaluate_crossing_state(crossing, runs_s, now_soon, src_s, age_s)
    assert st_soon.state == CrossingState.CLOSING_SOON
    expected_min = (st_soon.countdown_sec + 59) // 60
    assert f"Closing in ~{expected_min} min" in st_soon.summary


def test_next_closure_summary_shows_single_vs_merged_and_duration() -> None:
    from backend.models import TrainRun

    crossing = get_primary_crossing()

    def _make_train(train_no: str, name: str, direction: Direction, dep_hm: str) -> TrainRun:
        hh, mm = map(int, dep_hm.split(":"))
        dt = datetime(2026, 12, 3, hh, mm, tzinfo=IST)
        return TrainRun(
            train_no=train_no,
            name=name,
            category="EXPRESS",
            direction=direction,
            halts_at_mdnr=True,
            delay_min=0,
            station_times={"MDNR": {"arr": dt, "dep": dt + timedelta(minutes=1)}},
            corridor_status="UPCOMING",
        )

    # 1. Single closure upcoming (CLEAR_OPEN -> Next closure mentions single closure, ~min, till HH:MM)
    now = datetime(2026, 12, 3, 14, 0, tzinfo=IST)
    t_single = _make_train("14682", "Jalandhar Exp", Direction.NORTH, "14:20")
    st_single = evaluate_crossing_state(crossing, [t_single], now, "simulator", 0)
    assert st_single.state == CrossingState.CLEAR_OPEN
    assert st_single.next_block is not None and st_single.next_block.is_merged_cluster is False
    assert "single closure" in st_single.summary
    assert "min closure" in st_single.summary
    assert f"till {st_single.next_block.end.strftime('%H:%M')}" in st_single.summary

    # 2. Merged closure upcoming (two trains closing within 90s gap -> merged closure (2 trains))
    t_m1 = _make_train("14662", "Shalimar Exp", Direction.NORTH, "14:20")
    t_m2 = _make_train("14522", "Ambala Int", Direction.SOUTH, "14:26")
    st_merged = evaluate_crossing_state(crossing, [t_m1, t_m2], now, "simulator", 0)
    assert st_merged.state == CrossingState.CLEAR_OPEN
    assert st_merged.next_block is not None and st_merged.next_block.is_merged_cluster is True
    assert "merged closure (2 trains)" in st_merged.summary
    assert "min closure" in st_merged.summary
    assert f"till {st_merged.next_block.end.strftime('%H:%M')}" in st_merged.summary

    # 2b. CLEAR_OPEN with two separated blocks also shows Second next closure
    t_second = _make_train("64556", "MEMU", Direction.SOUTH, "14:55")
    st_clear_two = evaluate_crossing_state(crossing, [t_single, t_second], now, "simulator", 0)
    assert st_clear_two.state == CrossingState.CLEAR_OPEN
    second_blk = st_clear_two.upcoming_blocks[1]
    expected_second_hm = second_blk.start.strftime("%H:%M")
    expected_second_min = (int((second_blk.start - now).total_seconds()) + 59) // 60
    assert f"Second next closure at {expected_second_hm} (in ~{expected_second_min} min" in st_clear_two.summary

    # 3. CLOSING_SOON also mentions closure type, duration, reopen time, and following closure if present
    now_soon = datetime(2026, 12, 3, 14, 11, tzinfo=IST)
    st_soon = evaluate_crossing_state(crossing, [t_m1, t_m2], now_soon, "simulator", 0)
    assert st_soon.state == CrossingState.CLOSING_SOON
    assert "merged closure (2 trains)" in st_soon.summary
    assert f"till {st_soon.next_block.end.strftime('%H:%M')}" in st_soon.summary

    t_next = _make_train("64555", "MEMU", Direction.SOUTH, "14:55")
    st_soon_with_next = evaluate_crossing_state(crossing, [t_single, t_next], now_soon, "simulator", 0)
    assert st_soon_with_next.state == CrossingState.CLOSING_SOON
    following_blk = st_soon_with_next.upcoming_blocks[1]
    expected_follow_hm = following_blk.start.strftime("%H:%M")
    expected_follow_min = (int((following_blk.start - now_soon).total_seconds()) + 59) // 60
    assert f"Next closure at {expected_follow_hm} (in ~{expected_follow_min} min" in st_soon_with_next.summary

    # 4. CLOSED mentions next closure time and remaining time from now when upcoming train exists
    t_next = _make_train("64555", "MEMU", Direction.SOUTH, "14:55")
    now_closed = datetime(2026, 12, 3, 14, 18, tzinfo=IST)
    st_closed = evaluate_crossing_state(crossing, [t_single, t_next], now_closed, "simulator", 0)
    assert st_closed.state == CrossingState.CLOSED
    assert st_closed.next_block is not None
    expected_next_hm = st_closed.next_block.start.strftime("%H:%M")
    expected_in_min = (int((st_closed.next_block.start - now_closed).total_seconds()) + 59) // 60
    assert f"Next closure at {expected_next_hm} (in ~{expected_in_min} min" in st_closed.summary


def test_stale_ntes_downgrades_confidence_and_flags_summary() -> None:
    from backend.engine.eta import compute_closure_window
    from backend.models import TrainRun

    crossing = get_primary_crossing()
    now = datetime(2026, 12, 3, 14, 0, tzinfo=IST)
    dep = datetime(2026, 12, 3, 14, 25, tzinfo=IST)

    def _live_halting_train(train_no: str, ntes_age_min: int) -> TrainRun:
        return TrainRun(
            train_no=train_no,
            name="Test Exp",
            category="EXPRESS",
            direction=Direction.NORTH,
            halts_at_mdnr=True,
            delay_min=0,
            station_times={"MDNR": {"arr": dep, "dep": dep + timedelta(minutes=1)}},
            corridor_status="UPCOMING",
            has_live_anchor=True,
            ntes_last_updated=now - timedelta(minutes=ntes_age_min),
        )

    # 1. Fresh NTES (10m <= 20m) -> HIGH confidence, no warning
    t_fresh = _live_halting_train("14682", 10)
    assert compute_closure_window(t_fresh, crossing, now=now).confidence == ConfidenceLevel.HIGH
    st_fresh = evaluate_crossing_state(crossing, [t_fresh], now, "irctc.dev", 0)
    assert st_fresh.confidence == ConfidenceLevel.HIGH
    assert "⚠️ NTES" not in st_fresh.summary

    # 2. Stale NTES (26m > 20m) -> capped at MEDIUM, banner flags warning
    t_med = _live_halting_train("14682", 26)
    assert compute_closure_window(t_med, crossing, now=now).confidence == ConfidenceLevel.MEDIUM
    st_med = evaluate_crossing_state(crossing, [t_med], now, "irctc.dev", 0)
    assert st_med.confidence == ConfidenceLevel.MEDIUM
    assert "⚠️ NTES 26m old — train position may be delayed further" in st_med.summary

    # 3. Very stale NTES (45m > 40m) -> capped at LOW even when halting/live or merged with fresh train
    t_low = _live_halting_train("14522", 45)
    assert compute_closure_window(t_low, crossing, now=now).confidence == ConfidenceLevel.LOW
    st_low = evaluate_crossing_state(crossing, [t_fresh, t_low], now, "irctc.dev", 0)
    assert st_low.confidence == ConfidenceLevel.LOW
    assert "⚠️ NTES 45m old — train position may be delayed further" in st_low.summary

    # 4. Early-arrival recovery allowance when delay > 20m AND NTES > 20m stale
    from backend.engine.eta import compute_recovery_allowance_min

    assert compute_recovery_allowance_min(15, now - timedelta(minutes=30), now) is None  # delay <= 20
    assert compute_recovery_allowance_min(60, now - timedelta(minutes=10), now) is None  # NTES fresh
    assert compute_recovery_allowance_min(45, now - timedelta(minutes=30), now) == 15  # min(20, 45//3)
    assert compute_recovery_allowance_min(90, now - timedelta(minutes=45), now) == 20  # capped at 20

    t_late_stale = TrainRun(
        train_no="18477",
        name="Kalinga Utkal Express",
        category="EXPRESS",
        direction=Direction.NORTH,
        halts_at_mdnr=False,
        delay_min=60,
        eta_crossing_override=now + timedelta(minutes=38),  # ETA 14:38 -> closes 14:30; recovery 20m -> 14:10
        station_times={"MDNR": {"arr": dep, "dep": dep + timedelta(minutes=1)}},
        corridor_status="UPCOMING",
        has_live_anchor=True,
        ntes_last_updated=now - timedelta(minutes=35),
    )
    st_recovery = evaluate_crossing_state(crossing, [t_late_stale], now, "irctc.dev", 0)
    assert st_recovery.state == CrossingState.CLEAR_OPEN
    assert "could close from ~14:10 if late train recovers slack" in st_recovery.summary


def test_merged_closure_trains_ordered_by_closest_eta() -> None:
    """Multiple trains in a merged closure are ordered by closest upcoming ETA first."""
    from backend.models import TrainRun

    crossing = get_primary_crossing()

    def _run(train_no: str, name: str, eta: datetime) -> TrainRun:
        return TrainRun(
            train_no=train_no,
            name=name,
            category="EXPRESS",
            direction=Direction.SOUTH,
            halts_at_mdnr=True,
            delay_min=0,
            eta_crossing_override=eta,
            station_times={"MDNR": {"arr": eta, "dep": eta + timedelta(minutes=1)}},
            corridor_status="UPCOMING",
            has_live_anchor=True,
        )

    t_first = datetime(2026, 12, 18, 10, 14, tzinfo=IST)
    t_second = datetime(2026, 12, 18, 10, 22, tzinfo=IST)
    t_third = datetime(2026, 12, 18, 10, 28, tzinfo=IST)
    # Pass out of order to confirm sorting by closest ETA
    runs = [
        _run("12056", "Jan Shatabdi", t_third),
        _run("64555", "MEMU", t_first),
        _run("18478", "Utkal Exp", t_second),
    ]

    # Before the cluster starts (09:51): closest upcoming ETA first -> 64555, 18478, 12056
    now_before = datetime(2026, 12, 18, 9, 51, tzinfo=IST)
    st_before = evaluate_crossing_state(crossing, runs, now_before, "irctc.dev", 0)
    assert st_before.next_block is not None
    assert [t.train_no for t in st_before.next_block.trains] == ["64555", "18478", "12056"]
    assert st_before.summary.index("64555") < st_before.summary.index("18478") < st_before.summary.index("12056")

    # Mid-closure (10:18, after 64555 at 10:14 already crossed): closest upcoming ETA 18478 (10:22) comes first
    now_mid = datetime(2026, 12, 18, 10, 18, tzinfo=IST)
    st_mid = evaluate_crossing_state(crossing, runs, now_mid, "irctc.dev", 0)
    assert st_mid.state == CrossingState.CLOSED
    assert st_mid.active_block is not None
    assert [t.train_no for t in st_mid.active_block.trains] == ["18478", "12056", "64555"]
    assert st_mid.summary.index("18478") < st_mid.summary.index("12056") < st_mid.summary.index("64555")
