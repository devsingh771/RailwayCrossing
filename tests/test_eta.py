"""Tests for single-fatak configuration, corridor filtering, and two-tier ETA math."""

from datetime import datetime

from backend.config import IST
from backend.data_loader import get_primary_crossing, load_crossings
from backend.engine.eta import compute_closure_window
from backend.engine.filter import is_excluded_train
from backend.models import Direction, TrainRun


def test_only_single_target_fatak_configured() -> None:
    crossings = load_crossings()
    assert len(crossings) == 1
    fatak = get_primary_crossing()
    assert abs(fatak.lat - 28.830938) < 1e-6
    assert abs(fatak.lon - 77.574246) < 1e-6


def test_filter_excludes_rrts_and_hapur_trains() -> None:
    assert is_excluded_train("14511", "Nauchandi Express")
    assert is_excluded_train("14164", "Sangam Express")
    assert is_excluded_train("99901", "Namo Bharat RRTS", ["Modinagar South", "Modinagar North"])
    assert is_excluded_train("14000", "Test Train", ["GZB", "HPU", "MTC"])
    assert not is_excluded_train("12017", "Dehradun Shatabdi", ["GZB", "MTC"])


def test_tier1_halting_northbound_vs_southbound_eta() -> None:
    fatak = get_primary_crossing()
    north_run = TrainRun(
        train_no="19031",
        name="Yoga Express",
        category="EXPRESS",
        direction=Direction.NORTH,
        halts_at_mdnr=True,
        has_live_anchor=True,
        station_times={
            "MDNR": {
                "arr": datetime(2026, 12, 3, 6, 25, tzinfo=IST),
                "dep": datetime(2026, 12, 3, 6, 27, tzinfo=IST),
            }
        },
    )
    w_north = compute_closure_window(north_run, fatak)
    assert w_north is not None
    assert w_north.tier == "TIER_1_FLANKING"
    # Northbound closes 8m (480s) before ETA fatak and passes fatak ~30s after MDNR departure
    assert w_north.close_start < north_run.station_times["MDNR"]["arr"]
    assert int((w_north.eta_crossing - w_north.close_start).total_seconds()) == 480
    assert w_north.eta_crossing > north_run.station_times["MDNR"]["dep"]

    south_run = TrainRun(
        train_no="14662",
        name="Shalimar Malani Express",
        category="EXPRESS",
        direction=Direction.SOUTH,
        halts_at_mdnr=True,
        has_live_anchor=True,
        station_times={
            "MDNR": {
                "arr": datetime(2026, 12, 3, 9, 18, tzinfo=IST),
                "dep": datetime(2026, 12, 3, 9, 20, tzinfo=IST),
            }
        },
    )
    w_south = compute_closure_window(south_run, fatak)
    assert w_south is not None
    assert w_south.eta_crossing < south_run.station_times["MDNR"]["arr"]


def test_tier2_non_stopping_shatabdi_interpolation() -> None:
    fatak = get_primary_crossing()
    shatabdi = TrainRun(
        train_no="12017",
        name="New Delhi - Dehradun Shatabdi",
        category="SHATABDI",
        direction=Direction.NORTH,
        halts_at_mdnr=False,
        has_live_anchor=True,
        station_times={
            "GZB": {"dep": datetime(2026, 12, 3, 7, 29, tzinfo=IST)},
            "MTC": {"arr": datetime(2026, 12, 3, 8, 1, tzinfo=IST)},
        },
    )
    win = compute_closure_window(shatabdi, fatak)
    assert win is not None
    assert win.tier == "TIER_2_ANCHOR"
    # 07:29 + 0.5696 * 32m ≈ 07:47:13
    assert datetime(2026, 12, 3, 7, 45, tzinfo=IST) <= win.eta_crossing <= datetime(2026, 12, 3, 7, 52, tzinfo=IST)
