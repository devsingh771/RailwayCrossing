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


def test_tier2_non_stopping_caps_terminal_padding() -> None:
    """Southbound non-stop trains with heavy GZB arrival padding (e.g. 14310 76m, 22458 46m)
    must use capped unpadded corridor run time instead of absorbing terminal padding into MDNR ETA."""
    fatak = get_primary_crossing()

    # 14310: MTC 11:30 -> GZB 12:46 (76m padded!). Capped EXPRESS = 42m -> 11:30 + 0.4304 * 42m ≈ 11:48:04
    ujjaini_south = TrainRun(
        train_no="14310",
        name="Rishikesh - Indore/LMNR Exp",
        category="EXPRESS",
        direction=Direction.SOUTH,
        halts_at_mdnr=False,
        has_live_anchor=False,
        station_times={
            "MTC": {"dep": datetime(2026, 12, 2, 11, 30, tzinfo=IST)},
            "GZB": {"arr": datetime(2026, 12, 2, 12, 46, tzinfo=IST)},
        },
    )
    w_14310 = compute_closure_window(ujjaini_south, fatak)
    assert w_14310 is not None
    assert datetime(2026, 12, 2, 11, 47, tzinfo=IST) <= w_14310.eta_crossing <= datetime(2026, 12, 2, 11, 49, tzinfo=IST)

    # 22458: MTC 10:39 -> GZB 11:25 (46m padded!). Capped VANDE_BHARAT = 34m -> 10:39 + 0.4304 * 34m ≈ 10:53:38
    vb_south = TrainRun(
        train_no="22458",
        name="Dehradun - Anand Vihar Vande Bharat",
        category="VANDE_BHARAT",
        direction=Direction.SOUTH,
        halts_at_mdnr=False,
        has_live_anchor=False,
        station_times={
            "MTC": {"dep": datetime(2026, 12, 3, 10, 39, tzinfo=IST)},
            "GZB": {"arr": datetime(2026, 12, 3, 11, 25, tzinfo=IST)},
        },
    )
    w_22458 = compute_closure_window(vb_south, fatak)
    assert w_22458 is not None
    assert datetime(2026, 12, 3, 10, 52, tzinfo=IST) <= w_22458.eta_crossing <= datetime(2026, 12, 3, 10, 55, tzinfo=IST)
