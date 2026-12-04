"""Two-tier ETA and closure window calculation for the Modinagar level crossing."""

from __future__ import annotations

from datetime import datetime, timedelta

from backend.config import (
    CLEARANCE_SEC_BY_CATEGORY,
    DEFAULT_CLEARANCE_SEC,
    MDNR_TO_FATAK_OFFSET_SEC,
)
from backend.models import ClosureWindow, ConfidenceLevel, Crossing, Direction, TrainRun


def _pick_time(stop_times: dict[str, datetime] | None, prefer: str) -> datetime | None:
    if not stop_times:
        return None
    other = "arr" if prefer == "dep" else "dep"
    return stop_times.get(prefer) or stop_times.get(other)


def compute_closure_window(
    train: TrainRun,
    crossing: Crossing,
) -> ClosureWindow | None:
    """Compute crossing ETA and [close_start, close_end] interval for a single train run."""
    clearance_sec = CLEARANCE_SEC_BY_CATEGORY.get(train.category, DEFAULT_CLEARANCE_SEC)
    t_pre = timedelta(seconds=crossing.t_pre_sec)
    t_post = timedelta(seconds=clearance_sec + crossing.t_post_sec)
    fatak_offset = timedelta(seconds=MDNR_TO_FATAK_OFFSET_SEC)

    st = train.station_times
    mdnr = st.get("MDNR")

    if train.halts_at_mdnr and mdnr:
        t_arr = mdnr.get("arr") or mdnr.get("dep")
        t_dep = mdnr.get("dep") or mdnr.get("arr")
        if not t_arr or not t_dep:
            return None

        if train.direction == Direction.NORTH:
            # Fatak is ~340m north of MDNR platform; closes t_pre before ETA fatak, opens after departure clears fatak.
            eta = t_dep + fatak_offset
            close_start = eta - t_pre
            close_end = eta + t_post
        else:
            # Southbound train crosses the fatak ~30s before entering MDNR platform.
            eta = t_arr - fatak_offset
            close_start = eta - t_pre
            close_end = eta + t_post

        confidence = ConfidenceLevel.HIGH if train.has_live_anchor else ConfidenceLevel.MEDIUM
        return ClosureWindow(
            train_no=train.train_no,
            train_name=train.name,
            category=train.category,
            direction=train.direction,
            halts_at_mdnr=train.halts_at_mdnr,
            delay_min=train.delay_min,
            eta_crossing=eta,
            close_start=close_start,
            close_end=close_end,
            tier="TIER_1_FLANKING",
            confidence=confidence,
            has_live_anchor=train.has_live_anchor,
        )

    # Tier 2: Non-stopping express/superfast interpolated between GZB and MTC anchors
    t_gzb = _pick_time(st.get("GZB"), "dep" if train.direction == Direction.NORTH else "arr")
    t_mtc = _pick_time(st.get("MTC"), "arr" if train.direction == Direction.NORTH else "dep")
    if not t_gzb or not t_mtc:
        return None

    alpha = crossing.alpha_gzb_to_mtc
    if train.direction == Direction.NORTH:
        run_duration = t_mtc - t_gzb
        eta = t_gzb + run_duration * alpha
    else:
        run_duration = t_gzb - t_mtc
        eta = t_mtc + run_duration * (1.0 - alpha)

    if run_duration.total_seconds() <= 0:
        return None

    confidence = ConfidenceLevel.MEDIUM if train.has_live_anchor else ConfidenceLevel.LOW
    return ClosureWindow(
        train_no=train.train_no,
        train_name=train.name,
        category=train.category,
        direction=train.direction,
        halts_at_mdnr=train.halts_at_mdnr,
        delay_min=train.delay_min,
        eta_crossing=eta,
        close_start=eta - t_pre,
        close_end=eta + t_post,
        tier="TIER_2_ANCHOR",
        confidence=confidence,
        has_live_anchor=train.has_live_anchor,
    )
