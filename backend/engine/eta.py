"""Two-tier ETA and closure window calculation for the Modinagar level crossing."""

from __future__ import annotations

from datetime import datetime, timedelta

from backend.config import (
    CLEARANCE_SEC_BY_CATEGORY,
    DEFAULT_CLEARANCE_SEC,
    DEFAULT_NONSTOP_MAX_CORRIDOR_MIN,
    LIVE_STALE_NTES_EARLY_DELAY_MIN,
    MDNR_TO_FATAK_OFFSET_SEC,
    NONSTOP_MAX_CORRIDOR_MIN_BY_CATEGORY,
    NTES_STALE_LOW_AGE_MIN,
    NTES_STALE_MEDIUM_AGE_MIN,
)
from backend.models import ClosureWindow, ConfidenceLevel, Crossing, Direction, TrainRun


def _pick_time(stop_times: dict[str, datetime] | None, prefer: str) -> datetime | None:
    if not stop_times:
        return None
    other = "arr" if prefer == "dep" else "dep"
    return stop_times.get(prefer) or stop_times.get(other)


def compute_recovery_allowance_min(
    delay_min: int,
    ntes_last_updated: datetime | None,
    now: datetime,
) -> int | None:
    """Return realistic slack recovery allowance (min) when delay > 20m and NTES > 20m stale."""
    if delay_min <= LIVE_STALE_NTES_EARLY_DELAY_MIN or ntes_last_updated is None:
        return None
    if (now - ntes_last_updated).total_seconds() / 60.0 <= NTES_STALE_MEDIUM_AGE_MIN:
        return None
    allowance = min(20, delay_min // 3)
    return allowance if allowance > 0 else None


def _cap_confidence_for_stale_ntes(
    confidence: ConfidenceLevel,
    train: TrainRun,
    now: datetime | None,
) -> ConfidenceLevel:
    """Downgrade confidence when NTES lastUpdated is stale (>20m -> max MEDIUM, >40m -> LOW)."""
    if now is None or train.ntes_last_updated is None:
        return confidence
    ntes_age_min = (now - train.ntes_last_updated).total_seconds() / 60.0
    if ntes_age_min > NTES_STALE_LOW_AGE_MIN:
        return ConfidenceLevel.LOW
    if ntes_age_min > NTES_STALE_MEDIUM_AGE_MIN and confidence == ConfidenceLevel.HIGH:
        return ConfidenceLevel.MEDIUM
    return confidence


def compute_closure_window(
    train: TrainRun,
    crossing: Crossing,
    now: datetime | None = None,
) -> ClosureWindow | None:
    """Compute crossing ETA and [close_start, close_end] interval for a single train run."""
    if train.suppress_closure:
        return None
    clearance_sec = CLEARANCE_SEC_BY_CATEGORY.get(train.category, DEFAULT_CLEARANCE_SEC)
    t_pre = timedelta(seconds=crossing.t_pre_sec)
    t_post = timedelta(seconds=clearance_sec + crossing.t_post_sec)
    fatak_offset = timedelta(seconds=MDNR_TO_FATAK_OFFSET_SEC)

    st = train.station_times
    mdnr = st.get("MDNR")

    if train.eta_crossing_override is not None:
        eta = train.eta_crossing_override
        tier = "TIER_1_FLANKING" if train.halts_at_mdnr else "TIER_2_ANCHOR"
        confidence = _cap_confidence_for_stale_ntes(
            ConfidenceLevel.HIGH if train.halts_at_mdnr else ConfidenceLevel.MEDIUM,
            train,
            now,
        )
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
            tier=tier,
            confidence=confidence,
            has_live_anchor=train.has_live_anchor,
            api_updated_at=train.api_updated_at,
            ntes_last_updated=train.ntes_last_updated,
            last_checked_at=train.last_checked_at,
            current_location_label=train.current_location_label,
        )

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

        confidence = _cap_confidence_for_stale_ntes(
            ConfidenceLevel.HIGH if train.has_live_anchor else ConfidenceLevel.MEDIUM,
            train,
            now,
        )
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
            api_updated_at=train.api_updated_at,
            ntes_last_updated=train.ntes_last_updated,
            last_checked_at=train.last_checked_at,
            current_location_label=train.current_location_label,
        )

    # Tier 2: Non-stopping express/superfast interpolated between GZB and MTC anchors
    t_gzb = _pick_time(st.get("GZB"), "dep" if train.direction == Direction.NORTH else "arr")
    t_mtc = _pick_time(st.get("MTC"), "arr" if train.direction == Direction.NORTH else "dep")
    if not t_gzb or not t_mtc:
        return None

    max_corridor_min = NONSTOP_MAX_CORRIDOR_MIN_BY_CATEGORY.get(
        train.category, DEFAULT_NONSTOP_MAX_CORRIDOR_MIN
    )
    max_corridor_dur = timedelta(minutes=max_corridor_min)
    alpha = crossing.alpha_gzb_to_mtc
    if train.direction == Direction.NORTH:
        raw_duration = t_mtc - t_gzb
        effective_duration = min(raw_duration, max_corridor_dur)
        eta = t_gzb + effective_duration * alpha
    else:
        raw_duration = t_gzb - t_mtc
        effective_duration = min(raw_duration, max_corridor_dur)
        eta = t_mtc + effective_duration * (1.0 - alpha)

    if raw_duration.total_seconds() <= 0:
        return None

    confidence = _cap_confidence_for_stale_ntes(
        ConfidenceLevel.MEDIUM if train.has_live_anchor else ConfidenceLevel.LOW,
        train,
        now,
    )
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
        api_updated_at=train.api_updated_at,
        ntes_last_updated=train.ntes_last_updated,
        last_checked_at=train.last_checked_at,
        current_location_label=train.current_location_label,
    )
