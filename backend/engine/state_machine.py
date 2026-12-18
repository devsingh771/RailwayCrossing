"""Crossing state machine converting merged closure blocks into crossing states."""

from __future__ import annotations

from datetime import datetime, timedelta

from backend.config import (
    CLOSING_SOON_WINDOW_SEC,
    LOOKAHEAD_HOURS,
    MERGE_GAP_SEC,
    NTES_STALE_LOW_AGE_MIN,
    NTES_STALE_MEDIUM_AGE_MIN,
    OPENED_RECENTLY_WINDOW_SEC,
    STALE_FEED_SEC,
)
from backend.engine.eta import compute_closure_window, compute_recovery_allowance_min
from backend.engine.interval_merger import merge_closure_windows
from backend.models import (
    ClosureWindow,
    ConfidenceLevel,
    Crossing,
    CrossingState,
    CrossingStatusResponse,
    MergedClosureBlock,
    TrainRun,
)


def _order_block_trains_by_closest_eta(
    block: MergedClosureBlock,
    now: datetime,
) -> MergedClosureBlock:
    """Return a copy of `block` with trains ordered by closest upcoming ETA to `now` first."""
    cutoff = now - timedelta(seconds=30)
    ordered = sorted(
        block.trains,
        key=lambda t: (
            0 if t.eta_crossing >= cutoff else 1,
            abs((t.eta_crossing - now).total_seconds()),
            t.eta_crossing,
        ),
    )
    if ordered == block.trains:
        return block
    return block.model_copy(update={"trains": ordered})


def _format_train_list(block: MergedClosureBlock) -> str:
    return ", ".join(f"{t.train_no} {t.train_name} ({t.direction.value[0]})" for t in block.trains)


def _format_closure_type_and_duration(block: MergedClosureBlock) -> str:
    """Format whether a closure block is single or merged, plus ~duration and expected reopen time."""
    dur_min = max(1, round(block.duration_sec / 60))
    kind = f"merged closure ({block.train_count} trains)" if block.is_merged_cluster else "single closure"
    return f"{kind}, ~{dur_min} min closure (till {block.end.strftime('%H:%M')})"


def _format_next_closure_note(
    next_block: MergedClosureBlock,
    now: datetime,
    *,
    include_remaining_min: bool = False,
    label: str = "Next closure",
) -> str:
    prefix = ""
    if include_remaining_min:
        mins_to_next = _ceil_min(int((next_block.start - now).total_seconds()))
        prefix = f"in ~{mins_to_next} min · "
    return (
        f"{label} at {next_block.start.strftime('%H:%M')} "
        f"({prefix}{_format_closure_type_and_duration(next_block)}: "
        f"{_format_train_list(next_block)})"
    )


def _ceil_min(seconds: int) -> int:
    """Round remaining seconds up to whole minutes so banner text matches countdown timer."""
    return max(1, (max(0, seconds) + 59) // 60)


def _max_stale_ntes_age_min(block: MergedClosureBlock | None, now: datetime | None) -> int | None:
    """Return worst NTES age (whole minutes) if any train in `block` has NTES age > 20m."""
    if block is None or now is None:
        return None
    max_age_sec: float | None = None
    for tr in block.trains:
        if tr.ntes_last_updated is None:
            continue
        age_sec = (now - tr.ntes_last_updated).total_seconds()
        if age_sec / 60.0 > NTES_STALE_MEDIUM_AGE_MIN:
            if max_age_sec is None or age_sec > max_age_sec:
                max_age_sec = age_sec
    return int(max_age_sec // 60) if max_age_sec is not None else None


def _format_stale_ntes_warning(block: MergedClosureBlock | None, now: datetime) -> str:
    age_min = _max_stale_ntes_age_min(block, now)
    if age_min is None:
        return ""
    return f" · ⚠️ NTES {age_min}m old — train position may be delayed further"


def _format_early_recovery_warning(block: MergedClosureBlock | None, now: datetime) -> str:
    """Warn if an upcoming stale+delayed train could close earlier by recovering schedule slack."""
    if block is None:
        return ""
    earliest_close: datetime | None = None
    for tr in block.trains:
        allowance = compute_recovery_allowance_min(tr.delay_min, tr.ntes_last_updated, now)
        if allowance is None:
            continue
        candidate = tr.close_start - timedelta(minutes=allowance)
        if earliest_close is None or candidate < earliest_close:
            earliest_close = candidate
    if earliest_close is None:
        return ""
    if earliest_close <= now:
        return " · could close early anytime if late train recovers slack"
    return f" · could close from ~{earliest_close.strftime('%H:%M')} if late train recovers slack"


def _overall_confidence(
    blocks: list[MergedClosureBlock],
    is_stale: bool,
    now: datetime | None = None,
) -> ConfidenceLevel:
    if is_stale or not blocks:
        return ConfidenceLevel.LOW if is_stale else ConfidenceLevel.MEDIUM
    target_block = blocks[0]
    target_trains = target_block.trains
    if all(t.confidence == ConfidenceLevel.HIGH for t in target_trains):
        conf = ConfidenceLevel.HIGH
    elif any(t.confidence in (ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM) for t in target_trains):
        conf = ConfidenceLevel.MEDIUM
    else:
        conf = ConfidenceLevel.LOW

    stale_age_min = _max_stale_ntes_age_min(target_block, now)
    if stale_age_min is not None:
        if stale_age_min > NTES_STALE_LOW_AGE_MIN:
            return ConfidenceLevel.LOW
        if stale_age_min > NTES_STALE_MEDIUM_AGE_MIN and conf == ConfidenceLevel.HIGH:
            return ConfidenceLevel.MEDIUM
    return conf


def evaluate_crossing_state(
    crossing: Crossing,
    trains: list[TrainRun],
    now: datetime,
    telemetry_source: str,
    telemetry_age_sec: int = 0,
    closing_soon_window_sec: int = CLOSING_SOON_WINDOW_SEC,
    opened_recently_window_sec: int = OPENED_RECENTLY_WINDOW_SEC,
    merge_gap_sec: int = MERGE_GAP_SEC,
    lookahead_hours: int = LOOKAHEAD_HOURS,
) -> CrossingStatusResponse:
    """Evaluate current state (CLOSED > CLOSING_SOON > OPENED_RECENTLY > CLEAR_OPEN) and upcoming closures."""
    horizon_end = now + timedelta(hours=lookahead_hours)
    recent_cutoff = now - timedelta(seconds=opened_recently_window_sec)

    windows: list[ClosureWindow] = []
    for train in trains:
        win = compute_closure_window(train, crossing, now=now)
        if win is None:
            continue
        if win.close_end >= recent_cutoff and win.close_start <= horizon_end:
            windows.append(win)

    merged_blocks = merge_closure_windows(windows, merge_gap_sec=merge_gap_sec)
    is_stale = telemetry_age_sec > STALE_FEED_SEC

    raw_active = next((b for b in merged_blocks if b.start <= now <= b.end), None)
    active_block = (
        _order_block_trains_by_closest_eta(raw_active, now) if raw_active is not None else None
    )
    upcoming_blocks = [
        _order_block_trains_by_closest_eta(b, now) for b in merged_blocks if b.start > now
    ]
    next_block = upcoming_blocks[0] if upcoming_blocks else None
    recent_blocks = [
        b
        for b in merged_blocks
        if b.end < now and (now - b.end).total_seconds() <= opened_recently_window_sec
    ]
    last_recent_block = recent_blocks[-1] if recent_blocks else None

    confidence = _overall_confidence(
        [active_block] if active_block else upcoming_blocks,
        is_stale=is_stale,
        now=now,
    )

    if is_stale:
        return CrossingStatusResponse(
            crossing=crossing,
            state=CrossingState.UNKNOWN,
            confidence=ConfidenceLevel.LOW,
            evaluated_at=now,
            telemetry_source=telemetry_source,
            active_block=active_block,
            next_block=next_block,
            upcoming_blocks=upcoming_blocks,
            summary=f"Live feed unavailable ({telemetry_source}); showing scheduled closure estimates below.",
        )

    if active_block is not None:
        countdown = max(0, int((active_block.end - now).total_seconds()))
        mins = _ceil_min(countdown)
        dur_min = max(1, round(active_block.duration_sec / 60))
        cluster_note = (
            f" (merged closure, {active_block.train_count} trains)"
            if active_block.is_merged_cluster
            else " (single closure)"
        )
        next_note = (
            f" · {_format_next_closure_note(next_block, now, include_remaining_min=True)}"
            f"{_format_early_recovery_warning(next_block, now)}"
            if next_block is not None
            else ""
        )
        return CrossingStatusResponse(
            crossing=crossing,
            state=CrossingState.CLOSED,
            confidence=confidence,
            evaluated_at=now,
            telemetry_source=telemetry_source,
            countdown_sec=countdown,
            next_change_at=active_block.end,
            active_block=active_block,
            next_block=next_block,
            upcoming_blocks=upcoming_blocks,
            summary=(
                f"Gate likely CLOSED{cluster_note} · Opens in ~{mins} min "
                f"(till {active_block.end.strftime('%H:%M')}, ~{dur_min} min total) · "
                f"Trains: {_format_train_list(active_block)}"
                f"{next_note}"
                f"{_format_stale_ntes_warning(active_block, now)}"
            ),
        )

    if next_block is not None:
        sec_until_close = max(0, int((next_block.start - now).total_seconds()))
        if sec_until_close <= closing_soon_window_sec:
            mins = _ceil_min(sec_until_close)
            following_block = upcoming_blocks[1] if len(upcoming_blocks) > 1 else None
            following_note = (
                f" · {_format_next_closure_note(following_block, now, include_remaining_min=True)}"
                f"{_format_early_recovery_warning(following_block, now)}"
                if following_block is not None
                else ""
            )
            return CrossingStatusResponse(
                crossing=crossing,
                state=CrossingState.CLOSING_SOON,
                confidence=confidence,
                evaluated_at=now,
                telemetry_source=telemetry_source,
                countdown_sec=sec_until_close,
                next_change_at=next_block.start,
                next_block=next_block,
                upcoming_blocks=upcoming_blocks,
                summary=(
                    f"Closing in ~{mins} min (at {next_block.start.strftime('%H:%M')}, "
                    f"{_format_closure_type_and_duration(next_block)}) · "
                    f"Approaching: {_format_train_list(next_block)}"
                    f"{following_note}"
                    f"{_format_stale_ntes_warning(next_block, now)}"
                ),
            )

    if last_recent_block is not None:
        clear_open_at = last_recent_block.end + timedelta(seconds=opened_recently_window_sec)
        sec_until_clear = max(0, int((clear_open_at - now).total_seconds()))
        mins_since_open = max(0, int((now - last_recent_block.end).total_seconds()) // 60)
        next_note = (
            f" · {_format_next_closure_note(next_block, now)}"
            f"{_format_early_recovery_warning(next_block, now)}"
            f"{_format_stale_ntes_warning(next_block, now)}"
            if next_block is not None
            else ""
        )
        return CrossingStatusResponse(
            crossing=crossing,
            state=CrossingState.OPENED_RECENTLY,
            confidence=confidence,
            evaluated_at=now,
            telemetry_source=telemetry_source,
            countdown_sec=sec_until_clear,
            next_change_at=clear_open_at,
            next_block=next_block,
            upcoming_blocks=upcoming_blocks,
            summary=(
                f"Opened recently (~{mins_since_open} min ago · Cleared: {_format_train_list(last_recent_block)})"
                f" · Clear Open at {clear_open_at.strftime('%H:%M')}{next_note}"
            ),
        )

    if next_block is not None:
        sec_until_close = max(0, int((next_block.start - now).total_seconds()))
        following_block = upcoming_blocks[1] if len(upcoming_blocks) > 1 else None
        following_note = (
            f" · {_format_next_closure_note(following_block, now, include_remaining_min=True, label='Second next closure')}"
            f"{_format_early_recovery_warning(following_block, now)}"
            if following_block is not None
            else ""
        )
        return CrossingStatusResponse(
            crossing=crossing,
            state=CrossingState.CLEAR_OPEN,
            confidence=confidence,
            evaluated_at=now,
            telemetry_source=telemetry_source,
            countdown_sec=sec_until_close,
            next_change_at=next_block.start,
            next_block=next_block,
            upcoming_blocks=upcoming_blocks,
            summary=(
                f"Clear Open · {_format_next_closure_note(next_block, now)}"
                f"{_format_early_recovery_warning(next_block, now)}"
                f"{_format_stale_ntes_warning(next_block, now)}"
                f"{following_note}"
            ),
        )

    return CrossingStatusResponse(
        crossing=crossing,
        state=CrossingState.CLEAR_OPEN,
        confidence=ConfidenceLevel.MEDIUM,
        evaluated_at=now,
        telemetry_source=telemetry_source,
        upcoming_blocks=[],
        summary=f"Clear Open · No scheduled trains in the next {lookahead_hours} hours.",
    )
