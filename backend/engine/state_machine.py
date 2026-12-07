"""Crossing state machine converting merged closure blocks into crossing states."""

from __future__ import annotations

from datetime import datetime, timedelta

from backend.config import (
    CLOSING_SOON_WINDOW_SEC,
    LOOKAHEAD_HOURS,
    MERGE_GAP_SEC,
    OPENED_RECENTLY_WINDOW_SEC,
    STALE_FEED_SEC,
)
from backend.engine.eta import compute_closure_window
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


def _format_train_list(block: MergedClosureBlock) -> str:
    return ", ".join(f"{t.train_no} {t.train_name} ({t.direction.value[0]})" for t in block.trains)


def _format_closure_type_and_duration(block: MergedClosureBlock) -> str:
    """Format whether a closure block is single or merged, plus ~duration and expected reopen time."""
    dur_min = max(1, round(block.duration_sec / 60))
    kind = f"merged closure ({block.train_count} trains)" if block.is_merged_cluster else "single closure"
    return f"{kind}, ~{dur_min} min closure (till {block.end.strftime('%H:%M')})"


def _ceil_min(seconds: int) -> int:
    """Round remaining seconds up to whole minutes so banner text matches countdown timer."""
    return max(1, (max(0, seconds) + 59) // 60)


def _overall_confidence(blocks: list[MergedClosureBlock], is_stale: bool) -> ConfidenceLevel:
    if is_stale or not blocks:
        return ConfidenceLevel.LOW if is_stale else ConfidenceLevel.MEDIUM
    target_trains = blocks[0].trains
    if all(t.confidence == ConfidenceLevel.HIGH for t in target_trains):
        return ConfidenceLevel.HIGH
    if any(t.confidence in (ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM) for t in target_trains):
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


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
        win = compute_closure_window(train, crossing)
        if win is None:
            continue
        if win.close_end >= recent_cutoff and win.close_start <= horizon_end:
            windows.append(win)

    merged_blocks = merge_closure_windows(windows, merge_gap_sec=merge_gap_sec)
    is_stale = telemetry_age_sec > STALE_FEED_SEC

    active_block = next((b for b in merged_blocks if b.start <= now <= b.end), None)
    upcoming_blocks = [b for b in merged_blocks if b.start > now]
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
            ),
        )

    if next_block is not None:
        sec_until_close = max(0, int((next_block.start - now).total_seconds()))
        if sec_until_close <= closing_soon_window_sec:
            mins = _ceil_min(sec_until_close)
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
                ),
            )

    if last_recent_block is not None:
        clear_open_at = last_recent_block.end + timedelta(seconds=opened_recently_window_sec)
        sec_until_clear = max(0, int((clear_open_at - now).total_seconds()))
        mins_since_open = max(0, int((now - last_recent_block.end).total_seconds()) // 60)
        next_note = ""
        if next_block is not None:
            mins_to_next = _ceil_min(int((next_block.start - now).total_seconds()))
            next_note = (
                f" · Next closure at {next_block.start.strftime('%H:%M')} "
                f"(in ~{mins_to_next} min · {_format_closure_type_and_duration(next_block)}: "
                f"{_format_train_list(next_block)})"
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
        mins_away = _ceil_min(sec_until_close)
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
                f"Clear Open · Next closure at {next_block.start.strftime('%H:%M')} "
                f"(in ~{mins_away} min · {_format_closure_type_and_duration(next_block)}: "
                f"{_format_train_list(next_block)})"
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
