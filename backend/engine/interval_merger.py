"""Interval merging for overlapping or back-to-back double-track train closures."""

from __future__ import annotations

from datetime import timedelta

from backend.config import MERGE_GAP_SEC
from backend.models import ClosureWindow, MergedClosureBlock


def merge_closure_windows(
    windows: list[ClosureWindow],
    merge_gap_sec: int = MERGE_GAP_SEC,
) -> list[MergedClosureBlock]:
    """Sort closure windows and merge any separated by <= merge_gap_sec."""
    if not windows:
        return []

    sorted_windows = sorted(windows, key=lambda w: (w.close_start, w.close_end))
    gap = timedelta(seconds=merge_gap_sec)

    groups: list[list[ClosureWindow]] = [[sorted_windows[0]]]
    group_end = sorted_windows[0].close_end

    for w in sorted_windows[1:]:
        if w.close_start <= group_end + gap:
            groups[-1].append(w)
            if w.close_end > group_end:
                group_end = w.close_end
        else:
            groups.append([w])
            group_end = w.close_end

    blocks: list[MergedClosureBlock] = []
    for grp in groups:
        ordered_grp = sorted(grp, key=lambda w: (w.eta_crossing, w.close_start, w.close_end))
        start = min(w.close_start for w in ordered_grp)
        end = max(w.close_end for w in ordered_grp)
        blocks.append(
            MergedClosureBlock(
                start=start,
                end=end,
                duration_sec=int((end - start).total_seconds()),
                train_count=len(ordered_grp),
                trains=ordered_grp,
                is_merged_cluster=len(ordered_grp) > 1,
            )
        )
    return blocks
