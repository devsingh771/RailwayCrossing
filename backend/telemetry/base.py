"""Abstract telemetry provider interface for train running data on GZB <-> MTC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from backend.models import TrainRun


class TelemetryProvider(ABC):
    """Base interface implemented by both the simulator and live NTES/RapidAPI adapter."""

    @abstractmethod
    def get_corridor_trains(
        self,
        now: datetime,
        delays: dict[str, int] | None = None,
        ignore_day_filter: bool = False,
    ) -> tuple[list[TrainRun], str, int]:
        """Return (trains, source_label, telemetry_age_sec)."""
        raise NotImplementedError
