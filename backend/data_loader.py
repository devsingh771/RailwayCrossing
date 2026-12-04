"""Static JSON loaders and time-parsing helpers for corridor, crossing, and train chart data."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from functools import lru_cache

from backend.config import DATA_DIR, IST
from backend.models import Corridor, Crossing, TrainSchedule


@lru_cache(maxsize=1)
def load_corridor() -> Corridor:
    raw = json.loads((DATA_DIR / "corridor.json").read_text(encoding="utf-8"))
    return Corridor(**raw)


@lru_cache(maxsize=1)
def load_crossings() -> list[Crossing]:
    raw = json.loads((DATA_DIR / "crossings.json").read_text(encoding="utf-8"))
    return [Crossing(**item) for item in raw["crossings"]]


def get_primary_crossing() -> Crossing:
    crossings = [c for c in load_crossings() if c.is_active]
    if not crossings:
        raise ValueError("No active crossing configured in data/crossings.json")
    return crossings[0]


@lru_cache(maxsize=1)
def load_train_chart() -> list[TrainSchedule]:
    raw = json.loads((DATA_DIR / "modinagar_trains.json").read_text(encoding="utf-8"))
    return [TrainSchedule(**item) for item in raw["trains"]]


def parse_hhmm(hhmm: str, service_date: date) -> datetime:
    """Parse 'HH:MM' on a given IST service date."""
    hour, minute = map(int, hhmm.split(":"))
    return datetime.combine(service_date, time(hour=hour, minute=minute), tzinfo=IST)


def build_dated_station_times(
    schedule: dict[str, dict[str, str]] | dict,
    service_date: date,
    station_order: list[str],
    delay_min: int = 0,
) -> dict[str, dict[str, datetime]]:
    """Convert HH:MM station schedule into sequential IST datetimes, handling midnight wrap."""
    result: dict[str, dict[str, datetime]] = {}
    last_dt: datetime | None = None
    delay_delta = timedelta(minutes=delay_min)

    for code in station_order:
        stop = schedule.get(code)
        if not stop:
            continue
        stop_dict = stop if isinstance(stop, dict) else stop.model_dump(exclude_none=True)
        dated_stop: dict[str, datetime] = {}

        for key in ("arr", "dep"):
            val = stop_dict.get(key)
            if not val:
                continue
            dt = parse_hhmm(val, service_date)
            # Handle midnight crossing if a subsequent stop is earlier in clock time
            while last_dt is not None and dt < last_dt:
                dt += timedelta(days=1)
            last_dt = dt
            dated_stop[key] = dt + delay_delta

        if dated_stop:
            result[code] = dated_stop

    return result
