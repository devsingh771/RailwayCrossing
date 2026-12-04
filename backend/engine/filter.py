"""Corridor filtering rules: excludes RRTS viaduct traffic, via-Hapur trains, and off-day runs."""

from __future__ import annotations

from datetime import date

from backend.models import TrainSchedule

WEEKDAY_CODES = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")

EXCLUDED_VIA_HAPUR_TRAINS = frozenset({"14511", "14512", "14163", "14164"})
EXCLUDED_STATION_KEYWORDS = ("rrts", "namo bharat", "modinagar south", "modinagar north", "hpu")


def is_excluded_train(
    train_no: str,
    train_name: str = "",
    route_stations: list[str] | None = None,
) -> bool:
    """Return True if train is RRTS or routed via Hapur rather than Modinagar."""
    if train_no.strip() in EXCLUDED_VIA_HAPUR_TRAINS:
        return True
    name_lower = train_name.lower()
    if any(kw in name_lower for kw in ("rrts", "namo bharat", "nauchandi", "sangam")):
        return True
    if route_stations:
        for st in route_stations:
            st_lower = st.strip().lower()
            if st_lower == "hpu" or any(kw in st_lower for kw in EXCLUDED_STATION_KEYWORDS):
                return True
    return False


def runs_on_date(train: TrainSchedule, service_date: date, ignore_day_filter: bool = False) -> bool:
    """Check whether the train operates on the given service date's weekday."""
    if ignore_day_filter:
        return True
    day_code = WEEKDAY_CODES[service_date.weekday()]
    return day_code in train.days
