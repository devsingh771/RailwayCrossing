"""Schedule + configurable delay simulator for testing Modinagar crossing predictions."""

from __future__ import annotations

from datetime import datetime, timedelta

from backend.data_loader import build_dated_station_times, load_corridor, load_train_chart
from backend.engine.filter import is_excluded_train, runs_on_date
from backend.models import Direction, Station, TrainRun
from backend.telemetry.base import TelemetryProvider

NORTH_ORDER = ["GZB", "MUD", "MDNR", "MUZ", "MTC"]
SOUTH_ORDER = ["MTC", "MUZ", "MDNR", "MUD", "GZB"]


def _interpolate_geo(stations: list[Station], km: float) -> tuple[float, float]:
    """Interpolate lat/lon along ordered corridor stations for a given km_from_gzb."""
    if km <= stations[0].km_from_gzb:
        return stations[0].lat, stations[0].lon
    if km >= stations[-1].km_from_gzb:
        return stations[-1].lat, stations[-1].lon

    for a, b in zip(stations, stations[1:]):
        if a.km_from_gzb <= km <= b.km_from_gzb:
            span = b.km_from_gzb - a.km_from_gzb
            frac = (km - a.km_from_gzb) / span if span > 0 else 0.0
            lat = a.lat + frac * (b.lat - a.lat)
            lon = a.lon + frac * (b.lon - a.lon)
            return round(lat, 6), round(lon, 6)
    return stations[-1].lat, stations[-1].lon


def _estimate_position(
    station_times: dict[str, dict[str, datetime]],
    direction: Direction,
    stations_by_code: dict[str, Station],
    ordered_stations: list[Station],
    now: datetime,
) -> tuple[float | None, float | None, float | None, str]:
    """Estimate current km_from_gzb, lat, lon, and corridor_status at timestamp `now`."""
    chain = NORTH_ORDER if direction == Direction.NORTH else SOUTH_ORDER
    events: list[tuple[datetime, float]] = []
    for code in chain:
        st = station_times.get(code)
        if not st:
            continue
        km = stations_by_code[code].km_from_gzb
        if "arr" in st:
            events.append((st["arr"], km))
        if "dep" in st:
            events.append((st["dep"], km))

    if not events:
        return None, None, None, "SCHEDULED"

    first_t, first_km = events[0]
    last_t, last_km = events[-1]

    if now < first_t:
        return None, None, None, "APPROACHING" if (first_t - now) <= timedelta(minutes=45) else "SCHEDULED"
    if now > last_t:
        return None, None, None, "CLEARED"

    for (t1, km1), (t2, km2) in zip(events, events[1:]):
        if t1 <= now <= t2:
            span = (t2 - t1).total_seconds()
            frac = ((now - t1).total_seconds() / span) if span > 0 else 0.0
            km = km1 + frac * (km2 - km1)
            lat, lon = _interpolate_geo(ordered_stations, km)
            return round(km, 2), lat, lon, "ON_CORRIDOR"

    lat, lon = _interpolate_geo(ordered_stations, last_km)
    return round(last_km, 2), lat, lon, "ON_CORRIDOR"


def build_corridor_runs(
    now: datetime,
    delays: dict[str, int] | None = None,
    ignore_day_filter: bool = False,
    live_train_nos: set[str] | None = None,
    all_live: bool = True,
    lookback_minutes: int = 45,
) -> list[TrainRun]:
    """Build active/upcoming TrainRun instances on GZB <-> MTC around `now`."""
    corridor = load_corridor()
    chart = load_train_chart()
    stations_by_code = {s.code: s for s in corridor.stations}
    delays = delays or {}
    live_train_nos = live_train_nos or set()

    runs: list[TrainRun] = []
    # Evaluate yesterday, today, and tomorrow to cleanly cover midnight crossings
    candidate_dates = [
        (now - timedelta(days=1)).date(),
        now.date(),
        (now + timedelta(days=1)).date(),
    ]

    for train in chart:
        if is_excluded_train(train.train_no, train.name, list(train.schedule.keys())):
            continue

        order = NORTH_ORDER if train.direction == Direction.NORTH else SOUTH_ORDER

        for svc_date in candidate_dates:
            if not runs_on_date(train, svc_date, ignore_day_filter=ignore_day_filter):
                continue

            scoped_key = f"{svc_date.isoformat()}:{train.train_no}"
            delay_min = int(delays.get(scoped_key, delays.get(train.train_no, 0)))

            dated = build_dated_station_times(
                train.schedule,
                service_date=svc_date,
                station_order=order,
                delay_min=delay_min,
            )
            if not dated:
                continue

            all_times = [dt for stop in dated.values() for dt in stop.values()]
            start_t, end_t = min(all_times), max(all_times)
            # Keep runs within [-lookback_minutes, +5h] of `now`
            if end_t < now - timedelta(minutes=lookback_minutes) or start_t > now + timedelta(hours=5):
                continue

            km, lat, lon, status = _estimate_position(
                dated,
                train.direction,
                stations_by_code,
                corridor.stations,
                now,
            )

            origin_dt = (svc_date - timedelta(days=max(0, train.journey_day - 1))).isoformat()
            is_live = all_live or (scoped_key in live_train_nos) or (train.train_no in live_train_nos)
            runs.append(
                TrainRun(
                    train_no=train.train_no,
                    name=train.name,
                    category=train.category,
                    direction=train.direction,
                    halts_at_mdnr=train.halts_at_mdnr,
                    journey_day=train.journey_day,
                    service_date=svc_date.isoformat(),
                    origin_date=origin_dt,
                    delay_min=delay_min,
                    station_times=dated,
                    current_km_from_gzb=km,
                    current_lat=lat,
                    current_lon=lon,
                    corridor_status=status,
                    has_live_anchor=is_live,
                )
            )

    return runs


class SimulatorTelemetryProvider(TelemetryProvider):
    """Generates TrainRun snapshots from modinagar_trains.json with optional per-train delays."""

    def get_corridor_trains(
        self,
        now: datetime,
        delays: dict[str, int] | None = None,
        ignore_day_filter: bool = False,
    ) -> tuple[list[TrainRun], str, int]:
        runs = build_corridor_runs(
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
            all_live=True,
        )
        return runs, "simulator (timetable + delay model)", 0
