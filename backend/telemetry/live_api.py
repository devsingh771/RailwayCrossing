"""Dynamic direction-aware irctc.dev /api/v1/live/{trainNo} telemetry adapter."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

from backend.config import (
    DEFAULT_NONSTOP_GZB_TO_FATAK_MIN,
    DEFAULT_NONSTOP_MTC_TO_FATAK_MIN,
    IRCTC_API_BASE_URL,
    IRCTC_API_KEY,
    LIVE_API_DELAY_LAG_MIN,
    LIVE_EARLY_CHECK_MIN,
    LIVE_FINAL_CHECK_MIN,
    LIVE_FLANKING_CONFIRM_CHECK_MIN,
    LIVE_LATE_RECOVERY_CHECK_MIN,
    LIVE_MAX_CHECKS_PER_TRAIN,
    LIVE_MUD_TO_FATAK_MIN,
    LIVE_MUZ_TO_FATAK_MIN,
    LIVE_NONSTOP_API_DELAY_LAG_MIN,
    LIVE_NONSTOP_LEAD_MIN,
    LIVE_NONSTOP_MUD_TO_FATAK_MIN,
    LIVE_NONSTOP_MUZ_TO_FATAK_MIN,
    LIVE_NORTH_HALT_LEAD_MIN,
    LIVE_SOUTH_HALT_LEAD_MIN,
    LIVE_STABILITY_DIFF_MIN,
    LIVE_STALE_NTES_AGE_MIN,
    LIVE_STALE_NTES_EARLY_DELAY_MIN,
    LIVE_STALE_NTES_EARLY_LEAD_MIN,
    LIVE_STALE_NTES_EXTRA_CHECKS,
    LIVE_STALE_NTES_FAR_HEARTBEAT_COOLDOWN_SEC,
    LIVE_STALE_NTES_MAX_EARLY_LEAD_MIN,
    LIVE_STALE_NTES_POST_ETA_MIN,
    LIVE_STALE_NTES_RETRY_COOLDOWN_SEC,
    LIVE_STARTUP_LOOKBACK_MIN,
    LIVE_STARTUP_SCAN_COOLDOWN_SEC,
    NONSTOP_GZB_TO_FATAK_MIN_BY_CATEGORY,
    NONSTOP_MTC_TO_FATAK_MIN_BY_CATEGORY,
    TRACKER_CACHE_PATH,
    UPSTASH_REDIS_REST_TOKEN,
    UPSTASH_REDIS_REST_URL,
    UPSTASH_TRACKER_KEY,
)
from backend.data_loader import get_primary_crossing, load_corridor
from backend.engine.eta import compute_closure_window
from backend.engine.filter import is_excluded_train
from backend.engine.state_machine import evaluate_crossing_state
from backend.models import CrossingState, Direction, TrainRun
from backend.telemetry.base import TelemetryProvider
from backend.telemetry.simulator import _estimate_position, build_corridor_runs
from backend.telemetry.whereismytrain_web import (
    WebEtaResult,
    fetch_whereismytrain_eta,
    is_web_crosscheck_eligible,
)
from backend.upstash_store import UpstashJsonStore

MIN_RECHECK_COOLDOWN_SEC = 180
PRE_CLOSURE_MIN_COOLDOWN_SEC = 120
LATE_FAR_RECHECK_COOLDOWN_SEC = 300
PRE_CLOSURE_CHECK_MIN = 18
COLD_START_GRACE_MIN = 60
ERROR_RETRY_COOLDOWN_SEC = 120
STARTUP_SCAN_COOLDOWN_SEC = LIVE_STARTUP_SCAN_COOLDOWN_SEC
REMOTE_SYNC_INTERVAL_SEC = 60
UNSTARTED_WEB_CHECK_INTERVAL_SEC = 1800
UNSTARTED_WEB_MAX_CHECKS = 10
STALE_WEB_CHECK_INTERVAL_SEC = 600
STALE_WEB_MAX_CHECKS = 10
_DEFAULT_REQUESTS_GET = requests.get

_HR_MIN_RE = re.compile(
    r"(\d+)\s*(?:hours|hour|hrs|hr|h)\s*(?:(\d+)\s*(?:minutes|minute|mins|min|m)?)?",
    re.I,
)
_FIRST_INT_RE = re.compile(r"([+-]?\d+)")


def _coerce_int(val: object) -> int | None:
    """Safely parse integer delay minutes from numeric or formatted delay strings."""
    if val is None or val == "" or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return max(0, int(val))
    text = str(val).strip()
    hr_match = _HR_MIN_RE.search(text)
    if hr_match:
        hours = int(hr_match.group(1))
        mins = int(hr_match.group(2) or 0)
        return max(0, hours * 60 + mins)
    int_match = _FIRST_INT_RE.search(text)
    if int_match:
        return max(0, int(int_match.group(1)))
    return None


_CORRIDOR_NAME_TO_CODE = (
    ("modinagar", "MDNR"),
    ("muradnagar", "MUD"),
    ("ghaziabad", "GZB"),
    ("mohiuddinpur", "MUZ"),
    ("meerut city", "MTC"),
    ("hapur", "HPU"),
)


def _station_code_from_name(name: object) -> str:
    """Map known corridor station names to codes when `stationCode` is omitted."""
    if not isinstance(name, str):
        return ""
    lower = name.strip().lower()
    if not lower or "rrts" in lower or "modinagar south" in lower or "modinagar north" in lower:
        return ""
    for substr, code in _CORRIDOR_NAME_TO_CODE:
        if substr in lower:
            return code
    return ""


def _extract_station_code(stop: dict) -> str:
    """Extract normalized station code from code or stationName fields."""
    explicit = str(stop.get("stationCode") or stop.get("code") or "").strip().upper()
    if explicit:
        return explicit
    return _station_code_from_name(stop.get("stationName") or stop.get("name"))


def _extract_route_stops(data: dict) -> list[dict]:
    for key in ("stops", "route", "stations", "halts"):
        val = data.get(key)
        if isinstance(val, list):
            return val
    return []


def _stop_delay(stops: list[dict], target_code: str) -> int | None:
    for stop in stops:
        if not isinstance(stop, dict):
            continue
        code = _extract_station_code(stop)
        if code == target_code:
            for key in ("delayMin", "arrivalDelayMin", "departureDelayMin", "delay"):
                parsed = _coerce_int(stop.get(key))
                if parsed is not None:
                    return parsed
    return None


def _extract_train_delay_and_route(
    payload: dict,
    direction: Direction | None = None,
    scheduled_eta: datetime | None = None,
) -> tuple[int, list[str], bool, bool]:
    """Extract (delay_min, route_codes, passed_mdnr, reached_downstream) from /api/v1/live/{trainNo}."""
    data = payload.get("data")
    if not isinstance(data, dict):
        data = payload

    stops = _extract_route_stops(data)
    route_codes = [
        _extract_station_code(s)
        for s in stops
        if isinstance(s, dict)
    ]

    downstream_codes = ("MUZ", "MTC") if direction == Direction.NORTH else ("MUD", "GZB")
    passed_mdnr = False
    reached_downstream = False

    # Inspect currentStation / currentLocation (dict or irctc.dev top-level strings)
    curr_station = data.get("currentStation") or data.get("currentLocation")
    if isinstance(curr_station, dict):
        curr_code = _extract_station_code(curr_station)
        loc_status = str(curr_station.get("locationStatus") or "").strip().lower()
        if curr_code in downstream_codes:
            reached_downstream = True
            passed_mdnr = True
        elif curr_code == "MDNR" and ("depart" in loc_status or "pass" in loc_status or "cross" in loc_status):
            passed_mdnr = True
    elif isinstance(curr_station, str):
        curr_code = _station_code_from_name(curr_station) or curr_station.strip().upper()
        loc_status = str(data.get("locationStatus") or "").strip().lower()
        if curr_code in downstream_codes:
            reached_downstream = True
            passed_mdnr = True
        elif curr_code == "MDNR" and ("depart" in loc_status or "pass" in loc_status or "cross" in loc_status):
            passed_mdnr = True

    # Inspect route stop statuses for MDNR and downstream stations
    mdnr_stop: dict | None = None
    for stop in stops:
        if not isinstance(stop, dict):
            continue
        code = _extract_station_code(stop)
        st_flag = str(stop.get("status") or "").strip().lower()
        if code == "MDNR":
            mdnr_stop = stop
            if "pass" in st_flag or "depart" in st_flag or "cross" in st_flag:
                passed_mdnr = True
        elif code in downstream_codes and (
            "pass" in st_flag or "current" in st_flag or "arriv" in st_flag or "depart" in st_flag or "cross" in st_flag
        ):
            reached_downstream = True
            passed_mdnr = True

    # 1. If train already passed MDNR, strictly use MDNR's own delay/actual time (never downstream delay)
    if mdnr_stop is not None:
        mdnr_delay = _stop_delay([mdnr_stop], "MDNR")
        if passed_mdnr:
            if mdnr_delay is not None:
                return mdnr_delay, route_codes, passed_mdnr, reached_downstream
            if scheduled_eta is not None:
                for time_key in ("actualDeparture", "actualArrival", "departs", "arrives"):
                    raw_t = mdnr_stop.get(time_key)
                    if isinstance(raw_t, str) and ":" in raw_t:
                        try:
                            hh, mm = map(int, raw_t.strip()[:5].split(":"))
                            actual_dt = scheduled_eta.replace(hour=hh, minute=mm, second=0, microsecond=0)
                            if (scheduled_eta - actual_dt).total_seconds() > 12 * 3600:
                                actual_dt += timedelta(days=1)
                            elif (actual_dt - scheduled_eta).total_seconds() > 12 * 3600:
                                actual_dt -= timedelta(days=1)
                            computed = max(0, int((actual_dt - scheduled_eta).total_seconds() // 60))
                            return computed, route_codes, passed_mdnr, reached_downstream
                        except Exception:
                            pass
        elif mdnr_delay is not None and mdnr_delay > 0:
            return mdnr_delay, route_codes, passed_mdnr, reached_downstream

    # 2. Train-level live delay (only while approaching / not yet passed downstream)
    delay_obj = data.get("delay")
    if isinstance(delay_obj, dict):
        for key in ("currentDelayMin", "delayMin", "delay", "currentDelayStr"):
            parsed = _coerce_int(delay_obj.get(key))
            if parsed is not None:
                return parsed, route_codes, passed_mdnr, reached_downstream

    for key in ("currentDelayMin", "delayMin", "delay", "delay_min"):
        parsed = _coerce_int(data.get(key))
        if parsed is not None:
            return parsed, route_codes, passed_mdnr, reached_downstream

    # 3. Upstream-only fallback (never check downstream adjacent stations past MDNR)
    upstream_codes = ("MUD", "GZB") if direction == Direction.NORTH else ("MUZ", "MTC")
    for target_code in upstream_codes:
        parsed = _stop_delay(stops, target_code)
        if parsed is not None:
            return parsed, route_codes, passed_mdnr, reached_downstream

    return 0, route_codes, passed_mdnr, reached_downstream


_YET_TO_START_PHRASES = ("yet to start", "not started", "not departed")
_STARTED_STOP_FLAGS = ("passed", "departed", "crossed", "arrived", "current")


def _parse_hhmm_on_date(raw_time: object, base_date: date, tzinfo) -> datetime | None:
    """Parse HH:MM (or ISO datetime string) on `base_date` in `tzinfo`."""
    if not isinstance(raw_time, str):
        return None
    text = raw_time.strip()
    if not text:
        return None
    if "T" in text:
        text = text.split("T", 1)[1]
    match = re.match(r"^(\d{1,2}):(\d{2})", text)
    if not match:
        return None
    hh, mm = int(match.group(1)), int(match.group(2))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return datetime(base_date.year, base_date.month, base_date.day, hh, mm, tzinfo=tzinfo)


def _parse_stop_date(raw_date: object, ref_date: date) -> date | None:
    """Parse stop date like '05-Dec', '05 Dec', or '2026-12-05' relative to `ref_date`."""
    if not isinstance(raw_date, str):
        return None
    text = raw_date.strip()
    if not text:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        try:
            return datetime.strptime(text, "%Y-%m-%d").date()
        except ValueError:
            return None
    for fmt in ("%d-%b-%Y", "%d %b %Y"):
        sep = "-" if "-" in fmt else " "
        best: tuple[int, date] | None = None
        for yr in (ref_date.year - 1, ref_date.year, ref_date.year + 1):
            try:
                parsed = datetime.strptime(f"{text}{sep}{yr}", fmt).date()
            except ValueError:
                continue
            diff = abs((parsed - ref_date).days)
            if best is None or diff < best[0]:
                best = (diff, parsed)
        if best is not None:
            return best[1]
    return None


def _parse_last_updated(raw_val: object, tzinfo) -> datetime | None:
    """Parse irctc.dev `lastUpdated` (e.g. '05 Dec 2026 22:54' IST or ISO timestamp)."""
    if not isinstance(raw_val, str):
        return None
    text = raw_val.strip()
    if not text:
        return None
    for fmt in ("%d %b %Y %H:%M", "%d %B %Y %H:%M", "%d-%b-%Y %H:%M"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=tzinfo)
        except ValueError:
            continue
    try:
        iso = text.replace("Z", "+00:00") if text.endswith("Z") else text
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(tzinfo) if dt.tzinfo else dt.replace(tzinfo=tzinfo)
    except ValueError:
        return None


def _extract_station_departure(
    payload: dict,
    target_code: str,
    now: datetime,
    run: TrainRun | None = None,
) -> datetime | None:
    """Return actual departure datetime at `target_code` once passed/departed, else None."""
    data = payload.get("data")
    if not isinstance(data, dict):
        data = payload

    stops = _extract_route_stops(data)
    target_stop: dict | None = None
    target_passed = False
    for stop in stops:
        if not isinstance(stop, dict):
            continue
        if _extract_station_code(stop) == target_code:
            target_stop = stop
            st_flag = str(stop.get("status") or "").strip().lower()
            if "pass" in st_flag or "depart" in st_flag or "cross" in st_flag:
                target_passed = True
            break

    curr_station = data.get("currentStation") or data.get("currentLocation")
    curr_code = ""
    loc_status = ""
    if isinstance(curr_station, dict):
        curr_code = _extract_station_code(curr_station)
        loc_status = str(curr_station.get("locationStatus") or "").strip().lower()
    elif isinstance(curr_station, str):
        curr_code = _station_code_from_name(curr_station) or curr_station.strip().upper()
        loc_status = str(data.get("locationStatus") or "").strip().lower()

    if curr_code == target_code and (
        "depart" in loc_status or "pass" in loc_status or "cross" in loc_status
    ):
        target_passed = True

    if not target_passed:
        return None

    if target_stop is not None:
        stop_date = _parse_stop_date(target_stop.get("date"), now.date())
        for key in (
            "actualDeparture",
            "departs",
            "actualDep",
            "dep",
            "passedAt",
            "actualPass",
            "actualTime",
            "actualArrival",
            "arrives",
        ):
            raw_t = target_stop.get(key)
            if not raw_t:
                continue
            if stop_date is not None:
                parsed = _parse_hhmm_on_date(raw_t, stop_date, now.tzinfo)
                if parsed is not None:
                    return parsed
            else:
                candidates = [
                    _parse_hhmm_on_date(raw_t, now.date() + timedelta(days=offset), now.tzinfo)
                    for offset in (-1, 0, 1)
                ]
                valid = [c for c in candidates if c is not None]
                if valid:
                    return min(valid, key=lambda dt: abs((now - dt).total_seconds()))

        if run is not None and target_code in run.station_times:
            sched_dt = run.station_times[target_code].get("dep") or run.station_times[target_code].get("arr")
            target_delay = _stop_delay([target_stop], target_code)
            if sched_dt is not None and target_delay is not None:
                return sched_dt + timedelta(minutes=target_delay)

    if curr_code == target_code:
        last_upd = _parse_last_updated(data.get("lastUpdated"), now.tzinfo)
        if last_upd is not None and 0 <= (now - last_upd).total_seconds() <= LIVE_STALE_NTES_AGE_MIN * 60:
            return last_upd

    return None


def _extract_flanking_departure(
    payload: dict,
    direction: Direction | None,
    now: datetime,
    run: TrainRun | None = None,
) -> datetime | None:
    """Return actual departure datetime at MUD (North) or MUZ (South) once passed, else None."""
    if direction is None:
        return None
    flanking_code = "MUD" if direction == Direction.NORTH else "MUZ"
    return _extract_station_departure(payload, flanking_code, now, run=run)


def _compute_earliest_possible_eta(
    payload: dict,
    direction: Direction | None,
    now: datetime,
    run: TrainRun | None = None,
) -> datetime | None:
    """Compute physical lower-bound Fatak ETA using only adjacent/corridor stations (MUD/GZB or MUZ/MTC).

    Uses actual departure for stopping trains and pass-by time for non-stopping trains at those stations.
    """
    if direction is None:
        return None
    if direction == Direction.NORTH:
        candidates = (("MUD", LIVE_NONSTOP_MUD_TO_FATAK_MIN), ("GZB", 19))
    else:
        candidates = (("MUZ", LIVE_NONSTOP_MUZ_TO_FATAK_MIN), ("MTC", 15))
    for station_code, min_run_min in candidates:
        station_dt = _extract_station_departure(payload, station_code, now, run=run)
        if station_dt is not None:
            return station_dt + timedelta(minutes=min_run_min)
    return None


def _extract_freshness_metadata(
    payload: dict,
    tzinfo,
) -> tuple[datetime | None, datetime | None, str | None]:
    """Extract (api_updated_at, ntes_last_updated, current_location_label) from irctc.dev payload."""
    data = payload.get("data")
    if not isinstance(data, dict):
        data = payload

    api_updated_at = _parse_last_updated(data.get("updatedAt"), tzinfo)
    ntes_last_updated = _parse_last_updated(data.get("lastUpdated"), tzinfo)

    curr_station = data.get("currentStation") or data.get("currentLocation")
    loc_label: str | None = None
    if isinstance(curr_station, dict):
        stn_name = str(curr_station.get("stationName") or curr_station.get("stationCode") or "").strip()
        loc_status = str(curr_station.get("locationStatus") or "").strip()
        combined = f"{loc_status} {stn_name}".strip()
        loc_label = combined or None
    elif isinstance(curr_station, str):
        stn_name = curr_station.strip()
        loc_status = str(data.get("locationStatus") or "").strip()
        combined = f"{loc_status} {stn_name}".strip()
        loc_label = combined or None

    return api_updated_at, ntes_last_updated, loc_label


def _compute_yet_to_start_delay(
    payload: dict,
    origin_date: str | None,
    now: datetime,
    run: TrainRun | None = None,
) -> int | None:
    """Compute overdue origin-departure delay when API says train is yet to start.

    `irctc.dev` often reports `delayMin = 0` or `null` ('right time') with
    `locationStatus = "yet to start"` before a train departs its first station.
    Returns `max(0, floor((now - origin_dep_dt) / 60))` when yet to start, else `None`.
    """
    data = payload.get("data")
    if not isinstance(data, dict):
        data = payload

    stops = _extract_route_stops(data)
    first_stop = stops[0] if stops and isinstance(stops[0], dict) else {}
    first_flag = str(first_stop.get("status") or "").strip().lower()
    curr_station = data.get("currentStation") or data.get("currentLocation")

    status_texts: list[str] = [
        str(data.get("locationStatus") or ""),
        str(data.get("status") or ""),
        str(data.get("trainStatus") or ""),
        str(data.get("runningStatus") or ""),
        str(data.get("message") or ""),
        first_flag,
    ]
    if isinstance(curr_station, dict):
        status_texts.append(str(curr_station.get("locationStatus") or ""))
        status_texts.append(str(curr_station.get("status") or ""))
    elif isinstance(curr_station, str):
        status_texts.append(curr_station)

    has_explicit_yet_to_start = any(
        phrase in txt.lower()
        for txt in status_texts
        if txt
        for phrase in _YET_TO_START_PHRASES
    )

    if any(
        isinstance(s, dict) and str(s.get("status") or "").strip().lower() in _STARTED_STOP_FLAGS
        for s in stops
    ):
        return None

    first_code = _extract_station_code(first_stop) if first_stop else ""
    curr_code = ""
    if isinstance(curr_station, dict):
        curr_code = _extract_station_code(curr_station)

    is_yet_to_start = has_explicit_yet_to_start or (
        bool(first_stop)
        and first_flag in ("upcoming", "scheduled", "yet to start", "not started")
        and (not curr_code or curr_code == first_code)
    )
    if not is_yet_to_start:
        return None

    if origin_date:
        try:
            base_date = datetime.strptime(origin_date, "%Y-%m-%d").date()
        except ValueError:
            base_date = now.date()
    else:
        base_date = now.date()

    stop_day = _coerce_int(first_stop.get("day")) if first_stop else None
    if stop_day is not None and stop_day > 1:
        base_date = base_date + timedelta(days=stop_day - 1)

    origin_dep_dt: datetime | None = None
    dep_keys = (
        "scheduledDeparture",
        "departs",
        "departureTime",
        "departure",
        "schDep",
        "scheduledTime",
        "scheduledArrival",
        "arrives",
        "arrival",
        "schArr",
        "time",
    )
    for source in (first_stop, data):
        if not source:
            continue
        for dep_key in dep_keys:
            origin_dep_dt = _parse_hhmm_on_date(source.get(dep_key), base_date, now.tzinfo)
            if origin_dep_dt is not None:
                break
        if origin_dep_dt is not None:
            break

    # Fallback when irctc.dev omits `stops` for a Day-1 local train still yet to start
    if (
        origin_dep_dt is None
        and has_explicit_yet_to_start
        and run is not None
        and run.journey_day == 1
        and run.station_times
    ):
        corridor_dts = [dt for ev in run.station_times.values() for dt in ev.values()]
        if corridor_dts:
            origin_dep_dt = min(corridor_dts)

    if origin_dep_dt is None:
        return None

    if not origin_date and (origin_dep_dt - now).total_seconds() > 12 * 3600:
        origin_dep_dt -= timedelta(days=1)

    return max(0, int((now - origin_dep_dt).total_seconds() // 60))


@dataclass
class _TrainTrackerState:
    scheduled_eta: datetime
    latest_eta: datetime
    latest_delay_min: int = 0
    checks_done: int = 0
    stale_extra_checks: int = 0
    locked_until_final: bool = False
    final_window_check_done: bool = False
    final_check_done: bool = False
    pre_closure_check_done: bool = False
    passed_anchor: bool = False
    excluded: bool = False
    no_live_data: bool = False
    last_checked_at: datetime | None = None
    last_error_at: datetime | None = None
    eta_override: datetime | None = None
    earliest_eta: datetime | None = None
    api_updated_at: datetime | None = None
    ntes_last_updated: datetime | None = None
    last_web_checked_at: datetime | None = None
    current_location_label: str | None = None
    suppress_closure: bool = False
    unstarted_web_checks: int = 0
    stale_web_checks: int = 0
    web_eta_verified: bool = False

    def to_dict(self) -> dict:
        return {
            "scheduled_eta": self.scheduled_eta.isoformat(),
            "latest_eta": self.latest_eta.isoformat(),
            "latest_delay_min": self.latest_delay_min,
            "checks_done": self.checks_done,
            "stale_extra_checks": self.stale_extra_checks,
            "locked_until_final": self.locked_until_final,
            "final_window_check_done": self.final_window_check_done,
            "final_check_done": self.final_check_done,
            "pre_closure_check_done": self.pre_closure_check_done,
            "passed_anchor": self.passed_anchor,
            "excluded": self.excluded,
            "no_live_data": self.no_live_data,
            "last_checked_at": self.last_checked_at.isoformat() if self.last_checked_at else None,
            "last_error_at": self.last_error_at.isoformat() if self.last_error_at else None,
            "eta_override": self.eta_override.isoformat() if self.eta_override else None,
            "earliest_eta": self.earliest_eta.isoformat() if self.earliest_eta else None,
            "api_updated_at": self.api_updated_at.isoformat() if self.api_updated_at else None,
            "ntes_last_updated": self.ntes_last_updated.isoformat() if self.ntes_last_updated else None,
            "last_web_checked_at": self.last_web_checked_at.isoformat() if self.last_web_checked_at else None,
            "current_location_label": self.current_location_label,
            "suppress_closure": self.suppress_closure,
            "unstarted_web_checks": self.unstarted_web_checks,
            "stale_web_checks": self.stale_web_checks,
            "web_eta_verified": self.web_eta_verified,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "_TrainTrackerState":
        last_chk = raw.get("last_checked_at")
        last_err = raw.get("last_error_at")
        eta_ovr = raw.get("eta_override")
        earliest_raw = raw.get("earliest_eta")
        api_upd = raw.get("api_updated_at")
        ntes_upd = raw.get("ntes_last_updated")
        web_chk = raw.get("last_web_checked_at")
        return cls(
            scheduled_eta=datetime.fromisoformat(raw["scheduled_eta"]),
            latest_eta=datetime.fromisoformat(raw["latest_eta"]),
            latest_delay_min=int(raw.get("latest_delay_min", 0)),
            checks_done=int(raw.get("checks_done", 0)),
            stale_extra_checks=int(raw.get("stale_extra_checks", 0)),
            locked_until_final=bool(raw.get("locked_until_final", False)),
            final_window_check_done=bool(raw.get("final_window_check_done", False)),
            final_check_done=bool(raw.get("final_check_done", False)),
            pre_closure_check_done=bool(raw.get("pre_closure_check_done", False)),
            passed_anchor=bool(raw.get("passed_anchor", False)),
            excluded=bool(raw.get("excluded", False)),
            no_live_data=bool(raw.get("no_live_data", False)),
            last_checked_at=datetime.fromisoformat(last_chk) if last_chk else None,
            last_error_at=datetime.fromisoformat(last_err) if last_err else None,
            eta_override=datetime.fromisoformat(eta_ovr) if eta_ovr else None,
            earliest_eta=datetime.fromisoformat(earliest_raw) if earliest_raw else None,
            api_updated_at=datetime.fromisoformat(api_upd) if api_upd else None,
            ntes_last_updated=datetime.fromisoformat(ntes_upd) if ntes_upd else None,
            last_web_checked_at=datetime.fromisoformat(web_chk) if web_chk else None,
            current_location_label=raw.get("current_location_label"),
            suppress_closure=bool(raw.get("suppress_closure", False)),
            unstarted_web_checks=int(raw.get("unstarted_web_checks", 0)),
            stale_web_checks=int(raw.get("stale_web_checks", 0)),
            web_eta_verified=bool(raw.get("web_eta_verified", False)),
        )


class LiveApiTelemetryProvider(TelemetryProvider):
    """Direction-aware per-train polling for /api/v1/live/{trainNo}.

    Rules:
    - Non-stopping trains (either direction): check 20 min before ETA; repeat at updated_ETA - 20m
      until consecutive ETAs differ by < 3 min (when delay <= 3m), run pre-closure check at latest_ETA - 11m,
      then allow 1 flanking confirmation check at latest_ETA - 5m if MUD/MUZ/MDNR has not yet been confirmed.
    - Halting at MDNR, Northbound (GZB -> MTC): 20 min lead + same stability, T-11m, & T-5m MUD/MUZ check.
    - Halting at MDNR, Southbound (MTC -> GZB): 20 min lead + same stability, T-11m, & T-5m MUD/MUZ check.
    - Late trains (delay > 3m) are not locked early, use a 5m cooldown while > 18m out,
      re-check near scheduled_ETA - 10m, and reserve a dedicated check at latest_ETA - 18m.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        nonstop_lead_min: int = LIVE_NONSTOP_LEAD_MIN,
        north_halt_lead_min: int = LIVE_NORTH_HALT_LEAD_MIN,
        south_halt_lead_min: int = LIVE_SOUTH_HALT_LEAD_MIN,
        final_check_min: int = LIVE_FINAL_CHECK_MIN,
        flanking_confirm_check_min: int = LIVE_FLANKING_CONFIRM_CHECK_MIN,
        early_check_min: int = LIVE_EARLY_CHECK_MIN,
        late_recovery_check_min: int = LIVE_LATE_RECOVERY_CHECK_MIN,
        stability_diff_min: int = LIVE_STABILITY_DIFF_MIN,
        max_checks_per_train: int = LIVE_MAX_CHECKS_PER_TRAIN,
        startup_lookback_min: int = LIVE_STARTUP_LOOKBACK_MIN,
        startup_scan_cooldown_sec: int = STARTUP_SCAN_COOLDOWN_SEC,
        api_delay_lag_min: int = LIVE_API_DELAY_LAG_MIN,
        nonstop_api_delay_lag_min: int = LIVE_NONSTOP_API_DELAY_LAG_MIN,
        mud_to_fatak_min: int = LIVE_MUD_TO_FATAK_MIN,
        muz_to_fatak_min: int = LIVE_MUZ_TO_FATAK_MIN,
        nonstop_mud_to_fatak_min: int = LIVE_NONSTOP_MUD_TO_FATAK_MIN,
        nonstop_muz_to_fatak_min: int = LIVE_NONSTOP_MUZ_TO_FATAK_MIN,
        stale_ntes_age_min: int = LIVE_STALE_NTES_AGE_MIN,
        stale_ntes_retry_cooldown_sec: int = LIVE_STALE_NTES_RETRY_COOLDOWN_SEC,
        stale_ntes_extra_checks: int = LIVE_STALE_NTES_EXTRA_CHECKS,
        stale_ntes_post_eta_min: int = LIVE_STALE_NTES_POST_ETA_MIN,
        stale_ntes_early_delay_min: int = LIVE_STALE_NTES_EARLY_DELAY_MIN,
        stale_ntes_early_lead_min: int = LIVE_STALE_NTES_EARLY_LEAD_MIN,
        stale_ntes_max_early_lead_min: int = LIVE_STALE_NTES_MAX_EARLY_LEAD_MIN,
        stale_ntes_far_heartbeat_cooldown_sec: int = LIVE_STALE_NTES_FAR_HEARTBEAT_COOLDOWN_SEC,
        timeout_sec: int = 12,
        enable_web_crosscheck: bool = True,
        web_timeout_sec: float = 6.0,
        unstarted_web_check_interval_sec: int = UNSTARTED_WEB_CHECK_INTERVAL_SEC,
        unstarted_web_max_checks: int = UNSTARTED_WEB_MAX_CHECKS,
        stale_web_check_interval_sec: int = STALE_WEB_CHECK_INTERVAL_SEC,
        stale_web_max_checks: int = STALE_WEB_MAX_CHECKS,
        persist_path: Path | None = None,
        upstash_url: str | None = None,
        upstash_token: str | None = None,
        upstash_key: str | None = None,
    ) -> None:
        self.default_api_key = (IRCTC_API_KEY if api_key is None else api_key).strip()
        self.base_url = (base_url or IRCTC_API_BASE_URL).rstrip("/")
        self.nonstop_lead_min = nonstop_lead_min
        self.north_halt_lead_min = north_halt_lead_min
        self.south_halt_lead_min = south_halt_lead_min
        self.final_check_min = final_check_min
        self.flanking_confirm_check_min = max(0, min(self.final_check_min, int(flanking_confirm_check_min)))
        self.early_check_min = max(0, int(early_check_min))
        self.late_recovery_check_min = max(0, int(late_recovery_check_min))
        self.stability_diff_min = stability_diff_min
        self.max_checks_per_train = max_checks_per_train
        self.startup_lookback_min = startup_lookback_min
        self.startup_scan_cooldown_sec = max(0, int(startup_scan_cooldown_sec))
        self.api_delay_lag_min = max(0, int(api_delay_lag_min))
        self.nonstop_api_delay_lag_min = max(0, int(nonstop_api_delay_lag_min))
        self.mud_to_fatak_min = max(1, int(mud_to_fatak_min))
        self.muz_to_fatak_min = max(1, int(muz_to_fatak_min))
        self.nonstop_mud_to_fatak_min = max(1, int(nonstop_mud_to_fatak_min))
        self.nonstop_muz_to_fatak_min = max(1, int(nonstop_muz_to_fatak_min))
        self.stale_ntes_age_min = max(1, int(stale_ntes_age_min))
        self.stale_ntes_retry_cooldown_sec = max(60, int(stale_ntes_retry_cooldown_sec))
        self.stale_ntes_extra_checks = max(0, int(stale_ntes_extra_checks))
        self.stale_ntes_post_eta_min = max(15, int(stale_ntes_post_eta_min))
        self.stale_ntes_early_delay_min = max(0, int(stale_ntes_early_delay_min))
        self.stale_ntes_early_lead_min = max(20, int(stale_ntes_early_lead_min))
        self.stale_ntes_max_early_lead_min = max(
            self.stale_ntes_early_lead_min, int(stale_ntes_max_early_lead_min)
        )
        self.stale_ntes_far_heartbeat_cooldown_sec = max(
            self.stale_ntes_retry_cooldown_sec, int(stale_ntes_far_heartbeat_cooldown_sec)
        )
        self.timeout_sec = timeout_sec
        self.enable_web_crosscheck = enable_web_crosscheck
        self.web_timeout_sec = web_timeout_sec
        self.unstarted_web_check_interval_sec = max(60, int(unstarted_web_check_interval_sec))
        self.unstarted_web_max_checks = max(1, int(unstarted_web_max_checks))
        self.stale_web_check_interval_sec = max(60, int(stale_web_check_interval_sec))
        self.stale_web_max_checks = max(1, int(stale_web_max_checks))
        self.persist_path = persist_path
        self._persist_mtime: float = 0.0
        use_env_upstash = persist_path is not None and persist_path == TRACKER_CACHE_PATH
        resolved_upstash_url = upstash_url if upstash_url is not None else (
            UPSTASH_REDIS_REST_URL if use_env_upstash else ""
        )
        resolved_upstash_token = upstash_token if upstash_token is not None else (
            UPSTASH_REDIS_REST_TOKEN if use_env_upstash else ""
        )
        resolved_upstash_key = upstash_key if upstash_key is not None else UPSTASH_TRACKER_KEY
        self._remote_store = UpstashJsonStore(
            rest_url=resolved_upstash_url,
            rest_token=resolved_upstash_token,
            key=resolved_upstash_key,
        )
        self._last_remote_sync_epoch: float = 0.0
        self._lock = threading.RLock()
        self._session_local = threading.local()
        self._trackers: dict[tuple[str, str], _TrainTrackerState] = {}
        self._closing_soon_refresh_keys: list[str] = []
        self._last_startup_scan_at: datetime | None = None
        self._rate_limited_until: datetime | None = None
        self.last_error: str | None = None
        self._load_persisted_trackers()

    def _apply_persisted_payload(self, raw: object) -> bool:
        if not isinstance(raw, dict) or raw.get("_schema") != 3:
            return False
        loaded: dict[tuple[str, str], _TrainTrackerState] = {}
        trackers_dict = raw.get("trackers") or {}
        for key_str, state_dict in trackers_dict.items():
            key_hash, run_id = key_str.split("|", 1)
            loaded[(key_hash, run_id)] = _TrainTrackerState.from_dict(state_dict)
        self._trackers = loaded
        raw_closing_soon = raw.get("closing_soon_refresh_keys") or []
        self._closing_soon_refresh_keys = [
            str(item) for item in raw_closing_soon if isinstance(item, str)
        ][-30:]
        last_scan_raw = raw.get("last_startup_scan_at")
        self._last_startup_scan_at = (
            datetime.fromisoformat(last_scan_raw) if last_scan_raw else None
        )
        return True

    def _write_local_cache(self, payload: dict) -> None:
        if not self.persist_path:
            return
        tmp_path = self.persist_path.with_suffix(".tmp")
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_path, self.persist_path)
            self._persist_mtime = self.persist_path.stat().st_mtime
        except Exception:
            pass

    def _load_persisted_trackers(self, fetch_remote: bool = True) -> None:
        if fetch_remote and self._remote_store.enabled:
            self._last_remote_sync_epoch = time.time()
            remote_raw = self._remote_store.get_json()
            if remote_raw is not None and self._apply_persisted_payload(remote_raw):
                self._write_local_cache(remote_raw)
                return

        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            if not self._apply_persisted_payload(raw):
                self._trackers = {}
            self._persist_mtime = mtime
        except Exception:
            self._trackers = {}

    def _sync_persisted_if_newer(self) -> None:
        if self._remote_store.enabled and (time.time() - self._last_remote_sync_epoch) >= REMOTE_SYNC_INTERVAL_SEC:
            self._last_remote_sync_epoch = time.time()
            remote_raw = self._remote_store.get_json()
            if remote_raw is not None and self._apply_persisted_payload(remote_raw):
                self._write_local_cache(remote_raw)
                return

        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            if mtime > self._persist_mtime:
                self._load_persisted_trackers(fetch_remote=False)
        except Exception:
            pass

    def _save_persisted_trackers(self, now: datetime) -> None:
        if not self.persist_path and not self._remote_store.enabled:
            return
        cutoff = now - timedelta(days=2)
        serializable = {
            f"{kh}|{rid}": st.to_dict()
            for (kh, rid), st in self._trackers.items()
            if st.latest_eta >= cutoff
        }
        payload = {
            "_schema": 3,
            "last_startup_scan_at": (
                self._last_startup_scan_at.isoformat()
                if self._last_startup_scan_at
                else None
            ),
            "closing_soon_refresh_keys": list(self._closing_soon_refresh_keys[-30:]),
            "trackers": serializable,
        }
        self._write_local_cache(payload)
        if self._remote_store.enabled:
            self._remote_store.set_json(payload, ex_sec=172800)
            self._last_remote_sync_epoch = time.time()

    def _lead_minutes(self, run: TrainRun) -> int:
        if not run.halts_at_mdnr:
            return self.nonstop_lead_min
        if run.direction == Direction.SOUTH:
            return self.south_halt_lead_min
        return self.north_halt_lead_min

    def _in_error_cooldown(self, tracker: _TrainTrackerState, now: datetime) -> bool:
        if (
            self._rate_limited_until is not None
            and 0 < (self._rate_limited_until - now).total_seconds() <= ERROR_RETRY_COOLDOWN_SEC
        ):
            return True
        if tracker.last_error_at is not None:
            elapsed = (now - tracker.last_error_at).total_seconds()
            if 0 <= elapsed < ERROR_RETRY_COOLDOWN_SEC:
                return True
        return False

    def _is_stale_ntes(self, tracker: _TrainTrackerState, now: datetime) -> bool:
        """Return True when NTES lastUpdated is older than threshold and train has not passed MDNR/MUD/MUZ."""
        if tracker.passed_anchor or tracker.ntes_last_updated is None:
            return False
        ntes_age_min = (now - tracker.ntes_last_updated).total_seconds() / 60.0
        return ntes_age_min > self.stale_ntes_age_min

    @staticmethod
    def _is_old_yesterday_ntes(ntes_last_updated: datetime | None, now: datetime) -> bool:
        """Return True when NTES lastUpdated belongs to an earlier calendar day and is >4h old."""
        if ntes_last_updated is None:
            return False
        return (
            ntes_last_updated.date() < now.date()
            and (now - ntes_last_updated) > timedelta(hours=4)
        )

    @classmethod
    def _should_suppress_closure(cls, tracker: _TrainTrackerState, now: datetime) -> bool:
        """Suppress closure display for unstarted trains or trains stuck on yesterday's NTES status."""
        if tracker.checks_done == 0 or tracker.passed_anchor or tracker.web_eta_verified:
            return False
        if tracker.suppress_closure:
            return True
        if tracker.current_location_label and any(
            phrase in tracker.current_location_label.lower()
            for phrase in _YET_TO_START_PHRASES
        ):
            return True
        return cls._is_old_yesterday_ntes(tracker.ntes_last_updated, now)

    def _should_query_web_unstarted(self, run: TrainRun, tracker: _TrainTrackerState, now: datetime) -> bool:
        """Check unstarted/yesterday trains via webpage every 30m up to 10 times with 0 API calls."""
        if not self.enable_web_crosscheck or not is_web_crosscheck_eligible(run, now):
            return False
        if tracker.excluded or tracker.no_live_data or tracker.final_check_done:
            return False
        if not self._should_suppress_closure(tracker, now):
            return False
        if tracker.unstarted_web_checks >= self.unstarted_web_max_checks:
            return False
        if tracker.last_web_checked_at is not None:
            elapsed = abs((now - tracker.last_web_checked_at).total_seconds())
            if elapsed < self.unstarted_web_check_interval_sec:
                return False
        return True

    def _apply_unstarted_web_result(
        self,
        run: TrainRun,
        tracker: _TrainTrackerState,
        web_res: WebEtaResult | None,
        now: datetime,
    ) -> bool:
        """Apply webpage check result for an unstarted train; return True if a valid live ETA was adopted."""
        tracker.last_web_checked_at = now
        if web_res is not None:
            check_dt = (
                web_res.station_eta
                if (not run.halts_at_mdnr and web_res.station_eta is not None)
                else web_res.eta
            )
            is_valid_started = web_res.passed or check_dt >= now - timedelta(minutes=2)
        else:
            is_valid_started = False
        if is_valid_started and web_res is not None:
            tracker.eta_override = web_res.eta
            tracker.latest_eta = web_res.eta
            tracker.latest_delay_min = max(
                0, int((web_res.eta - tracker.scheduled_eta).total_seconds() // 60)
            )
            tracker.pre_closure_check_done = now >= web_res.eta - timedelta(
                minutes=PRE_CLOSURE_CHECK_MIN
            )
            tracker.suppress_closure = False
            tracker.web_eta_verified = True
            tracker.current_location_label = f"whereismytrain.org.in ({web_res.source_detail})"
            if web_res.passed:
                tracker.passed_anchor = True
                tracker.final_check_done = True
            else:
                tracker.final_check_done = False
                tracker.locked_until_final = False
            return True

        tracker.unstarted_web_checks += 1
        if tracker.unstarted_web_checks >= self.unstarted_web_max_checks:
            tracker.no_live_data = True
            tracker.final_check_done = True
        return False

    def _should_query_web_stale(self, run: TrainRun, tracker: _TrainTrackerState, now: datetime) -> bool:
        """Check started stale-NTES trains via webpage every 10m (0 API calls) up to 10 tries."""
        if not self.enable_web_crosscheck or not is_web_crosscheck_eligible(run, now):
            return False
        if (
            (tracker.checks_done == 0 and not tracker.web_eta_verified)
            or tracker.excluded
            or tracker.no_live_data
            or tracker.final_check_done
        ):
            return False
        if self._should_suppress_closure(tracker, now):
            return False
        if not self._is_stale_ntes(tracker, now):
            return False
        if tracker.stale_web_checks >= self.stale_web_max_checks:
            return False
        last_chk = tracker.last_web_checked_at or tracker.last_checked_at
        if last_chk is not None:
            elapsed = abs((now - last_chk).total_seconds())
            if elapsed < self.stale_web_check_interval_sec:
                return False
        return True

    def _apply_web_eta_to_tracker(
        self,
        tracker: _TrainTrackerState,
        web_res: WebEtaResult,
        now: datetime,
    ) -> None:
        """Apply a selected webpage ETA onto `tracker`."""
        web_eta = web_res.eta
        tracker.eta_override = web_eta
        tracker.latest_eta = web_eta
        tracker.latest_delay_min = max(
            0, int((web_eta - tracker.scheduled_eta).total_seconds() // 60)
        )
        tracker.pre_closure_check_done = now >= web_eta - timedelta(
            minutes=PRE_CLOSURE_CHECK_MIN
        )
        if web_res.passed:
            tracker.passed_anchor = True
            tracker.final_check_done = True
        elif web_eta > now and not tracker.passed_anchor:
            tracker.final_check_done = False

    def _apply_stale_web_result(
        self,
        tracker: _TrainTrackerState,
        web_res: WebEtaResult | None,
        now: datetime,
    ) -> bool:
        """Update stale train ETA from webpage check; return True when webpage ETA was applied."""
        tracker.last_web_checked_at = now
        tracker.stale_web_checks += 1
        if web_res is None:
            return False
        self._apply_web_eta_to_tracker(tracker, web_res, now)
        return True

    def _apply_fresh_web_result(
        self,
        tracker: _TrainTrackerState,
        web_res: WebEtaResult | None,
        now: datetime,
    ) -> bool:
        """For fresh NTES, select webpage ETA when it is earlier (closest) or already passed; else keep API ETA."""
        if web_res is None:
            return False
        tracker.last_web_checked_at = now
        if not (web_res.eta < tracker.latest_eta or (web_res.passed and not tracker.passed_anchor)):
            return False
        self._apply_web_eta_to_tracker(tracker, web_res, now)
        tracker.current_location_label = f"whereismytrain.org.in ({web_res.source_detail})"
        if not web_res.passed and now >= web_res.eta - timedelta(minutes=self.final_check_min):
            tracker.locked_until_final = True
            tracker.final_window_check_done = True
            if tracker.passed_anchor or now >= web_res.eta - timedelta(minutes=self.flanking_confirm_check_min):
                tracker.final_check_done = True
            else:
                tracker.final_check_done = False
        return True

    def _should_query_web_early(
        self,
        run: TrainRun,
        tracker: _TrainTrackerState,
        lead_min: int,
        now: datetime,
    ) -> bool:
        """Run T-45m / T-30m checks via webpage only (0 API calls) before T-18m / T-20m."""
        if not self.enable_web_crosscheck or not is_web_crosscheck_eligible(run, now):
            return False
        if tracker.excluded or tracker.no_live_data or tracker.final_check_done or tracker.passed_anchor:
            return False
        if self._should_suppress_closure(tracker, now):
            return False

        pre_closure_at = tracker.latest_eta - timedelta(minutes=PRE_CLOSURE_CHECK_MIN)
        if now >= pre_closure_at:
            return False

        last_any_check = max(
            (dt for dt in (tracker.last_checked_at, tracker.last_web_checked_at) if dt is not None),
            default=None,
        )
        if last_any_check is not None:
            if abs((now - last_any_check).total_seconds()) < MIN_RECHECK_COOLDOWN_SEC:
                return False

        lead_30_at = tracker.latest_eta - timedelta(minutes=self.early_check_min)
        lead_45_at = tracker.latest_eta - timedelta(minutes=self.late_recovery_check_min)

        if tracker.checks_done == 0:
            return (
                self.early_check_min > lead_min
                and now >= lead_30_at
                and now < tracker.scheduled_eta - timedelta(minutes=lead_min)
                and (tracker.last_web_checked_at is None or tracker.last_web_checked_at < lead_30_at)
            )

        early_30m_due = (
            self.early_check_min > lead_min
            and now >= lead_30_at
            and (last_any_check is None or last_any_check < lead_30_at)
        )
        early_45m_due = (
            self.late_recovery_check_min > self.early_check_min
            and tracker.latest_delay_min > 20
            and now >= lead_45_at
            and (last_any_check is None or last_any_check < lead_45_at)
        )
        return early_30m_due or early_45m_due

    def _apply_early_web_result(
        self,
        tracker: _TrainTrackerState,
        web_res: WebEtaResult | None,
        now: datetime,
    ) -> bool:
        """Apply T-45m / T-30m web-only check result onto `tracker` (0 API calls)."""
        tracker.last_web_checked_at = now
        if web_res is None:
            return False
        self._apply_web_eta_to_tracker(tracker, web_res, now)
        tracker.current_location_label = f"whereismytrain.org.in ({web_res.source_detail})"
        if not web_res.passed and tracker.latest_delay_min > 3:
            tracker.locked_until_final = False
            tracker.final_window_check_done = False
        return True

    def _should_query_now(
        self,
        tracker: _TrainTrackerState,
        lead_min: int,
        now: datetime,
    ) -> bool:
        """Return True if a direction-aware live check should run at `now`."""
        if tracker.final_check_done or tracker.excluded or tracker.no_live_data:
            return False
        if self._in_error_cooldown(tracker, now):
            return False
        if self._should_suppress_closure(tracker, now):
            return False

        has_upstream_anchor = tracker.eta_override is not None and not tracker.passed_anchor
        post_eta_min = 60 if has_upstream_anchor else 15
        post_eta_cutoff = tracker.latest_eta + timedelta(minutes=post_eta_min)
        if tracker.checks_done == 0:
            cold_cutoff = tracker.scheduled_eta + timedelta(minutes=COLD_START_GRACE_MIN)
            return tracker.scheduled_eta - timedelta(minutes=lead_min) <= now <= cold_cutoff

        if now > post_eta_cutoff:
            tracker.final_check_done = True
            return False

        pre_closure_at = tracker.latest_eta - timedelta(minutes=PRE_CLOSURE_CHECK_MIN)
        final_at = tracker.latest_eta - timedelta(minutes=self.final_check_min)
        flanking_at = tracker.latest_eta - timedelta(minutes=self.flanking_confirm_check_min)
        elapsed_since_last = (
            abs((now - tracker.last_checked_at).total_seconds())
            if tracker.last_checked_at is not None
            else float(MIN_RECHECK_COOLDOWN_SEC)
        )
        pre_closure_due = (
            tracker.latest_delay_min > 3
            and not tracker.pre_closure_check_done
            and now >= pre_closure_at
            and elapsed_since_last >= PRE_CLOSURE_MIN_COOLDOWN_SEC
        )

        if tracker.locked_until_final:
            if pre_closure_due:
                return True
            if not tracker.final_window_check_done:
                return now >= final_at and elapsed_since_last >= MIN_RECHECK_COOLDOWN_SEC
            return now >= flanking_at and elapsed_since_last >= MIN_RECHECK_COOLDOWN_SEC

        if pre_closure_due:
            return True

        sched_recheck_at = tracker.scheduled_eta - timedelta(minutes=10)
        approaching_sched = (
            tracker.latest_delay_min > 3
            and now >= sched_recheck_at
            and (tracker.last_checked_at is None or tracker.last_checked_at < sched_recheck_at)
        )
        next_trigger = tracker.latest_eta - timedelta(minutes=lead_min)
        use_earliest = tracker.earliest_eta is not None and not (
            tracker.last_checked_at is not None
            and now > tracker.earliest_eta + timedelta(minutes=15)
            and tracker.last_checked_at >= tracker.earliest_eta - timedelta(minutes=5)
        )
        if use_earliest and tracker.earliest_eta is not None:
            next_trigger = min(
                next_trigger,
                tracker.earliest_eta - timedelta(minutes=lead_min),
            )
        if now < next_trigger and not approaching_sched:
            return False

        if tracker.last_checked_at is not None:
            elapsed = abs((now - tracker.last_checked_at).total_seconds())
            if tracker.latest_delay_min > 3 and now < pre_closure_at:
                cooldown_sec = LATE_FAR_RECHECK_COOLDOWN_SEC
            else:
                cooldown_sec = MIN_RECHECK_COOLDOWN_SEC
            if elapsed < cooldown_sec:
                return False

        return True

    def _should_query_startup(
        self,
        tracker: _TrainTrackerState,
        now: datetime,
    ) -> bool:
        """On first open/reload, check unseen trains in [now - 2h, now] to catch very late trains."""
        if tracker.checks_done > 0 or tracker.excluded or tracker.no_live_data:
            return False
        if self._in_error_cooldown(tracker, now):
            return False
        lookback_start = now - timedelta(minutes=self.startup_lookback_min)
        return lookback_start <= tracker.scheduled_eta <= now

    def _get_http_get(self):
        """Return a thread-local Session.get in production while honoring patched requests.get in tests."""
        if requests.get is not _DEFAULT_REQUESTS_GET:
            return requests.get
        sess = getattr(self._session_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._session_local.session = sess
        return sess.get

    def _fetch_train_payload(
        self,
        train_no: str,
        resolved_key: str,
        origin_date: str | None,
    ) -> tuple[str, dict, str | None]:
        """Thread-safe HTTP fetch returning ('ok' | 'no_live_data' | 'rate_limited' | 'error', payload, error_msg)."""
        url = f"{self.base_url}/api/v1/live/{train_no}"
        headers = {"x-api-key": resolved_key, "accept": "application/json"}
        params = {"date": origin_date} if origin_date else None
        try:
            http_get = self._get_http_get()
            resp = http_get(url, params=params, headers=headers, timeout=self.timeout_sec)
            payload: dict = {}
            try:
                payload = resp.json()
            except Exception:
                payload = {}

            err_code = str(payload.get("code") or "").upper()
            if resp.status_code == 404 or err_code in ("NO_LIVE_DATA", "NOT_FOUND", "TRAIN_NOT_RUNNING", "CANCELLED"):
                return "no_live_data", payload, None

            if resp.status_code == 429:
                return "rate_limited", payload, f"train {train_no}: HTTP 429 (rate limited)"

            if resp.status_code != 200:
                snippet = (resp.text or "").strip().replace("\n", " ")[:120]
                return "error", payload, f"train {train_no}: HTTP {resp.status_code} ({snippet or 'no body'})"

            if payload.get("success") is False or payload.get("status") is False:
                msg = str(payload.get("message") or payload.get("error") or "success=false")
                msg_l = msg.lower()
                if "cancel" in msg_l or "not running" in msg_l or "no live" in msg_l:
                    return "no_live_data", payload, None
                return "error", payload, f"train {train_no}: {msg}"

            data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            cancel_probe = " ".join(
                str(data.get(k) or "")
                for k in ("locationStatus", "status", "trainStatus", "runningStatus", "message")
            ).lower()
            if "cancelled" in cancel_probe or "canceled" in cancel_probe or "not running today" in cancel_probe:
                return "no_live_data", payload, None

            return "ok", payload, None
        except Exception as exc:
            return "error", {}, f"train {train_no}: {type(exc).__name__}: {exc}"

    def _apply_fetch_result(
        self,
        run: TrainRun,
        tracker: _TrainTrackerState,
        outcome: str,
        payload: dict,
        error_msg: str | None,
        now: datetime,
    ) -> str:
        """Apply fetched API outcome to `_TrainTrackerState` using live-adjusted `new_eta`."""
        if outcome == "no_live_data":
            tracker.no_live_data = True
            tracker.final_check_done = True
            tracker.last_checked_at = now
            tracker.last_error_at = None
            return "no_live_data"
        if outcome != "ok":
            tracker.last_error_at = now
            if outcome == "rate_limited":
                self._rate_limited_until = now + timedelta(seconds=ERROR_RETRY_COOLDOWN_SEC)
            if error_msg:
                self.last_error = error_msg
            return "error"

        tracker.last_error_at = None
        prev_eta_override = tracker.eta_override
        prev_latest_eta = tracker.latest_eta
        prev_delay_min = tracker.latest_delay_min
        prev_web_verified = tracker.web_eta_verified
        had_web_override = (
            prev_eta_override is not None
            and tracker.last_web_checked_at is not None
            and (tracker.stale_web_checks > 0 or prev_web_verified)
        )

        api_updated_at, ntes_last_updated, loc_label = _extract_freshness_metadata(payload, now.tzinfo)
        if api_updated_at is not None:
            tracker.api_updated_at = api_updated_at
        if ntes_last_updated is not None:
            tracker.ntes_last_updated = ntes_last_updated
        if loc_label is not None:
            tracker.current_location_label = loc_label

        delay_min, route_codes, passed_mdnr, reached_downstream = _extract_train_delay_and_route(
            payload,
            direction=run.direction,
            scheduled_eta=tracker.scheduled_eta,
        )
        yet_delay: int | None = None
        flanking_dep_dt: datetime | None = None
        anchor_dep_dt: datetime | None = None
        if not passed_mdnr and not reached_downstream:
            yet_delay = _compute_yet_to_start_delay(payload, run.origin_date, now, run=run)
            if yet_delay is not None:
                delay_min = yet_delay if delay_min <= 0 else max(delay_min, yet_delay)
            else:
                lag_min = self.api_delay_lag_min if run.halts_at_mdnr else self.nonstop_api_delay_lag_min
                delay_min += lag_min
                flanking_dep_dt = _extract_flanking_departure(
                    payload,
                    direction=run.direction,
                    now=now,
                    run=run,
                )
                if flanking_dep_dt is None and not run.halts_at_mdnr:
                    anchor_code = "GZB" if run.direction == Direction.NORTH else "MTC"
                    anchor_dep_dt = _extract_station_departure(
                        payload,
                        anchor_code,
                        now=now,
                        run=run,
                    )
        tracker.excluded = is_excluded_train(run.train_no, route_stations=route_codes)
        prev_eta = tracker.latest_eta
        if flanking_dep_dt is not None:
            if run.direction == Direction.NORTH:
                travel_min = self.mud_to_fatak_min if run.halts_at_mdnr else self.nonstop_mud_to_fatak_min
            else:
                travel_min = self.muz_to_fatak_min if run.halts_at_mdnr else self.nonstop_muz_to_fatak_min
            new_eta = flanking_dep_dt + timedelta(minutes=travel_min)
            tracker.eta_override = new_eta
        elif anchor_dep_dt is not None:
            if run.direction == Direction.NORTH:
                anchor_travel = NONSTOP_GZB_TO_FATAK_MIN_BY_CATEGORY.get(
                    run.category, DEFAULT_NONSTOP_GZB_TO_FATAK_MIN
                )
                flanking_min = self.nonstop_mud_to_fatak_min
            else:
                anchor_travel = NONSTOP_MTC_TO_FATAK_MIN_BY_CATEGORY.get(
                    run.category, DEFAULT_NONSTOP_MTC_TO_FATAK_MIN
                )
                flanking_min = self.nonstop_muz_to_fatak_min
            anchor_eta = anchor_dep_dt + timedelta(minutes=anchor_travel)
            delay_eta = tracker.scheduled_eta + timedelta(minutes=delay_min)
            new_eta = delay_eta if delay_eta > anchor_eta + timedelta(minutes=2) else anchor_eta

            # While still upstream of MUD/MUZ and MDNR, never freeze ETA in the past (or <5m out on stale NTES).
            max_anchor_eta = anchor_dep_dt + timedelta(minutes=90)
            ntes_is_stale_now = (
                tracker.ntes_last_updated is not None
                and (now - tracker.ntes_last_updated).total_seconds() / 60.0 > self.stale_ntes_age_min
            )
            if now <= max_anchor_eta and (
                now >= new_eta
                or (ntes_is_stale_now and new_eta < now + timedelta(minutes=5))
            ):
                slid_eta = min(max_anchor_eta, now + timedelta(minutes=flanking_min))
                if slid_eta > new_eta:
                    new_eta = slid_eta
            delay_min = max(delay_min, int((new_eta - tracker.scheduled_eta).total_seconds() // 60))
            tracker.eta_override = new_eta
        else:
            tracker.eta_override = None
            new_eta = tracker.scheduled_eta + timedelta(minutes=delay_min)

        # Physical sanity guard: if train already reached MUD/GZB (South) or MUZ/MTC (North),
        # it cleared MDNR at least ~12 min ago even if downstream currentDelayMin grew afterwards.
        if reached_downstream:
            max_eta = now - timedelta(minutes=12)
            if new_eta > max_eta:
                new_eta = max_eta
                delay_min = max(0, int((new_eta - tracker.scheduled_eta).total_seconds() // 60))
        elif passed_mdnr:
            max_eta = now - timedelta(minutes=2)
            if new_eta > max_eta:
                new_eta = max_eta
                delay_min = max(0, int((new_eta - tracker.scheduled_eta).total_seconds() // 60))

        tracker.earliest_eta = (
            _compute_earliest_possible_eta(payload, run.direction, now, run=run)
            if not passed_mdnr and not reached_downstream
            else None
        )
        tracker.passed_anchor = passed_mdnr or reached_downstream or (flanking_dep_dt is not None)
        is_old_yesterday = self._is_old_yesterday_ntes(tracker.ntes_last_updated, now)
        ntes_still_stale = self._is_stale_ntes(tracker, now)
        ntes_still_unstarted = yet_delay is not None or is_old_yesterday
        preserve_web_eta = (
            had_web_override
            and not passed_mdnr
            and not reached_downstream
            and flanking_dep_dt is None
            and anchor_dep_dt is None
            and (
                (ntes_still_stale and not ntes_still_unstarted)
                or (prev_web_verified and ntes_still_unstarted)
            )
        )
        if preserve_web_eta:
            tracker.eta_override = prev_eta_override
            new_eta = prev_latest_eta
            delay_min = prev_delay_min

        if prev_web_verified and ntes_still_unstarted and not passed_mdnr and not reached_downstream:
            tracker.suppress_closure = False
            tracker.web_eta_verified = True
        else:
            tracker.suppress_closure = (not tracker.passed_anchor) and ntes_still_unstarted
            if not tracker.suppress_closure:
                tracker.web_eta_verified = False

        if not ntes_still_stale:
            tracker.stale_web_checks = 0
        tracker.latest_delay_min = delay_min
        tracker.latest_eta = new_eta
        tracker.checks_done += 1
        tracker.last_checked_at = now
        tracker.pre_closure_check_done = now >= new_eta - timedelta(minutes=PRE_CLOSURE_CHECK_MIN)

        diff_min = abs((new_eta - prev_eta).total_seconds()) / 60.0
        final_window_dt = new_eta - timedelta(minutes=self.final_check_min)
        flanking_confirm_dt = new_eta - timedelta(minutes=self.flanking_confirm_check_min)
        in_final_window = now >= final_window_dt
        in_flanking_confirm_window = now >= flanking_confirm_dt

        # Evaluate T - final_check_min (11m) completion strictly against UPDATED live ETA (or passed status).
        # Keep T - 11m pre-closure check, then allow 1 follow-up check at T - 5m until MUD/MUZ/MDNR passes.
        if passed_mdnr or reached_downstream:
            tracker.locked_until_final = True
            tracker.final_window_check_done = True
            tracker.final_check_done = True
        elif in_final_window:
            tracker.locked_until_final = True
            tracker.final_window_check_done = True
            if tracker.passed_anchor or in_flanking_confirm_window:
                tracker.final_check_done = True
            else:
                tracker.final_check_done = False
        elif tracker.web_eta_verified and ntes_still_unstarted:
            # Web crosscheck already confirmed departure while irctc.dev remains stuck unstarted;
            # lock polling until milestone/final checks instead of repeatedly discarding API responses.
            tracker.locked_until_final = True
            tracker.final_window_check_done = False
        elif tracker.checks_done >= self.max_checks_per_train:
            tracker.locked_until_final = True
            tracker.final_window_check_done = False
        elif yet_delay is not None:
            # Never lock a train that has not departed its origin yet; re-evaluate as delay grows
            tracker.locked_until_final = False
            tracker.final_window_check_done = False
        elif delay_min > 3:
            # Late trains can recover schedule slack; keep checking until T - final_check_min
            tracker.locked_until_final = False
            tracker.final_window_check_done = False
        elif diff_min < self.stability_diff_min and now >= new_eta - timedelta(minutes=self._lead_minutes(run)):
            tracker.locked_until_final = True
            tracker.final_window_check_done = False

        return "ok"

    def _pick_closest_upcoming_train(
        self,
        scheduled_runs: list[TrainRun],
        crossing,
        key_hash: str,
        now: datetime,
    ) -> tuple[TrainRun, _TrainTrackerState, str] | None:
        """Select the single upcoming/approaching train closest to `now`, skipping finished ones."""
        best: tuple[tuple[int, float], TrainRun, _TrainTrackerState, str] | None = None
        cutoff = now - timedelta(minutes=5)

        for run in scheduled_runs:
            win = compute_closure_window(run, crossing)
            if win is None:
                continue
            scoped_id = f"{run.service_date or win.eta_crossing.date().isoformat()}:{run.train_no}"
            tracker = self._trackers.get((key_hash, scoped_id))
            if tracker is None:
                tracker = _TrainTrackerState(
                    scheduled_eta=win.eta_crossing,
                    latest_eta=win.eta_crossing,
                )
                self._trackers[(key_hash, scoped_id)] = tracker

            if tracker.excluded or tracker.no_live_data or tracker.final_check_done:
                continue
            eta = tracker.latest_eta
            shift = eta - win.eta_crossing
            live_close_end = win.close_end + shift
            if live_close_end < now and eta < cutoff:
                continue

            # Strongly prefer non-suppressed upcoming/active trains (not already past ETA by >30s)
            suppressed_penalty = 1 if self._should_suppress_closure(tracker, now) else 0
            past_penalty = 0 if eta >= now - timedelta(seconds=30) else 1
            rank = (suppressed_penalty, past_penalty, abs((eta - now).total_seconds()))
            if best is None or rank < best[0]:
                best = (rank, run, tracker, scoped_id)

        return (best[1], best[2], best[3]) if best is not None else None

    @staticmethod
    def _pick_upcoming_runs_by_train_nos(
        run_entries: list[tuple[TrainRun, _TrainTrackerState, str]],
        crossing,
        now: datetime,
        target_train_nos: list[str],
    ) -> list[tuple[TrainRun, _TrainTrackerState, str]]:
        """Pick the earliest upcoming non-finished run for each requested train number."""
        picked: list[tuple[TrainRun, _TrainTrackerState, str]] = []
        cutoff = now - timedelta(minutes=5)
        for target_no in target_train_nos:
            best_entry: tuple[datetime, TrainRun, _TrainTrackerState, str] | None = None
            for run, tracker, scoped_id in run_entries:
                if run.train_no != target_no:
                    continue
                if tracker.excluded or tracker.no_live_data or tracker.final_check_done:
                    continue
                win = compute_closure_window(run, crossing)
                if win is None:
                    continue
                eta = tracker.latest_eta
                live_close_end = win.close_end + (eta - win.eta_crossing)
                if live_close_end < cutoff and eta < cutoff:
                    continue
                if best_entry is None or eta < best_entry[0]:
                    best_entry = (eta, run, tracker, scoped_id)
            if best_entry is not None:
                picked.append((best_entry[1], best_entry[2], best_entry[3]))
        return picked

    @classmethod
    def _apply_tracker_overrides(
        cls,
        runs: list[TrainRun],
        excluded_scoped_ids: set[str],
        tracker_by_id: dict[str, _TrainTrackerState],
        now: datetime | None = None,
        stale_web_max_checks: int = STALE_WEB_MAX_CHECKS,
    ) -> list[TrainRun]:
        """Exclude cancelled/rerouted runs and attach ETA overrides + freshness metadata."""
        filtered: list[TrainRun] = []
        for run in runs:
            sid = f"{run.service_date or ''}:{run.train_no}"
            if sid in excluded_scoped_ids:
                continue
            tr = tracker_by_id.get(sid)
            if tr is not None:
                if tr.eta_override is not None:
                    run.eta_crossing_override = tr.eta_override
                run.api_updated_at = tr.api_updated_at
                run.ntes_last_updated = tr.ntes_last_updated
                run.last_checked_at = tr.last_checked_at
                run.last_web_checked_at = tr.last_web_checked_at
                run.current_location_label = tr.current_location_label
                run.suppress_closure = (
                    cls._should_suppress_closure(tr, now) if now is not None else tr.suppress_closure
                )
                run.stale_web_exhausted = tr.stale_web_checks >= stale_web_max_checks
            filtered.append(run)
        return filtered

    @staticmethod
    def _build_runs_from_scheduled(
        scheduled_runs: list[TrainRun],
        merged_delays: dict[str, int],
        live_scoped_ids: set[str],
        now: datetime,
    ) -> list[TrainRun]:
        """Reuse base scheduled runs, recomputing station times/position only for delayed trains."""
        corridor = load_corridor()
        stations_by_code = {s.code: s for s in corridor.stations}
        horizon_start_limit = now + timedelta(hours=5)
        result: list[TrainRun] = []

        for run in scheduled_runs:
            scoped_key = f"{run.service_date or ''}:{run.train_no}"
            delay_min = int(merged_delays.get(scoped_key, merged_delays.get(run.train_no, 0)))
            is_live = (scoped_key in live_scoped_ids) or (run.train_no in live_scoped_ids)
            if delay_min == 0:
                result.append(run.model_copy(update={"has_live_anchor": True}) if is_live else run)
                continue

            delta = timedelta(minutes=delay_min)
            delayed_times = {
                code: {ev: dt + delta for ev, dt in stop.items()}
                for code, stop in run.station_times.items()
            }
            all_times = [dt for stop in delayed_times.values() for dt in stop.values()]
            if not all_times:
                continue
            start_t = min(all_times)
            if start_t > horizon_start_limit:
                continue
            km, lat, lon, corr_status = _estimate_position(
                delayed_times,
                run.direction,
                stations_by_code,
                corridor.stations,
                now,
            )
            result.append(
                run.model_copy(
                    update={
                        "delay_min": delay_min,
                        "station_times": delayed_times,
                        "current_km_from_gzb": km,
                        "current_lat": lat,
                        "current_lon": lon,
                        "corridor_status": corr_status,
                        "has_live_anchor": is_live,
                    }
                )
            )
        return result

    def get_corridor_trains(
        self,
        now: datetime,
        delays: dict[str, int] | None = None,
        ignore_day_filter: bool = False,
        api_key: str | None = None,
        force_refresh: bool = False,
        startup_scan: bool = False,
        force_train_nos: list[str] | set[str] | None = None,
        closing_soon_key: str | None = None,
    ) -> tuple[list[TrainRun], str, int]:
        resolved_key = (self.default_api_key if api_key is None else api_key).strip()
        if not resolved_key:
            fallback_runs = build_corridor_runs(
                now=now,
                delays=delays,
                ignore_day_filter=ignore_day_filter,
                all_live=False,
            )
            return fallback_runs, "live_api (irctc.dev API key not set - scheduled fallback)", 999

        crossing = get_primary_crossing()
        key_hash = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()
        unstarted_window_min = (
            self.unstarted_web_max_checks * self.unstarted_web_check_interval_sec
        ) // 60 + 60
        base_lookback = max(
            45,
            self.startup_lookback_min if startup_scan else 45,
            COLD_START_GRACE_MIN + 15,
        )

        with self._lock:
            self._sync_persisted_if_newer()
            needed_lookback = base_lookback
            for (kh, _), tr in self._trackers.items():
                if kh != key_hash or tr.excluded or tr.no_live_data:
                    continue
                if tr.suppress_closure or not tr.final_check_done:
                    age_min = int((now - tr.scheduled_eta).total_seconds() // 60) + 30
                    if age_min > needed_lookback:
                        needed_lookback = age_min
            scan_lookback = min(max(base_lookback, unstarted_window_min), needed_lookback)

        scheduled_runs = build_corridor_runs(
            now=now,
            delays=None,
            ignore_day_filter=ignore_day_filter,
            all_live=False,
            lookback_minutes=scan_lookback,
        )

        with self._lock:
            self._sync_persisted_if_newer()
            run_entries: list[tuple[TrainRun, _TrainTrackerState, str]] = []
            for run in scheduled_runs:
                win = compute_closure_window(run, crossing)
                if win is None:
                    continue
                scoped_id = f"{run.service_date or win.eta_crossing.date().isoformat()}:{run.train_no}"
                tracker = self._trackers.get((key_hash, scoped_id))
                if tracker is None:
                    tracker = _TrainTrackerState(
                        scheduled_eta=win.eta_crossing,
                        latest_eta=win.eta_crossing,
                    )
                    self._trackers[(key_hash, scoped_id)] = tracker
                run_entries.append((run, tracker, scoped_id))

            effective_startup_scan = startup_scan
            if (
                effective_startup_scan
                and self._last_startup_scan_at is not None
                and 0 <= (now - self._last_startup_scan_at).total_seconds() < self.startup_scan_cooldown_sec
            ):
                effective_startup_scan = False

            to_fetch: list[tuple[TrainRun, _TrainTrackerState, str]] = []
            closest_train_no: str | None = None
            closing_soon_checked_nos: list[str] = []
            scoped_closing_soon_token: str | None = None

            normalized_force_nos: list[str] = []
            if force_train_nos:
                seen_force: set[str] = set()
                for raw_no in force_train_nos:
                    t_no = str(raw_no).strip()
                    if t_no and t_no not in seen_force:
                        seen_force.add(t_no)
                        normalized_force_nos.append(t_no)

            if normalized_force_nos and closing_soon_key:
                candidate_token = f"{key_hash}|{closing_soon_key.strip()}"
                if candidate_token in self._closing_soon_refresh_keys:
                    normalized_force_nos = []
                else:
                    scoped_closing_soon_token = candidate_token

            if normalized_force_nos:
                for run, tracker, scoped_id in self._pick_upcoming_runs_by_train_nos(
                    run_entries, crossing, now, normalized_force_nos
                ):
                    to_fetch.append((run, tracker, scoped_id))
                    closing_soon_checked_nos.append(run.train_no)

            if force_refresh:
                picked = self._pick_closest_upcoming_train(scheduled_runs, crossing, key_hash, now)
                if picked is not None:
                    closest_run, closest_tracker, scoped_id = picked
                    closest_train_no = closest_run.train_no
                    if all(sid != scoped_id for _, _, sid in to_fetch):
                        to_fetch.append((closest_run, closest_tracker, scoped_id))

            already_queued = {sid for _, _, sid in to_fetch}
            for run, tracker, scoped_id in run_entries:
                if scoped_id in already_queued:
                    continue
                should_call = (
                    self._should_query_startup(tracker, now) if effective_startup_scan else False
                ) or self._should_query_now(tracker, self._lead_minutes(run), now)
                if should_call:
                    to_fetch.append((run, tracker, scoped_id))
                    already_queued.add(scoped_id)

            web_only_to_fetch: list[tuple[TrainRun, _TrainTrackerState, str]] = []
            for run, tracker, scoped_id in run_entries:
                if scoped_id in already_queued:
                    continue
                if (
                    self._should_query_web_unstarted(run, tracker, now)
                    or self._should_query_web_stale(run, tracker, now)
                    or self._should_query_web_early(run, tracker, self._lead_minutes(run), now)
                ):
                    web_only_to_fetch.append((run, tracker, scoped_id))

            web_eligible_to_fetch = [
                (run, tracker, sid)
                for run, tracker, sid in to_fetch
                if self.enable_web_crosscheck and is_web_crosscheck_eligible(run, now)
            ]

        attempted = len(to_fetch)
        attempted_web = len(web_only_to_fetch)
        fetched_results: list[
            tuple[TrainRun, _TrainTrackerState, str, str, dict, str | None]
        ] = []
        web_only_results: list[tuple[TrainRun, _TrainTrackerState, str, WebEtaResult | None]] = []
        succeeded = 0
        no_data_trains: list[str] = []
        applied_outcomes: dict[str, str] = {}
        web_results_by_sid: dict[str, WebEtaResult | None] = {}

        if attempted == 1 and attempted_web == 0 and not web_eligible_to_fetch:
            run, tracker, sid = to_fetch[0]
            outcome, payload, err = self._fetch_train_payload(run.train_no, resolved_key, run.origin_date)
            fetched_results.append((run, tracker, sid, outcome, payload, err))
            with self._lock:
                res = self._apply_fetch_result(run, tracker, outcome, payload, err, now)
                applied_outcomes[sid] = res
                if res == "ok":
                    succeeded += 1
                elif res == "no_live_data":
                    no_data_trains.append(run.train_no)
        elif attempted >= 1 or attempted_web >= 1:
            total_workers = min(8, attempted + len(web_eligible_to_fetch) + attempted_web)
            with ThreadPoolExecutor(max_workers=max(1, total_workers)) as pool:
                api_fut_map = {
                    pool.submit(self._fetch_train_payload, run.train_no, resolved_key, run.origin_date): (
                        run,
                        tracker,
                        sid,
                    )
                    for run, tracker, sid in to_fetch
                }
                simultaneous_web_futs = {
                    sid: pool.submit(
                        fetch_whereismytrain_eta,
                        run,
                        tracker.scheduled_eta,
                        now,
                        timeout_sec=self.web_timeout_sec,
                        nonstop_mud_to_fatak_min=self.nonstop_mud_to_fatak_min,
                        nonstop_muz_to_fatak_min=self.nonstop_muz_to_fatak_min,
                    )
                    for run, tracker, sid in web_eligible_to_fetch
                }
                web_only_futs = [
                    (
                        run,
                        tracker,
                        sid,
                        pool.submit(
                            fetch_whereismytrain_eta,
                            run,
                            tracker.scheduled_eta,
                            now,
                            timeout_sec=self.web_timeout_sec,
                            nonstop_mud_to_fatak_min=self.nonstop_mud_to_fatak_min,
                            nonstop_muz_to_fatak_min=self.nonstop_muz_to_fatak_min,
                        ),
                    )
                    for run, tracker, sid in web_only_to_fetch
                ]

                for api_fut in as_completed(api_fut_map):
                    run, tracker, sid = api_fut_map[api_fut]
                    outcome, payload, err = api_fut.result()
                    fetched_results.append((run, tracker, sid, outcome, payload, err))
                    with self._lock:
                        res = self._apply_fetch_result(run, tracker, outcome, payload, err, now)
                        applied_outcomes[sid] = res
                        if res == "ok":
                            succeeded += 1
                        elif res == "no_live_data":
                            no_data_trains.append(run.train_no)

                for sid, web_fut in simultaneous_web_futs.items():
                    if applied_outcomes.get(sid) == "ok":
                        web_results_by_sid[sid] = web_fut.result()
                for run, tracker, sid, web_fut in web_only_futs:
                    web_only_results.append((run, tracker, sid, web_fut.result()))

        web_eta_used_trains: list[str] = []
        web_unstarted_checked_trains: list[str] = []
        with self._lock:
            for run, tracker, sid, _, _, _ in fetched_results:
                if applied_outcomes.get(sid) != "ok":
                    continue
                if sid not in web_results_by_sid or not is_web_crosscheck_eligible(run, now):
                    continue
                web_res = web_results_by_sid[sid]
                if self._should_suppress_closure(tracker, now):
                    if self._apply_unstarted_web_result(run, tracker, web_res, now):
                        web_eta_used_trains.append(run.train_no)
                    else:
                        web_unstarted_checked_trains.append(run.train_no)
                    continue
                if web_res is None:
                    continue
                if self._is_stale_ntes(tracker, now):
                    if self._apply_stale_web_result(tracker, web_res, now):
                        web_eta_used_trains.append(run.train_no)
                elif self._apply_fresh_web_result(tracker, web_res, now):
                    web_eta_used_trains.append(run.train_no)

            for run, tracker, sid, web_res in web_only_results:
                if self._should_suppress_closure(tracker, now):
                    if self._apply_unstarted_web_result(run, tracker, web_res, now):
                        web_eta_used_trains.append(run.train_no)
                    else:
                        web_unstarted_checked_trains.append(run.train_no)
                elif self._is_stale_ntes(tracker, now):
                    if self._apply_stale_web_result(tracker, web_res, now):
                        web_eta_used_trains.append(run.train_no)
                elif self._apply_early_web_result(tracker, web_res, now):
                    web_eta_used_trains.append(run.train_no)

            api_reachable = succeeded > 0 or len(no_data_trains) > 0
            startup_updated = False
            if effective_startup_scan and (attempted == 0 or api_reachable):
                self._last_startup_scan_at = now
                startup_updated = True

            closing_soon_recorded = False
            if (
                scoped_closing_soon_token is not None
                and scoped_closing_soon_token not in self._closing_soon_refresh_keys
            ):
                self._closing_soon_refresh_keys.append(scoped_closing_soon_token)
                if len(self._closing_soon_refresh_keys) > 30:
                    self._closing_soon_refresh_keys = self._closing_soon_refresh_keys[-30:]
                closing_soon_recorded = True

            if attempted > 0 or attempted_web > 0 or startup_updated or closing_soon_recorded:
                self._save_persisted_trackers(now)

            known_delays: dict[str, int] = {}
            live_scoped_ids: set[str] = set()
            excluded_scoped_ids: set[str] = set()
            tracker_by_id: dict[str, _TrainTrackerState] = {}

            for run, tracker, scoped_id in run_entries:
                if tracker.excluded or tracker.no_live_data:
                    excluded_scoped_ids.add(scoped_id)
                elif tracker.checks_done > 0 or tracker.web_eta_verified or tracker.eta_override is not None:
                    known_delays[scoped_id] = tracker.latest_delay_min
                    live_scoped_ids.add(scoped_id)
                    tracker_by_id[scoped_id] = tracker

        if attempted > 0 and not api_reachable:
            fallback_runs = build_corridor_runs(
                now=now,
                delays={**known_delays, **(delays or {})},
                ignore_day_filter=ignore_day_filter,
                live_train_nos=live_scoped_ids,
                all_live=False,
            )
            fallback_runs = self._apply_tracker_overrides(
                fallback_runs,
                excluded_scoped_ids,
                tracker_by_id,
                now=now,
                stale_web_max_checks=self.stale_web_max_checks,
            )
            detail = self.last_error or "unreachable or quota/key error"
            if live_scoped_ids:
                return (
                    fallback_runs,
                    f"irctc.dev partial ({len(live_scoped_ids)} live tracked; poll failed: {detail})",
                    0,
                )
            return (
                fallback_runs,
                f"live_api ({detail} - scheduled fallback)",
                999,
            )

        merged_delays = {**known_delays, **(delays or {})}
        max_delay = max((d for d in merged_delays.values() if d > 0), default=0)
        if max_delay <= max(0, scan_lookback - 45):
            runs = self._build_runs_from_scheduled(
                scheduled_runs,
                merged_delays,
                live_scoped_ids,
                now,
            )
        else:
            runs = build_corridor_runs(
                now=now,
                delays=merged_delays,
                ignore_day_filter=ignore_day_filter,
                live_train_nos=live_scoped_ids,
                all_live=False,
                lookback_minutes=max(scan_lookback, 45 + max_delay),
            )
        runs = self._apply_tracker_overrides(
            runs,
            excluded_scoped_ids,
            tracker_by_id,
            now=now,
            stale_web_max_checks=self.stale_web_max_checks,
        )
        normal_cutoff = now - timedelta(minutes=45)
        runs = [
            r
            for r in runs
            if r.suppress_closure
            or max(
                (dt for stop in r.station_times.values() for dt in stop.values()),
                default=now,
            )
            >= normal_cutoff
        ]

        no_data_note = f"; no live run for {', '.join(no_data_trains)}" if no_data_trains else ""
        web_note = f"; web ETA: {', '.join(web_eta_used_trains)}" if web_eta_used_trains else ""
        web_unstarted_note = (
            f"; web unstarted check: {', '.join(web_unstarted_checked_trains)}"
            if web_unstarted_checked_trains
            else ""
        )
        if closing_soon_checked_nos and not force_refresh and not effective_startup_scan:
            source = (
                f"irctc.dev closing-soon check -> checked {', '.join(closing_soon_checked_nos)} "
                f"({succeeded} ok{no_data_note}{web_note}{web_unstarted_note}; {len(live_scoped_ids)} tracked)"
            )
        elif force_refresh and closest_train_no and attempted == 1:
            source = f"irctc.dev Refresh Now -> checked train {closest_train_no} (1 call{no_data_note}{web_note}{web_unstarted_note})"
        elif force_refresh and closest_train_no and attempted > 1 and not effective_startup_scan:
            source = (
                f"irctc.dev Refresh Now -> checked train {closest_train_no} + "
                f"{attempted - 1} due ({succeeded} ok{no_data_note}{web_note}{web_unstarted_note}; {len(live_scoped_ids)} tracked)"
            )
        elif effective_startup_scan and attempted > 0:
            source = f"irctc.dev startup 2h scan ({succeeded} ok{no_data_note}{web_note}{web_unstarted_note}; {len(live_scoped_ids)} tracked)"
        elif attempted == 0 and attempted_web > 0:
            source = f"irctc.dev direction-aware (0 new calls{web_note}{web_unstarted_note}; {len(live_scoped_ids)} tracked)"
        elif attempted == 0:
            source = f"irctc.dev direction-aware (0 new calls; {len(live_scoped_ids)} tracked)"
        else:
            source = f"irctc.dev /live/{{trainNo}} ({succeeded} ok{no_data_note}{web_note}{web_unstarted_note}; {len(live_scoped_ids)} tracked)"
        return runs, source, 0

    def peek_crossing_state(
        self,
        crossing,
        now: datetime,
        delays: dict[str, int] | None = None,
        ignore_day_filter: bool = False,
        api_key: str | None = None,
    ) -> CrossingState:
        """Estimate crossing state from cached live trackers + timetable with zero HTTP calls."""
        resolved_key = (self.default_api_key if api_key is None else api_key).strip()
        known_delays: dict[str, int] = {}
        live_scoped_ids: set[str] = set()
        excluded_scoped_ids: set[str] = set()
        tracker_by_id: dict[str, _TrainTrackerState] = {}

        with self._lock:
            self._sync_persisted_if_newer()
            if resolved_key:
                key_hash = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()
                for (kh, scoped_id), tracker in self._trackers.items():
                    if kh != key_hash:
                        continue
                    if tracker.excluded or tracker.no_live_data:
                        excluded_scoped_ids.add(scoped_id)
                    elif tracker.checks_done > 0 or tracker.web_eta_verified or tracker.eta_override is not None:
                        known_delays[scoped_id] = tracker.latest_delay_min
                        live_scoped_ids.add(scoped_id)
                        tracker_by_id[scoped_id] = tracker

        merged_delays = {**known_delays, **(delays or {})}
        runs = build_corridor_runs(
            now=now,
            delays=merged_delays,
            ignore_day_filter=ignore_day_filter,
            live_train_nos=live_scoped_ids,
            all_live=False,
        )
        runs = self._apply_tracker_overrides(
            runs,
            excluded_scoped_ids,
            tracker_by_id,
            now=now,
            stale_web_max_checks=self.stale_web_max_checks,
        )
        return evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source="cached/timetable",
            telemetry_age_sec=0,
        ).state
