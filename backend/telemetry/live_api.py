"""Dynamic direction-aware irctc.dev /api/v1/live/{trainNo} telemetry adapter."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

from backend.config import (
    IRCTC_API_BASE_URL,
    IRCTC_API_KEY,
    LIVE_FINAL_CHECK_MIN,
    LIVE_MAX_CHECKS_PER_TRAIN,
    LIVE_NONSTOP_LEAD_MIN,
    LIVE_NORTH_HALT_LEAD_MIN,
    LIVE_SOUTH_HALT_LEAD_MIN,
    LIVE_STABILITY_DIFF_MIN,
    LIVE_STARTUP_LOOKBACK_MIN,
    LIVE_API_DELAY_LAG_MIN,
    LIVE_NONSTOP_API_DELAY_LAG_MIN,
)
from backend.data_loader import get_primary_crossing
from backend.engine.eta import compute_closure_window
from backend.engine.filter import is_excluded_train
from backend.engine.state_machine import evaluate_crossing_state
from backend.models import CrossingState, Direction, TrainRun
from backend.telemetry.base import TelemetryProvider
from backend.telemetry.simulator import build_corridor_runs

MIN_RECHECK_COOLDOWN_SEC = 180
COLD_START_GRACE_MIN = 60
ERROR_RETRY_COOLDOWN_SEC = 120
STARTUP_SCAN_COOLDOWN_SEC = 120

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
            if st_flag in ("passed", "departed", "crossed"):
                passed_mdnr = True
        elif code in downstream_codes and st_flag in ("passed", "current", "arrived", "departed"):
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
    locked_until_final: bool = False
    final_check_done: bool = False
    excluded: bool = False
    no_live_data: bool = False
    last_checked_at: datetime | None = None
    last_error_at: datetime | None = None

    def to_dict(self) -> dict:
        return {
            "scheduled_eta": self.scheduled_eta.isoformat(),
            "latest_eta": self.latest_eta.isoformat(),
            "latest_delay_min": self.latest_delay_min,
            "checks_done": self.checks_done,
            "locked_until_final": self.locked_until_final,
            "final_check_done": self.final_check_done,
            "excluded": self.excluded,
            "no_live_data": self.no_live_data,
            "last_checked_at": self.last_checked_at.isoformat() if self.last_checked_at else None,
            "last_error_at": self.last_error_at.isoformat() if self.last_error_at else None,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "_TrainTrackerState":
        last_chk = raw.get("last_checked_at")
        last_err = raw.get("last_error_at")
        return cls(
            scheduled_eta=datetime.fromisoformat(raw["scheduled_eta"]),
            latest_eta=datetime.fromisoformat(raw["latest_eta"]),
            latest_delay_min=int(raw.get("latest_delay_min", 0)),
            checks_done=int(raw.get("checks_done", 0)),
            locked_until_final=bool(raw.get("locked_until_final", False)),
            final_check_done=bool(raw.get("final_check_done", False)),
            excluded=bool(raw.get("excluded", False)),
            no_live_data=bool(raw.get("no_live_data", False)),
            last_checked_at=datetime.fromisoformat(last_chk) if last_chk else None,
            last_error_at=datetime.fromisoformat(last_err) if last_err else None,
        )


class LiveApiTelemetryProvider(TelemetryProvider):
    """Direction-aware per-train polling for /api/v1/live/{trainNo}.

    Rules:
    - Non-stopping trains (either direction): check 20 min before ETA; repeat at updated_ETA - 20m
      until consecutive ETAs differ by < 3 min, then do 1 last check at latest_ETA - 6m and stop.
    - Halting at MDNR, Northbound (GZB -> MTC): 20 min lead + same stability & T-6m check.
    - Halting at MDNR, Southbound (MTC -> GZB): 15 min lead + same stability & T-6m check.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        nonstop_lead_min: int = LIVE_NONSTOP_LEAD_MIN,
        north_halt_lead_min: int = LIVE_NORTH_HALT_LEAD_MIN,
        south_halt_lead_min: int = LIVE_SOUTH_HALT_LEAD_MIN,
        final_check_min: int = LIVE_FINAL_CHECK_MIN,
        stability_diff_min: int = LIVE_STABILITY_DIFF_MIN,
        max_checks_per_train: int = LIVE_MAX_CHECKS_PER_TRAIN,
        startup_lookback_min: int = LIVE_STARTUP_LOOKBACK_MIN,
        api_delay_lag_min: int = LIVE_API_DELAY_LAG_MIN,
        nonstop_api_delay_lag_min: int = LIVE_NONSTOP_API_DELAY_LAG_MIN,
        timeout_sec: int = 12,
        persist_path: Path | None = None,
    ) -> None:
        self.default_api_key = (IRCTC_API_KEY if api_key is None else api_key).strip()
        self.base_url = (base_url or IRCTC_API_BASE_URL).rstrip("/")
        self.nonstop_lead_min = nonstop_lead_min
        self.north_halt_lead_min = north_halt_lead_min
        self.south_halt_lead_min = south_halt_lead_min
        self.final_check_min = final_check_min
        self.stability_diff_min = stability_diff_min
        self.max_checks_per_train = max_checks_per_train
        self.startup_lookback_min = startup_lookback_min
        self.api_delay_lag_min = max(0, int(api_delay_lag_min))
        self.nonstop_api_delay_lag_min = max(0, int(nonstop_api_delay_lag_min))
        self.timeout_sec = timeout_sec
        self.persist_path = persist_path
        self._persist_mtime: float = 0.0
        self._lock = threading.RLock()
        self._trackers: dict[tuple[str, str], _TrainTrackerState] = {}
        self._last_startup_scan_at: datetime | None = None
        self._rate_limited_until: datetime | None = None
        self.last_error: str | None = None
        self._load_persisted_trackers()

    def _load_persisted_trackers(self) -> None:
        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("_schema") != 3:
                self._trackers = {}
                self._persist_mtime = mtime
                return
            loaded: dict[tuple[str, str], _TrainTrackerState] = {}
            trackers_dict = raw.get("trackers") or {}
            for key_str, state_dict in trackers_dict.items():
                key_hash, run_id = key_str.split("|", 1)
                loaded[(key_hash, run_id)] = _TrainTrackerState.from_dict(state_dict)
            self._trackers = loaded
            self._persist_mtime = mtime
        except Exception:
            self._trackers = {}

    def _sync_persisted_if_newer(self) -> None:
        if not self.persist_path or not self.persist_path.is_file():
            return
        try:
            mtime = self.persist_path.stat().st_mtime
            if mtime > self._persist_mtime:
                self._load_persisted_trackers()
        except Exception:
            pass

    def _save_persisted_trackers(self, now: datetime) -> None:
        if not self.persist_path:
            return
        cutoff = now - timedelta(days=2)
        serializable = {
            f"{kh}|{rid}": st.to_dict()
            for (kh, rid), st in self._trackers.items()
            if st.latest_eta >= cutoff
        }
        tmp_path = self.persist_path.with_suffix(".tmp")
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(
                json.dumps({"_schema": 3, "trackers": serializable}),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.persist_path)
            self._persist_mtime = self.persist_path.stat().st_mtime
        except Exception:
            pass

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

        post_eta_cutoff = tracker.latest_eta + timedelta(minutes=15)
        if tracker.checks_done == 0:
            cold_cutoff = tracker.scheduled_eta + timedelta(minutes=COLD_START_GRACE_MIN)
            return tracker.scheduled_eta - timedelta(minutes=lead_min) <= now <= cold_cutoff

        if now > post_eta_cutoff:
            tracker.final_check_done = True
            return False

        if tracker.locked_until_final:
            return now >= tracker.latest_eta - timedelta(minutes=self.final_check_min)

        next_trigger = tracker.latest_eta - timedelta(minutes=lead_min)
        if now < next_trigger:
            return False

        if tracker.last_checked_at is not None:
            elapsed = abs((now - tracker.last_checked_at).total_seconds())
            if elapsed < MIN_RECHECK_COOLDOWN_SEC:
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
            resp = requests.get(url, params=params, headers=headers, timeout=self.timeout_sec)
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

        delay_min, route_codes, passed_mdnr, reached_downstream = _extract_train_delay_and_route(
            payload,
            direction=run.direction,
            scheduled_eta=tracker.scheduled_eta,
        )
        yet_delay: int | None = None
        if not passed_mdnr and not reached_downstream:
            yet_delay = _compute_yet_to_start_delay(payload, run.origin_date, now, run=run)
            if yet_delay is not None:
                delay_min = yet_delay if delay_min <= 0 else max(delay_min, yet_delay)
            else:
                # Approaching live train: compensate API delay reporting lag (0 min for non-stop trains)
                lag_min = self.api_delay_lag_min if run.halts_at_mdnr else self.nonstop_api_delay_lag_min
                delay_min += lag_min
        tracker.excluded = is_excluded_train(run.train_no, route_stations=route_codes)
        prev_eta = tracker.latest_eta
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

        tracker.latest_delay_min = delay_min
        tracker.latest_eta = new_eta
        tracker.checks_done += 1
        tracker.last_checked_at = now

        diff_min = abs((new_eta - prev_eta).total_seconds()) / 60.0
        # Evaluate T - 6m final completion strictly against the UPDATED live ETA (or passed status)
        if passed_mdnr or reached_downstream or now >= new_eta - timedelta(minutes=self.final_check_min):
            tracker.locked_until_final = True
            tracker.final_check_done = True
        elif yet_delay is not None:
            # Never lock a train that has not departed its origin yet; re-evaluate as delay grows
            tracker.locked_until_final = False
        elif diff_min < self.stability_diff_min or tracker.checks_done >= self.max_checks_per_train:
            tracker.locked_until_final = True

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

            # Strongly prefer upcoming/active trains (not already past ETA by >30s)
            past_penalty = 0 if eta >= now - timedelta(seconds=30) else 1
            rank = (past_penalty, abs((eta - now).total_seconds()))
            if best is None or rank < best[0]:
                best = (rank, run, tracker, scoped_id)

        return (best[1], best[2], best[3]) if best is not None else None

    def get_corridor_trains(
        self,
        now: datetime,
        delays: dict[str, int] | None = None,
        ignore_day_filter: bool = False,
        api_key: str | None = None,
        force_refresh: bool = False,
        startup_scan: bool = False,
    ) -> tuple[list[TrainRun], str, int]:
        resolved_key = (self.default_api_key if api_key is None else api_key).strip()
        # Keep at least startup_lookback_min + 30m so previously discovered late trains stay in scope
        scan_lookback = max(45, self.startup_lookback_min + 30, COLD_START_GRACE_MIN + 30)
        scheduled_runs = build_corridor_runs(
            now=now,
            delays=None,
            ignore_day_filter=ignore_day_filter,
            all_live=False,
            lookback_minutes=scan_lookback,
        )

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
                and 0 <= (now - self._last_startup_scan_at).total_seconds() < STARTUP_SCAN_COOLDOWN_SEC
            ):
                effective_startup_scan = False

            to_fetch: list[tuple[TrainRun, _TrainTrackerState, str]] = []
            closest_train_no: str | None = None

            if force_refresh:
                picked = self._pick_closest_upcoming_train(scheduled_runs, crossing, key_hash, now)
                if picked is not None:
                    closest_run, closest_tracker, scoped_id = picked
                    closest_train_no = closest_run.train_no
                    to_fetch.append((closest_run, closest_tracker, scoped_id))
            else:
                for run, tracker, scoped_id in run_entries:
                    should_call = (
                        self._should_query_startup(tracker, now) if effective_startup_scan else False
                    ) or self._should_query_now(tracker, self._lead_minutes(run), now)
                    if should_call:
                        to_fetch.append((run, tracker, scoped_id))

        attempted = len(to_fetch)
        fetched_results: list[tuple[TrainRun, _TrainTrackerState, str, dict, str | None]] = []

        if attempted == 1:
            run, tracker, _ = to_fetch[0]
            outcome, payload, err = self._fetch_train_payload(run.train_no, resolved_key, run.origin_date)
            fetched_results.append((run, tracker, outcome, payload, err))
        elif attempted > 1:
            with ThreadPoolExecutor(max_workers=min(2, attempted)) as pool:
                futures = [
                    (run, tracker, pool.submit(self._fetch_train_payload, run.train_no, resolved_key, run.origin_date))
                    for run, tracker, _ in to_fetch
                ]
                for run, tracker, fut in futures:
                    outcome, payload, err = fut.result()
                    fetched_results.append((run, tracker, outcome, payload, err))

        succeeded = 0
        no_data_trains: list[str] = []

        with self._lock:
            for run, tracker, outcome, payload, err in fetched_results:
                res = self._apply_fetch_result(run, tracker, outcome, payload, err, now)
                if res == "ok":
                    succeeded += 1
                elif res == "no_live_data":
                    no_data_trains.append(run.train_no)

            if attempted > 0:
                self._save_persisted_trackers(now)

            api_reachable = succeeded > 0 or len(no_data_trains) > 0
            if effective_startup_scan and (attempted == 0 or api_reachable):
                self._last_startup_scan_at = now

            known_delays: dict[str, int] = {}
            live_scoped_ids: set[str] = set()
            excluded_scoped_ids: set[str] = set()

            for run, tracker, scoped_id in run_entries:
                if tracker.excluded or tracker.no_live_data:
                    excluded_scoped_ids.add(scoped_id)
                elif tracker.checks_done > 0:
                    known_delays[scoped_id] = tracker.latest_delay_min
                    live_scoped_ids.add(scoped_id)

        if attempted > 0 and not api_reachable:
            fallback_runs = build_corridor_runs(
                now=now,
                delays={**known_delays, **(delays or {})},
                ignore_day_filter=ignore_day_filter,
                live_train_nos=live_scoped_ids,
                all_live=False,
            )
            if excluded_scoped_ids:
                fallback_runs = [
                    r
                    for r in fallback_runs
                    if f"{r.service_date or ''}:{r.train_no}" not in excluded_scoped_ids
                ]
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
        runs = build_corridor_runs(
            now=now,
            delays=merged_delays,
            ignore_day_filter=ignore_day_filter,
            live_train_nos=live_scoped_ids,
            all_live=False,
        )
        if excluded_scoped_ids:
            runs = [
                r
                for r in runs
                if f"{r.service_date or ''}:{r.train_no}" not in excluded_scoped_ids
            ]

        no_data_note = f"; no live run for {', '.join(no_data_trains)}" if no_data_trains else ""
        if force_refresh and closest_train_no:
            source = f"irctc.dev Refresh Now -> checked train {closest_train_no} (1 call{no_data_note})"
        elif effective_startup_scan and attempted > 0:
            source = f"irctc.dev startup 2h scan ({succeeded} ok{no_data_note}; {len(live_scoped_ids)} tracked)"
        elif attempted == 0:
            source = f"irctc.dev direction-aware (0 new calls; {len(live_scoped_ids)} tracked)"
        else:
            source = f"irctc.dev /live/{{trainNo}} ({succeeded} ok{no_data_note}; {len(live_scoped_ids)} tracked)"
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

        with self._lock:
            self._sync_persisted_if_newer()
            if resolved_key:
                key_hash = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()
                for (kh, scoped_id), tracker in self._trackers.items():
                    if kh != key_hash:
                        continue
                    if tracker.excluded or tracker.no_live_data:
                        excluded_scoped_ids.add(scoped_id)
                    elif tracker.checks_done > 0:
                        known_delays[scoped_id] = tracker.latest_delay_min
                        live_scoped_ids.add(scoped_id)

        merged_delays = {**known_delays, **(delays or {})}
        runs = build_corridor_runs(
            now=now,
            delays=merged_delays,
            ignore_day_filter=ignore_day_filter,
            live_train_nos=live_scoped_ids,
            all_live=False,
        )
        if excluded_scoped_ids:
            runs = [
                r
                for r in runs
                if f"{r.service_date or ''}:{r.train_no}" not in excluded_scoped_ids
            ]
        return evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source="cached/timetable",
            telemetry_age_sec=0,
        ).state
