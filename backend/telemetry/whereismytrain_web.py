"""Fetch and parse live station arrival/departure ETAs from whereismytrain.org.in."""

from __future__ import annotations

import html as html_mod
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import requests

from backend.config import (
    DEFAULT_NONSTOP_GZB_TO_FATAK_MIN,
    DEFAULT_NONSTOP_MTC_TO_FATAK_MIN,
    IST,
    LIVE_NONSTOP_MUD_TO_FATAK_MIN,
    LIVE_NONSTOP_MUZ_TO_FATAK_MIN,
    MDNR_TO_FATAK_OFFSET_SEC,
    NONSTOP_GZB_TO_FATAK_MIN_BY_CATEGORY,
    NONSTOP_MTC_TO_FATAK_MIN_BY_CATEGORY,
)
from backend.models import Direction, TrainRun

WHEREISMYTRAIN_STATUS_BASE_URL = "https://whereismytrain.org.in/status"
_HTTP_SESSION = requests.Session()
_http_get = _HTTP_SESSION.get
_REAL_HTTP_GET = _http_get
_H3_RE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S | re.I)
_CODE_RE = re.compile(r"\(([A-Z0-9]{2,5})\)")
_ARR_SECTION_RE = re.compile(r"ARRIVAL(.*?)(?:DEPARTURE|$)", re.S | re.I)
_DEP_SECTION_RE = re.compile(r"DEPARTURE(.*)$", re.S | re.I)
_TIME_AMP_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*([AP]M)\b", re.I)
_LAST_UPDATED_RE = re.compile(
    r"Last Updated:\s*(?P<prefix>[^\n<]{0,40}?)\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AP]M)\b(?P<suffix>[^\n<]{0,40})",
    re.I,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY_MONTH_RE = re.compile(r"\b(\d{1,2})[\s-]+([A-Za-z]{3,9})(?:[\s,-]+(\d{4}))?\b")
_MDY_MONTH_RE = re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:[\s,]+(\d{4}))?\b")
_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


@dataclass(frozen=True)
class WebStationTiming:
    code: str
    passed: bool
    arr_expected: str | None = None
    dep_expected: str | None = None


@dataclass(frozen=True)
class WebEtaResult:
    eta: datetime
    station_code: str
    passed: bool
    source_detail: str
    station_eta: datetime | None = None


def parse_whereismytrain_stations(html_text: str) -> dict[str, WebStationTiming]:
    """Parse station cards from whereismytrain.org.in HTML keyed by uppercase station code."""
    if not html_text:
        return {}
    cards: dict[str, WebStationTiming] = {}
    h3_matches = list(_H3_RE.finditer(html_text))
    for i, m in enumerate(h3_matches):
        title = re.sub(
            r"\s+",
            " ",
            html_mod.unescape(re.sub(r"<[^>]+>", " ", m.group(1))),
        ).strip()
        code_m = _CODE_RE.search(title)
        if not code_m:
            continue
        code = code_m.group(1).upper()
        prefix = html_text[max(0, m.start() - 320) : m.start()]
        end_pos = (
            h3_matches[i + 1].start()
            if i + 1 < len(h3_matches)
            else min(len(html_text), m.end() + 2500)
        )
        body = html_text[m.end() : min(end_pos, m.end() + 2500)]
        passed = ("bg-green-50" in prefix) or ("bg-green-500" in prefix)

        arr_m = _ARR_SECTION_RE.search(body)
        dep_m = _DEP_SECTION_RE.search(body)
        arr_times = _TIME_AMP_RE.findall(arr_m.group(1)) if arr_m else []
        dep_times = _TIME_AMP_RE.findall(dep_m.group(1)) if dep_m else []

        arr_expected = f"{arr_times[0][0]}:{arr_times[0][1]} {arr_times[0][2].upper()}" if arr_times else None
        dep_expected = f"{dep_times[0][0]}:{dep_times[0][1]} {dep_times[0][2].upper()}" if dep_times else None

        existing = cards.get(code)
        if existing is None or (existing.arr_expected is None and arr_expected is not None):
            cards[code] = WebStationTiming(
                code=code,
                passed=passed,
                arr_expected=arr_expected,
                dep_expected=dep_expected,
            )
    return cards


def _resolve_ampm_time(
    time_str: str,
    ref_dt: datetime,
    *,
    now: datetime | None = None,
    passed: bool = False,
) -> datetime | None:
    """Resolve 'HH:MM AM/PM' to a timezone-aware datetime closest to `ref_dt` (handling midnight)."""
    m = _TIME_AMP_RE.search(time_str)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    ampm = m.group(3).upper()
    if hh < 1 or hh > 12 or mm > 59:
        return None
    if ampm == "AM":
        hh24 = 0 if hh == 12 else hh
    else:
        hh24 = 12 if hh == 12 else hh + 12

    tz = ref_dt.tzinfo or IST
    candidates = [
        datetime.combine(
            ref_dt.date() + timedelta(days=offset),
            datetime.min.time(),
            tzinfo=tz,
        ).replace(hour=hh24, minute=mm)
        for offset in (-1, 0, 1)
    ]
    if passed and now is not None:
        not_future = [c for c in candidates if c <= now + timedelta(minutes=15)]
        if not not_future:
            return None
        resolved = min(not_future, key=lambda c: abs((c - ref_dt).total_seconds()))
        # A passed station cannot legitimately precede today's schedule by >30m (leftover yesterday run)
        if resolved < ref_dt - timedelta(minutes=30):
            return None
        return resolved

    valid = [c for c in candidates if -7200 <= (c - ref_dt).total_seconds() <= 18 * 3600]
    pool = valid or candidates
    return min(pool, key=lambda c: abs((c - ref_dt).total_seconds()))


def _station_sched_ref(run: TrainRun, code: str, fallback_dt: datetime) -> datetime:
    """Return un-delayed scheduled reference time for `code` when present on `run`."""
    stop = run.station_times.get(code)
    if stop:
        raw = stop.get("arr") or stop.get("dep")
        if raw is not None:
            return raw - timedelta(minutes=run.delay_min)
    return fallback_dt


def compute_web_eta_from_stations(
    stations: dict[str, WebStationTiming],
    run: TrainRun,
    scheduled_eta: datetime,
    *,
    now: datetime | None = None,
    nonstop_mud_to_fatak_min: int = LIVE_NONSTOP_MUD_TO_FATAK_MIN,
    nonstop_muz_to_fatak_min: int = LIVE_NONSTOP_MUZ_TO_FATAK_MIN,
) -> WebEtaResult | None:
    """Compute crossing ETA from parsed whereismytrain.org.in station timings."""
    if not stations:
        return None

    fatak_offset = timedelta(seconds=MDNR_TO_FATAK_OFFSET_SEC)

    if run.halts_at_mdnr:
        mdnr = stations.get("MDNR")
        if mdnr is None:
            return None
        ref_dt = _station_sched_ref(run, "MDNR", scheduled_eta)
        if run.direction == Direction.SOUTH:
            # Meerut -> Ghaziabad stopping train: use Modinagar expected arrival.
            raw_time = mdnr.arr_expected or mdnr.dep_expected
            if not raw_time:
                return None
            dt = _resolve_ampm_time(raw_time, ref_dt, now=now, passed=mdnr.passed)
            if dt is None:
                return None
            return WebEtaResult(
                eta=dt - fatak_offset,
                station_code="MDNR",
                passed=mdnr.passed,
                source_detail=f"MDNR arr {raw_time}",
                station_eta=dt,
            )

        # Ghaziabad -> Meerut stopping train: use Modinagar expected departure.
        raw_time = mdnr.dep_expected or mdnr.arr_expected
        if not raw_time:
            return None
        dt = _resolve_ampm_time(raw_time, ref_dt, now=now, passed=mdnr.passed)
        if dt is None:
            return None
        return WebEtaResult(
            eta=dt + fatak_offset,
            station_code="MDNR",
            passed=mdnr.passed,
            source_detail=f"MDNR dep {raw_time}",
            station_eta=dt,
        )

    # Non-stopping trains: derive MDNR ETA from downstream adjacent station expected arrival.
    if run.direction == Direction.SOUTH:
        # Meerut -> Ghaziabad: Muradnagar (MUD) or Ghaziabad (GZB) expected arrival minus travel time.
        gzb_min = NONSTOP_GZB_TO_FATAK_MIN_BY_CATEGORY.get(
            run.category, DEFAULT_NONSTOP_GZB_TO_FATAK_MIN
        )
        candidates = (
            ("MUD", nonstop_mud_to_fatak_min),
            ("GZB", gzb_min),
        )
    else:
        # Ghaziabad -> Meerut: Mohiuddinpur (MUZ) or Meerut City (MTC) expected arrival minus travel time.
        mtc_min = NONSTOP_MTC_TO_FATAK_MIN_BY_CATEGORY.get(
            run.category, DEFAULT_NONSTOP_MTC_TO_FATAK_MIN
        )
        candidates = (
            ("MUZ", nonstop_muz_to_fatak_min),
            ("MTC", mtc_min),
        )

    for code, travel_min in candidates:
        st = stations.get(code)
        if st is None:
            continue
        raw_time = st.arr_expected or st.dep_expected
        if not raw_time:
            continue
        ref_dt = _station_sched_ref(run, code, scheduled_eta)
        dt = _resolve_ampm_time(raw_time, ref_dt, now=now, passed=st.passed)
        if dt is None:
            continue
        return WebEtaResult(
            eta=dt - timedelta(minutes=travel_min),
            station_code=code,
            passed=st.passed,
            source_detail=f"{code} arr {raw_time} - {travel_min}m",
            station_eta=dt,
        )

    return None


def _extract_prefix_date(prefix: str, now_date: date) -> date | None:
    """Extract explicit calendar date or 'yesterday'/'today' from a 'Last Updated' prefix."""
    low = prefix.lower()
    if "yesterday" in low:
        return now_date - timedelta(days=1)
    if "today" in low:
        return now_date
    iso_m = _ISO_DATE_RE.search(prefix)
    if iso_m:
        try:
            return date(int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3)))
        except ValueError:
            return None
    dmy_m = _DMY_MONTH_RE.search(prefix)
    if dmy_m and dmy_m.group(2).lower() in _MONTH_MAP:
        day_i = int(dmy_m.group(1))
        mon_i = _MONTH_MAP[dmy_m.group(2).lower()]
        yr_i = int(dmy_m.group(3)) if dmy_m.group(3) else now_date.year
        try:
            return date(yr_i, mon_i, day_i)
        except ValueError:
            return None
    mdy_m = _MDY_MONTH_RE.search(prefix)
    if mdy_m and mdy_m.group(1).lower() in _MONTH_MAP:
        mon_i = _MONTH_MAP[mdy_m.group(1).lower()]
        day_i = int(mdy_m.group(2))
        yr_i = int(mdy_m.group(3)) if mdy_m.group(3) else now_date.year
        try:
            return date(yr_i, mon_i, day_i)
        except ValueError:
            return None
    return None


def _is_wimt_page_fresh(html_text: str, now: datetime, max_age_min: int = 60) -> bool:
    """Reject yesterday's or stale pages when 'Last Updated' is present and stale or dated earlier."""
    m = _LAST_UPDATED_RE.search(html_text)
    if not m:
        return True
    prefix = m.group("prefix") or ""
    suffix = m.group("suffix") or ""
    hh = int(m.group(2))
    mm = int(m.group(3))
    ss = int(m.group(4) or 0)
    ampm = m.group(5).upper()
    if hh < 1 or hh > 12 or mm > 59 or ss > 59:
        return True
    hh24 = (0 if hh == 12 else hh) if ampm == "AM" else (12 if hh == 12 else hh + 12)
    tz = now.tzinfo or IST
    explicit_date = _extract_prefix_date(prefix, now.date()) or _extract_prefix_date(suffix, now.date())
    if explicit_date is not None:
        if explicit_date > now.date():
            return False
        updated_dt = datetime.combine(explicit_date, datetime.min.time(), tzinfo=tz).replace(
            hour=hh24, minute=mm, second=ss
        )
        return 0 <= (now - updated_dt).total_seconds() <= max_age_min * 60

    candidates = [
        datetime.combine(now.date() + timedelta(days=offset), datetime.min.time(), tzinfo=tz).replace(
            hour=hh24, minute=mm, second=ss
        )
        for offset in (-1, 0)
    ]
    past_or_now = [c for c in candidates if c <= now + timedelta(minutes=5)]
    if not past_or_now:
        return False
    latest = max(past_or_now)
    return (now - latest).total_seconds() <= max_age_min * 60


def is_web_crosscheck_eligible(run: TrainRun, now: datetime) -> bool:
    """Allow webpage ETA scraping only for Day-1 runs originating and running today."""
    if getattr(run, "journey_day", 1) != 1:
        return False
    today_iso = now.date().isoformat()
    origin_date = getattr(run, "origin_date", None)
    if origin_date and origin_date != today_iso:
        return False
    service_date = getattr(run, "service_date", None)
    if service_date and service_date != today_iso:
        return False
    return True


def fetch_whereismytrain_eta(
    run: TrainRun,
    scheduled_eta: datetime,
    now: datetime,
    *,
    timeout_sec: float = 6.0,
    nonstop_mud_to_fatak_min: int = LIVE_NONSTOP_MUD_TO_FATAK_MIN,
    nonstop_muz_to_fatak_min: int = LIVE_NONSTOP_MUZ_TO_FATAK_MIN,
) -> WebEtaResult | None:
    """Fetch whereismytrain.org.in status page for `run` and compute its Modinagar crossing ETA."""
    if not is_web_crosscheck_eligible(run, now):
        return None
    if _http_get is _REAL_HTTP_GET:
        if "PYTEST_CURRENT_TEST" in os.environ:
            return None
        if abs((now - datetime.now(IST)).total_seconds()) > 12 * 3600:
            return None

    url = f"{WHEREISMYTRAIN_STATUS_BASE_URL}/{run.train_no.strip()}"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ModinagarFatakTracker/1.0)",
        "Accept": "text/html,application/xhtml+xml",
    }
    try:
        resp = _http_get(url, headers=headers, timeout=timeout_sec)
        if resp.status_code != 200 or not isinstance(resp.text, str):
            return None
        if not _is_wimt_page_fresh(resp.text, now):
            return None
        stations = parse_whereismytrain_stations(resp.text)
        return compute_web_eta_from_stations(
            stations,
            run,
            scheduled_eta,
            now=now,
            nonstop_mud_to_fatak_min=nonstop_mud_to_fatak_min,
            nonstop_muz_to_fatak_min=nonstop_muz_to_fatak_min,
        )
    except Exception:
        return None
