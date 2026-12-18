"""Configuration constants for the Modinagar Railway Crossing prediction engine."""

from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


_load_dotenv(BASE_DIR / ".env")

IST = ZoneInfo("Asia/Kolkata")

# Prediction & state machine parameters
CLOSING_SOON_WINDOW_SEC = 300  # 5 minutes before gate closure
OPENED_RECENTLY_WINDOW_SEC = 600  # 10 minutes after train clears -> OPENED_RECENTLY, then CLEAR_OPEN
MERGE_GAP_SEC = 90  # Merge closures if gate would reopen for <= 90 seconds
LOOKAHEAD_HOURS = 4  # Window horizon for upcoming trains
STALE_FEED_SEC = 300  # Mark feed UNKNOWN if telemetry is older than 5 minutes

# Estimated train clearance time (seconds) by train category
CLEARANCE_SEC_BY_CATEGORY: dict[str, int] = {
    "VANDE_BHARAT": 20,
    "SHATABDI": 22,
    "JAN_SHATABDI": 25,
    "SF": 30,
    "EXPRESS": 35,
    "SPECIAL": 35,
    "MEMU": 25,
    "PASSENGER": 30,
}
DEFAULT_CLEARANCE_SEC = 30

# Realistic max unpadded GZB <-> MTC corridor duration (minutes) for Tier 2 non-stop trains.
# Prevents terminal arrival padding (e.g. 50-76m into GZB/MTC) from skewing Modinagar ETAs late.
NONSTOP_MAX_CORRIDOR_MIN_BY_CATEGORY: dict[str, int] = {
    "VANDE_BHARAT": 34,
    "SHATABDI": 34,
    "JAN_SHATABDI": 38,
    "SF": 40,
    "EXPRESS": 42,
    "SPECIAL": 42,
    "MEMU": 42,
    "PASSENGER": 45,
}
DEFAULT_NONSTOP_MAX_CORRIDOR_MIN = 42

# Anchor run times (minutes) for non-stop trains once GZB (North) or MTC (South) departure is confirmed
NONSTOP_GZB_TO_FATAK_MIN_BY_CATEGORY: dict[str, int] = {
    "VANDE_BHARAT": 19,
    "SHATABDI": 19,
    "JAN_SHATABDI": 22,
    "SF": 23,
    "EXPRESS": 24,
    "SPECIAL": 24,
    "MEMU": 24,
    "PASSENGER": 25,
}
DEFAULT_NONSTOP_GZB_TO_FATAK_MIN = 24

NONSTOP_MTC_TO_FATAK_MIN_BY_CATEGORY: dict[str, int] = {
    "VANDE_BHARAT": 15,
    "SHATABDI": 15,
    "JAN_SHATABDI": 16,
    "SF": 17,
    "EXPRESS": 18,
    "SPECIAL": 18,
    "MEMU": 18,
    "PASSENGER": 19,
}
DEFAULT_NONSTOP_MTC_TO_FATAK_MIN = 18

# Seconds offset between MDNR platform and the fatak (28.830938, 77.574246, ~340m north of MDNR)
MDNR_TO_FATAK_OFFSET_SEC = 30

# Optional live API settings (irctc.dev dynamic direction-aware per-train status)
TELEMETRY_MODE = os.getenv("TELEMETRY_MODE", "simulator")
IRCTC_API_KEY = os.getenv("IRCTC_API_KEY", os.getenv("RAIL_API_KEY", ""))
IRCTC_API_BASE_URL = os.getenv("IRCTC_API_BASE_URL", "https://api.irctc.dev").rstrip("/")
LIVE_CACHE_TTL_SEC = int(os.getenv("LIVE_CACHE_TTL_SEC", "300"))
LIVE_NONSTOP_LEAD_MIN = int(os.getenv("LIVE_NONSTOP_LEAD_MIN", "20"))
LIVE_NORTH_HALT_LEAD_MIN = int(os.getenv("LIVE_NORTH_HALT_LEAD_MIN", "20"))
LIVE_SOUTH_HALT_LEAD_MIN = int(os.getenv("LIVE_SOUTH_HALT_LEAD_MIN", "20"))
LIVE_FINAL_CHECK_MIN = int(os.getenv("LIVE_FINAL_CHECK_MIN", "11"))
LIVE_FLANKING_CONFIRM_CHECK_MIN = int(os.getenv("LIVE_FLANKING_CONFIRM_CHECK_MIN", "5"))
LIVE_EARLY_CHECK_MIN = int(os.getenv("LIVE_EARLY_CHECK_MIN", "30"))
LIVE_LATE_RECOVERY_CHECK_MIN = int(os.getenv("LIVE_LATE_RECOVERY_CHECK_MIN", "45"))
LIVE_STABILITY_DIFF_MIN = int(os.getenv("LIVE_STABILITY_DIFF_MIN", "3"))
LIVE_MAX_CHECKS_PER_TRAIN = int(os.getenv("LIVE_MAX_CHECKS_PER_TRAIN", "5"))
LIVE_STARTUP_LOOKBACK_MIN = int(os.getenv("LIVE_STARTUP_LOOKBACK_MIN", "120"))
LIVE_STARTUP_SCAN_COOLDOWN_SEC = int(os.getenv("LIVE_STARTUP_SCAN_COOLDOWN_SEC", "3600"))  # 60 min global startup-scan cooldown
LIVE_API_DELAY_LAG_MIN = int(os.getenv("LIVE_API_DELAY_LAG_MIN", "0"))  # Replaced +6m blind lag with flanking MUD/MUZ departure anchor
LIVE_NONSTOP_API_DELAY_LAG_MIN = int(os.getenv("LIVE_NONSTOP_API_DELAY_LAG_MIN", "0"))
LIVE_MUD_TO_FATAK_MIN = int(os.getenv("LIVE_MUD_TO_FATAK_MIN", "10"))  # Halting Northbound: MUD (17.0 km) -> Fatak (27.34 km)
LIVE_MUZ_TO_FATAK_MIN = int(os.getenv("LIVE_MUZ_TO_FATAK_MIN", "8"))  # Halting Southbound: MUZ (35.0 km) -> Fatak (27.34 km)
LIVE_NONSTOP_MUD_TO_FATAK_MIN = int(os.getenv("LIVE_NONSTOP_MUD_TO_FATAK_MIN", "7"))  # Non-stop Northbound: MUD -> Fatak
LIVE_NONSTOP_MUZ_TO_FATAK_MIN = int(os.getenv("LIVE_NONSTOP_MUZ_TO_FATAK_MIN", "7"))  # Non-stop Southbound: MUZ -> Fatak
LIVE_STALE_NTES_AGE_MIN = int(os.getenv("LIVE_STALE_NTES_AGE_MIN", "17"))  # Treat NTES older than 17m as stale
LIVE_STALE_NTES_RETRY_COOLDOWN_SEC = int(os.getenv("LIVE_STALE_NTES_RETRY_COOLDOWN_SEC", "480"))  # 8m follow-up retry on stale NTES
LIVE_STALE_NTES_EXTRA_CHECKS = int(os.getenv("LIVE_STALE_NTES_EXTRA_CHECKS", "4"))  # Safety cap (+4 extra checks)
LIVE_STALE_NTES_POST_ETA_MIN = int(os.getenv("LIVE_STALE_NTES_POST_ETA_MIN", "40"))  # Extend post-ETA cutoff to 40m on stale NTES
LIVE_STALE_NTES_EARLY_DELAY_MIN = int(os.getenv("LIVE_STALE_NTES_EARLY_DELAY_MIN", "20"))  # Delay threshold (>20m) to start stale retries earlier
LIVE_STALE_NTES_EARLY_LEAD_MIN = int(os.getenv("LIVE_STALE_NTES_EARLY_LEAD_MIN", "35"))  # Min early stale lead (35m before updated_ETA when >20m late)
LIVE_STALE_NTES_MAX_EARLY_LEAD_MIN = int(os.getenv("LIVE_STALE_NTES_MAX_EARLY_LEAD_MIN", "60"))  # Max proportional early lead (delay//2, capped at 60m)
LIVE_STALE_NTES_FAR_HEARTBEAT_COOLDOWN_SEC = int(os.getenv("LIVE_STALE_NTES_FAR_HEARTBEAT_COOLDOWN_SEC", "900"))  # 15m slow heartbeat while >35m out on stale NTES
NTES_STALE_MEDIUM_AGE_MIN = int(os.getenv("NTES_STALE_MEDIUM_AGE_MIN", "20"))  # Cap confidence at MEDIUM when NTES age > 20m
NTES_STALE_LOW_AGE_MIN = int(os.getenv("NTES_STALE_LOW_AGE_MIN", "40"))  # Cap confidence at LOW when NTES age > 40m
TRACKER_CACHE_PATH = BASE_DIR / ".tracker_cache.json"
TRAFFIC_CACHE_PATH = BASE_DIR / ".traffic_cache.json"
TOMTOM_CACHE_PATH = BASE_DIR / ".tomtom_cache.json"

# Optional external persistent store (Upstash Redis REST API) for Streamlit Cloud restarts/sleep
UPSTASH_REDIS_REST_URL = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
UPSTASH_REDIS_REST_TOKEN = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
UPSTASH_TRACKER_KEY = os.getenv("UPSTASH_TRACKER_KEY", "modinagar_fatak:tracker_cache_v3").strip()

# TomTom Orbis Traffic Flow Vector Tile API v2 settings
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY", "")
TOMTOM_API_BASE_URL = os.getenv("TOMTOM_API_BASE_URL", "https://api.tomtom.com").rstrip("/")
TOMTOM_TRAFFIC_ZOOM = int(os.getenv("TOMTOM_TRAFFIC_ZOOM", "14"))
TOMTOM_TRAFFIC_CACHE_TTL_SEC = int(os.getenv("TOMTOM_TRAFFIC_CACHE_TTL_SEC", "120"))
TOMTOM_FATAK_RADIUS_M = float(os.getenv("TOMTOM_FATAK_RADIUS_M", "25"))

# Relative speed (0.0 - 1.0) thresholds for Fatak Road traffic categorization
TRAFFIC_GREEN_MIN_REL_SPEED = 0.75      # >= 75% of free-flow speed -> Green Traffic
TRAFFIC_YELLOW_MIN_REL_SPEED = 0.50     # 50% - 75% -> Yellow Traffic
TRAFFIC_RED_MIN_REL_SPEED = 0.25        # 25% - 50% -> Red Traffic (< 25% or closed -> Deep Red Traffic)

# Google Maps Routes API v2 (primary traffic provider across Latifpur Tibra Road fatak)
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
GOOGLE_ROUTES_API_URL = os.getenv(
    "GOOGLE_ROUTES_API_URL",
    "https://routes.googleapis.com/directions/v2:computeRoutes",
)
GOOGLE_FATAK_ORIGIN_LAT = float(os.getenv("GOOGLE_FATAK_ORIGIN_LAT", "28.8316"))
GOOGLE_FATAK_ORIGIN_LON = float(os.getenv("GOOGLE_FATAK_ORIGIN_LON", "77.5732"))
GOOGLE_FATAK_DEST_LAT = float(os.getenv("GOOGLE_FATAK_DEST_LAT", "28.8297"))
GOOGLE_FATAK_DEST_LON = float(os.getenv("GOOGLE_FATAK_DEST_LON", "77.5752"))
GOOGLE_TRAFFIC_BIDIRECTIONAL = os.getenv("GOOGLE_TRAFFIC_BIDIRECTIONAL", "true").lower() in ("1", "true", "yes")
GOOGLE_MAX_ROUTE_DISTANCE_M = int(os.getenv("GOOGLE_MAX_ROUTE_DISTANCE_M", "550"))
GOOGLE_MAX_FATAK_OFFSET_M = float(os.getenv("GOOGLE_MAX_FATAK_OFFSET_M", "50"))
GOOGLE_TRAFFIC_ACTIVE_TTL_SEC = int(os.getenv("GOOGLE_TRAFFIC_ACTIVE_TTL_SEC", "300"))       # 5 min during gate activity
GOOGLE_TRAFFIC_CLEAR_OPEN_RECHECK_SEC = int(os.getenv("GOOGLE_TRAFFIC_CLEAR_OPEN_RECHECK_SEC", "600"))  # 10 min after entering CLEAR_OPEN (once)
GOOGLE_TRAFFIC_IDLE_TTL_SEC = int(os.getenv("GOOGLE_TRAFFIC_IDLE_TTL_SEC", "0"))             # 0 = no further interval checks after 2nd CLEAR_OPEN check
GOOGLE_TRAFFIC_SLOW_RATIO = float(os.getenv("GOOGLE_TRAFFIC_SLOW_RATIO", "2.00"))
GOOGLE_TRAFFIC_JAM_YELLOW_RATIO = float(os.getenv("GOOGLE_TRAFFIC_JAM_YELLOW_RATIO", "1.85"))
GOOGLE_TRAFFIC_JAM_RED_RATIO = float(os.getenv("GOOGLE_TRAFFIC_JAM_RED_RATIO", "2.50"))
GOOGLE_TRAFFIC_RED_RATIO = float(os.getenv("GOOGLE_TRAFFIC_RED_RATIO", "3.00"))
GOOGLE_TRAFFIC_JAM_DEEP_RED_RATIO = float(os.getenv("GOOGLE_TRAFFIC_JAM_DEEP_RED_RATIO", "3.30"))
GOOGLE_TRAFFIC_DEEP_RED_RATIO = float(os.getenv("GOOGLE_TRAFFIC_DEEP_RED_RATIO", "4.00"))
GOOGLE_TRAFFIC_MIN_YELLOW_EXTRA_SEC = int(os.getenv("GOOGLE_TRAFFIC_MIN_YELLOW_EXTRA_SEC", "45"))
GOOGLE_TRAFFIC_MIN_RED_EXTRA_SEC = int(os.getenv("GOOGLE_TRAFFIC_MIN_RED_EXTRA_SEC", "90"))
GOOGLE_TRAFFIC_MIN_DEEP_RED_EXTRA_SEC = int(os.getenv("GOOGLE_TRAFFIC_MIN_DEEP_RED_EXTRA_SEC", "150"))
