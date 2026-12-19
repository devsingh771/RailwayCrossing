"""Streamlit dashboard for Modinagar Railway Crossing (28.830938, 77.574246)."""

from __future__ import annotations

import html
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote

import folium
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _sync_streamlit_secrets_to_env() -> None:
    """Populate os.environ from st.secrets before backend.config/runtime read env vars at import time."""
    try:
        items = list(st.secrets.items())
    except Exception:
        return
    for key, val in items:
        if isinstance(val, (str, int, float, bool)) and not os.environ.get(str(key)):
            os.environ[str(key)] = str(val)


_sync_streamlit_secrets_to_env()

from backend.config import (
    CLOSING_SOON_WINDOW_SEC,
    IST,
    LOOKAHEAD_HOURS,
    MERGE_GAP_SEC,
    NTES_STALE_MEDIUM_AGE_MIN,
)
from backend.data_loader import get_primary_crossing, load_corridor, load_train_chart
from backend.engine.eta import compute_closure_window, compute_recovery_allowance_min
from backend.engine.state_machine import evaluate_crossing_state
from backend.models import (
    ClosureWindow,
    Corridor,
    CrossingState,
    CrossingStatusResponse,
    DashboardResponse,
    RoadTrafficStatus,
    TrafficLevel,
    TrainRun,
)
from backend.runtime import (
    google_traffic_provider as _GOOGLE_TRAFFIC_PROVIDER,
    live_provider as _LIVE_PROVIDER,
    simulator_provider as _SIMULATOR_PROVIDER,
    tomtom_traffic_provider as _TRAFFIC_PROVIDER,
)
from backend.telemetry.whereismytrain_web import is_web_crosscheck_eligible
from backend.traffic.resolver import fetch_fatak_traffic

RAW_BACKEND_URL = os.getenv("BACKEND_URL", "").strip()
BACKEND_URL = RAW_BACKEND_URL or "http://127.0.0.1:8000"
WHEREISMYTRAIN_STATUS_BASE_URL = "https://whereismytrain.org.in/status"

STATE_STYLES: dict[str, dict[str, str]] = {
    "CLEAR_OPEN": {"bg": "#0f5132", "border": "#198754", "badge": "CLEAR OPEN", "map_color": "green"},
    "OPEN": {"bg": "#0f5132", "border": "#198754", "badge": "CLEAR OPEN", "map_color": "green"},
    "OPENED_RECENTLY": {"bg": "#0c5460", "border": "#20c997", "badge": "OPENED RECENTLY", "map_color": "lightblue"},
    "CLOSING_SOON": {"bg": "#664d03", "border": "#ffc107", "badge": "CLOSING SOON", "map_color": "orange"},
    "CLOSED": {"bg": "#842029", "border": "#dc3545", "badge": "CLOSED", "map_color": "red"},
    "UNKNOWN": {"bg": "#41464b", "border": "#6c757d", "badge": "UNKNOWN", "map_color": "gray"},
}


def _get_state_style(state: object) -> dict[str, str]:
    key = state.value if hasattr(state, "value") else str(state)
    return STATE_STYLES.get(key, STATE_STYLES["UNKNOWN"])


# UI display remapping: API GREEN/YELLOW -> Green, API RED -> Yellow, API DEEP_RED -> Red
_GREEN_TRAFFIC_STYLE: dict[str, str] = {
    "bg": "#0f5132",
    "border": "#198754",
    "badge": "GREEN TRAFFIC",
    "label": "Green Traffic",
    "map_color": "#198754",
}
_YELLOW_TRAFFIC_STYLE: dict[str, str] = {
    "bg": "#664d03",
    "border": "#ffc107",
    "badge": "YELLOW TRAFFIC",
    "label": "Yellow Traffic",
    "map_color": "#ffc107",
}
_RED_TRAFFIC_STYLE: dict[str, str] = {
    "bg": "#842029",
    "border": "#dc3545",
    "badge": "RED TRAFFIC",
    "label": "Red Traffic",
    "map_color": "#dc3545",
}
_UNKNOWN_TRAFFIC_STYLE: dict[str, str] = {
    "bg": "#41464b",
    "border": "#6c757d",
    "badge": "UNKNOWN TRAFFIC",
    "label": "Unknown Traffic",
    "map_color": "#6c757d",
}

TRAFFIC_STYLES: dict[str, dict[str, str]] = {
    TrafficLevel.GREEN.value: _GREEN_TRAFFIC_STYLE,
    TrafficLevel.YELLOW.value: _GREEN_TRAFFIC_STYLE,
    TrafficLevel.RED.value: _YELLOW_TRAFFIC_STYLE,
    TrafficLevel.DEEP_RED.value: _RED_TRAFFIC_STYLE,
    TrafficLevel.UNKNOWN.value: _UNKNOWN_TRAFFIC_STYLE,
}


def _get_traffic_style(level: object) -> dict[str, str]:
    key = level.value if hasattr(level, "value") else str(level)
    return TRAFFIC_STYLES.get(key, TRAFFIC_STYLES[TrafficLevel.UNKNOWN.value])


def _format_traffic_ui_summary(road_traffic: RoadTrafficStatus) -> str:
    """Align the leading API traffic color label in summary with the remapped UI color."""
    t_style = _get_traffic_style(road_traffic.status)
    return re.sub(
        r"^(?:Deep Red|Red|Yellow|Green)\s+Traffic\b",
        t_style["label"],
        road_traffic.summary,
    )


def _format_traffic_source_html(source: str) -> str:
    """Escape traffic source and highlight the 'Updated ...' timestamp in yellow."""
    escaped = html.escape(source)
    return re.sub(
        r"(Updated [^()]+(?:\([^)]*\))?)",
        lambda m: _badge_span(m.group(1), "#ffc107", "#111111"),
        escaped,
    )


def _fetch_from_backend_or_local(
    sim_time_iso: str | None,
    delays: dict[str, int],
    ignore_day_filter: bool,
    closing_soon_sec: int,
    merge_gap_sec: int,
    lookahead_hours: int,
    mode: str,
    use_api: bool,
    irctc_api_key: str = "",
    google_api_key: str = "",
    tomtom_api_key: str = "",
    traffic_provider: str = "auto",
    force_refresh: bool = False,
    force_traffic_refresh: bool = False,
    startup_scan: bool = False,
    force_train_nos: list[str] | None = None,
    closing_soon_key: str | None = None,
) -> tuple[Corridor, CrossingStatusResponse, list[TrainRun], RoadTrafficStatus | None, str]:
    """Call FastAPI backend when available; otherwise execute engine directly in-process."""
    delay_json = json.dumps(delays) if delays else None
    req_headers: dict[str, str] = {}
    if irctc_api_key:
        req_headers["X-IRCTC-API-Key"] = irctc_api_key
    if google_api_key:
        req_headers["X-Google-Maps-API-Key"] = google_api_key
    if tomtom_api_key:
        req_headers["X-TomTom-API-Key"] = tomtom_api_key
    if use_api:
        try:
            params = {
                "ignore_day_filter": ignore_day_filter,
                "closing_soon_window_sec": closing_soon_sec,
                "merge_gap_sec": merge_gap_sec,
                "lookahead_hours": lookahead_hours,
                "mode": mode,
                "traffic_provider": traffic_provider,
                "force_refresh": force_refresh,
                "force_traffic_refresh": force_traffic_refresh,
                "startup_scan": startup_scan,
            }
            if sim_time_iso:
                params["sim_time"] = sim_time_iso
            if delay_json:
                params["delay_json"] = delay_json
            if force_train_nos:
                params["force_train_nos"] = ",".join(force_train_nos)
            if closing_soon_key:
                params["closing_soon_key"] = closing_soon_key

            dash_resp = requests.get(
                f"{BACKEND_URL}/api/crossings/modinagar-fatak-main/dashboard",
                params=params,
                headers=req_headers,
                timeout=30,
            )
            if dash_resp.ok:
                dash = DashboardResponse(**dash_resp.json())
                return (
                    dash.corridor,
                    dash.status,
                    dash.corridor_trains,
                    dash.road_traffic,
                    f"FastAPI ({BACKEND_URL})",
                )
        except requests.RequestException:
            pass

    now = datetime.fromisoformat(sim_time_iso) if sim_time_iso else datetime.now(IST)
    corridor = load_corridor()
    crossing = get_primary_crossing()
    if mode == "live_api":
        approx_state = _LIVE_PROVIDER.peek_crossing_state(
            crossing=crossing,
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
            api_key=irctc_api_key or None,
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs_fut = pool.submit(
                _LIVE_PROVIDER.get_corridor_trains,
                now=now,
                delays=delays,
                ignore_day_filter=ignore_day_filter,
                api_key=irctc_api_key or None,
                force_refresh=force_refresh,
                startup_scan=startup_scan,
                force_train_nos=force_train_nos,
                closing_soon_key=closing_soon_key,
            )
            traffic_fut = pool.submit(
                fetch_fatak_traffic,
                crossing=crossing,
                mode=mode,
                now=now,
                crossing_state=approx_state,
                google_provider=_GOOGLE_TRAFFIC_PROVIDER,
                tomtom_provider=_TRAFFIC_PROVIDER,
                google_api_key=google_api_key or None,
                tomtom_api_key=tomtom_api_key or None,
                traffic_provider=traffic_provider,
                force_refresh=force_traffic_refresh,
            )
            runs, source_label, age_sec = runs_fut.result()
            road_traffic = traffic_fut.result()
        status = evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source=source_label,
            telemetry_age_sec=age_sec,
            closing_soon_window_sec=closing_soon_sec,
            merge_gap_sec=merge_gap_sec,
            lookahead_hours=lookahead_hours,
        )
    else:
        runs, source_label, age_sec = _SIMULATOR_PROVIDER.get_corridor_trains(
            now=now,
            delays=delays,
            ignore_day_filter=ignore_day_filter,
        )
        status = evaluate_crossing_state(
            crossing=crossing,
            trains=runs,
            now=now,
            telemetry_source=source_label,
            telemetry_age_sec=age_sec,
            closing_soon_window_sec=closing_soon_sec,
            merge_gap_sec=merge_gap_sec,
            lookahead_hours=lookahead_hours,
        )
        road_traffic = fetch_fatak_traffic(
            crossing=crossing,
            mode=mode,
            now=now,
            crossing_state=status.state,
            google_provider=_GOOGLE_TRAFFIC_PROVIDER,
            tomtom_provider=_TRAFFIC_PROVIDER,
            google_api_key=google_api_key or None,
            tomtom_api_key=tomtom_api_key or None,
            traffic_provider=traffic_provider,
            force_refresh=force_traffic_refresh,
        )
    return corridor, status, runs, road_traffic, "In-Process Engine (Direct)"


def _build_corridor_map(
    corridor: Corridor,
    status: CrossingStatusResponse,
    trains: list[TrainRun],
    road_traffic: RoadTrafficStatus | None = None,
) -> folium.Map:
    crossing = status.crossing
    fmap = folium.Map(location=[crossing.lat, crossing.lon], zoom_start=12, tiles="OpenStreetMap")

    line_pts = [[s.lat, s.lon] for s in corridor.stations]
    folium.PolyLine(line_pts, color="#1f4e79", weight=4, opacity=0.75, tooltip=corridor.name).add_to(fmap)

    if road_traffic and road_traffic.segments:
        for seg in road_traffic.segments:
            if len(seg.coordinates) < 2:
                continue
            t_style = _get_traffic_style(seg.status)
            pct = f"{round(seg.relative_speed * 100)}%" if seg.relative_speed is not None else "n/a"
            road_lbl = seg.road_category or "road"
            folium.PolyLine(
                seg.coordinates,
                color=t_style["map_color"],
                weight=6,
                opacity=0.9,
                tooltip=f"Latifpur Tibra Road ({road_lbl}) · {t_style['badge']} ({pct}, {seg.distance_m}m)",
            ).add_to(fmap)

    for stn in corridor.stations:
        folium.CircleMarker(
            location=[stn.lat, stn.lon],
            radius=6,
            color="#1f4e79",
            fill=True,
            fill_color="#ffffff",
            fill_opacity=1.0,
            tooltip=f"{stn.code} · {stn.name} (km {stn.km_from_gzb})",
        ).add_to(fmap)

    style = _get_state_style(status.state)
    next_str = status.next_block.start.strftime("%H:%M") if status.next_block else "Clear"
    folium.Marker(
        location=[crossing.lat, crossing.lon],
        popup=folium.Popup(
            f"<b>{crossing.name}</b><br>State: <b>{style['badge']}</b><br>Next closure: {next_str}",
            max_width=260,
        ),
        tooltip=f"Modinagar Fatak ({crossing.lat}, {crossing.lon}) — {style['badge']}",
        icon=folium.Icon(color=style["map_color"], icon="road", prefix="fa"),
    ).add_to(fmap)

    for tr in trains:
        if tr.corridor_status != "ON_CORRIDOR" or tr.current_lat is None or tr.current_lon is None:
            continue
        arrow = "▲ North (GZB→MTC)" if tr.direction.value == "NORTH" else "▼ South (MTC→GZB)"
        folium.CircleMarker(
            location=[tr.current_lat, tr.current_lon],
            radius=7,
            color="#d63384" if tr.direction.value == "NORTH" else "#0d6efd",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"{tr.train_no} {tr.name} | {arrow} | Delay: +{tr.delay_min}m",
        ).add_to(fmap)

    return fmap


def _badge_span(text: str, bg: str, fg: str = "#ffffff", span_id: str | None = None) -> str:
    id_attr = f' id="{span_id}"' if span_id else ""
    return (
        f'<span{id_attr} style="background:{bg}; color:{fg}; padding:2px 8px; '
        f'border-radius:6px; font-weight:700; display:inline-block; margin:2px 0;">{text}</span>'
    )


def _split_top_level_summary_parts(text: str) -> list[str]:
    """Split summary on ' · ' separators outside parentheses and HTML tags."""
    parts: list[str] = []
    buf: list[str] = []
    paren_depth = 0
    in_tag = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "<":
            in_tag = True
            buf.append(ch)
            i += 1
            continue
        if in_tag:
            buf.append(ch)
            if ch == ">":
                in_tag = False
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
            i += 1
            continue
        if paren_depth == 0 and text.startswith(" · ", i):
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf.clear()
            i += 3
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


_TRAIN_ITEM_SPLIT_RE = re.compile(r"(?<=\([NS]\)),\s*")


def _format_train_list_lines(header: str, trains_raw: str) -> str:
    """Render a header followed by each closure train on its own indented line."""
    items = [t.strip() for t in _TRAIN_ITEM_SPLIT_RE.split(trains_raw) if t.strip()]
    if not items:
        return f"{header} {trains_raw}".strip()
    trains_html = "".join(
        f'<div class="fatak-summary-train" style="margin-top:3px; padding-left:12px;">• {item}</div>'
        for item in items
    )
    return f"{header}{trains_html}"


def _format_summary_line_with_trains(line_html: str) -> str:
    """Break multi-train closure lists onto separate lines inside a summary row."""
    if line_html.startswith(("Trains: ", "Approaching: ")):
        label, rest = line_html.split(": ", 1)
        return _format_train_list_lines(f"{label}:", rest)

    if line_html.startswith(("Next closure at ", "Second next closure at ")) and ": " in line_html:
        header, rest = line_html.split(": ", 1)
        if rest.endswith(")"):
            rest = rest[:-1]
            header = f"{header}):"
        else:
            header = f"{header}:"
        return _format_train_list_lines(header, rest)

    if line_html.startswith("Opened recently ") and "Cleared: " in line_html:
        header, rest = line_html.split("Cleared: ", 1)
        if rest.endswith(")"):
            rest = rest[:-1]
            header = f"{header}Cleared):"
        else:
            header = f"{header}Cleared:"
        return _format_train_list_lines(header, rest)

    return line_html


def _format_summary_html(summary: str) -> str:
    """Escape summary HTML, highlight key status phrases, and put each item on its own line."""
    escaped = html.escape(summary)
    is_closed = escaped.startswith("Gate likely CLOSED")
    is_closing_soon = escaped.startswith("Closing in ")

    if is_closed:
        highlights = (
            (r"\b(\d{2}:\d{2} \(in ~\d+ min)\b", "#0d9488", "#ffffff"),
            (r"(merged closure \(\d+ trains\))", "#7c3aed", "#ffffff"),
            (r"(single closure)", "#2563eb", "#ffffff"),
            (r"(~\d+ min closure \(till \d{2}:\d{2}\))", "#ffc107", "#111111"),
            (r"(could close [^·]+)", "#ea580c", "#ffffff"),
            (r"(⚠️ NTES .*)$", "#d97706", "#ffffff"),
        )
    elif is_closing_soon:
        highlights = (
            (r"\b(\d{2}:\d{2} \(in ~\d+ min)\b", "#0d9488", "#ffffff"),
            (r"\b(at \d{2}:\d{2})(?! \(in ~\d+ min)\b", "#dc3545", "#ffffff"),
            (r"(merged closure \(\d+ trains\))", "#7c3aed", "#ffffff"),
            (r"(single closure)", "#2563eb", "#ffffff"),
            (r"(~\d+ min closure \(till \d{2}:\d{2}\))", "#ffc107", "#111111"),
            (r"(could close [^·]+)", "#ea580c", "#ffffff"),
            (r"(⚠️ NTES .*)$", "#d97706", "#ffffff"),
        )
    else:
        highlights = (
            (r"(Opened recently \(~\d+ min ago)", "#198754", "#ffffff"),
            (r"(Clear Open at \d{2}:\d{2})", "#198754", "#ffffff"),
            (r"(?<=Next closure at )(\d{2}:\d{2}(?: \(in ~\d+ min)?)", "#dc3545", "#ffffff"),
            (r"(?<=Second next closure at )(\d{2}:\d{2}(?: \(in ~\d+ min)?)", "#0d9488", "#ffffff"),
            (r"(merged closure \(\d+ trains\))", "#7c3aed", "#ffffff"),
            (r"(single closure)", "#2563eb", "#ffffff"),
            (r"(~\d+ min closure \(till \d{2}:\d{2}\))", "#ffc107", "#111111"),
            (r"(could close [^·]+)", "#ea580c", "#ffffff"),
            (r"(⚠️ NTES .*)$", "#d97706", "#ffffff"),
        )

    parts = _split_top_level_summary_parts(escaped) or [escaped]
    rendered_lines: list[str] = []
    for idx, part in enumerate(parts):
        line_html = part
        if is_closed:
            line_html = re.sub(
                r"\b(Opens in ~\d+ min)\b",
                lambda m: _badge_span(m.group(1), "#ffc107", "#111111", span_id="opens-in-live"),
                line_html,
            )
        for pattern, bg, fg in highlights:
            line_html = re.sub(
                pattern,
                lambda m, b=bg, f=fg: _badge_span(m.group(1), b, f),
                line_html,
            )
        line_html = _format_summary_line_with_trains(line_html)
        rendered_lines.append(
            f'<div class="fatak-summary-line" style="margin-top:{0 if idx == 0 else 5}px;">{line_html}</div>'
        )
    return "".join(rendered_lines)


def _build_whereismytrain_url(train_no: str) -> str:
    """Return the live status webpage URL on whereismytrain.org.in for a train number."""
    clean = str(train_no).strip()
    if not clean:
        return ""
    return f"{WHEREISMYTRAIN_STATUS_BASE_URL}/{quote(clean, safe='')}"


def _get_closing_trains_for_tracking(
    status: CrossingStatusResponse,
) -> tuple[str, list[ClosureWindow]]:
    """Select unique trains from the active closure block, or the next upcoming closure block."""
    if status.active_block and status.active_block.trains:
        label = "Closing Fatak Now"
        candidates = status.active_block.trains
    elif status.next_block and status.next_block.trains:
        label = (
            "Closing Soon"
            if status.state == CrossingState.CLOSING_SOON
            else "Next Closing Train"
        )
        candidates = status.next_block.trains
    else:
        return "", []

    unique_trains: list[ClosureWindow] = []
    seen: set[str] = set()
    for tr in candidates:
        t_no = tr.train_no.strip()
        if not t_no or t_no in seen:
            continue
        seen.add(t_no)
        unique_trains.append(tr)
    return label, unique_trains


@st.dialog("Live Train Tracking", width="large")
def _show_live_train_tracker_dialog(train_no: str, train_name: str, url: str) -> None:
    """Render the embedded whereismytrain.org.in live status webpage only when opened by click."""
    st.markdown(
        f"**{train_no} · {train_name}** &nbsp;·&nbsp; "
        f"[Open in new tab ↗]({url})"
    )
    if hasattr(st, "iframe"):
        st.iframe(url, height=540)
    else:
        components.iframe(url, height=540, scrolling=True)


def _render_closing_train_tracker_links(status: CrossingStatusResponse) -> None:
    """Render compact clickable links for the closing fatak train(s) that open an embedded tracker on click."""
    label, trains = _get_closing_trains_for_tracking(status)
    if not trains:
        return

    with st.container(
        key="closing-train-links",
        horizontal=True,
        vertical_alignment="center",
        gap="small",
    ):
        st.markdown(
            f'<span style="font-size:13px; color:#94a3b8; font-weight:600; white-space:nowrap;">'
            f'🚆 {html.escape(label)}:</span>',
            unsafe_allow_html=True,
        )
        for tr in trains:
            url = _build_whereismytrain_url(tr.train_no)
            if not url:
                continue
            if st.button(
                f"{tr.train_no} · {tr.train_name} ↗",
                key=f"track_closing_train_{tr.train_no}",
                type="tertiary",
                width="content",
                help=f"Click to open embedded live tracking ({url})",
            ):
                _show_live_train_tracker_dialog(tr.train_no, tr.train_name, url)


def _render_live_timer_header(
    status: CrossingStatusResponse,
    clock_mode: str,
) -> None:
    """Render status banner and a client-side 1s JS countdown timer without clipping on narrow screens."""
    style = _get_state_style(status.state)
    initial_countdown = (
        f"{status.countdown_sec // 60}m {status.countdown_sec % 60:02d}s"
        if status.countdown_sec is not None
        else "—"
    )
    target_iso = status.next_change_at.isoformat() if status.next_change_at else ""
    is_live_clock = "true" if (clock_mode == "Current IST Time" and target_iso) else "false"
    summary_html = _format_summary_html(status.summary)
    eval_str = status.evaluated_at.strftime("%a %d %b %Y, %H:%M:%S IST")

    # Render main status banner via st.markdown so long summaries / mobile wrapping auto-expand cleanly.
    st.markdown(
        f"""
        <div style="background:{style['bg']}; border-left:8px solid {style['border']};
                    padding:16px 20px; border-radius:10px; margin-bottom:10px; color:#fafafa;">
          <div style="font-size:13px; opacity:0.88; letter-spacing:0.4px;">
            MODINAGAR FATAK (28.830938, 77.574246)
          </div>
          <div style="font-size:28px; font-weight:700; margin:4px 0;">
            {style['badge']}
          </div>
          <div style="font-size:15px; line-height:1.45; word-break:break-word;">{summary_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_closing_train_tracker_links(status)

    components.html(
        f"""
        <style>
          html, body {{ margin: 0; padding: 0; overflow: hidden; background: transparent; }}
        </style>
        <div id="header-root" style="font-family: system-ui, -apple-system, sans-serif; color: #fafafa; padding-top:3px;">
          <div style="font-size:clamp(13px, 3.8vw, 15px); margin-bottom:10px; display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span style="color:#cbd5e1; font-weight:600;">🕒 Live Clock</span>
            <span id="live-ist-clock" style="background:linear-gradient(135deg, #0f172a, #1e293b); color:#38bdf8; border:1px solid #0284c7; box-shadow:0 2px 10px rgba(2, 132, 199, 0.38); padding:4px 13px; border-radius:999px; font-weight:700; font-size:clamp(13px, 3.8vw, 15px); letter-spacing:0.3px; font-variant-numeric:tabular-nums;">{eval_str}</span>
          </div>
          <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:10px;">
            <div style="background:#1b1f24; padding:10px 12px; border-radius:8px; border:1px solid #2d333b;">
              <div style="font-size:12px; color:#9da7b3;">Next State Change</div>
              <div id="countdown-val" style="font-size:clamp(18px, 5vw, 24px); font-weight:700; margin-top:4px; line-height:1.2;">{initial_countdown}</div>
            </div>
            <div style="background:#1b1f24; padding:10px 12px; border-radius:8px; border:1px solid #2d333b;">
              <div style="font-size:12px; color:#9da7b3;">Confidence</div>
              <div style="font-size:clamp(18px, 5vw, 24px); font-weight:700; margin-top:4px; line-height:1.2;">{status.confidence.value}</div>
            </div>
          </div>
        </div>

        <script>
        (function() {{
          const root = document.getElementById("header-root");
          function syncHeight() {{
            if (!root) return;
            const h = Math.ceil(root.getBoundingClientRect().height) + 6;
            if (window.frameElement) {{
              window.frameElement.style.height = h + "px";
            }}
            window.parent.postMessage({{ isStreamlitMessage: true, type: "streamlit:setFrameHeight", height: h }}, "*");
          }}
          syncHeight();
          if (typeof ResizeObserver !== "undefined" && root) {{
            new ResizeObserver(syncHeight).observe(root);
          }}
          window.addEventListener("resize", syncHeight);

          const isLive = {is_live_clock};
          const targetIso = "{target_iso}";
          const cdEl = document.getElementById("countdown-val");
          const clkEl = document.getElementById("live-ist-clock");

          if (!isLive || !targetIso) return;
          const targetMs = Date.parse(targetIso);

          function getOpenEl() {{
            try {{
              return window.parent.document.getElementById("opens-in-live");
            }} catch (e) {{
              return null;
            }}
          }}

          function tick() {{
            const nowMs = Date.now();
            const istStr = new Intl.DateTimeFormat("en-GB", {{
              timeZone: "Asia/Kolkata",
              weekday: "short", day: "2-digit", month: "short", year: "numeric",
              hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false
            }}).format(new Date(nowMs)) + " IST";
            if (clkEl) clkEl.textContent = istStr;

            const diffSec = Math.floor((targetMs - nowMs) / 1000);
            if (!cdEl) return;
            const openEl = getOpenEl();
            if (diffSec <= 0) {{
              cdEl.textContent = "0m 00s (Updating...)";
              cdEl.style.fontSize = "16px";
              cdEl.style.color = "#ffc107";
              if (openEl) {{
                openEl.textContent = "Opens in 0m 00s (Updating...)";
                openEl.style.background = "#198754";
                openEl.style.color = "#ffffff";
              }}
              if (timerId) clearInterval(timerId);
              syncHeight();
            }} else {{
              const hrs = Math.floor(diffSec / 3600);
              const mins = Math.floor((diffSec % 3600) / 60);
              const secs = diffSec % 60;
              const pad = (n) => String(n).padStart(2, "0");
              const fmt = hrs > 0 ? `${{hrs}}h ${{pad(mins)}}m ${{pad(secs)}}s` : `${{mins}}m ${{pad(secs)}}s`;
              cdEl.textContent = fmt;
              if (openEl) {{
                openEl.textContent = `Opens in ${{fmt}}`;
              }}
            }}
          }}
          let timerId = null;
          tick();
          timerId = setInterval(tick, 1000);
        }})();
        </script>
        """,
        height=165,
    )


LIVE_APPROACH_POLL_INTERVAL_SEC = 60
LIVE_APPROACH_WATCH_WINDOW_MIN = 40
LIVE_DELAYED_WATCH_WINDOW_MIN = 60


def _next_state_transition_dt(
    status: CrossingStatusResponse,
    closing_soon_window_sec: int = CLOSING_SOON_WINDOW_SEC,
) -> datetime | None:
    """Return the exact next timestamp (+1s buffer) when crossing state will automatically transition."""
    candidates: list[datetime] = []
    if status.next_change_at is not None:
        candidates.append(status.next_change_at)
    if (
        status.state in (CrossingState.CLEAR_OPEN, CrossingState.OPENED_RECENTLY)
        and status.next_block is not None
    ):
        closing_soon_at = status.next_block.start - timedelta(seconds=closing_soon_window_sec)
        if closing_soon_at > status.evaluated_at:
            candidates.append(closing_soon_at)
    if not candidates:
        return None
    return min(candidates) + timedelta(seconds=1)


def _next_live_poll_dt(
    status: CrossingStatusResponse,
    poll_interval_sec: int = LIVE_APPROACH_POLL_INTERVAL_SEC,
    approach_window_min: int = LIVE_APPROACH_WATCH_WINDOW_MIN,
    delayed_window_min: int = LIVE_DELAYED_WATCH_WINDOW_MIN,
    runs: list[TrainRun] | None = None,
) -> datetime | None:
    """Return next periodic wake-up timestamp for live API lead-window checks and 30m unstarted webpage checks."""
    if "not set" in status.telemetry_source:
        return None

    now = status.evaluated_at
    blocks = ([status.active_block] if status.active_block else []) + status.upcoming_blocks
    earliest_watch_start: datetime | None = None

    for blk in blocks:
        for tr in blk.trains:
            watch_min = delayed_window_min if tr.delay_min > 20 else approach_window_min
            watch_start = tr.eta_crossing - timedelta(minutes=watch_min)
            watch_end = tr.eta_crossing + timedelta(minutes=15)
            if now > watch_end:
                continue
            if now >= watch_start:
                return now + timedelta(seconds=poll_interval_sec)
            if earliest_watch_start is None or watch_start < earliest_watch_start:
                earliest_watch_start = watch_start

    if runs:
        for r in runs:
            if not is_web_crosscheck_eligible(r, now):
                continue
            if getattr(r, "suppress_closure", False):
                last_web = getattr(r, "last_web_checked_at", None) or getattr(r, "last_checked_at", None)
                next_web = (last_web + timedelta(minutes=30)) if last_web is not None else (now + timedelta(seconds=poll_interval_sec))
                if next_web <= now:
                    next_web = now + timedelta(seconds=poll_interval_sec)
                if earliest_watch_start is None or next_web < earliest_watch_start:
                    earliest_watch_start = next_web
            elif (
                getattr(r, "ntes_last_updated", None) is not None
                and not getattr(r, "stale_web_exhausted", False)
            ):
                ntes_age_min = (now - r.ntes_last_updated).total_seconds() / 60.0
                if ntes_age_min > 17 and getattr(r, "corridor_status", "") != "CLEARED":
                    last_web = getattr(r, "last_web_checked_at", None) or getattr(r, "last_checked_at", None)
                    if last_web is not None:
                        next_web = last_web + timedelta(minutes=10)
                        if next_web <= now:
                            next_web = now + timedelta(seconds=poll_interval_sec)
                        if earliest_watch_start is None or next_web < earliest_watch_start:
                            earliest_watch_start = next_web

    return earliest_watch_start


def _next_watcher_wake_dt(
    status: CrossingStatusResponse,
    closing_soon_window_sec: int = CLOSING_SOON_WINDOW_SEC,
    poll_interval_sec: int = LIVE_APPROACH_POLL_INTERVAL_SEC,
    runs: list[TrainRun] | None = None,
) -> datetime | None:
    """Wake at the earliest of next crossing state change, approaching-train poll, or 30m unstarted web check."""
    candidates = [
        dt
        for dt in (
            _next_state_transition_dt(status, closing_soon_window_sec=closing_soon_window_sec),
            _next_live_poll_dt(status, poll_interval_sec=poll_interval_sec, runs=runs),
        )
        if dt is not None
    ]
    return min(candidates) if candidates else None


@st.fragment(run_every=2)
def _state_transition_watcher() -> None:
    """Check every 2s in memory and auto-rerun the app when crossing crosses a state boundary."""
    target_iso = st.session_state.get("watch_until_iso")
    if not target_iso:
        return
    try:
        target_dt = datetime.fromisoformat(target_iso)
    except ValueError:
        return

    now_ist = datetime.now(IST)
    if now_ist < target_dt:
        return

    last_target = st.session_state.get("last_auto_wake_target")
    last_at_iso = st.session_state.get("last_auto_wake_at")
    recently_woke = False
    if last_at_iso:
        try:
            recently_woke = (now_ist - datetime.fromisoformat(last_at_iso)).total_seconds() < 4
        except ValueError:
            recently_woke = False

    if last_target != target_iso and not recently_woke:
        st.session_state["last_auto_wake_target"] = target_iso
        st.session_state["last_auto_wake_at"] = now_ist.isoformat()
        st.rerun(scope="app")


def _render_fatak_traffic_card(road_traffic: RoadTrafficStatus | None) -> None:
    """Render color-coded Fatak Road traffic banner (Green, Yellow, Red)."""
    if road_traffic is None:
        return
    t_style = _get_traffic_style(road_traffic.status)
    if road_traffic.delay_ratio is not None and road_traffic.duration_sec is not None:
        speed_txt = f"{road_traffic.duration_sec}s vs {road_traffic.static_duration_sec}s ({road_traffic.delay_ratio:.2f}x)"
    elif road_traffic.relative_speed is not None:
        speed_txt = f"{round(road_traffic.relative_speed * 100)}% of free-flow"
    else:
        speed_txt = "Speed n/a"
    meta_txt = (
        f"{road_traffic.distance_meters}m route"
        if road_traffic.distance_meters is not None
        else f"Tile {road_traffic.tile_z}/{road_traffic.tile_x}/{road_traffic.tile_y}"
    )
    summary_escaped = html.escape(_format_traffic_ui_summary(road_traffic))
    source_html = _format_traffic_source_html(road_traffic.source)

    st.markdown(
        f"""
        <div style="background:{t_style['bg']}; border-left:8px solid {t_style['border']};
                    padding:14px 18px; border-radius:10px; margin-bottom:14px; color:#fafafa;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
              <div style="font-size:12px; color:rgba(250,250,250,0.88); letter-spacing:0.4px;">
                LATIFPUR TIBRA ROAD (FATAK ROAD) TRAFFIC · {source_html} · {meta_txt}
              </div>
              <div style="font-size:22px; font-weight:700; margin:3px 0;">
                {t_style['badge']}
                <span style="font-size:15px; font-weight:500; opacity:0.92; margin-left:8px;">({speed_txt})</span>
              </div>
              <div style="font-size:14px; opacity:0.95;">{summary_escaped}</div>
            </div>
            <div style="display:flex; gap:6px; flex-wrap:wrap; font-size:11px; font-weight:600;">
              <span style="background:#198754; color:#fff; padding:3px 8px; border-radius:999px;">Green ≥50%</span>
              <span style="background:#ffc107; color:#111; padding:3px 8px; border-radius:999px;">Yellow 25–49%</span>
              <span style="background:#dc3545; color:#fff; padding:3px 8px; border-radius:999px;">Red &lt;25% / Closed</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _get_master_chart_df() -> pd.DataFrame:
    """Build and cache the sorted 48-train Modinagar Master Train Chart DataFrame."""
    chart = load_train_chart()

    def _chart_sort_key(t) -> int:
        mdnr = t.schedule.get("MDNR")
        if mdnr and (mdnr.arr or mdnr.dep):
            hh, mm = map(int, (mdnr.arr or mdnr.dep).split(":"))
            return hh * 60 + mm
        gzb = t.schedule.get("GZB")
        mtc = t.schedule.get("MTC")
        t1 = (gzb.dep or gzb.arr) if gzb else None
        t2 = (mtc.arr or mtc.dep) if mtc else None
        if t1 and t2:
            h1, m1 = map(int, t1.split(":"))
            h2, m2 = map(int, t2.split(":"))
            return (h1 * 60 + m1 + h2 * 60 + m2) // 2
        return 0

    chart_rows = [
        {
            "Train No": t.train_no,
            "Name": t.name,
            "Category": t.category,
            "Direction": t.direction.value,
            "Halts MDNR": "Yes" if t.halts_at_mdnr else "No",
            "Days (MDNR)": ", ".join(t.days),
            "Origin Day": f"Day {getattr(t, 'journey_day', 1)}",
            "Origin Days": ", ".join(getattr(t, "origin_days", None) or t.days),
            "GZB": (t.schedule.get("GZB").dep or t.schedule.get("GZB").arr) if t.schedule.get("GZB") else "—",
            "MDNR": (t.schedule.get("MDNR").arr or "—") if t.schedule.get("MDNR") else "Non-Stop",
            "MTC": (t.schedule.get("MTC").arr or t.schedule.get("MTC").dep) if t.schedule.get("MTC") else "—",
        }
        for t in sorted(chart, key=_chart_sort_key)
    ]
    return pd.DataFrame(chart_rows)


def _build_mobile_table_html(
    data: pd.DataFrame | list[dict[str, object]],
    max_height_px: int | None = None,
) -> str:
    """Build a native HTML scrollable table string (avoids Streamlit canvas dataframe glitches on mobile)."""
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if df.empty:
        return ""
    headers_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html_parts: list[str] = []
    for row in df.itertuples(index=False, name=None):
        cells = "".join(
            f"<td>{html.escape('—' if val is None or (isinstance(val, float) and pd.isna(val)) else str(val))}</td>"
            for val in row
        )
        rows_html_parts.append(f"<tr>{cells}</tr>")
    rows_html = "".join(rows_html_parts)
    use_vscroll = max_height_px is not None and len(df) > 10
    wrap_style = (
        f"max-height:{max_height_px}px; overflow-y:auto;"
        if use_vscroll
        else "overflow-y:visible;"
    )
    return (
        f'<div class="fatak-table-wrap" style="{wrap_style}">'
        f'<table class="fatak-table"><thead><tr>{headers_html}</tr></thead>'
        f"<tbody>{rows_html}</tbody></table></div>"
    )


def _render_mobile_table(
    data: pd.DataFrame | list[dict[str, object]],
    max_height_px: int | None = None,
) -> None:
    """Render a native HTML scrollable table with mobile touch-scroll support."""
    table_html = _build_mobile_table_html(data, max_height_px=max_height_px)
    if table_html:
        st.markdown(table_html, unsafe_allow_html=True)


def _format_age_label(dt: datetime | None, ref_dt: datetime) -> str:
    """Format a timestamp's age relative to `ref_dt` as 'just now' or 'Xm ago (HH:MM)'."""
    if dt is None:
        return ""
    age_sec = max(0, int((ref_dt - dt).total_seconds()))
    if age_sec < 60:
        ago = "just now"
    elif age_sec < 3600:
        ago = f"{age_sec // 60}m ago"
    else:
        ago = f"{age_sec // 3600}h {(age_sec % 3600) // 60}m ago"
    return f"{ago} ({dt.strftime('%H:%M IST')})"


def _stale_ntes_age_min(obj: object, ref_dt: datetime) -> int | None:
    """Return whole minutes since NTES update if > NTES_STALE_MEDIUM_AGE_MIN (20m), else None."""
    ntes_upd = getattr(obj, "ntes_last_updated", None)
    if ntes_upd is None:
        return None
    age_sec = (ref_dt - ntes_upd).total_seconds()
    if age_sec / 60.0 > NTES_STALE_MEDIUM_AGE_MIN:
        return int(age_sec // 60)
    return None


def _format_ntes_updated_cell(obj: object, ref_dt: datetime) -> str:
    """Format only NTES lastUpdated timestamp/age for breakdown & corridor tables."""
    ntes_upd = getattr(obj, "ntes_last_updated", None)
    if ntes_upd is None:
        return "—"
    label = _format_age_label(ntes_upd, ref_dt)
    if _stale_ntes_age_min(obj, ref_dt) is not None:
        return f"⚠️ {label} (stale)"
    return label


def _format_eta_range_cell(dt: datetime | None, recovery_min: int | None) -> str:
    """Show earliest-possible recovery range (~early–nominal) when train is stale+delayed."""
    if dt is None:
        return "—"
    if recovery_min is not None and recovery_min > 0:
        early_dt = dt - timedelta(minutes=recovery_min)
        return f"~{early_dt.strftime('%H:%M')}–{dt.strftime('%H:%M:%S')}"
    return dt.strftime("%H:%M:%S")


def _format_freshness_summary(obj: object, ref_dt: datetime) -> str:
    """Build concise freshness string from api_updated_at, ntes_last_updated, and last_checked_at."""
    parts: list[str] = []
    api_upd = getattr(obj, "api_updated_at", None)
    ntes_upd = getattr(obj, "ntes_last_updated", None)
    polled_at = getattr(obj, "last_checked_at", None)
    if api_upd is not None:
        parts.append(f"API updated {_format_age_label(api_upd, ref_dt)}")
    if ntes_upd is not None:
        stale_min = _stale_ntes_age_min(obj, ref_dt)
        if stale_min is not None:
            parts.append(f"⚠️ NTES updated {_format_age_label(ntes_upd, ref_dt)} (stale)")
        else:
            parts.append(f"NTES updated {_format_age_label(ntes_upd, ref_dt)}")
    if polled_at is not None:
        parts.append(f"Polled {_format_age_label(polled_at, ref_dt)}")
    return " · ".join(parts) if parts else "—"


def _pick_banner_freshness(
    status: CrossingStatusResponse,
    runs: list[TrainRun],
) -> str:
    """Return upstream freshness summary for the primary live train (or freshest tracked train)."""
    candidates: list[object] = []
    for blk in ([status.active_block] if status.active_block else []) + status.upcoming_blocks:
        for tr in blk.trains:
            if getattr(tr, "has_live_anchor", False):
                candidates.append(tr)
    for r in runs:
        if getattr(r, "has_live_anchor", False):
            candidates.append(r)

    for cand in candidates:
        if any(
            getattr(cand, attr, None) is not None
            for attr in ("api_updated_at", "ntes_last_updated", "last_checked_at")
        ):
            summary = _format_freshness_summary(cand, status.evaluated_at)
            t_no = getattr(cand, "train_no", "")
            loc = getattr(cand, "current_location_label", None)
            loc_note = f" — {loc}" if loc else ""
            return f"Train {t_no}{loc_note}: {summary}"
    return ""


def _maybe_refresh_on_clear_to_closing_soon(
    *,
    session_state: dict,
    corridor: Corridor,
    status: CrossingStatusResponse,
    runs: list[TrainRun],
    road_traffic: RoadTrafficStatus | None,
    runtime_mode: str,
    mode: str,
    use_api: bool,
    sim_time_iso: str | None,
    closing_soon_sec: int,
    merge_gap_sec: int,
    lookahead_hours: int,
    fetch_fn=_fetch_from_backend_or_local,
) -> tuple[Corridor, CrossingStatusResponse, list[TrainRun], RoadTrafficStatus | None, str]:
    """Hit the API once after CLEAR_OPEN -> CLOSING_SOON to refresh next-closure train ETAs."""
    if mode != "live_api":
        session_state.pop("last_crossing_state", None)
        session_state.pop("last_next_block_start_iso", None)
        return corridor, status, runs, road_traffic, runtime_mode

    prev_state = session_state.get("last_crossing_state")
    prev_next_start_iso = session_state.get("last_next_block_start_iso")

    if (
        prev_state == CrossingState.CLEAR_OPEN.value
        and status.state == CrossingState.CLOSING_SOON
        and "not set" not in status.telemetry_source
        and "closing-soon check" not in status.telemetry_source
        and status.next_block is not None
        and status.next_block.trains
    ):
        anchor = prev_next_start_iso or status.next_block.start.isoformat()
        closing_soon_key = f"closing_soon:{status.crossing.id}:{anchor}"
        if anchor and session_state.get("last_closing_soon_refresh_key") != closing_soon_key:
            session_state["last_closing_soon_refresh_key"] = closing_soon_key
            target_trains = list(status.next_block.trains)
            if len(status.upcoming_blocks) > 1:
                target_trains.extend(status.upcoming_blocks[1].trains)
            next_train_nos = list(dict.fromkeys(tr.train_no for tr in target_trains if tr.train_no))
            if next_train_nos:
                corridor, status, runs, road_traffic, runtime_mode = fetch_fn(
                    sim_time_iso=sim_time_iso,
                    delays={},
                    ignore_day_filter=False,
                    closing_soon_sec=closing_soon_sec,
                    merge_gap_sec=merge_gap_sec,
                    lookahead_hours=lookahead_hours,
                    mode=mode,
                    use_api=use_api,
                    force_refresh=False,
                    force_traffic_refresh=False,
                    startup_scan=False,
                    force_train_nos=next_train_nos,
                    closing_soon_key=closing_soon_key,
                )

    session_state["last_crossing_state"] = status.state.value
    session_state["last_next_block_start_iso"] = (
        status.next_block.start.isoformat() if status.next_block else None
    )
    return corridor, status, runs, road_traffic, runtime_mode


def _default_use_api() -> bool:
    """Default to FastAPI when BACKEND_URL is set or local uvicorn is reachable."""
    if RAW_BACKEND_URL:
        return True
    if "default_use_api" not in st.session_state:
        try:
            resp = requests.get(f"{BACKEND_URL}/health", timeout=0.2)
            st.session_state["default_use_api"] = resp.ok
        except requests.RequestException:
            st.session_state["default_use_api"] = False
    return bool(st.session_state["default_use_api"])


def main() -> None:
    st.set_page_config(
        page_title="Modinagar Railway Crossing Live Status",
        page_icon="🚆",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            overscroll-behavior-y: contain !important;
        }
        .fatak-table-wrap {
            width: 100%;
            max-width: 100%;
            overflow-x: auto;
            overflow-y: auto;
            -webkit-overflow-scrolling: touch;
            overscroll-behavior-x: contain;
            touch-action: pan-x pan-y;
            border: 1px solid #2d333b;
            border-radius: 8px;
            background: #0e1117;
        }
        .fatak-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            line-height: 1.4;
            color: #fafafa;
        }
        .fatak-table th {
            position: sticky;
            top: 0;
            z-index: 2;
            background: #1b1f24;
            color: #cbd5e1;
            font-weight: 600;
            text-align: left;
            padding: 9px 11px;
            border-bottom: 1px solid #30363d;
            white-space: nowrap;
        }
        .fatak-table td {
            padding: 8px 11px;
            border-bottom: 1px solid #21262d;
            white-space: nowrap;
            vertical-align: top;
        }
        .fatak-table tbody tr:nth-child(even) {
            background: #14181f;
        }
        .fatak-table tbody tr:hover {
            background: #1f2630;
        }
        .st-key-closing-train-links {
            margin: 2px 0 8px 0;
        }
        .st-key-closing-train-links button {
            padding: 3px 10px !important;
            min-height: 0 !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            color: #38bdf8 !important;
            background: rgba(15, 23, 42, 0.75) !important;
            border: 1px solid rgba(56, 189, 248, 0.4) !important;
            border-radius: 999px !important;
            text-decoration: underline;
            text-underline-offset: 2px;
        }
        .st-key-closing-train-links button:hover {
            background: rgba(2, 132, 199, 0.25) !important;
            border-color: #38bdf8 !important;
            color: #7dd3fc !important;
        }
        @media (max-width: 768px) {
            .fatak-table {
                font-size: 12px;
            }
            .fatak-table th, .fatak-table td {
                padding: 7px 9px;
            }
            [data-baseweb="tab-list"] {
                flex-wrap: wrap !important;
                gap: 4px 10px !important;
            }
            [data-baseweb="tab-list"] button {
                padding-top: 6px !important;
                padding-bottom: 6px !important;
                font-size: 13px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Modinagar Railway Crossing Status & Prediction")
    st.caption("Target Fatak: `28.830938, 77.574246` · Corridor: `GZB ↔ MUD ↔ MDNR ↔ MUZ ↔ MTC` (Method 1 Engine)")

    with st.sidebar:
        st.header("Live Engine Controls")
        use_api = st.checkbox("Use FastAPI Backend (auto-fallback if offline)", value=_default_use_api())

        clock_mode = st.radio("Clock", options=["Current IST Time", "Simulated Time"])
        mode = "simulator" if clock_mode == "Simulated Time" else "live_api"

        if clock_mode == "Simulated Time":
            sim_date = st.date_input("Service Date", value=datetime.now(IST).date())
            sim_t = st.time_input("Time (IST)", value=time(9, 18), step=60)
            sim_dt = datetime.combine(sim_date, sim_t, tzinfo=IST)
            sim_time_iso = sim_dt.isoformat()
        else:
            sim_time_iso = None

    if "force_refresh_once" not in st.session_state:
        st.session_state["force_refresh_once"] = False
    if "startup_scan_done" not in st.session_state:
        st.session_state["startup_scan_done"] = False

    top_left, top_right = st.columns([4, 1])
    with top_right:
        if st.button("Refresh Now", use_container_width=True):
            st.session_state["force_refresh_once"] = True
            st.rerun()
    with top_left:
        if clock_mode == "Current IST Time":
            st.caption("Timer ticks live every 1s and auto-refreshes at 0m 00s. Click Refresh Now to check the closest train & Google traffic.")
        else:
            st.caption("Simulated Time mode (offline schedule simulator; live API paused).")

    manual_refresh = bool(st.session_state.pop("force_refresh_once", False))
    initial_open = (
        (not manual_refresh)
        and (mode == "live_api")
        and (not st.session_state["startup_scan_done"])
    )
    force_refresh = manual_refresh
    force_traffic_refresh = manual_refresh
    startup_scan = initial_open

    corridor, status, runs, road_traffic, runtime_mode = _fetch_from_backend_or_local(
        sim_time_iso=sim_time_iso,
        delays={},
        ignore_day_filter=False,
        closing_soon_sec=CLOSING_SOON_WINDOW_SEC,
        merge_gap_sec=MERGE_GAP_SEC,
        lookahead_hours=LOOKAHEAD_HOURS,
        mode=mode,
        use_api=use_api,
        force_refresh=force_refresh,
        force_traffic_refresh=force_traffic_refresh,
        startup_scan=startup_scan,
    )
    corridor, status, runs, road_traffic, runtime_mode = _maybe_refresh_on_clear_to_closing_soon(
        session_state=st.session_state,
        corridor=corridor,
        status=status,
        runs=runs,
        road_traffic=road_traffic,
        runtime_mode=runtime_mode,
        mode=mode,
        use_api=use_api,
        sim_time_iso=sim_time_iso,
        closing_soon_sec=CLOSING_SOON_WINDOW_SEC,
        merge_gap_sec=MERGE_GAP_SEC,
        lookahead_hours=LOOKAHEAD_HOURS,
    )
    if (
        initial_open
        and status.state != CrossingState.UNKNOWN
        and "scheduled fallback" not in status.telemetry_source
    ):
        st.session_state["startup_scan_done"] = True

    _render_live_timer_header(status, clock_mode)
    _render_fatak_traffic_card(road_traffic)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Per-Train Closure Breakdown",
            "Active Corridor Trains",
            "Modinagar Master Train Chart",
            "Fatak Road Traffic",
        ]
    )

    with tab1:
        all_blocks = ([status.active_block] if status.active_block else []) + status.upcoming_blocks
        detail_rows = []
        for blk in all_blocks:
            for tr in blk.trains:
                stale_min = _stale_ntes_age_min(tr, status.evaluated_at)
                recovery_min = compute_recovery_allowance_min(
                    tr.delay_min,
                    getattr(tr, "ntes_last_updated", None),
                    status.evaluated_at,
                )
                conf_label = (
                    f"{tr.confidence.value} (⚠️ NTES {stale_min}m old)"
                    if stale_min is not None
                    else tr.confidence.value
                )
                detail_rows.append(
                    {
                        "Train No": tr.train_no,
                        "Name": tr.train_name,
                        "Gate Closes": _format_eta_range_cell(tr.close_start, recovery_min),
                        "Live Location": getattr(tr, "current_location_label", None) or "—",
                        "NTES Updated": _format_ntes_updated_cell(tr, status.evaluated_at),
                        "Confidence": conf_label,
                        "Halts MDNR": "Yes" if tr.halts_at_mdnr else "No (Non-Stop)",
                        "Delay (m)": tr.delay_min,
                        "ETA Fatak": _format_eta_range_cell(tr.eta_crossing, recovery_min),
                        "Gate Opens": tr.close_end.strftime("%H:%M:%S"),
                        "Dir": tr.direction.value,
                        "Source": "Live (irctc.dev)" if getattr(tr, "has_live_anchor", False) else "Scheduled",
                    }
                )
        if detail_rows:
            _render_mobile_table(detail_rows, max_height_px=420)
        else:
            st.write("No trains in the current lookahead window.")

    with tab2:
        active_with_eta: list[tuple[datetime, TrainRun, datetime | None]] = []
        for r in runs:
            if r.corridor_status not in ("ON_CORRIDOR", "APPROACHING"):
                continue
            win = compute_closure_window(r, status.crossing, now=status.evaluated_at)
            sort_dt = win.eta_crossing if win is not None else min(
                dt for stop in r.station_times.values() for dt in stop.values()
            )
            active_with_eta.append((sort_dt, r, win.eta_crossing if win else None))
        active_with_eta.sort(key=lambda item: item[0])

        active_rows = [
            {
                "Train No": r.train_no,
                "Name": r.name,
                "Direction": r.direction.value,
                "Status": r.corridor_status,
                "ETA Fatak": _format_eta_range_cell(
                    eta_dt,
                    compute_recovery_allowance_min(
                        r.delay_min,
                        getattr(r, "ntes_last_updated", None),
                        status.evaluated_at,
                    ),
                ),
                "Km from GZB": r.current_km_from_gzb if r.current_km_from_gzb is not None else "—",
                "Delay (m)": r.delay_min,
                "Live Location": getattr(r, "current_location_label", None) or "—",
                "NTES Updated": _format_ntes_updated_cell(r, status.evaluated_at),
            }
            for _, r, eta_dt in active_with_eta
        ]
        if active_rows:
            _render_mobile_table(active_rows, max_height_px=420)
        else:
            st.write("No trains currently approaching or on the GZB–MTC corridor.")

    with tab3:
        st.caption(
            "Excludes Namo Bharat RRTS (elevated viaduct) and Meerut trains via Hapur (14511/14512 Nauchandi, 14163/14164 Sangam)."
        )
        _render_mobile_table(_get_master_chart_df(), max_height_px=440)

    with tab4:
        if road_traffic is None:
            st.write("Road traffic data unavailable.")
        else:
            if road_traffic.duration_sec is not None and road_traffic.static_duration_sec is not None:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Live Travel Time", f"{road_traffic.duration_sec}s")
                c2.metric("Free-Flow Time", f"{road_traffic.static_duration_sec}s")
                c3.metric("Delay Ratio", f"{road_traffic.delay_ratio:.2f}x" if road_traffic.delay_ratio else "—")
                c4.metric("Route Length", f"{road_traffic.distance_meters} m" if road_traffic.distance_meters else "—")
            st.caption(f"Source: {road_traffic.source}")
            if road_traffic.segments:
                seg_rows = [
                    {
                        "Status": _get_traffic_style(s.status)["badge"],
                        "Relative Speed": f"{round(s.relative_speed * 100)}%" if s.relative_speed is not None else "—",
                        "Road / Segment": s.road_category or "—",
                        "Signal": s.road_subcategory or "—",
                        "Road Closure": "Yes" if s.road_closure else "No",
                        "Distance from Fatak (m)": s.distance_m,
                    }
                    for s in road_traffic.segments
                ]
                _render_mobile_table(seg_rows, max_height_px=420)
            else:
                st.write(road_traffic.summary)

    freshness_note = _pick_banner_freshness(status, runs) if mode == "live_api" else ""
    if freshness_note:
        st.info(f"Telemetry: {status.telemetry_source} | {freshness_note} — {status.disclaimer}")
    else:
        st.info(f"Telemetry: {status.telemetry_source} — {status.disclaimer}")

    st.subheader("Corridor & Fatak Map")
    next_blk_start = status.next_block.start.strftime("%H:%M") if status.next_block else ""
    train_sigs = tuple(
        sorted(
            (r.train_no, round(r.current_km_from_gzb or -1.0, 1), r.delay_min)
            for r in runs
            if r.corridor_status == "ON_CORRIDOR"
        )
    )
    traffic_sig = (
        road_traffic.status.value if road_traffic else "NONE",
        len(road_traffic.segments) if road_traffic else 0,
    )
    map_sig = (status.state.value, next_blk_start, train_sigs, traffic_sig)
    if st.session_state.get("cached_map_sig") != map_sig or "cached_map_obj" not in st.session_state:
        st.session_state["cached_map_obj"] = _build_corridor_map(corridor, status, runs, road_traffic)
        st.session_state["cached_map_sig"] = map_sig
    st_folium(
        st.session_state["cached_map_obj"],
        key="modinagar_corridor_map",
        height=430,
        use_container_width=True,
        returned_objects=[],
    )

    if clock_mode == "Current IST Time":
        next_wake = _next_watcher_wake_dt(status, CLOSING_SOON_WINDOW_SEC, runs=runs)
        st.session_state["watch_until_iso"] = next_wake.isoformat() if next_wake else None
        _state_transition_watcher()
    else:
        st.session_state["watch_until_iso"] = None


if __name__ == "__main__":
    main()
