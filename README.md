# Modinagar Railway Crossing Status & Prediction App

Method 1 (**Live Train Tracking + Geofence Math + Interval Merging**) for the single target level crossing (phatak) at **`28.830938, 77.574246`** on the `GZB <-> MUD <-> MDNR <-> MUZ <-> MTC` Northern Railway corridor.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Backend + Streamlit Frontend

1. Start the FastAPI prediction backend:
```powershell
uvicorn backend.main:app --reload --port 8000
```

2. Start the Streamlit frontend in a second terminal:
```powershell
streamlit run frontend/app.py
```

*(Note: If you run `streamlit run frontend/app.py` alone without starting `uvicorn`, the frontend automatically falls back to calling the Python prediction engine in-process.)*

## Live Mode (`irctc.dev`)

Set your API key in `.env` (`IRCTC_API_KEY`) or paste it directly into the Streamlit sidebar when `Live API (irctc.dev)` is selected.

The backend uses a dynamic direction-aware schedule over `GET https://api.irctc.dev/api/v1/live/{trainNo}`:
- **Non-stopping trains** and **Northbound (`GZB -> MTC`) halting trains**: starts checking `20 min` before ETA, re-checks `20 min` before updated ETA until consecutive ETAs differ by `< 3 min`, then makes one final confirmation check `6 min` before latest ETA and stops polling.
- **Southbound (`MTC -> GZB`) halting trains**: same flow with a `15 min` lead.
- **Post-passage states**: switches to `OPENED_RECENTLY` for `10 min` after a train clears, then `CLEAR_OPEN` (automatically overridden if the next train is `CLOSED` or `CLOSING_SOON`).

## Run Tests

```powershell
pytest -v
```

## Latifpur Tibra Road (Fatak Road) Traffic

1. **Primary — Google Maps Routes API (`computeRoutes`):**
   Set `GOOGLE_MAPS_API_KEY` in `.env`. Queries `TRAFFIC_AWARE` + `TRAFFIC_ON_POLYLINE` bidirectionally across `(28.8316, 77.5732) <-> (28.8297, 77.5752)` with smart-polling (`5 min` while `CLOSED`/`CLOSING_SOON`/`OPENED_RECENTLY`; immediately on transitioning to `CLEAR_OPEN` plus one follow-up check `10 min` later with no further interval checks). Clicking **Refresh Now** refreshes both the closest train and Google traffic.
2. **Fallback — TomTom Orbis Vector Flow Tiles:**
   Set `TOMTOM_API_KEY` in `.env` (or sidebar) to query `GET https://api.tomtom.com/maps/orbis/traffic/flow/vector/tile/{z}/{x}/{y}?apiVersion=2&key=...` filtered to Latifpur Tibra Road.

Traffic status categories:
- **Green Traffic**: `NORMAL` intervals & delay ratio `< 1.20x` (TomTom `relative_speed >= 75%`)
- **Yellow Traffic**: `SLOW` interval or delay ratio `1.20x – 1.49x` (TomTom `50% – 74%`)
- **Red Traffic**: `TRAFFIC_JAM` interval or delay ratio `1.50x – 2.19x` (TomTom `25% – 49%`)
- **Deep Red Traffic**: delay ratio `>= 2.20x`, or `TRAFFIC_JAM` with `>= 1.80x` (TomTom `< 25%` or road closed)
