"""Lightweight Upstash Redis REST JSON store (no extra dependencies beyond requests)."""

from __future__ import annotations

import json
from typing import Any, Optional
from urllib.parse import quote

import requests


class UpstashJsonStore:
    """Persist small JSON blobs in Upstash Redis via its HTTPS REST API."""

    def __init__(
        self,
        rest_url: str,
        rest_token: str,
        key: str,
        timeout_sec: float = 4.0,
    ) -> None:
        self.rest_url = rest_url.strip().rstrip("/")
        self.rest_token = rest_token.strip()
        self.key = key.strip()
        self.timeout_sec = timeout_sec
        self._session = requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.rest_url and self.rest_token and self.key)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.rest_token}"}

    def get_json(self) -> Optional[dict[str, Any]]:
        """Fetch and decode JSON dict from Upstash Redis, or return None on miss/error."""
        if not self.enabled:
            return None
        try:
            url = f"{self.rest_url}/get/{quote(self.key, safe='')}"
            resp = self._session.get(url, headers=self._headers(), timeout=self.timeout_sec)
            if resp.status_code != 200:
                return None
            body = resp.json()
            raw = body.get("result") if isinstance(body, dict) else None
            if raw is None:
                return None
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def set_json(self, payload: dict[str, Any], ex_sec: int = 172800) -> bool:
        """Store JSON dict in Upstash Redis with TTL `ex_sec` (default 2 days)."""
        if not self.enabled:
            return False
        try:
            cmd = ["SET", self.key, json.dumps(payload), "EX", int(ex_sec)]
            resp = self._session.post(
                self.rest_url,
                headers=self._headers(),
                json=cmd,
                timeout=self.timeout_sec,
            )
            return resp.status_code == 200
        except Exception:
            return False
