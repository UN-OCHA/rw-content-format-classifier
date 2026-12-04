"""Minimal ReliefWeb API v2 client (read-only, standard library only).

Credentials come from ``.env``: ``RELIEFWEB_API_APPNAME`` (required) and
``RELIEFWEB_API_URL`` (default: https://api.reliefweb.int/v2).

Error messages never include the request URL, because it contains the app name.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

from rw_content_format_classifier.config import REPO_ROOT

RETRY_STATUS = (429, 500, 502, 503, 504)
PAGE_LIMIT = 1000  # maximum page size of the API


class ReliefWebError(RuntimeError):
    """The API returned an error or kept failing."""


def settings() -> tuple[str, str]:
    """(base_url, appname) from the environment; raises if the app name is missing."""
    load_dotenv(REPO_ROOT / ".env")
    appname = os.environ.get("RELIEFWEB_API_APPNAME", "").strip()
    base = os.environ.get("RELIEFWEB_API_URL", "https://api.reliefweb.int/v2").rstrip("/")
    if not appname:
        raise ReliefWebError("RELIEFWEB_API_APPNAME is required (set it in .env)")
    return base, appname


def post_reports(payload: dict, retries: int = 5, timeout: float = 120.0) -> dict:
    """POST to /reports with retries and exponential back-off."""
    base, appname = settings()
    url = f"{base}/reports?appname={urllib.parse.quote(appname)}"
    body = json.dumps(payload).encode()
    last = "unknown error"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = json.loads(response.read())
            if "error" in data:
                raise ReliefWebError(str(data["error"]))
            return data
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in RETRY_STATUS:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = type(exc).__name__
        time.sleep(2**attempt)
    raise ReliefWebError(f"ReliefWeb request failed: {last}")


def iter_reports(
    filter_body: dict | None,
    fields: list[str],
    *,
    page_limit: int = PAGE_LIMIT,
    start_after_id: int = 0,
    pause: float = 0.1,
) -> Iterator[dict]:
    """Yield every matching report in id order.

    Pages by id (``id > last id seen``) instead of by offset, so the crawl does not slow down
    on deep pages and can resume from ``start_after_id``.
    """
    last_id = int(start_after_id)
    while True:
        id_range = {"field": "id", "value": {"from": last_id + 1}}
        body = id_range if filter_body is None else {"operator": "AND", "conditions": [id_range, filter_body]}
        page = post_reports(
            {"filter": body, "fields": {"include": fields}, "sort": ["id:asc"], "limit": page_limit}
        )
        items = page.get("data") or []
        if not items:
            return
        for item in items:
            yield item
        newest = max(int((item.get("fields") or {}).get("id") or item["id"]) for item in items)
        if newest <= last_id:
            raise ReliefWebError("API paging did not advance")
        last_id = newest
        time.sleep(pause)


def fetch_by_ids(ids: list[int], fields: list[str]) -> list[dict]:
    """Fetch the reports with the given ids (at most PAGE_LIMIT per call)."""
    ids = [int(i) for i in ids]
    page = post_reports(
        {
            "filter": {"field": "id", "value": ids},
            "fields": {"include": fields},
            "sort": ["id:asc"],
            "limit": len(ids),
        }
    )
    return page.get("data") or []


def as_list(value: Any) -> list[dict]:
    """API fields are a dict, a list of dicts or missing; always return a list of dicts."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    return [v for v in value if isinstance(v, dict)]


def download_file(url: str, dest: Path, retries: int = 6, timeout: float = 60.0) -> tuple[bool, str]:
    """Download ``url`` to ``dest`` (skipped when it already exists). Returns (ok, message)."""
    if dest.exists() and dest.stat().st_size > 0:
        return True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    last = "unknown error"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as response:
                tmp.write_bytes(response.read())
            tmp.replace(dest)
            return True, "ok"
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in RETRY_STATUS:
                break
            retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
            time.sleep(max(float(retry_after) if retry_after.isdigit() else 0.0, 2.0 * 2**attempt))
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = type(exc).__name__
        time.sleep(2**attempt)
    tmp.unlink(missing_ok=True)
    return False, last
