"""
reconstruct/multiset_submit.py -- provider-abstracted MultiSet ingestion.

MULTISET_INGEST_MODE:
  manual (default) -- store the artifact under RECONSTRUCT_ARTIFACT_ROOT and
                      return a download URL in the job result so an operator
                      uploads it through MultiSet's portal / CLI. map_code and
                      object_anchor_id stay null; the app records the row and
                      the operator fills the ids in once MultiSet has processed
                      the upload.
  api              -- ***STUB*** (clearly marked). Sketches upload +
                      processing-status polling against MultiSet's ingestion
                      endpoint. It is NOT wired to a confirmed API contract:
                      until credentials + docs are in hand it returns a
                      structured `pending_api` result and never raises on the
                      job path. Fill in `_api_upload` / `_api_poll` then.

The worker never talks to Supabase; the app owns persistence.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from typing import Any, Dict, Optional

from . import config

log = logging.getLogger("safelens-vision-worker.reconstruct.multiset")


def artifact_url_for(filename: str) -> str:
    base = config.artifact_base_url()
    rel = f"/capture/artifacts/{filename}"
    return f"{base}{rel}" if base else rel


def store_artifact(src_path: str, filename: str) -> Dict[str, Any]:
    """Copy an artifact into the served artifact root; returns {path, url, bytes}."""
    root = config.artifact_root()
    os.makedirs(root, exist_ok=True)
    dst = os.path.join(root, filename)
    if os.path.abspath(src_path) != os.path.abspath(dst):
        shutil.copyfile(src_path, dst)
    return {"path": dst, "url": artifact_url_for(filename), "bytes": os.path.getsize(dst)}


def submit(scan_type: str, artifact_path: str, filename: str, *,
           metric: bool, mode: Optional[str] = None) -> Dict[str, Any]:
    """Provider-abstracted submission. Never raises; always returns
    {provider_mode, artifact_url, map_code, object_anchor_id, submission}."""
    mode = mode or config.multiset_mode()
    stored = store_artifact(artifact_path, filename)
    out: Dict[str, Any] = {
        "provider_mode": mode, "artifact_url": stored["url"],
        "artifact_bytes": stored["bytes"],
        "map_code": None, "object_anchor_id": None,
        "submission": {"status": "manual_pending",
                       "note": "Upload the artifact via MultiSet's portal/CLI; "
                               "record the returned map_code / anchor id in scan_sessions."},
    }
    if mode == "api":
        out["submission"] = _api_submit(scan_type, stored["path"], metric=metric)
        out["map_code"] = out["submission"].get("map_code")
        out["object_anchor_id"] = out["submission"].get("object_anchor_id")
    return out


# -- API mode: ***STUB*** ------------------------------------------------------
#
# What is known about MultiSet's flow: maps ("VPS") and object anchors are
# created through their ingestion service, processed asynchronously, and then
# addressed by a map_code / anchor id which the app's MultiSet VPS provider
# localises against. The exact endpoints, auth handshake and payload shape
# must be confirmed against their docs before this is switched on.
#
# When wiring it up: use `requests` (already a worker dependency), a bounded
# timeout, and keep credentials in MULTISET_CLIENT_ID / MULTISET_CLIENT_SECRET
# (never baked into the image).

API_TIMEOUT_S = 60
API_POLL_INTERVAL_S = 15
API_POLL_MAX_S = 20 * 60


def _api_submit(scan_type: str, artifact_path: str, *, metric: bool) -> Dict[str, Any]:
    if not metric:
        return {"status": "refused", "reason": "unscaled artifact never submitted to MultiSet"}
    if not (config.multiset_client_id() and config.multiset_client_secret()):
        return {"status": "pending_api", "reason": "MULTISET_CLIENT_ID/SECRET not configured"}
    try:
        upload = _api_upload(scan_type, artifact_path)
        if upload.get("status") != "uploaded":
            return upload
        return _api_poll(scan_type, upload["ingest_id"])
    except NotImplementedError as exc:
        return {"status": "pending_api", "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- never break the job path
        log.warning("multiset api submit failed: %s", exc)
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}


def _api_upload(scan_type: str, artifact_path: str) -> Dict[str, Any]:
    """STUB. Intended shape:
        POST {MULTISET_API_BASE}/{maps|objects}/ingest  (multipart: file, meta)
        -> {ingest_id}
    """
    raise NotImplementedError("MultiSet ingestion API upload not yet confirmed")


def _api_poll(scan_type: str, ingest_id: str) -> Dict[str, Any]:
    """STUB. Intended shape:
        GET {MULTISET_API_BASE}/{maps|objects}/ingest/{ingest_id}
        -> {status: processing|ready|failed, map_code? | object_anchor_id?}
    Poll every API_POLL_INTERVAL_S up to API_POLL_MAX_S."""
    deadline = time.monotonic() + API_POLL_MAX_S  # noqa: F841 -- kept for the real impl
    raise NotImplementedError("MultiSet ingestion API status polling not yet confirmed")
