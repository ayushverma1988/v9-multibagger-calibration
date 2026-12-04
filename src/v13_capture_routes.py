"""Reviewed public routes for V13 capture, with unchanged original-source identity."""
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import urlsplit, urlunsplit
from zipfile import BadZipFile
import hashlib
import re

EXCHANGE_MIRRORS = {
    "www.nseindia.com": ("www.nseindia.in", "betanseapi.nseindia.com"),
    "nsearchives.nseindia.com": ("nsearchives.nseindia.in",),
}
DATASET = "https://huggingface.co/datasets/tejhq/indian-markets/resolve/"
TREE_MIRROR = "https://data.tejhq.dev/"


def permitted_routes(original):
    parts = urlsplit(original)
    if parts.scheme == "https" and not parts.fragment:
        if parts.netloc in EXCHANGE_MIRRORS:
            return (original, *(urlunsplit(parts._replace(netloc=host))
                                for host in EXCHANGE_MIRRORS[parts.netloc]))
        if original.startswith(DATASET):
            suffix = original[len(DATASET):]
            match = re.fullmatch(r"[0-9a-f]{40}/(prices_adjusted/nse_[0-9]{4}\.parquet)\?download=true", suffix)
            if match:
                return (original, TREE_MIRROR + match[1])
    return (original,)


def valid_transport(receipt, canonical):
    return (receipt.get("source_url") == canonical
            and receipt.get("retrieved_url", canonical) in permitted_routes(canonical))


def publisher_validator(meta):
    oid = str((meta.get("lfs") or {}).get("oid", ""))
    size = meta.get("size")
    if not re.fullmatch(r"[0-9a-f]{64}", oid) or not isinstance(size, int) or size <= 0:
        raise ValueError("Missing immutable publisher hash or length")

    def check(raw):
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != oid:
            raise ValueError("Bytes differ from the immutable publisher hash or length")
    return check


def fetch_routes(stage, url, limit, fetch, *, validate, attempts=None,
                 clock=lambda: datetime.now(timezone.utc), deadline=None):
    """Return validated bytes, actual transport and time at end of transfer."""
    for route in permitted_routes(url):
        if deadline is not None and clock() > deadline:
            raise ValueError(stage + ": cutoff reached")
        try:
            raw = fetch(route, limit)
            seen = clock()
            if deadline is not None and seen > deadline:
                raise ValueError(stage + ": transfer finished after cutoff")
            validate(raw)
            return raw, route, seen
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            if attempts is not None:
                attempts.append({"stage": stage, "url": route, "observed_utc": clock().isoformat(),
                                 "error": type(exc).__name__, "http_status": exc.code if isinstance(exc, HTTPError) else None,
                                 "reason": (str(exc)[:160] if not isinstance(exc, OSError) else None)})
            last = exc
    detail = f"HTTP {last.code}" if isinstance(last, HTTPError) else type(last).__name__
    raise ValueError(f"{stage}: no approved route produced usable bytes ({detail})") from last
