"""URL canonicalization and safety helpers for webpage citations.

Webpage sources reach the chat as clickable citation targets. Only absolute
``http``/``https`` URLs with a usable host are allowed to become clickable
sources; schemes such as ``javascript:``, ``data:`` or ``file:`` and malformed
values are rejected so they can never be rendered as a link (the classic
``javascript:`` XSS vector).

The canonical form is also the identity used for deduplication: the same page
reached through a different casing of the host, a default port or a fragment
is the same citation source.
"""

from __future__ import annotations

import posixpath
from urllib.parse import urlsplit, urlunsplit

SAFE_CITATION_SCHEMES = frozenset({"http", "https"})

_DEFAULT_PORTS = {"http": 80, "https": 443}


def canonicalize_web_url(url: str | None) -> str | None:
    """Return the canonical, safe form of *url*.

    Returns ``None`` when *url* is missing, malformed or uses a scheme that
    is not safe for a clickable citation (anything other than http/https).

    Normalization performed:

    * surrounding whitespace stripped;
    * scheme and host lower-cased;
    * default ports (``:80`` for http, ``:443`` for https) removed;
    * user-info (``user:pass@``) dropped from the authority;
    * dot-segments (``.``/``..``) resolved in the path;
    * the fragment removed (client-side only);
    * an empty path rendered as ``/``.

    The query string is preserved verbatim because query parameters often
    identify the resource (e.g. ``?id=42``).
    """
    if not isinstance(url, str):
        return None

    raw = url.strip()
    if not raw:
        return None

    # Control characters and embedded whitespace are never valid in a URL
    # handed to a link renderer.
    if any(ch.isspace() or ord(ch) < 0x20 for ch in raw):
        return None

    try:
        parts = urlsplit(raw)
    except ValueError:
        return None

    scheme = (parts.scheme or "").lower()
    if scheme not in SAFE_CITATION_SCHEMES:
        return None

    try:
        hostname = parts.hostname
    except ValueError:
        return None
    if not hostname:
        return None

    try:
        port = parts.port
    except ValueError:
        # Non-numeric or out-of-range port.
        return None

    host = hostname.lower()

    # Rebuild the authority without user-info and with a normalized port.
    if ":" in host:  # IPv6 literal, e.g. ``[::1]``
        netloc = f"[{host}]"
        if port is not None and port != _DEFAULT_PORTS[scheme]:
            netloc = f"{netloc}:{port}"
    else:
        netloc = host
        if port is not None and port != _DEFAULT_PORTS[scheme]:
            netloc = f"{host}:{port}"

    path = parts.path or "/"
    if not path.startswith("/"):
        path = f"/{path}"
    normalized_path = posixpath.normpath(path)
    if not normalized_path or normalized_path == ".":
        normalized_path = "/"

    # Fragments are not sent to servers and do not identify the page itself.
    return urlunsplit((scheme, netloc, normalized_path, parts.query, ""))


def is_safe_clickable_url(url: str | None) -> bool:
    """Return ``True`` when *url* can safely be used as a clickable source."""
    return canonicalize_web_url(url) is not None
