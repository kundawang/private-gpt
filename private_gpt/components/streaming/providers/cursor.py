"""Resumable SSE cursor codec and shared cursor validation helpers.

The async chat stream exposes an append-only event log (an in-memory list or
a Redis Stream).  Every stored event has a stable, provider-native id
(``<milliseconds>-<sequence>`` in both implementations).  The SSE layer
publishes an opaque *wire cursor* for each event so that a reconnecting
client can send it back as ``Last-Event-ID`` and resume strictly after the
last event it already observed.

The wire cursor binds the owning ``message_id`` (the stream correlation
id) to the provider event id.  This makes a cursor minted for one
conversation reject explicitly when presented to another stream, instead of
silently resuming at a colliding native id.

Cursor resolution rules (shared by the memory and Redis providers so the
two brokers behave identically):

* ``None`` / empty / ``"0"`` — start of the log (legacy behaviour).
* A well-formed wire token — decode, verify session ownership, then validate
  the native id against the retained log.
* A bare native id (e.g. a raw Redis stream id) — validate against the log
  directly; callers that want session binding should use the wire token.
* Unknown / malformed cursors raise :class:`CursorUnknownError`.
* Cursors that point before the oldest retained event (evicted by
  ``MAXLEN`` / retention) raise :class:`CursorExpiredError`.
* Cursors owned by another session raise :class:`CursorWrongSessionError`.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any

CURSOR_SCHEME = "pgpt-cursor-v1"
#: Sentinel native id meaning "read from the very beginning".
FROM_START: str = "0"

_STREAM_ID_RE = re.compile(r"^(\d+)-(\d+)$")


class CursorError(ValueError):
    """Base class for unacceptable resume cursors.

    Subclasses carry a stable ``code`` used by the HTTP layer and a
    ``status_code`` hint.  Cursor errors are always raised before the SSE
    response starts, so the client receives a normal JSON error response
    and the model/worker is never touched.
    """

    code: str = "cursor_invalid"
    status_code: int = 400

    def __init__(self, message: str, *, cursor: str | None = None) -> None:
        super().__init__(message)
        self.cursor = cursor

    def to_detail(self, message_id: str) -> dict[str, Any]:
        """Structured error payload for the HTTP error response."""
        return {
            "code": self.code,
            "message": str(self),
            "message_id": message_id,
            "cursor": self.cursor,
        }


class CursorUnknownError(CursorError):
    """The cursor is malformed or names an event absent from the log."""

    code = "cursor_unknown"


class CursorExpiredError(CursorError):
    """The cursor names an event that left the retained window.

    This happens when the stream was trimmed (Redis ``MAXLEN`` or the
    in-memory bounded log) or its retention key expired.  The client must
    start a fresh subscription rather than receive a partial replay.
    """

    code = "cursor_expired"
    status_code = 410


class CursorWrongSessionError(CursorError):
    """The cursor was minted for a different ``message_id``/stream."""

    code = "cursor_wrong_session"
    status_code = 403


@dataclass(frozen=True, order=True)
class StreamId:
    """Orderable provider-native stream id (Redis-style ``<ms>-<seq>``)."""

    millis: int
    sequence: int

    @classmethod
    def parse(cls, value: str) -> StreamId | None:
        """Parse a native stream id; return ``None`` when malformed."""
        match = _STREAM_ID_RE.match(value)
        if match is None:
            return None
        return cls(int(match.group(1)), int(match.group(2)))

    def __str__(self) -> str:
        return f"{self.millis}-{self.sequence}"


def encode_cursor(correlation_id: str, event_id: str) -> str:
    """Build the opaque, session-bound wire cursor for one stored event."""
    payload = json.dumps(
        {"s": correlation_id, "i": event_id, "v": 1},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    return f"{CURSOR_SCHEME}.{token}"


def decode_cursor(token: str) -> tuple[str, str]:
    """Decode a wire cursor into ``(correlation_id, native_event_id)``.

    Raises :class:`CursorUnknownError` for any malformed or tampered token.
    """
    try:
        scheme, encoded = token.split(".", 1)
        if scheme != CURSOR_SCHEME or not encoded:
            raise ValueError("unsupported cursor scheme")
        padding = "=" * (-len(encoded) % 4)
        raw = base64.urlsafe_b64decode(encoded + padding)
        data = json.loads(raw.decode("utf-8"))
        correlation_id = data["s"]
        event_id = data["i"]
        if not isinstance(correlation_id, str) or not correlation_id:
            raise ValueError("missing session")
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("missing event id")
        return correlation_id, event_id
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise CursorUnknownError(
            f"Malformed resume cursor: {token!r}", cursor=token
        ) from exc


def parse_wire_cursor(wire: str | None, message_id: str) -> str:
    """Convert an HTTP-supplied cursor to the provider-native start id.

    ``wire`` comes from the ``Last-Event-ID`` header or the
    ``last_event_id`` query parameter.  Returns :data:`FROM_START` for an
    absent/empty/``"0"`` value.  Encoded cursors are checked for session
    ownership; bare native ids are passed through for provider-side
    existence/retention validation.
    """
    if wire is None:
        return FROM_START
    wire = wire.strip()
    if not wire or wire == FROM_START:
        return FROM_START
    if wire.startswith(CURSOR_SCHEME + "."):
        owner, event_id = decode_cursor(wire)
        if owner != message_id:
            raise CursorWrongSessionError(
                f"Cursor belongs to a different stream ({owner!r}); "
                f"it cannot resume stream {message_id!r}.",
                cursor=wire,
            )
        return event_id
    return wire


def classify_missing_cursor(
    cursor_id: str,
    oldest_id: str | None,
) -> CursorError:
    """Classify a native cursor that was not found in the retained log.

    Shared by both providers so the error category is identical regardless
    of broker.  ``oldest_id`` is the oldest event id still retained (or
    ``None`` for an empty/missing log).
    """
    parsed = StreamId.parse(cursor_id)
    oldest = StreamId.parse(oldest_id) if oldest_id else None
    if parsed is not None and oldest is not None and parsed < oldest:
        return CursorExpiredError(
            f"Resume cursor {cursor_id!r} has expired from the stream "
            f"retention window (oldest retained event is {oldest_id!r}); "
            "please start a fresh subscription.",
            cursor=cursor_id,
        )
    return CursorUnknownError(
        f"Unknown resume cursor {cursor_id!r}: no event with that id in this stream.",
        cursor=cursor_id,
    )
