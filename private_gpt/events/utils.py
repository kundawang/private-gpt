from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from typing import Any, NamedTuple

from private_gpt.events.models import (
    ContentBlockType,
    Event,
    FatalError,
    Message,
    StopReasonEnum,
    Usage,
)
from private_gpt.events.sse.sse_formatter import SSEFormatter


class SSEFrame(NamedTuple):
    """One SSE frame: a stable resume cursor (``id:`` value) plus the event.

    ``cursor_id`` is ``None`` only for synthetic frames that have no position
    in the append-only event log (e.g. keepalive pings before the first real
    event); such frames are rendered without an ``id:`` line.
    """

    cursor_id: str | None
    event: Event


def to_message(
    content: list[ContentBlockType] | None,
    exception: BaseException | None = None,
    stop_reason: str | StopReasonEnum | None = None,
    usage: Usage | dict[str, Any] | None = None,
) -> Message | FatalError:
    if isinstance(exception, BaseException):
        return FatalError.from_exception(exception)

    return Message(
        content=content or [],
        stop_reason=str(
            StopReasonEnum(stop_reason)
            if stop_reason and isinstance(stop_reason, str)
            else (stop_reason or StopReasonEnum.END_TURN)
        ),
        usage=usage
        if isinstance(usage, Usage)
        else Usage(**usage)
        if usage
        else Usage(),
    )


async def to_sse_stream(
    event_generator: AsyncGenerator[Event, None],
) -> AsyncIterator[str]:
    async with aclosing(event_generator):
        async for event in event_generator:
            yield SSEFormatter.to_sse_event(event)


async def to_resumable_sse_stream(
    frame_generator: AsyncGenerator[SSEFrame | Event, None],
) -> AsyncIterator[str]:
    """Render a cursor-aware SSE stream.

    Accepted items are either :class:`SSEFrame` (stored chat events carrying
    their stable cursor) or bare :class:`Event` instances produced by the
    ping interceptor.  Synthetic ping events are stamped with the last
    delivered cursor so a reconnect after a keepalive resumes at exactly the
    last real event; a ping before any real event is rendered without an
    ``id:`` line and therefore does not move the client's position.
    """
    last_cursor: str | None = None
    async with aclosing(frame_generator):
        async for item in frame_generator:
            if isinstance(item, SSEFrame):
                if item.cursor_id:
                    last_cursor = item.cursor_id
                yield SSEFormatter.to_sse_frame(item)
            else:
                yield SSEFormatter.to_sse_frame(SSEFrame(last_cursor, item))
