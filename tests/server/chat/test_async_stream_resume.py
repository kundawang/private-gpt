"""HTTP-level verification for resumable async chat SSE cursors.

Covers the contract of ``GET /v1/messages/async/{message_id}/stream``:

* every visible event is framed with a stable, session-bound ``id:`` cursor;
* reconnecting with ``Last-Event-ID`` (header or ``last_event_id`` query)
  replays only the suffix and then the live stream — the client-visible
  sequence is the fixed event sequence exactly once;
* disconnect mid-stream and reconnect works while the producer keeps running;
* unknown / malformed / foreign-session / expired cursors produce explicit
  4xx errors before any SSE bytes, and never restart the model or re-run
  tools;
* concurrent sessions are isolated.

The no-restart guarantee is additionally exercised at the service layer with
a counting fake chat facade.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from private_gpt.components.streaming.providers.cursor import (
    decode_cursor,
    encode_cursor,
)
from private_gpt.components.streaming.providers.in_memory_stream_service import (
    InMemoryStreamService,
)
from private_gpt.components.streaming.providers.models import StreamStatus
from private_gpt.components.streaming.stream.stream_manager import StreamManager
from private_gpt.components.streaming.stream.stream_processor import StreamProcessor
from private_gpt.components.streaming.stream.stream_reader import StreamReader
from private_gpt.components.streaming.stream_component import StreamComponent
from private_gpt.components.streaming.tasks.task_manager import TaskManager
from private_gpt.events.event_serializer import StreamingEventHandler
from private_gpt.events.utils import to_resumable_sse_stream
from private_gpt.server.chat_async.chat_async_service import ChatAsyncService
from private_gpt.settings.settings import Settings
from tests.fixtures._cursor_sequence import (
    FIXED_CHAT_TYPES,
    SSEBuffer,
    build_fixed_chat_events,
    parse_sse_frames,
)

if TYPE_CHECKING:
    from httpx import AsyncClient

    from tests.fixtures.mock_injector import MockInjector

pytestmark = pytest.mark.anyio

STREAM_URL = "/v1/messages/async/{message_id}/stream"


async def _populate_fixed_stream(
    service: InMemoryStreamService,
    message_id: str,
    *,
    events: list[Any] | None = None,
    completed: bool = True,
) -> list[str]:
    """Create a stream and append the fixed sequence; return native ids."""
    await service.create_stream("chat_completion", correlation_id=message_id)
    handler = StreamingEventHandler()
    event_list = events if events is not None else build_fixed_chat_events()
    native_ids: list[str] = []
    for event in event_list:
        native_ids.append(
            await service.push_event(message_id, handler.serialize(event))
        )
    if completed:
        await service.update_stream_status(message_id, StreamStatus.COMPLETED)
    return native_ids


def _wire_ids(message_id: str, native_ids: list[str]) -> list[str]:
    return [encode_cursor(message_id, native_id) for native_id in native_ids]


async def _get_stream(
    client: AsyncClient,
    message_id: str,
    *,
    last_event_id: str | None = None,
    query_cursor: str | None = None,
) -> Any:
    headers = {"Last-Event-ID": last_event_id} if last_event_id is not None else None
    params = {"last_event_id": query_cursor} if query_cursor is not None else None
    return await client.get(
        STREAM_URL.format(message_id=message_id),
        headers=headers,
        params=params,
    )


async def test_stream_frames_carry_stable_session_bound_ids(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    service = injector.get(StreamComponent).stream
    message_id = "http-fixed-ids"
    native_ids = await _populate_fixed_stream(service, message_id)

    response = await _get_stream(async_test_client, message_id)
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    frames = parse_sse_frames(response.text)
    assert [frame.event_type for frame in frames] == FIXED_CHAT_TYPES
    assert len(frames) == len(FIXED_CHAT_TYPES)

    # Every frame carries a non-empty cursor; the raw wire format puts `id:`
    # on its own line and the token is bound to this message_id.
    for frame, native_id in zip(frames, native_ids, strict=True):
        assert frame.cursor_id
        owner, decoded_native = decode_cursor(frame.cursor_id)
        assert owner == message_id
        assert decoded_native == native_id
    assert response.text.count("id: pgpt-cursor-v1.") == len(FIXED_CHAT_TYPES)


async def test_disconnect_reconnect_with_last_event_id_is_exactly_once(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    service = injector.get(StreamComponent).stream
    message_id = "http-reconnect-once"
    native_ids = await _populate_fixed_stream(service, message_id)
    expected_wire = _wire_ids(message_id, native_ids)

    # --- First connection: read the first 4 visible events then disconnect.
    buffer = SSEBuffer()
    async with async_test_client.stream(
        "GET", STREAM_URL.format(message_id=message_id)
    ) as response:
        assert response.status_code == 200
        try:
            async for chunk in response.aiter_text():
                buffer.feed(chunk)
                if len(buffer.frames) >= 4:
                    break
        except asyncio.CancelledError:  # pragma: no cover
            raise

    assert len(buffer.frames) >= 4
    first_four = buffer.frames[:4]
    assert [frame.event_type for frame in first_four] == FIXED_CHAT_TYPES[:4]
    last_seen_cursor = first_four[-1].cursor_id
    assert last_seen_cursor == expected_wire[3]

    # --- Reconnect echoing the last received id: only the suffix is replayed.
    reconnect = await _get_stream(
        async_test_client, message_id, last_event_id=last_seen_cursor
    )
    assert reconnect.status_code == 200
    suffix_frames = parse_sse_frames(reconnect.text)
    assert [frame.event_type for frame in suffix_frames] == FIXED_CHAT_TYPES[4:]
    assert [frame.cursor_id for frame in suffix_frames] == expected_wire[4:]

    # Client-visible order is the fixed sequence exactly once (no duplicates,
    # no gap at the reconnect boundary).
    visible = first_four + suffix_frames
    assert [frame.event_type for frame in visible] == FIXED_CHAT_TYPES
    assert [frame.cursor_id for frame in visible] == expected_wire

    # --- Reconnect from the final cursor yields no duplicate terminal event.
    tail = await _get_stream(
        async_test_client, message_id, last_event_id=expected_wire[-1]
    )
    assert tail.status_code == 200
    assert parse_sse_frames(tail.text) == []


async def test_query_cursor_and_header_precedence(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    service = injector.get(StreamComponent).stream
    message_id = "http-cursor-transport"
    native_ids = await _populate_fixed_stream(service, message_id)
    wire = _wire_ids(message_id, native_ids)

    # Query parameter alone is accepted (EventSource/curl-friendly path).
    by_query = await _get_stream(async_test_client, message_id, query_cursor=wire[6])
    assert by_query.status_code == 200
    assert [f.event_type for f in parse_sse_frames(by_query.text)] == FIXED_CHAT_TYPES[
        7:
    ]

    # Header takes precedence over the query parameter when both are present.
    both = await _get_stream(
        async_test_client,
        message_id,
        last_event_id=wire[2],
        query_cursor=wire[8],
    )
    assert both.status_code == 200
    assert [f.event_type for f in parse_sse_frames(both.text)] == FIXED_CHAT_TYPES[3:]


async def test_unknown_and_foreign_cursors_return_explicit_4xx(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    service = injector.get(StreamComponent).stream
    message_id = "http-cursor-errors"
    native_ids = await _populate_fixed_stream(service, message_id)

    # Malformed / unknown (but in-range) cursors -> 400 with a stable code.
    # An ancient well-formed id is classified as expired (410) and is covered
    # by the dedicated retention test below.
    for bad_cursor in ("not-a-valid-cursor", "9999999999999-99"):
        response = await _get_stream(
            async_test_client, message_id, last_event_id=bad_cursor
        )
        assert response.status_code == 400, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "cursor_unknown"
        assert detail["message_id"] == message_id

    # A cursor belonging to another session -> 403, never a silent replay.
    other_id = "http-other-session"
    other_service = injector.get(StreamComponent).stream
    other_native = await _populate_fixed_stream(other_service, other_id)
    foreign_token = encode_cursor(other_id, other_native[0])
    foreign_response = await _get_stream(
        async_test_client, message_id, last_event_id=foreign_token
    )
    assert foreign_response.status_code == 403
    detail = foreign_response.json()["detail"]
    assert detail["code"] == "cursor_wrong_session"
    assert detail["message_id"] == message_id

    # The original stream is still fully observable after the rejected calls.
    healthy = await _get_stream(async_test_client, message_id)
    assert healthy.status_code == 200
    assert [f.event_type for f in parse_sse_frames(healthy.text)] == FIXED_CHAT_TYPES
    assert native_ids  # populated above


async def test_expired_cursor_after_retention_returns_410(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    # Bind a bounded broker (exact retention) into this test's injector BEFORE
    # any request resolves the StreamManager/StreamComponent singletons.
    bounded = InMemoryStreamService(max_stream_length=4)
    injector.bind_mock(StreamComponent, SimpleNamespace(stream=bounded))

    message_id = "http-expired-cursor"
    native_ids = await _populate_fixed_stream(bounded, message_id)
    assert len(native_ids) == len(FIXED_CHAT_TYPES)

    # The first events were trimmed by MAXLEN-equivalent retention.
    expired_cursor = native_ids[0]
    response = await _get_stream(
        async_test_client, message_id, last_event_id=expired_cursor
    )
    assert response.status_code == 410, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "cursor_expired"

    # The oldest retained cursor still resumes with its suffix.
    oldest_retained = native_ids[-4]
    resumed = await _get_stream(
        async_test_client, message_id, last_event_id=oldest_retained
    )
    assert resumed.status_code == 200
    frames = parse_sse_frames(resumed.text)
    # Cursor at index 7 (the 8th event) -> events 8..10.
    assert [f.event_type for f in frames] == FIXED_CHAT_TYPES[8:]


async def test_live_producer_continues_across_disconnect_and_reconnect(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    service = injector.get(StreamComponent).stream
    message_id = "http-live-reconnect"
    await service.create_stream("chat_completion", correlation_id=message_id)
    handler = StreamingEventHandler()

    async def produce_live() -> None:
        for event in build_fixed_chat_events():
            await service.push_event(message_id, handler.serialize(event))
            await asyncio.sleep(0.02)
        await service.update_stream_status(message_id, StreamStatus.COMPLETED)

    pusher = asyncio.create_task(produce_live())

    # Connect while production is ongoing and disconnect after 4 frames.
    buffer = SSEBuffer()
    async with async_test_client.stream(
        "GET", STREAM_URL.format(message_id=message_id)
    ) as response:
        assert response.status_code == 200
        async for chunk in response.aiter_text():
            buffer.feed(chunk)
            if len(buffer.frames) >= 4:
                break
    last_seen = buffer.frames[3].cursor_id

    # The model/producer run is unaffected by the dropped subscription.
    await asyncio.wait_for(pusher, timeout=10)

    reconnect = await _get_stream(
        async_test_client, message_id, last_event_id=last_seen
    )
    assert reconnect.status_code == 200
    suffix = parse_sse_frames(reconnect.text)
    visible = buffer.frames[:4] + suffix
    assert [f.event_type for f in visible] == FIXED_CHAT_TYPES
    # Every event in the reconnect suffix carries a cursor after the break.
    assert all(frame.cursor_id for frame in suffix)


async def test_concurrent_http_sessions_are_isolated(
    async_test_client: AsyncClient,
    injector: MockInjector,
) -> None:
    service = injector.get(StreamComponent).stream
    id_a = "http-concurrent-A"
    id_b = "http-concurrent-B"
    ids_a = await _populate_fixed_stream(service, id_a)
    ids_b = await _populate_fixed_stream(service, id_b)

    response_a, response_b = await asyncio.gather(
        _get_stream(async_test_client, id_a),
        _get_stream(async_test_client, id_b),
    )
    assert response_a.status_code == 200
    assert response_b.status_code == 200
    frames_a = parse_sse_frames(response_a.text)
    frames_b = parse_sse_frames(response_b.text)
    assert [f.event_type for f in frames_a] == FIXED_CHAT_TYPES
    assert [f.event_type for f in frames_b] == FIXED_CHAT_TYPES
    assert [f.cursor_id for f in frames_a] == _wire_ids(id_a, ids_a)
    assert [f.cursor_id for f in frames_b] == _wire_ids(id_b, ids_b)

    # A cursor from session A is rejected on session B's endpoint.
    cross = await _get_stream(
        async_test_client, id_b, last_event_id=_wire_ids(id_a, ids_a)[2]
    )
    assert cross.status_code == 403
    assert cross.json()["detail"]["code"] == "cursor_wrong_session"


class _CountingChatFacade:
    """Stand-in for ChatFacadeService that counts generator construction and
    simulates exactly one tool execution per producer run."""

    def __init__(self) -> None:
        self.generator_calls = 0
        self.tool_executions = 0

    async def create_chat_event_generator(self, request: Any) -> Any:
        del request
        self.generator_calls += 1

        async def events() -> Any:
            from private_gpt.events.models import (
                RawContentBlockDeltaEvent,
                RawContentBlockStartEvent,
                RawContentBlockStopEvent,
                RawMessageDeltaEvent,
                RawMessageStartEvent,
                RawMessageStopEvent,
            )
            from private_gpt.events.models._content_blocks import TextBlock
            from private_gpt.events.models._deltas import TextDelta

            yield RawMessageStartEvent.from_defaults()
            yield RawContentBlockStartEvent(
                block_id="b", content_block=TextBlock(text="")
            )
            yield RawContentBlockDeltaEvent(block_id="b", delta=TextDelta(text="ok"))
            yield RawContentBlockStopEvent(block_id="b")
            # The tool side effect happens exactly once, inside the single
            # producer generator — never in a SSE read subscription.
            self.tool_executions += 1
            yield RawContentBlockStartEvent(
                block_id="t",
                content_block={
                    "type": "tool_use",
                    "id": "tool_once",
                    "name": "side_effect_tool",
                    "input": {},
                },
            )
            yield RawContentBlockStopEvent(block_id="t")
            yield RawMessageDeltaEvent.model_validate(
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}
            )
            yield RawMessageStopEvent.from_defaults()

        return events()


async def _drain_service_stream(
    service: ChatAsyncService, message_id: str, cursor: str | None = None
) -> list[Any]:
    generator = await service.get_resumable_stream(message_id, cursor)
    chunks: list[str] = []
    async for chunk in to_resumable_sse_stream(generator):
        chunks.append(chunk)
    return parse_sse_frames("".join(chunks))


async def test_resume_never_restarts_model_or_reruns_tools(
    injector: MockInjector,
) -> None:
    from unittest.mock import MagicMock

    settings = injector.get(Settings)
    broker = InMemoryStreamService()
    component = SimpleNamespace(stream=broker)
    task_manager = TaskManager()
    processor = StreamProcessor(component, task_manager)
    reader = StreamReader(component)
    manager = StreamManager(settings, component, processor, reader)
    facade = _CountingChatFacade()
    chat_service = ChatAsyncService(stream_manager=manager, chat_facade=facade)

    # Mirror tests/server/chat/test_chat_async_worker.py's request stub.
    request = MagicMock()
    request.messages = [object()]
    request.thinking.enabled = False
    updated_request = MagicMock()
    updated_request.messages = request.messages
    updated_request.thinking.enabled = False
    request.model_copy.return_value = updated_request

    message_id = await chat_service.initiate_chat_stream(
        request=request, message_id="once-only-resume"
    )
    assert message_id == "once-only-resume"

    # Wait for the single background producer to finish.
    for _ in range(250):
        metadata = await manager.get_stream_metadata(message_id)
        if metadata is not None and metadata.status == StreamStatus.COMPLETED:
            break
        await asyncio.sleep(0.02)
    else:  # pragma: no cover
        raise AssertionError("producer did not complete in time")

    full = await _drain_service_stream(chat_service, message_id)
    assert [f.event_type for f in full] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert all(frame.cursor_id for frame in full)

    # Reconnect twice with cursors — pure reads of the stored log.
    suffix = await _drain_service_stream(chat_service, message_id, full[2].cursor_id)
    assert [f.event_type for f in suffix] == [
        "content_block_stop",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    tail = await _drain_service_stream(chat_service, message_id, full[-1].cursor_id)
    assert tail == []

    # The model event generator was created exactly once and the tool ran once.
    assert facade.generator_calls == 1
    assert facade.tool_executions == 1
    active = task_manager.get_active_tasks()
    assert message_id not in active
