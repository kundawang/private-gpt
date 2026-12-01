"""Resumable cursor parity for the in-memory and Redis stream providers.

These tests pin the contract that the ``/v1/messages/async/{id}/stream``
resume feature relies on:

* every stored event has a stable broker id and the SSE cursor codec binds
  that id to the owning ``message_id``;
* resuming after a cursor returns exactly the suffix and then the live log;
* unknown / malformed / expired (trimmed) / foreign-session cursors raise the
  documented ``CursorError`` subclasses instead of replaying from ``0``;
* the tagged reader yields the same stable cursor sequence through both
  brokers, and concurrent sessions stay isolated.

The Redis parametrisation runs against ``fakeredis`` (with the Lua engine)
and, when available, a real Redis reached via ``PGPT_TEST_REDIS_URL``
(defaults to ``redis://127.0.0.1:6390/15``).  Missing backends skip rather
than fail so the module is collectable in minimal environments.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from types import SimpleNamespace
from typing import Any

import pytest

from private_gpt.components.streaming.providers.cursor import (
    CursorExpiredError,
    CursorUnknownError,
    CursorWrongSessionError,
    decode_cursor,
    encode_cursor,
    parse_wire_cursor,
)
from private_gpt.components.streaming.providers.in_memory_stream_service import (
    InMemoryStreamService,
)
from private_gpt.components.streaming.providers.models import StreamStatus
from private_gpt.components.streaming.stream.stream_reader import StreamReader
from tests.fixtures._cursor_sequence import FIXED_CHAT_TYPES, build_fixed_chat_events

pytestmark = pytest.mark.anyio

BACKENDS = ["memory", "redis-fake", "redis-real"]

#: Fixed raw payload sequence used for broker-level ordering checks.
FIXED_PAYLOADS = [f'{{"seq":{i:02d},"marker":"fixed"}}' for i in range(1, 13)]


def _make_redis_service(client: Any, maxlen: int) -> Any:
    from private_gpt.components.streaming.providers.redis_stream_service import (
        RedisStreamConfig,
        RedisStreamService,
    )

    config = RedisStreamConfig(
        redis_url="redis://cursor-test/15",
        stream_prefix="cursor-test-stream",
        status_prefix="cursor-test-status",
        expiry_seconds=3600,
        max_stream_length=maxlen,
        minimum_connections=None,
    )
    return RedisStreamService(config=config, redis_client=client)


async def _build_backend(backend: str, maxlen: int) -> tuple[Any, Any]:
    if backend == "memory":
        return InMemoryStreamService(max_stream_length=maxlen), None

    if backend == "redis-fake":
        fakeredis_aioredis = pytest.importorskip("fakeredis.aioredis")
        client = fakeredis_aioredis.FakeRedis(decode_responses=True)
        # create_stream uses a Lua EVAL; skip the Redis case when the
        # fakeredis Lua runtime (lupa) is not installed.
        try:
            await client.eval("return 1", 0)
        except Exception:  # pragma: no cover - environment dependent
            await client.aclose()
            pytest.skip("fakeredis Lua support (lupa) is unavailable")
        return _make_redis_service(client, maxlen), client

    if backend == "redis-real":
        import redis.asyncio as aioredis

        url = os.environ.get("PGPT_TEST_REDIS_URL", "redis://127.0.0.1:6390/15")
        client = aioredis.Redis.from_url(
            url, decode_responses=True, socket_connect_timeout=1
        )
        try:
            await client.ping()
        except Exception:
            await client.aclose()
            pytest.skip(f"no real Redis reachable at {url}")
        await client.flushdb()
        return _make_redis_service(client, maxlen), client

    raise AssertionError(f"unknown backend {backend!r}")


async def _teardown(backend: str, service: Any, client: Any) -> None:
    with contextlib.suppress(Exception):
        await service.close()
    if client is not None:
        if backend == "redis-real":
            with contextlib.suppress(Exception):
                await client.flushdb()
        with contextlib.suppress(Exception):
            await client.aclose()


async def _push_fixed(service: Any, cid: str, payloads: list[str]) -> list[str]:
    ids: list[str] = []
    for payload in payloads:
        ids.append(await service.push_event(cid, payload))
    return ids


async def _drain_tagged(
    reader: StreamReader, handler: Any, cid: str, last_id: str = "0"
):
    gen = await reader.stream_tagged_events(
        event_handler=handler,
        correlation_id=cid,
        last_id=last_id,
        block_ms=100,
    )
    return [tagged async for tagged in gen]


def test_cursor_codec_is_session_bound_and_opaque() -> None:
    token = encode_cursor("session-a", "1732000000000-7")
    assert token.startswith("pgpt-cursor-v1.")
    owner, native_id = decode_cursor(token)
    assert owner == "session-a"
    assert native_id == "1732000000000-7"

    # HTTP-supplied values resolve to the native cursor.
    assert parse_wire_cursor(None, "session-a") == "0"
    assert parse_wire_cursor("", "session-a") == "0"
    assert parse_wire_cursor("0", "session-a") == "0"
    assert parse_wire_cursor(token, "session-a") == "1732000000000-7"
    # Bare native ids pass through for provider-side validation.
    assert parse_wire_cursor("1732000000000-7", "session-a") == "1732000000000-7"

    # A token minted for another session is rejected at the codec boundary.
    foreign = encode_cursor("session-b", "1732000000000-7")
    with pytest.raises(CursorWrongSessionError) as exc_info:
        parse_wire_cursor(foreign, "session-a")
    assert exc_info.value.code == "cursor_wrong_session"
    assert exc_info.value.status_code == 403

    # Tampered / malformed ENCODED tokens are unknown cursors, never
    # silently treated as "from start".
    with pytest.raises(CursorUnknownError):
        parse_wire_cursor("pgpt-cursor-v1.not-base64!", "session-a")
    # A well-formed envelope whose payload is not a cursor also fails.
    import base64

    bad_payload = base64.urlsafe_b64encode(b'{"unexpected": true}').decode().rstrip("=")
    with pytest.raises(CursorUnknownError):
        parse_wire_cursor(f"pgpt-cursor-v1.{bad_payload}", "session-a")

    # A value without the cursor scheme is accepted as a bare provider-native
    # id and deferred to the broker's existence/retention validation.
    assert parse_wire_cursor("totally-not-a-cursor-token", "session-a") == (
        "totally-not-a-cursor-token"
    )


@pytest.mark.parametrize("backend", BACKENDS)
async def test_fixed_sequence_replay_and_resume_suffix(backend: str) -> None:
    service, client = await _build_backend(backend, maxlen=100_000)
    try:
        cid = "session-fixed"
        await service.create_stream("chat_completion", correlation_id=cid)
        ids = await _push_fixed(service, cid, FIXED_PAYLOADS)

        # Full first subscription sees the exact fixed order with stable ids.
        records, next_id = await service.read_event_records(cid, "0")
        assert [record.data for record in records] == FIXED_PAYLOADS
        assert [record.event_id for record in records] == ids
        assert next_id == ids[-1]

        # Resume after several checkpoints: exclusive suffix, no overlap.
        for checkpoint in (0, 3, 8, len(ids) - 1):
            cursor_wire = encode_cursor(cid, ids[checkpoint])
            native = parse_wire_cursor(cursor_wire, cid)
            validated = await service.resolve_resume_id(cid, native)
            assert validated == ids[checkpoint]

            prefix, _ = await service.read_event_records(cid, "0", count=checkpoint + 1)
            suffix, suffix_next = await service.read_event_records(cid, validated)
            assert [r.data for r in prefix] == FIXED_PAYLOADS[: checkpoint + 1]
            assert [r.data for r in suffix] == FIXED_PAYLOADS[checkpoint + 1 :]
            assert suffix_next == ids[-1] if suffix else validated

            # The wire cursor sequence reconstructed from prefix+suffix is the
            # stable per-event sequence for this session.
            wire_prefix = [encode_cursor(cid, r.event_id) for r in prefix]
            wire_suffix = [encode_cursor(cid, r.event_id) for r in suffix]
            assert wire_prefix + wire_suffix == [
                encode_cursor(cid, event_id) for event_id in ids
            ]
    finally:
        await _teardown(backend, service, client)


@pytest.mark.parametrize("backend", BACKENDS)
async def test_unknown_and_malformed_cursors_are_rejected(backend: str) -> None:
    service, client = await _build_backend(backend, maxlen=100_000)
    try:
        cid = "session-errors"
        await service.create_stream("chat_completion", correlation_id=cid)
        ids = await _push_fixed(service, cid, FIXED_PAYLOADS[:3])

        for bad in ("9999999999999-99", "not-a-stream-id", "123", ""):
            if bad == "":
                continue  # empty is the valid "from start" sentinel
            with pytest.raises(CursorUnknownError) as exc_info:
                await service.resolve_resume_id(cid, bad)
            assert exc_info.value.code == "cursor_unknown"

        # A valid cursor still resolves after the rejected attempts.
        assert await service.resolve_resume_id(cid, ids[1]) == ids[1]
    finally:
        await _teardown(backend, service, client)


@pytest.mark.parametrize("backend", BACKENDS)
async def test_expired_cursor_after_retention_trim_is_rejected(backend: str) -> None:
    maxlen = 4
    service, client = await _build_backend(backend, maxlen=maxlen)
    try:
        cid = "session-retention"
        await service.create_stream("chat_completion", correlation_id=cid)
        ids = await _push_fixed(service, cid, FIXED_PAYLOADS)

        retained, _ = await service.read_event_records(cid, "0")
        assert len(retained) == maxlen
        assert [r.event_id for r in retained] == ids[-maxlen:]
        assert [r.data for r in retained] == FIXED_PAYLOADS[-maxlen:]

        # Every trimmed cursor is reported as expired (not replayed from 0).
        for trimmed_id in ids[:-maxlen]:
            with pytest.raises(CursorExpiredError) as exc_info:
                await service.resolve_resume_id(cid, trimmed_id)
            assert exc_info.value.code == "cursor_expired"
            assert exc_info.value.status_code == 410

        # The oldest retained cursor is still resumable with its suffix.
        oldest_retained = ids[-maxlen]
        assert await service.resolve_resume_id(cid, oldest_retained) == oldest_retained
        suffix, _ = await service.read_event_records(cid, oldest_retained)
        assert [r.data for r in suffix] == FIXED_PAYLOADS[-maxlen + 1 :]
    finally:
        await _teardown(backend, service, client)


@pytest.mark.parametrize("backend", BACKENDS)
async def test_tagged_reader_yields_stable_cursors_and_exact_suffix(
    backend: str,
) -> None:
    from private_gpt.events.event_serializer import StreamingEventHandler

    service, client = await _build_backend(backend, maxlen=100_000)
    try:
        cid = "session-tagged"
        await service.create_stream("chat_completion", correlation_id=cid)
        handler = StreamingEventHandler()
        events = build_fixed_chat_events()
        native_ids: list[str] = []
        for event in events:
            native_ids.append(await service.push_event(cid, handler.serialize(event)))
        await service.update_stream_status(cid, StreamStatus.COMPLETED)

        reader = StreamReader(SimpleNamespace(stream=service))

        # Full subscription: every visible event carries a stable wire cursor
        # that decodes to this session and the broker's native id.
        full = await _drain_tagged(reader, handler, cid)
        assert [tagged.event.type for tagged in full] == FIXED_CHAT_TYPES
        assert len(full) == len(FIXED_CHAT_TYPES)
        wire_ids = [tagged.cursor_id for tagged in full]
        assert len(set(wire_ids)) == len(wire_ids)
        for tagged, native_id in zip(full, native_ids, strict=True):
            owner, decoded_native = decode_cursor(tagged.cursor_id)
            assert owner == cid
            assert decoded_native == native_id

        # Reconnect after the 4th visible event: only the 7 remaining events.
        checkpoint = 3
        last_wire = wire_ids[checkpoint]
        native = await service.resolve_resume_id(cid, parse_wire_cursor(last_wire, cid))
        suffix = await _drain_tagged(reader, handler, cid, last_id=native)
        assert [tagged.event.type for tagged in suffix] == FIXED_CHAT_TYPES[
            checkpoint + 1 :
        ]
        suffix_wire = [tagged.cursor_id for tagged in suffix]
        assert suffix_wire == wire_ids[checkpoint + 1 :]

        # Partition concatenation is exactly the fixed sequence, once.
        prefix_types = [tagged.event.type for tagged in full[: checkpoint + 1]]
        suffix_types = [tagged.event.type for tagged in suffix]
        assert prefix_types + suffix_types == FIXED_CHAT_TYPES

        # Resuming after the final event yields no duplicate terminal event.
        tail_native = await service.resolve_resume_id(cid, native_ids[-1])
        tail = await _drain_tagged(reader, handler, cid, last_id=tail_native)
        assert tail == []
    finally:
        await _teardown(backend, service, client)


@pytest.mark.parametrize("backend", BACKENDS)
async def test_concurrent_sessions_and_concurrent_readers_are_isolated(
    backend: str,
) -> None:
    from private_gpt.events.event_serializer import StreamingEventHandler

    service, client = await _build_backend(backend, maxlen=100_000)
    try:
        handler = StreamingEventHandler()
        reader = StreamReader(SimpleNamespace(stream=service))

        # Two distinct sessions with raw marker payloads.
        await service.create_stream("chat_completion", correlation_id="session-A")
        await service.create_stream("chat_completion", correlation_id="session-B")
        ids_b = await _push_fixed(service, "session-B", [f"B-{i}" for i in range(4)])
        await _push_fixed(service, "session-A", [f"A-{i}" for i in range(6)])

        records_a, records_b = await asyncio.gather(
            service.read_event_records("session-A", "0"),
            service.read_event_records("session-B", "0"),
        )
        assert [r.data for r in records_a[0]] == [f"A-{i}" for i in range(6)]
        assert [r.data for r in records_b[0]] == [f"B-{i}" for i in range(4)]

        # A cursor minted for B is rejected when resuming A.
        foreign_token = encode_cursor("session-B", ids_b[0])
        with pytest.raises(CursorWrongSessionError):
            parse_wire_cursor(foreign_token, "session-A")

        # A third session carries the fixed chat sequence; two concurrent
        # tagged readers on the SAME stream each receive the complete,
        # identically-cursored sequence (independent fan-out, no shared
        # read position).
        cid = "session-fanout"
        await service.create_stream("chat_completion", correlation_id=cid)
        for event in build_fixed_chat_events():
            await service.push_event(cid, handler.serialize(event))
        await service.update_stream_status(cid, StreamStatus.COMPLETED)

        batch_a, batch_b = await asyncio.gather(
            _drain_tagged(reader, handler, cid),
            _drain_tagged(reader, handler, cid),
        )
        expected_types = FIXED_CHAT_TYPES
        assert [tagged.event.type for tagged in batch_a] == expected_types
        assert [tagged.event.type for tagged in batch_b] == expected_types
        assert [t.cursor_id for t in batch_a] == [t.cursor_id for t in batch_b]
    finally:
        await _teardown(backend, service, client)
