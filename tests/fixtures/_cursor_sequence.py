"""Shared deterministic event sequence and SSE parsing for cursor tests.

The sequence is a fixed, ordered chat stream that includes plain text deltas
and a tool-use block, so resume tests can assert the client-visible order
and prove text/tool events are never applied twice.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, NamedTuple

from private_gpt.events.event_serializer import StreamingEventHandler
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

if TYPE_CHECKING:
    from pydantic import BaseModel

#: Exact client-visible event-type order of :func:`build_fixed_chat_events`.
FIXED_CHAT_TYPES: list[str] = [
    "message_start",
    "content_block_start",  # text block
    "content_block_delta",  # "Hel"
    "content_block_delta",  # "lo "
    "content_block_delta",  # "world"
    "content_block_stop",  # text block
    "content_block_start",  # tool_use block
    "content_block_delta",  # input_json_delta
    "content_block_stop",  # tool_use block
    "message_delta",
    "message_stop",
]

FIXED_TEXT = "Hello world"
FIXED_TOOL_NAME = "echo"
FIXED_TOOL_ID = "tool_fixed_1"


class SSEFrameRecord(NamedTuple):
    cursor_id: str | None
    event_type: str | None
    data: dict[str, Any]


def build_fixed_chat_events() -> list[BaseModel]:
    """Build the canonical fixed event sequence (fresh model instances)."""
    events: list[BaseModel] = [RawMessageStartEvent.from_defaults()]

    events.append(
        RawContentBlockStartEvent(
            block_id="block_text", content_block=TextBlock(text="")
        )
    )
    for piece in ("Hel", "lo ", "world"):
        events.append(
            RawContentBlockDeltaEvent(
                block_id="block_text", delta=TextDelta(text=piece)
            )
        )
    events.append(RawContentBlockStopEvent(block_id="block_text"))

    events.append(
        RawContentBlockStartEvent(
            block_id="block_tool",
            content_block={
                "type": "tool_use",
                "id": FIXED_TOOL_ID,
                "name": FIXED_TOOL_NAME,
                "input": {"directory": "/tmp"},
            },
        )
    )
    events.append(
        RawContentBlockDeltaEvent(
            block_id="block_tool",
            delta={"type": "input_json_delta", "partial_json": '{"directory":"/tmp"}'},
        )
    )
    events.append(RawContentBlockStopEvent(block_id="block_tool"))

    events.append(
        RawMessageDeltaEvent.model_validate(
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}
        )
    )
    events.append(RawMessageStopEvent.from_defaults())

    assert [event.type for event in events] == FIXED_CHAT_TYPES
    return events


def serialize_fixed_sequence(
    handler: StreamingEventHandler | None = None,
) -> list[str]:
    """Serialize the fixed sequence to stored JSON strings."""
    handler = handler or StreamingEventHandler()
    return [handler.serialize(event) for event in build_fixed_chat_events()]


def parse_sse_block(block: str) -> SSEFrameRecord | None:
    cursor_id: str | None = None
    event_type: str | None = None
    data_lines: list[str] = []
    for line in block.split("\n"):
        if line.startswith("id:"):
            cursor_id = line[3:].lstrip(" ")
        elif line.startswith("event:"):
            event_type = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if not data_lines:
        return None
    data = json.loads("\n".join(data_lines))
    return SSEFrameRecord(cursor_id=cursor_id, event_type=event_type, data=data)


def parse_sse_frames(text: str) -> list[SSEFrameRecord]:
    """Parse a complete ``text/event-stream`` body into frame records."""
    frames: list[SSEFrameRecord] = []
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block.strip():
            continue
        frame = parse_sse_block(block)
        if frame is not None:
            frames.append(frame)
    return frames


class SSEBuffer:
    """Incremental SSE parser for streamed ``aiter_text`` chunks."""

    def __init__(self) -> None:
        self._buffer = ""
        self.frames: list[SSEFrameRecord] = []

    def feed(self, chunk: str) -> list[SSEFrameRecord]:
        self._buffer += chunk
        while "\n\n" in self._buffer:
            block, self._buffer = self._buffer.split("\n\n", 1)
            frame = parse_sse_block(block)
            if frame is not None:
                self.frames.append(frame)
        return self.frames

    def feed_remaining(self) -> list[SSEFrameRecord]:
        """Parse any trailing complete-ish block at end of stream."""
        if self._buffer.strip():
            frame = parse_sse_block(self._buffer)
            if frame is not None:
                self.frames.append(frame)
            self._buffer = ""
        return self.frames
