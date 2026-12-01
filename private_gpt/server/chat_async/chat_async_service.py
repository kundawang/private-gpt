from collections.abc import AsyncGenerator
from typing import cast
from uuid import uuid4

from injector import inject, singleton

from private_gpt.components.chat.models.chat_config_models import ChatRequest
from private_gpt.components.streaming.providers.models import StreamMetadata
from private_gpt.components.streaming.stream.stream_manager import StreamManager
from private_gpt.events.event_serializer import StreamingEventHandler
from private_gpt.events.interceptors.ping_event_interceptor import (
    PingEventInterceptor,
)
from private_gpt.events.models import Event
from private_gpt.events.utils import SSEFrame
from private_gpt.observability.tracing import link_current_span, trace_reference
from private_gpt.server.chat.chat_facade import ChatFacadeService


@singleton
class ChatAsyncService:
    @inject
    def __init__(
        self,
        stream_manager: StreamManager,
        chat_facade: ChatFacadeService,
    ):
        self.stream_manager = stream_manager
        self._chat_facade = chat_facade

    async def initiate_chat_stream(
        self, request: ChatRequest, message_id: str | None = None
    ) -> str:
        """Initiate a chat completion stream."""
        message_id = message_id or str(uuid4())
        if message_id and await self.stream_manager.stream_exists(message_id):
            raise ValueError("Stream with this message_id already exists")

        request = request.model_copy(
            update={
                "context": request.context.model_copy(
                    update={"correlation_id": message_id}
                )
            }
        )
        event_generator = await self._chat_facade.create_chat_event_generator(
            request=request
        )
        return await self.stream_manager.create_and_start_stream(
            event_handler=StreamingEventHandler(),
            stream_type="chat_completion",
            event_generator=event_generator,
            correlation_id=message_id,
            metadata={
                "message_count": len(request.messages),
                "thinking_enabled": request.thinking.enabled,
                **trace_reference(),
            },
        )

    async def get_stream_events(
        self, message_id: str
    ) -> AsyncGenerator[Event, None] | None:
        """Get Events stream for a chat completion."""
        metadata = await self.stream_manager.get_stream_metadata(message_id)
        if metadata is None:
            return None
        link_current_span(metadata.metadata, message_id=message_id)

        event_generator = self.stream_manager.stream_events(
            event_handler=StreamingEventHandler(), correlation_id=message_id
        )
        return await PingEventInterceptor().intercept(event_generator)

    async def get_resumable_stream(
        self,
        message_id: str,
        last_event_id: str | None = None,
    ) -> AsyncGenerator[SSEFrame | Event, None] | None:
        """Get a cursor-aware SSE frame stream for a chat completion.

        Validates ``last_event_id`` (the ``Last-Event-ID`` header or
        ``last_event_id`` query parameter) before any SSE byte is produced:

        * absent/``0`` → replay the whole log from the start and continue live;
        * a valid cursor for this stream → replay only events after it;
        * unknown/expired/foreign cursors raise a
          :class:`~private_gpt.components.streaming.providers.cursor.CursorError`
          subclass (the router maps it to an HTTP 4xx) — the background model
          task is never restarted and tools are never re-executed.

        Returns ``None`` when the message/stream does not exist (HTTP 404).
        """
        metadata = await self.stream_manager.get_stream_metadata(message_id)
        if metadata is None:
            return None
        link_current_span(metadata.metadata, message_id=message_id)

        # Raises CursorError subclasses for unacceptable cursors.
        start_last_id = await self.stream_manager.resolve_resume_cursor(
            message_id, last_event_id
        )

        tagged_generator = self.stream_manager.stream_tagged_events(
            event_handler=StreamingEventHandler(),
            correlation_id=message_id,
            last_id=start_last_id,
        )

        async def frame_generator() -> AsyncGenerator[SSEFrame, None]:
            async for tagged_event in tagged_generator:
                # StreamingEventHandler.deserialize returns the discriminated
                # Event union; the Protocol types it as BaseModel.
                yield SSEFrame(
                    cursor_id=tagged_event.cursor_id,
                    event=cast(Event, tagged_event.event),
                )

        # Keep the same idle keepalive behaviour as the legacy path; the
        # interceptor passes SSEFrame items through and injects PingEvents.
        return await PingEventInterceptor().intercept(frame_generator())

    async def cancel_stream(self, message_id: str) -> bool | None:
        """Cancel an active chat stream."""
        return await self.stream_manager.cancel_stream(message_id)

    async def clean_up_stream(self, message_id: str) -> None:
        """Cleanup resources associated with a stream."""
        await self.stream_manager.clean_up_stream(message_id)

    async def get_stream_metadata(self, message_id: str) -> StreamMetadata | None:
        """Get stream status and metadata."""
        metadata = await self.stream_manager.get_stream_metadata(message_id)
        if metadata is not None:
            link_current_span(metadata.metadata, message_id=message_id)
        return metadata
