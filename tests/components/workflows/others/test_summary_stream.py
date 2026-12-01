"""Tests for the consumable asynchronous summary stream.

A scripted, recorded LLM emits multi-chunk model responses. The tests verify:

* fragment ordering and final concatenation against the non-streaming summary;
* clean termination for an empty model response (and the fallback chunk);
* propagation + cleanup when the model fails mid-stream;
* upstream generator release when the consumer cancels/closes the stream;
* structured ``output_cls`` staying on the non-streaming pipeline.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from llama_index.core import PromptTemplate, QueryBundle
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.custom import CustomLLM
from llama_index.core.schema import NodeWithScore, TextNode
from pydantic import BaseModel, Field

from private_gpt.components.workflows.others.summary import SummarizeWorkflow
from private_gpt.components.workflows.others.summary_query_engine import (
    SummaryQueryEngine,
)
from private_gpt.components.workflows.others.summary_retriever import (
    InMemoryRetriever,
)

MULTI_CHUNKS = ["The ", "quick brown ", "fox jumps ", "over the lazy ", "dog."]
FULL_TEXT = "".join(MULTI_CHUNKS)


class ScriptedStreamLLM(CustomLLM):
    """Recorded chat LLM with a scripted async token stream.

    Streaming behavior is scripted per call so tests can target the final
    synthesis call independently of the per-node map-phase calls. Every stream
    generator finalization increments ``closed_calls`` (its ``finally`` block),
    which is the observable proof that upstream resources were released.
    """

    chunks: list[str] = Field(default_factory=lambda: list(MULTI_CHUNKS))
    # Optional per-call chunk scripts (1-based call index -> chunks).
    per_call_chunks: list[list[str]] | None = None
    # Raise RuntimeError on the given 1-based stream call after `fail_after`
    # chunks have been yielded.
    fail_call: int | None = None
    fail_after: int | None = None
    # Park the generator on an event (before yielding chunk index 1) for the
    # given 1-based stream call, so cancellation can be exercised mid-stream.
    gate_call: int | None = None
    reply: str | None = None
    stream_calls: int = 0
    closed_calls: int = 0
    gate: Any = None
    started: Any = None

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=8192,
            num_output=256,
            is_chat_model=True,
        )

    def _full_reply(self) -> str:
        return self.reply if self.reply is not None else "".join(self.chunks)

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> Any:
        return CompletionResponse(text=self._full_reply())

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> Any:
        raise NotImplementedError("Tests drive the async chat stream directly")

    def chat(self, messages: Any, **kwargs: Any) -> ChatResponse:
        return ChatResponse(
            message=ChatMessage(
                role=MessageRole.ASSISTANT,
                content=self._full_reply(),
            )
        )

    async def achat(self, messages: Any, **kwargs: Any) -> ChatResponse:
        return self.chat(messages, **kwargs)

    async def astream_chat(self, messages: Any, **kwargs: Any) -> Any:
        self.stream_calls += 1
        call = self.stream_calls
        if self.per_call_chunks is not None and call - 1 < len(self.per_call_chunks):
            chunks = list(self.per_call_chunks[call - 1])
        else:
            chunks = list(self.chunks)

        fail_call = self.fail_call
        fail_after = self.fail_after
        gate = self.gate if self.gate_call == call else None
        started = self.started if gate is not None else None

        async def gen() -> Any:
            try:
                for i, chunk in enumerate(chunks):
                    if gate is not None and i == 1:
                        if started is not None:
                            started.set()
                        await gate.wait()
                    if fail_call == call and fail_after is not None and i >= fail_after:
                        raise RuntimeError(f"scripted model failure on call {call}")
                    yield ChatResponse(
                        message=ChatMessage(role=MessageRole.ASSISTANT, content=chunk),
                        delta=chunk,
                    )
            finally:
                self.closed_calls += 1

        return gen()


class SummaryModel(BaseModel):
    text: str


class FakeLLMComponent:
    def __init__(self, llm: ScriptedStreamLLM) -> None:
        self._llm = llm

    def get_llm(self, model_id: str | None = None) -> ScriptedStreamLLM:
        return self._llm

    def get_tokenizer(self, model_id: str | None = None) -> Any:
        return lambda text: text.split()


class FakePromptBuilder:
    def create_summary_prompt(self, **kwargs: Any) -> PromptTemplate:
        return PromptTemplate("Summarize the provided context.")


def _retriever() -> InMemoryRetriever:
    return InMemoryRetriever(
        [
            NodeWithScore(
                node=TextNode(id_="doc-1", text="A document about transactions.")
            )
        ]
    )


def _make_workflow(llm: ScriptedStreamLLM) -> SummarizeWorkflow:
    return SummarizeWorkflow(
        settings=SimpleNamespace(server=SimpleNamespace(max_workers=2)),
        llm_component=FakeLLMComponent(llm),  # type: ignore[arg-type]
        retriever=_retriever(),
        prompt_builder_service=FakePromptBuilder(),  # type: ignore[arg-type]
    )


def _make_engine(llm: ScriptedStreamLLM, *, streaming: bool) -> SummaryQueryEngine:
    return SummaryQueryEngine.from_args(
        retriever=_retriever(),
        llm=llm,
        streaming=streaming,
        use_async=True,
        max_workers=2,
    )


@pytest.mark.asyncio
async def test_engine_stream_preserves_chunk_order_and_concatenation() -> None:
    llm = ScriptedStreamLLM()
    engine = _make_engine(llm, streaming=True)

    chunks = [chunk async for chunk in engine.astream_query(QueryBundle(query_str="q"))]

    assert chunks == MULTI_CHUNKS
    assert "".join(chunks) == FULL_TEXT
    # One per-node map call plus the final synthesis call; both drained/closed.
    assert llm.stream_calls == 2
    assert llm.closed_calls == 2


@pytest.mark.asyncio
async def test_engine_aquery_stream_response_is_consumable() -> None:
    from llama_index.core.base.response.schema import AsyncStreamingResponse

    llm = ScriptedStreamLLM()
    engine = _make_engine(llm, streaming=True)

    response = await engine.aquery(QueryBundle(query_str="q"))
    assert isinstance(response, AsyncStreamingResponse)

    chunks = [chunk async for chunk in response.async_response_gen()]
    assert chunks == MULTI_CHUNKS
    assert "".join(chunks) == FULL_TEXT


@pytest.mark.asyncio
async def test_stream_concatenation_matches_non_streaming_summary() -> None:
    stream_llm = ScriptedStreamLLM()
    stream_workflow = _make_workflow(stream_llm)
    stream_chunks: list[str] = []
    async for chunk in stream_workflow.run_summary_stream(instructions="summarize"):
        stream_chunks.append(chunk)

    non_stream_llm = ScriptedStreamLLM()
    non_stream_workflow = _make_workflow(non_stream_llm)
    blocks = await non_stream_workflow.run_summary(instructions="summarize")

    assert stream_chunks == MULTI_CHUNKS
    assert "".join(stream_chunks) == blocks[0].text
    assert blocks[0].text == FULL_TEXT


@pytest.mark.asyncio
async def test_run_summary_stream_flag_returns_full_summary() -> None:
    """The path that used to raise NotImplementedError/TypeError."""
    llm = ScriptedStreamLLM()
    workflow = _make_workflow(llm)

    blocks = await workflow.run_summary(instructions="summarize", stream=True)

    assert len(blocks) == 1
    assert blocks[0].text == FULL_TEXT
    # Streaming pipeline was used for both map and final calls.
    assert llm.stream_calls == 2


@pytest.mark.asyncio
async def test_stream_alias_matches_primary_entry() -> None:
    llm = ScriptedStreamLLM()
    workflow = _make_workflow(llm)

    chunks = [chunk async for chunk in workflow.stream_summary(instructions="q")]

    assert chunks == MULTI_CHUNKS


@pytest.mark.asyncio
async def test_empty_final_stream_terminates_without_chunks() -> None:
    # Per-node map call returns content; the final synthesis call is empty.
    llm = ScriptedStreamLLM(per_call_chunks=[MULTI_CHUNKS, []])
    workflow = _make_workflow(llm)

    chunks = [chunk async for chunk in workflow.run_summary_stream(instructions="q")]

    assert chunks == []
    assert llm.stream_calls == 2
    assert llm.closed_calls == 2


@pytest.mark.asyncio
async def test_empty_stream_emits_fallback_as_terminal_chunk() -> None:
    llm = ScriptedStreamLLM(chunks=[])
    workflow = _make_workflow(llm)

    chunks = [
        chunk
        async for chunk in workflow.run_summary_stream(
            instructions="q", empty_response_fallback="Fallback summary"
        )
    ]

    assert chunks == ["Fallback summary"]


@pytest.mark.asyncio
async def test_non_streaming_empty_summary_still_raises() -> None:
    llm = ScriptedStreamLLM(chunks=[])
    workflow = _make_workflow(llm)

    with pytest.raises(ValueError, match="No summary was generated"):
        await workflow.run_summary(instructions="q")


@pytest.mark.asyncio
async def test_mid_stream_failure_delivers_prior_chunks_and_closes_upstream() -> None:
    llm = ScriptedStreamLLM(fail_call=2, fail_after=2)
    workflow = _make_workflow(llm)

    received: list[str] = []

    async def consume() -> None:
        async for chunk in workflow.run_summary_stream(instructions="q"):
            received.append(chunk)

    with pytest.raises(RuntimeError, match="scripted model failure"):
        await consume()

    # Chunks before the failing index were delivered in order.
    assert received == MULTI_CHUNKS[:2]
    # The failing generator's finally block ran (resources released).
    assert llm.closed_calls == 2


@pytest.mark.asyncio
async def test_cancelling_consumer_stops_and_releases_upstream() -> None:
    llm = ScriptedStreamLLM(gate_call=2)
    llm.gate = asyncio.Event()
    llm.started = asyncio.Event()
    workflow = _make_workflow(llm)
    stream = workflow.run_summary_stream(instructions="q")

    received: list[str] = []

    async def consumer() -> None:
        try:
            async for chunk in stream:
                received.append(chunk)
        finally:
            # A well-behaved consumer (e.g. a disconnected SSE endpoint) closes
            # the generator in its cleanup path.
            await stream.aclose()

    consumer_task = asyncio.create_task(consumer())
    # Wait until the final upstream generator is parked inside the gate.
    await llm.started.wait()

    assert received == [MULTI_CHUNKS[0]]

    consumer_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer_task

    # Both stream generators (map + final) were finalized; the gated final one
    # was released by the cancellation/close cascade.
    assert llm.stream_calls == 2
    assert llm.closed_calls == 2


@pytest.mark.asyncio
async def test_structured_output_cls_uses_non_streaming_pipeline() -> None:
    llm = ScriptedStreamLLM(reply='{"text": "structured summary"}')
    workflow = _make_workflow(llm)

    # The stream entry serves structured results via the non-streaming path and
    # emits the serialized object as a single chunk.
    chunks = [
        chunk
        async for chunk in workflow.run_summary_stream(
            instructions="q", output_cls=SummaryModel
        )
    ]
    assert chunks == ['{"text":"structured summary"}']
    # No token streaming call happened: structured predict uses chat()/achat.
    assert llm.stream_calls == 0

    blocks = await workflow.run_summary(instructions="q", output_cls=SummaryModel)
    assert len(blocks) == 1
    assert blocks[0].text == '{"text":"structured summary"}'
    assert llm.stream_calls == 0
