"""Webpage citation mapping, deduplication and mixed-source numbering.

Fixed verification scenario (the one required by the citation fix):

* two fixed web pages (stable URLs + titles) coming from web-search results
  converted to ``Website`` sources;
* one local document chunk (``quarterly-report.pdf``, short id ``RPT1``);
* one fixed answer that cites webpage 1 twice (two text positions), webpage 2
  once and the local document once.

The tests prove that:

* web sources enter the chat citation events with title, canonical URL and a
  stable short id;
* the same webpage repeated at several answer positions keeps one id and one
  citation number (dedup), while mixed local documents get non-conflicting
  global numbers that follow text position;
* citation order/positions correspond to the marker order in the answer;
* invalid/unsafe URLs never become clickable sources;
* legacy document citation tags and old URL-style webpage tags keep working.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from private_gpt.chat.extensions.citation import ZylonCitation
from private_gpt.components.chat.processors.events.citations.citations import (
    process_citations,
)
from private_gpt.components.chunk.models import Chunk, Website
from private_gpt.components.engines.citations.types import Document
from private_gpt.components.engines.citations.url_safety import (
    canonicalize_web_url,
    is_safe_clickable_url,
)
from private_gpt.components.engines.citations.utils import (
    extract_citations_by_original_text,
    extract_sources_from_history,
    format_cite,
    process_history_citations,
)
from private_gpt.components.engines.citations.web_sources import (
    prepare_citation_documents,
    stable_webpage_short_id,
)
from private_gpt.events.models import (
    RawContentBlockDeltaEvent,
    SourceBlock,
    TextDelta,
)
from private_gpt.server.ingest.model import IngestedDoc

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

# ---------------------------------------------------------------------------
# Fixed fixtures: two web pages + one local document
# ---------------------------------------------------------------------------

W1_URL = "https://example.com/privategpt/citation-guide"
W1_TITLE = "Citing Web Sources in PrivateGPT"
W2_URL = "https://docs.privategpt.example/web-search"
W2_TITLE = "Web Search Integration"

DOC_SHORT_ID = "RPT1"
DOC_NODE_ID = "chunk-quarterly-1"
DOC_ARTIFACT_ID = "artifact-quarterly-report-0001"
DOC_FILENAME = "quarterly-report.pdf"

# The fixed answer. Markers use the stable short ids the prompt presents to
# the model after source preparation; W1 is cited at two positions.
ANSWER_TEMPLATE = (
    "The citation guide explains stable references [{w1}] for web pages. "
    "The web-search integration page documents the tool [{w2}]. "
    "The quarterly report gives the internal figure [{doc}]. "
    "The guide is referenced again for the dedup rule [{w1}]."
)

MARKER_ORDER = ("w1", "w2", "doc", "w1")


def make_webpages() -> tuple[Website, Website]:
    w1 = Website(
        id="website-fixed-w1",
        object="context.website",
        url=W1_URL,
        title=W1_TITLE,
        description="Guide for web citations.",
        content="Web citations use a stable short id and canonical URL.",
    )
    w2 = Website(
        id="website-fixed-w2",
        object="context.website",
        url=W2_URL,
        title=W2_TITLE,
        description="Web search integration docs.",
        content="The web search tool returns Website sources.",
    )
    return w1, w2


def make_local_chunk() -> Chunk:
    return Chunk(
        id=DOC_NODE_ID,
        object="context.chunk",
        score=0.91,
        document=IngestedDoc(
            object="ingest.document",
            artifact=DOC_ARTIFACT_ID,
            doc_metadata={"file_name": DOC_FILENAME},
        ),
        text="Quarterly revenue grew 12 percent year over year.",
        content_type="text/plain",
        metadata={
            "title": "Quarterly Report",
            "file_name": DOC_FILENAME,
            "shorter_id": DOC_SHORT_ID,
            "abs_idx": 3,
        },
    )


def mixed_history() -> list[ChatMessage]:
    """A realistic follow-up history carrying the mixed SourceBlock."""
    w1, w2 = make_webpages()
    local = make_local_chunk()
    source_block = SourceBlock.from_sources([w1, w2, local])
    return [
        ChatMessage(
            role=MessageRole.USER,
            content="Search the web for citation docs and check the quarterly report.",
        ),
        ChatMessage(
            role=MessageRole.TOOL,
            content="tool result",
            additional_kwargs={
                "source": [source_block],
                "tool_call_id": "tool_mixed_1",
                "tool_call_name": "web_search",
            },
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content="Here is the answer with citations.",
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="Which web pages did you cite just now?",
        ),
    ]


async def _prepared_mixed_documents() -> list[Document]:
    return await extract_sources_from_history(mixed_history())


# ---------------------------------------------------------------------------
# URL canonicalization and safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (W1_URL, W1_URL),
        ("HTTPS://Example.COM:443/privategpt/citation-guide#section", W1_URL),
        ("http://example.com:80/a/../b/./c", "http://example.com/b/c"),
        ("  https://example.com/path  ", "https://example.com/path"),
        ("https://example.com", "https://example.com/"),
    ],
)
def test_canonicalize_safe_urls(raw: str, expected: str) -> None:
    assert canonicalize_web_url(raw) == expected
    assert is_safe_clickable_url(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "javascript:alert(1)",
        "JavaScript:fetch('//evil')",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "vbscript:msgbox(1)",
        "ftp://example.com/file",
        "not-a-url",
        "",
        "   ",
        None,
        "http://",
        "https://example.com:notaport/",
        "https://exa mple.com/",
    ],
)
def test_unsafe_or_invalid_urls_are_rejected(raw: str | None) -> None:
    assert canonicalize_web_url(raw) is None
    assert is_safe_clickable_url(raw) is False


# ---------------------------------------------------------------------------
# Stable short ids
# ---------------------------------------------------------------------------


def test_webpage_short_id_is_stable_and_namespaced() -> None:
    canonical = canonicalize_web_url(W1_URL)
    assert canonical is not None
    first = stable_webpage_short_id(canonical)
    second = stable_webpage_short_id(canonical)
    assert first == second
    assert first.startswith("W")
    assert len(first) == 5
    assert stable_webpage_short_id(canonicalize_web_url(W2_URL) or W2_URL) != first


def test_prepare_dedupes_same_canonical_page_and_keeps_local_identity() -> None:
    w1, w2 = make_webpages()
    local = make_local_chunk()

    # Same page twice with different Website ids and a fragment/variant host.
    w1_duplicate = Website(
        id="website-dup-w1",
        object="context.website",
        url="https://EXAMPLE.com/privategpt/citation-guide#intro",
        title=W1_TITLE,
        content="duplicate",
    )
    docs = [
        Document.from_webpage(w1),
        Document.from_webpage(w1_duplicate),
        Document.from_webpage(w2),
        Document.from_chunk(local),
    ]

    prepared = prepare_citation_documents(docs)
    webpages = [d for d in prepared if d.type == "webpage"]
    documents = [d for d in prepared if d.type == "document"]

    assert len(webpages) == 2
    by_url = {d.url: d for d in webpages}
    assert set(by_url) == {W1_URL, W2_URL}
    # Both variants of W1 collapse to the same stable short id.
    w1_ids = {d.shorter_id for d in webpages if d.url == W1_URL}
    assert len(w1_ids) == 1
    assert next(iter(w1_ids)).startswith("W")
    # Local document identity is untouched.
    assert len(documents) == 1
    assert documents[0].id_ == DOC_NODE_ID
    assert documents[0].id == DOC_SHORT_ID
    # All in-text tokens are unique across the mixed set.
    tokens = [d.id.lower() for d in prepared]
    assert len(tokens) == len(set(tokens))


# ---------------------------------------------------------------------------
# Fixed scenario: mapping + dedup + numbering + event payloads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fixed_two_webpages_and_one_document_citation_mapping() -> None:
    documents = await _prepared_mixed_documents()

    web_docs = {d.url: d for d in documents if d.type == "webpage"}
    local_docs = [d for d in documents if d.type == "document"]
    assert len(web_docs) == 2
    assert len(local_docs) == 1
    local = local_docs[0]
    assert local.id == DOC_SHORT_ID
    assert local.title == DOC_FILENAME

    w1 = web_docs[W1_URL]
    w2 = web_docs[W2_URL]
    # Title and canonical URL survive on the citation source document.
    assert w1.title == W1_TITLE
    assert w2.title == W2_TITLE
    assert w1.url == W1_URL
    assert w2.url == W2_URL

    answer = ANSWER_TEMPLATE.format(w1=w1.id, w2=w2.id, doc=local.id)

    cleaned, citations, indices = extract_citations_by_original_text(
        answer, documents, is_final=True
    )

    # Every model marker became a citation tag and no raw bracket marker leaks.
    assert answer.count("[") == 4
    assert "[" + w1.id + "]" not in cleaned
    assert "[" + w2.id + "]" not in cleaned
    assert f"[{DOC_SHORT_ID}]" not in cleaned
    assert cleaned.count("<citation ") == 4

    # --- Citation event payloads (the chat citation events) ---
    events = [ZylonCitation.from_citation(c) for c in citations]
    assert [c.id for c in events] == [w1.id, w2.id, DOC_SHORT_ID, w1.id]
    # Global numbering follows first text position: 0,1,2 then reuse of 0.
    assert [c.index for c in events] == [0, 1, 2, 0]

    first_w1 = events[0]
    assert first_w1.source_type == "webpage"
    assert first_w1.title == W1_TITLE
    assert first_w1.url == W1_URL
    assert first_w1.source_id == W1_URL
    assert first_w1.artifact_id == W1_URL

    w2_event = events[1]
    assert w2_event.source_type == "webpage"
    assert w2_event.title == W2_TITLE
    assert w2_event.url == W2_URL

    doc_event = events[2]
    assert doc_event.source_type == "document"
    assert doc_event.id == DOC_SHORT_ID
    assert doc_event.source_id == DOC_NODE_ID
    assert doc_event.artifact_id == DOC_ARTIFACT_ID
    assert doc_event.title == DOC_FILENAME
    assert doc_event.url is None

    # The repeated W1 occurrence is the SAME source (one id, one number).
    assert events[3].id == events[0].id
    assert events[3].index == events[0].index
    assert events[3].url == W1_URL

    # Unique cited sources = 3, numbers {0,1,2} with no conflict.
    unique_by_id = {c.id: c for c in events}
    assert len(unique_by_id) == 3
    assert {c.index for c in unique_by_id.values()} == {0, 1, 2}
    assert indices == {W1_URL: 0, W2_URL: 1, DOC_NODE_ID: 2}

    # --- Positional correspondence with the original answer text ---
    # Removing the rendered tags leaves exactly the original prose with the
    # marker tokens removed, in the same order.
    tagless = re.sub(r"<citation\b[^>]*></citation>", "", cleaned)
    markerless_answer = answer
    for token in (w1.id, w2.id, DOC_SHORT_ID):
        markerless_answer = markerless_answer.replace(f"[{token}]", "")
    assert tagless == markerless_answer

    # The citation tags occur in marker order at the expected prose gaps.
    tag_positions = [m.start() for m in re.finditer(r"<citation\b", cleaned)]
    assert tag_positions == sorted(tag_positions)

    # Splitting on the rendered tags reproduces the exact prose segments
    # around each marker (the first marker sits mid-sentence, proving the
    # citation stays at its original text position rather than moving).
    segments = re.split(r"<citation\b[^>]*></citation>", cleaned)
    assert segments == [
        "The citation guide explains stable references ",
        " for web pages. The web-search integration page documents the tool ",
        ". The quarterly report gives the internal figure ",
        ". The guide is referenced again for the dedup rule ",
        ".",
    ]


@pytest.mark.asyncio
async def test_citation_events_stream_through_process_citations() -> None:
    """Web sources must reach the streamed chat citation events."""
    documents = await _prepared_mixed_documents()
    w1 = next(d for d in documents if d.url == W1_URL)
    w2 = next(d for d in documents if d.url == W2_URL)
    doc = next(d for d in documents if d.type == "document")
    answer = ANSWER_TEMPLATE.format(w1=w1.id, w2=w2.id, doc=doc.id)

    async def events() -> AsyncGenerator[object, None]:
        # Stream in small chunks to exercise incremental mapping.
        for i in range(0, len(answer), 7):
            yield RawContentBlockDeltaEvent(
                block_id="0", delta=TextDelta(text=answer[i : i + 7])
            )

    emitted_citations: list[ZylonCitation] = []
    emitted_text = ""
    async for event in process_citations(events(), lambda: documents):
        delta = getattr(event, "delta", None)
        if isinstance(delta, TextDelta):
            emitted_text += delta.text or ""
            if delta.citations:
                emitted_citations.extend(delta.citations)

    assert "<citation" in emitted_text
    assert len(emitted_citations) == 4
    assert [c.index for c in emitted_citations] == [0, 1, 2, 0]
    web_events = [c for c in emitted_citations if c.source_type == "webpage"]
    assert len(web_events) == 3  # W1 twice + W2 once
    assert {c.url for c in web_events} == {W1_URL, W2_URL}
    assert {c.title for c in web_events} == {W1_TITLE, W2_TITLE}
    # All emitted URLs are safe clickable http(s) URLs.
    assert all(is_safe_clickable_url(c.url) for c in emitted_citations if c.url)


def test_character_streaming_keeps_positions_and_dedup() -> None:
    """Character-by-character streaming maps markers in order and reuses ids."""
    documents = prepare_citation_documents(
        [
            Document.from_webpage(make_webpages()[0]),
            Document.from_webpage(make_webpages()[1]),
            Document.from_chunk(make_local_chunk()),
        ]
    )
    w1 = next(d for d in documents if d.url == W1_URL)
    w2 = next(d for d in documents if d.url == W2_URL)
    doc = next(d for d in documents if d.type == "document")
    answer = ANSWER_TEMPLATE.format(w1=w1.id, w2=w2.id, doc=doc.id)

    current_text = ""
    sent_text = ""
    emitted = ""
    indices: dict[str, int] = {}
    for char in answer:
        current_text += char
        cleaned, _citations, indices = extract_citations_by_original_text(
            current_text, documents, citation_indices=indices
        )
        assert cleaned.startswith(sent_text)
        emitted += cleaned[len(sent_text) :]
        sent_text = cleaned

    tags = re.findall(r"<citation\b[^>]*id='([^']+)'[^>]*index='(\d+)'", emitted)
    assert tags == [
        (w1.id, "0"),
        (w2.id, "1"),
        (DOC_SHORT_ID, "2"),
        (w1.id, "0"),
    ]


# ---------------------------------------------------------------------------
# Follow-up (history) path: historical webpage citations are findable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_follow_up_history_remaps_webpage_and_document_citations() -> None:
    documents = await _prepared_mixed_documents()
    w1 = next(d for d in documents if d.url == W1_URL)
    w2 = next(d for d in documents if d.url == W2_URL)
    doc = next(d for d in documents if d.type == "document")

    # Turn-1 answer carrying the exact citation tags the event pipeline emits.
    turn1_answer = (
        f"Pages and report: "
        f"{format_cite(0, w1, 0)} {format_cite(1, w2, 1)} "
        f"{format_cite(2, doc, 2)} {format_cite(0, w1, 0)}."
    )
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Search the web and check the report.",
        ),
        ChatMessage(
            role=MessageRole.TOOL,
            content="tool result",
            additional_kwargs={
                "source": [
                    SourceBlock.from_sources([*make_webpages(), make_local_chunk()])
                ],
                "tool_call_id": "tool_mixed_1",
            },
        ),
        ChatMessage(role=MessageRole.ASSISTANT, content=turn1_answer),
        ChatMessage(
            role=MessageRole.USER,
            content="Follow-up: which two web pages did you cite?",
        ),
    ]

    rewritten_history, history_docs, _ = await process_history_citations(history)

    # Webpages are no longer discarded from history.
    history_web_urls = {d.url for d in history_docs if d.type == "webpage"}
    assert history_web_urls == {W1_URL, W2_URL}
    assert any(d.id == DOC_SHORT_ID for d in history_docs)

    assistant_answer = next(
        m.content
        for m in rewritten_history
        if m.role == MessageRole.ASSISTANT
        and m.content
        and "Pages and report" in m.content
    )
    # Tags are rewritten to stable [short-id] markers; nothing is UNK-dropped.
    assert "<citation" not in assistant_answer
    assert f"[{w1.id}]" in assistant_answer
    assert f"[{w2.id}]" in assistant_answer
    assert f"[{DOC_SHORT_ID}]" in assistant_answer
    assert "UNK" not in assistant_answer
    # W1 appears twice as the same marker.
    assert assistant_answer.count(f"[{w1.id}]") == 2


@pytest.mark.asyncio
async def test_legacy_document_citation_format_still_compatible() -> None:
    """Old-style tags (id=short id, source_id=node id) keep rewriting."""
    local_chunk = make_local_chunk()
    local = Document.from_chunk(local_chunk)
    documents = prepare_citation_documents([local])
    assert documents[0].id == DOC_SHORT_ID

    legacy_tag = (
        f"<citation id='{DOC_SHORT_ID}' index='0' "
        f"artifact_id='{DOC_ARTIFACT_ID}' source_id='{DOC_NODE_ID}'></citation>"
    )
    history = [
        ChatMessage(role=MessageRole.USER, content="Summarize the report."),
        ChatMessage(
            role=MessageRole.TOOL,
            content="r",
            additional_kwargs={
                "source": [SourceBlock.from_sources([local_chunk])],
                "tool_call_id": "tool_doc_1",
            },
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=f"The figure is 12%. {legacy_tag}",
        ),
        ChatMessage(role=MessageRole.USER, content="More detail?"),
    ]
    rewritten, docs, _ = await process_history_citations(history)
    answer = next(
        m.content
        for m in rewritten
        if m.role == MessageRole.ASSISTANT and "12%" in (m.content or "")
    )
    assert answer == f"The figure is 12%. [{DOC_SHORT_ID}]"
    assert any(d.id == DOC_SHORT_ID for d in docs)


@pytest.mark.asyncio
async def test_legacy_raw_url_webpage_tag_remaps_to_stable_short_id() -> None:
    """Pre-fix webpage tags carried the raw URL as id; they still resolve."""
    w1, _ = make_webpages()
    history = [
        ChatMessage(role=MessageRole.USER, content="Find the guide."),
        ChatMessage(
            role=MessageRole.TOOL,
            content="tool result",
            additional_kwargs={"source": [SourceBlock.from_sources([w1])]},
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=(
                "See the guide. "
                f"<citation id='{W1_URL}' index='0' artifact_id='{W1_URL}' "
                f"source_id='{W1_URL}'></citation>"
            ),
        ),
        ChatMessage(role=MessageRole.USER, content="Which page?"),
    ]
    rewritten, docs, _ = await process_history_citations(history)
    w1_doc = next(d for d in docs if d.type == "webpage")
    answer = next(
        m.content
        for m in rewritten
        if m.role == MessageRole.ASSISTANT and "See the guide" in (m.content or "")
    )
    assert f"[{w1_doc.id}]" in answer
    assert "<citation" not in answer


# ---------------------------------------------------------------------------
# Unsafe URLs never become clickable sources
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unsafe_webpage_sources_are_excluded_from_citations() -> None:
    unsafe = Website(
        id="website-unsafe",
        object="context.website",
        url="javascript:alert(document.cookie)",
        title="Evil",
        content="x",
    )
    safe_w1, _ = make_webpages()

    documents = await extract_sources_from_history(
        [
            ChatMessage(
                role=MessageRole.TOOL,
                content="r",
                additional_kwargs={
                    "source": [SourceBlock.from_sources([unsafe, safe_w1])]
                },
            )
        ]
    )
    assert all(
        d.type != "webpage" or d.url != "javascript:alert(document.cookie)"
        for d in documents
    )
    assert {d.url for d in documents if d.type == "webpage"} == {W1_URL}

    # Even if an answer somehow references the unsafe raw identity, no
    # citation event/tag with a clickable unsafe URL is produced.
    unsafe_doc = Document.from_webpage(unsafe)
    good = next(d for d in documents if d.url == W1_URL)
    answer = f"Bad link [{unsafe_doc.id}] and good [{good.id}]."
    cleaned, citations, _ = extract_citations_by_original_text(
        answer, [unsafe_doc, *documents], is_final=True
    )
    # The unsafe marker never resolves into a <citation> tag.
    citation_tags = re.findall(r"<citation\b[^>]*>.*?</citation>", cleaned)
    assert citation_tags, "expected the safe webpage citation to render"
    assert all("javascript:" not in tag for tag in citation_tags)
    for citation in citations:
        z = ZylonCitation.from_citation(citation)
        assert z.url is None or is_safe_clickable_url(z.url)
    assert all(c.source_type != "webpage" or c.url == W1_URL for c in citations)


# ---------------------------------------------------------------------------
# Live web-search block shapes (same-turn tool path)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_web_search_result_blocks_become_webpage_documents() -> None:
    from private_gpt.events.models import WebSearchResultBlock

    block = WebSearchResultBlock(
        url=W1_URL,
        title=W1_TITLE,
        encrypted_content="page body",
        content="page body",
    )
    history = [
        ChatMessage(
            role=MessageRole.TOOL,
            content="rendered",
            additional_kwargs={
                "web_search_result": [block],
                "tool_call_id": "call_1",
            },
        )
    ]
    docs = await extract_sources_from_history(history)
    assert len(docs) == 1
    assert docs[0].type == "webpage"
    assert docs[0].url == W1_URL
    assert docs[0].title == W1_TITLE
    assert docs[0].id.startswith("W")
