"""Image nodes participate in text embeddings through their description.

The behaviour is checked end to end against the same pieces the app uses
(``ExtendIndex`` and ``PatchedQdrantVectorStore``), with an in-memory Qdrant
and a small embedding whose vector names the text it embedded, so no model
or external service is involved.
"""

import math
from collections.abc import Sequence

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import BaseNode, Document
from llama_index.core.vector_stores.types import VectorStoreQuery
from qdrant_client import AsyncQdrantClient, QdrantClient

from private_gpt.artifact_index.base_artifact_index import ExtendIndex
from private_gpt.components.ingest.transformations.combine_tree_transform import (
    CombineTreeTransform,
)
from private_gpt.components.ingest.transformations.flatten_tree_nodes_transform import (
    FlattenTreeNodesTransform,
)
from private_gpt.components.ingest.transformations.markdown_to_tree_transform import (
    MarkdownTreeNodeParser,
)
from private_gpt.components.readers.nodes.image_node import (
    ImageNode,
    normalize_image_description,
)
from private_gpt.components.readers.nodes.text_node import TextNode
from private_gpt.components.vector_store.patched_qdrant_store import (
    PatchedQdrantVectorStore,
)

_WORDS = ("alpha", "beta", "revenue")


class _WordEmbedding(BaseEmbedding):
    """Cosine vector over a tiny vocabulary: alpha and beta are orthogonal."""

    def _vector(self, text: str) -> list[float]:
        values = [0.0] * len(_WORDS)
        for word in text.lower().split():
            if word in _WORDS:
                values[_WORDS.index(word)] += 1.0
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)


def _store(collection: str) -> PatchedQdrantVectorStore:
    return PatchedQdrantVectorStore(
        client=QdrantClient(location=":memory:"),
        aclient=AsyncQdrantClient(location=":memory:"),
        collection_name=collection,
        embed_dim=len(_WORDS),
        parallel=1,
    )


def _embed_and_insert(
    nodes: Sequence[BaseNode], store: PatchedQdrantVectorStore
) -> None:
    source = VectorStoreIndex(
        nodes=[],
        storage_context=StorageContext.from_defaults(vector_store=store),
        embed_model=_WordEmbedding(),
    )
    ExtendIndex(source=source, embed_size=len(_WORDS)).insert(list(nodes))


def _pages(markdown_pages: Sequence[tuple[str, int]]) -> list[BaseNode]:
    """Parse pages of one PDF-like document into its flat list of nodes."""
    parser = MarkdownTreeNodeParser.from_defaults(include_metadata=True)
    roots = [
        parser(
            [
                Document(
                    text=markdown,
                    extra_info={
                        "file_name": "report.pdf",
                        "page": page,
                        "artifact_id": "report",
                        "collection": "docs",
                    },
                )
            ]
        )[0]
        for markdown, page in markdown_pages
    ]
    combined = CombineTreeTransform.from_defaults()(roots)
    return list(FlattenTreeNodesTransform.from_defaults()(combined))


# The same image bytes on every page; what differs is what the page says
# about it. The third page says nothing at all.
_SAME_IMAGE = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA"
    "60e6kgAAAABJRU5ErkJggg=="
)
_PAGE_1_DESCRIPTION = "alpha chart in the first quarter"
_PAGE_2_DESCRIPTION = "beta chart in the second quarter"
_UPDATED_DESCRIPTION = "revenue chart in the third quarter"


def _document() -> list[BaseNode]:
    return _pages(
        [
            (f"![{_PAGE_1_DESCRIPTION}](data:image/png;base64,{_SAME_IMAGE})", 1),
            (f"![{_PAGE_2_DESCRIPTION}](data:image/png;base64,{_SAME_IMAGE})", 2),
            (f"![](data:image/png;base64,{_SAME_IMAGE})", 3),
        ]
    )


def _images(nodes: Sequence[BaseNode]) -> list[ImageNode]:
    return [node for node in nodes if isinstance(node, ImageNode)]


def _search(store: PatchedQdrantVectorStore, query: str) -> dict[str, float]:
    found = store.query(
        VectorStoreQuery(
            query_embedding=_WordEmbedding()._get_query_embedding(query),
            similarity_top_k=10,
        )
    )
    return {
        node.id_: score
        for node, score in zip(found.nodes, found.similarities, strict=False)
    }


def test_an_image_only_page_becomes_an_image_node() -> None:
    """An image alone in a paragraph is the page image, not a text paragraph."""
    images = _images(_document())

    assert [image.metadata["page"] for image in images] == [1, 2, 3]
    assert images[0].description == _PAGE_1_DESCRIPTION
    assert images[2].description in (None, "")
    assert images[0].alt_text == _PAGE_1_DESCRIPTION


def test_a_paragraph_mixing_text_and_an_image_stays_text() -> None:
    nodes = _pages(
        [("quarterly alpha report ![a chart](data:image/png;base64,AAAA)", 1)]
    )

    assert _images(nodes) == []
    assert any(isinstance(node, TextNode) for node in nodes)


def test_a_described_image_is_embedded_by_its_description() -> None:
    nodes = _document()
    first, second, _ = _images(nodes)
    _embed_and_insert(nodes, _store("described"))

    for image in (first, second):
        content = image.get_content(metadata_mode="embed")
        assert image.description in content
        # Never the image itself: not the data URI, not the payload.
        assert "data:image" not in content
        assert "base64" not in content
        assert _SAME_IMAGE not in content


def test_an_image_without_a_description_is_not_indexed() -> None:
    nodes = _document()
    *_, undescribed = _images(nodes)

    assert undescribed.get_content(metadata_mode="embed") == ""
    # The rest of the node is untouched: chat still shows the image.
    assert f"](data:image/png;base64,{_SAME_IMAGE})" in undescribed.get_content(
        metadata_mode="user"
    )


def test_an_undescribed_image_is_never_found_but_is_still_readable() -> None:
    nodes = _document()
    *_, undescribed = _images(nodes)
    store = _store("undescribed")
    _embed_and_insert(nodes, store)

    for query in _WORDS:
        assert undescribed.id_ not in _search(store, query)

    # It is stored, not dropped: content retrieval by id still returns it.
    assert [node.id_ for node in store.get_nodes(node_ids=[undescribed.id_])] == [
        undescribed.id_
    ]


def test_search_ranks_the_page_the_description_belongs_to_first() -> None:
    nodes = _document()
    first, second, _ = _images(nodes)
    store = _store("recall")
    _embed_and_insert(nodes, store)

    alpha = store.query(
        VectorStoreQuery(
            query_embedding=_WordEmbedding()._get_query_embedding("alpha"),
            similarity_top_k=10,
        )
    )
    beta = store.query(
        VectorStoreQuery(
            query_embedding=_WordEmbedding()._get_query_embedding("beta"),
            similarity_top_k=10,
        )
    )

    assert alpha.ids[0] == first.id_
    assert beta.ids[0] == second.id_

    # A hit keeps the file and the page it was read from.
    hit = next(node for node in alpha.nodes if node.id_ == first.id_)
    assert hit.metadata["file_name"] == "report.pdf"
    assert hit.metadata["page"] == 1
    assert hit.metadata["artifact_id"] == "report"


def test_a_hit_keeps_its_file_and_page() -> None:
    nodes = _document()
    first = _images(nodes)[0]
    store = _store("citations")
    _embed_and_insert(nodes, store)

    hit = next(
        node
        for node in store.get_nodes(node_ids=[first.id_])
        if isinstance(node, ImageNode)
    )
    assert hit.metadata["file_name"] == "report.pdf"
    assert hit.metadata["page"] == 1
    assert hit.metadata["artifact_id"] == "report"


def test_a_rewritten_description_rebuilds_its_vector() -> None:
    nodes = _document()
    store = _store("updated")
    _embed_and_insert(nodes, store)

    first = _images(nodes)[0]
    first = next(
        node
        for node in store.get_nodes(node_ids=[first.id_])
        if isinstance(node, ImageNode)
    )
    # Before: the page answers to its own description, not to the other one.
    assert (
        store.query(
            VectorStoreQuery(
                query_embedding=_WordEmbedding()._get_query_embedding("alpha"),
                similarity_top_k=10,
            )
        ).ids[0]
        == first.id_
    )

    first.set_description(_UPDATED_DESCRIPTION)
    # The vector of the old description is dropped, so indexing rebuilds it.
    assert first.embedding is None
    _embed_and_insert([first], store)

    assert (
        store.query(
            VectorStoreQuery(
                query_embedding=_WordEmbedding()._get_query_embedding("revenue"),
                similarity_top_k=10,
            )
        ).ids[0]
        == first.id_
    )
    assert first.get_content(metadata_mode="embed").strip() == _UPDATED_DESCRIPTION


def test_setting_the_same_description_keeps_the_vector() -> None:
    image = ImageNode(description="alpha chart", embedding=[1.0, 0.0])

    image.set_description("alpha chart")

    assert image.embedding == [1.0, 0.0]


def test_a_node_without_a_description_gets_the_zero_vector_without_shifting_others() -> (
    None
):
    """A node with nothing to embed must not steal the next node's vector."""
    nodes: list[BaseNode] = [
        TextNode(id_="first", text="alpha"),
        ImageNode(id_="empty", description="Image", image="data:image/png;base64,AA"),
        TextNode(id_="third", text="beta"),
    ]

    embedded = ExtendIndex(
        source=VectorStoreIndex(nodes=[], embed_model=_WordEmbedding()),
        embed_size=len(_WORDS),
    )._get_node_with_embedding(nodes, False)

    assert {node.node_id: node.embedding for node in embedded} == {
        "first": [1.0, 0.0, 0.0],
        "empty": [0.0, 0.0, 0.0],
        "third": [0.0, 1.0, 0.0],
    }


def test_the_embedding_text_only_keeps_a_real_description() -> None:
    payload = "data:image/png;base64," + _SAME_IMAGE

    # Filler produced by readers names the kind of thing, not this image.
    assert normalize_image_description("Image", payload) == ""
    assert normalize_image_description("Figure 1", payload) == ""
    assert normalize_image_description("image/png", payload) == ""
    # Paths and markup are not descriptions.
    assert normalize_image_description("chart.png", payload) == ""
    # An inline image keeps its alt text (a description) but not its data URI.
    assert (
        normalize_image_description(f"![{_PAGE_1_DESCRIPTION}]({payload})", payload)
        == _PAGE_1_DESCRIPTION
    )
    # A real description survives, with the storage URI it mentions removed.
    assert normalize_image_description(_PAGE_1_DESCRIPTION, payload) == (
        _PAGE_1_DESCRIPTION
    )
    assert (
        normalize_image_description(f"alpha chart stored at {payload}", payload)
        == "alpha chart stored at"
    )


def test_a_text_node_never_embeds_an_image_payload_or_a_storage_uri() -> None:
    """Text keeping an inline image or a storage link embeds neither."""
    text = (
        f"see ![chart](data:image/png;base64,{_SAME_IMAGE}) "
        "and s3://bucket/private/report.png and "
        "/v1/artifacts/report/image here"
    )
    node = TextNode(text=text)

    embedded = node.get_content(metadata_mode="embed")

    assert "base64" not in embedded
    assert _SAME_IMAGE not in embedded
    assert "s3://" not in embedded
    assert "/v1/artifacts" not in embedded
    # The alt text of the inline image is text, and it stays.
    assert "chart" in embedded
    assert "see" in embedded
    assert "here" in embedded


def test_an_image_node_keeps_what_the_llm_and_user_see() -> None:
    """Describing the image must not change how it is shown to a reader."""
    image = ImageNode(
        alt_text=_PAGE_1_DESCRIPTION,
        description=_PAGE_1_DESCRIPTION,
        image=f"data:image/png;base64,{_SAME_IMAGE}",
    )

    for mode in ("llm", "user", "all"):
        assert (
            f"![{_PAGE_1_DESCRIPTION}](data:image/png;base64,{_SAME_IMAGE})"
            in image.get_content(metadata_mode=mode)
        )


def test_an_image_node_round_trips_its_description_and_vector() -> None:
    image = ImageNode(
        alt_text=_PAGE_1_DESCRIPTION,
        description=_PAGE_1_DESCRIPTION,
        image=f"data:image/png;base64,{_SAME_IMAGE}",
        embedding=[1.0, 0.0, 0.0],
    )

    restored = ImageNode.from_dict(image.dict())

    assert restored.description == _PAGE_1_DESCRIPTION
    assert restored.embedding == [1.0, 0.0, 0.0]
    assert restored.get_content(metadata_mode="embed").strip() == (_PAGE_1_DESCRIPTION)


def test_an_undescribed_image_is_marked_in_the_store_and_skipped_by_search() -> None:
    """The store marks a point with the zero vector, so no search returns it."""
    store = _store("marked")
    nodes = _document()
    _embed_and_insert(nodes, store)
    undescribed = _images(nodes)[2]

    marked = [
        record
        for batch in store.scroll_all_records(
            store.collection_name, with_payload=True, with_vectors=True
        )
        for record in batch
        if (record.payload or {}).get("_embedding") == "none"
    ]

    assert [str(record.id) for record in marked] == [undescribed.id_]
    assert all(value == 0 for value in marked[0].vector)
    # A read by id is not a search: it still returns the node.
    assert [node.id_ for node in store.get_nodes(node_ids=[undescribed.id_])] == [
        undescribed.id_
    ]
