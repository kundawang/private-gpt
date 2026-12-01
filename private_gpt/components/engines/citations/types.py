from dataclasses import dataclass
from typing import Any, Literal

from llama_index.core.schema import MetadataMode, NodeWithScore

from private_gpt.components.chunk.models import Chunk, SourceType, Website
from private_gpt.components.engines.citations.url_safety import canonicalize_web_url
from private_gpt.components.ingest.metadata_helper import (
    MetadataChunk,
    MetadataFlags,
    MetadataKeys,
    MetadataNode,
)


@dataclass
class Citation:
    """Represents a citation in a document.

    A citation is a reference to a document in the text.
    It has a start and end position in the text,
    and a value that contains the citation information.

    Attributes:
    - text: the citation text
    - value: the citation information
    - title: display title of the cited source (webpage title or document name)
    - url: canonical clickable URL for webpage sources (safe http/https only)
    - source_type: kind of the cited source ("document" or "webpage")
    """

    text: str
    value: dict[str, Any] | None = None
    doc_id: str | None = None
    artifact_id: str | None = None
    source_id: str | None = None
    title: str | None = None
    url: str | None = None
    source_type: str | None = None


@dataclass
class Document:
    """Represents a document in the system.

    It corresponds to a document in the database and
    contains information about the document to cite.

    Attributes:
    - id: the document id
    - shorter_id: the shorter document id.
            This is used for citation references to reduce the length of the reference.
    - document_id: the document id
    - text: the text of the document
    """

    id_: str
    shorter_id: str | None
    document_id: str | None

    type: Literal["document", "webpage"]
    text: str

    _metadata: dict[str, Any] | None = None

    @property
    def id(self) -> str:
        """Return the shorter id if available, otherwise return the full id."""
        return self.shorter_id or self.id_

    @classmethod
    def from_node(cls, node: NodeWithScore) -> "Document":
        """Create a Document instance from a node."""
        metadata = node.metadata or {}
        metadata.update(node.metadata)
        metadata.update(
            {
                MetadataNode.SCORE.value: node.score,
            }
        )

        return cls(
            id_=node.id_,
            type="document",
            shorter_id=node.metadata.get(MetadataFlags.SHORTER_ID.value),
            document_id=node.metadata.get(MetadataKeys.ARTIFACT_ID.value),
            text=node.get_content(MetadataMode.LLM),
            _metadata=node.metadata if node.metadata else None,
        )

    @classmethod
    def from_chunk(cls, chunk: Chunk) -> "Document":
        """Create a Document instance from a Chunk."""
        # Merge chunk-level metadata (shorter id, title, abs index, …) with
        # the parent document metadata (file name, artifact id, …) and the
        # relevance score; keep the merged mapping so citation events can
        # render the file name and other provenance.
        metadata: dict[str, Any] = dict(chunk.metadata or {})
        metadata.update(chunk.document.doc_metadata or {})
        metadata.update(
            {
                MetadataNode.SCORE.value: chunk.score,
            }
        )

        return cls(
            id_=chunk.id or str(chunk.document.artifact),
            type="document",
            shorter_id=metadata.get(MetadataFlags.SHORTER_ID.value),
            document_id=chunk.document.artifact,
            text=chunk.text,
            _metadata=metadata,
        )

    @classmethod
    def from_webpage(cls, website: Website) -> "Document":
        """Create a Document instance from a webpage."""
        metadata: dict[str, Any] = dict(website.metadata or {})

        if website.title:
            metadata[MetadataChunk.TITLE.value] = website.title
        if website.description:
            metadata["description"] = website.description

        canonical_url = canonicalize_web_url(website.url)
        # Keep the canonical URL as the stable identity when the URL is safe;
        # unsafe/invalid URLs keep the raw value so the preparation step can
        # drop the source instead of turning it into a clickable link.
        identity_url = canonical_url or website.url
        if canonical_url:
            metadata[MetadataKeys.URL.value] = canonical_url

        return cls(
            id_=identity_url,
            type="webpage",
            shorter_id=metadata.get(MetadataFlags.SHORTER_ID.value),
            document_id=identity_url,
            text=website.content or "",
            _metadata=metadata,
        )

    @classmethod
    def from_source(cls, source: SourceType) -> "Document":
        """Create a Document instance from a source."""
        match source:
            case Chunk():
                return cls.from_chunk(source)
            case Website():
                return cls.from_webpage(source)
            case _:
                raise ValueError(f"Unsupported source type: {type(source)}")

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the metadata of the document."""
        metadata: dict[str, Any] = self._metadata or {}
        metadata.update(
            {
                MetadataFlags.SHORTER_ID.value: self.shorter_id,
                MetadataKeys.ARTIFACT_ID.value: self.document_id,
            }
        )
        return metadata

    @property
    def title(self) -> str | None:
        """Human-readable title for citation events.

        Local documents use the ingested file name (the label users recognize
        in the source list); webpages use their page title. A generic
        ``title`` metadata value is the fallback for either kind.
        """
        metadata = self._metadata or {}
        if self.type == "document":
            filename = metadata.get(MetadataKeys.FILENAME.value)
            if filename:
                return str(filename)
        title = metadata.get(MetadataChunk.TITLE.value)
        if title:
            return str(title)
        filename = metadata.get(MetadataKeys.FILENAME.value)
        return str(filename) if filename else None

    @property
    def url(self) -> str | None:
        """Canonical clickable URL for webpage sources, otherwise ``None``.

        Only safe http(s) URLs are returned; invalid/unsafe values never
        reach citation events as clickable links.
        """
        if self.type != "webpage":
            return None
        metadata = self._metadata or {}
        stored = metadata.get(MetadataKeys.URL.value)
        candidate = str(stored) if stored else self.id_
        return canonicalize_web_url(candidate)

    def update_metadata(self, key: str, value: Any) -> None:
        """Update the metadata of the document."""
        if self._metadata is None:
            self._metadata = {}
        self._metadata[key] = value
