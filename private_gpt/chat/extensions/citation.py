from typing import Any, Literal

from pydantic import BaseModel, Field

from private_gpt.components.engines.citations.types import Citation


def _optional_str(*candidates: Any) -> str | None:
    """Return the first non-empty string candidate (mocks/garbage ignored)."""
    for candidate in candidates:
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _optional_int(value: Any) -> int | None:
    """Coerce a citation index (tag attributes carry it as a string)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lstrip("-").isdigit():
            return int(stripped)
    return None


class ZylonCitation(BaseModel):
    """ZylonCitation represents a citation in the Zylon format."""

    id: str | None = Field(
        default=None,
        description="Unique identifier for the citation. For webpage sources "
        "this is the stable short id derived from the canonical URL.",
    )
    index: int | None = Field(
        default=None,
        description="Index of the citation in the document",
    )
    artifact_id: str | None = Field(
        default=None,
        description="Identifier of the artifact associated with the citation",
    )
    source_id: str | None = Field(
        default=None,
        description="Identifier of the source document from which the citation is derived",
    )
    source_type: Literal["document", "webpage"] | None = Field(
        default=None,
        description="Kind of the cited source: a local document or a web page.",
    )
    title: str | None = Field(
        default=None,
        description="Display title of the cited source (webpage title or document name).",
    )
    url: str | None = Field(
        default=None,
        description="Canonical, safe http(s) URL of a webpage source. "
        "Always None for local documents and for invalid/unsafe URLs.",
    )

    @classmethod
    def from_citation(cls, citation: Citation) -> "ZylonCitation":
        value = citation.value if isinstance(citation.value, dict) else {}

        source_type = _optional_str(
            getattr(citation, "source_type", None), value.get("source_type")
        )
        if source_type not in ("document", "webpage"):
            source_type = None

        return cls(
            id=_optional_str(citation.doc_id, value.get("id")),
            index=_optional_int(value.get("index")),
            artifact_id=_optional_str(
                getattr(citation, "artifact_id", None), value.get("artifact_id")
            ),
            source_id=_optional_str(
                getattr(citation, "source_id", None), value.get("source_id")
            ),
            source_type=source_type,
            title=_optional_str(getattr(citation, "title", None), value.get("title")),
            url=_optional_str(getattr(citation, "url", None), value.get("url")),
        )

    @classmethod
    def to_citation(cls, zylon_citation: "ZylonCitation") -> Citation:
        value: dict | None = None
        if zylon_citation.index is not None or zylon_citation.artifact_id is not None:
            value = {
                "index": zylon_citation.index,
                "artifact_id": zylon_citation.artifact_id,
                "source_id": zylon_citation.source_id,
            }
            if zylon_citation.source_type is not None:
                value["source_type"] = zylon_citation.source_type
            if zylon_citation.title is not None:
                value["title"] = zylon_citation.title
            if zylon_citation.url is not None:
                value["url"] = zylon_citation.url
        return Citation(
            text="",
            doc_id=zylon_citation.id,
            artifact_id=zylon_citation.artifact_id,
            source_id=zylon_citation.source_id,
            value=value,
            title=zylon_citation.title,
            url=zylon_citation.url,
            source_type=zylon_citation.source_type,
        )
