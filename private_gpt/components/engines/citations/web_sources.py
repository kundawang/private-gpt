"""Prepare citation documents for the citation pipeline.

The citation engine accepts a mixed list of local ``Document`` chunks and
``webpage`` documents (converted from web-search ``Website`` sources). This
module applies the cross-source invariants the citation events rely on:

* invalid or unsafe webpage URLs are dropped (they can never be clickable);
* webpages sharing a canonical URL are deduplicated to a single source;
* every webpage receives a deterministic, namespaced stable short id
  (``W`` + 4 characters seeded from the canonical URL) so the same page gets
  the same in-text reference across turns and sessions, and the ``W`` prefix
  keeps it from colliding with the 4-character ids used by local documents;
* short-id tokens are made unique across the whole mixed list so numbering
  (and identifier resolution) never conflicts.

Local document chunks are passed through untouched: their ids are identity
for persisted citation tags and history rewriting.
"""

from __future__ import annotations

import logging
import random
import string
import zlib
from dataclasses import replace
from typing import TYPE_CHECKING

from private_gpt.components.engines.citations.url_safety import canonicalize_web_url
from private_gpt.components.ingest.metadata_helper import MetadataKeys

if TYPE_CHECKING:
    from private_gpt.components.engines.citations.types import Document

logger = logging.getLogger(__name__)

WEBPAGE_SHORT_ID_PREFIX = "W"
WEBPAGE_SHORT_ID_LENGTH = 4
_WEBPAGE_ID_SEED_PREFIX = "private-gpt-web-citation:"
_ALPHABET = string.ascii_uppercase + string.digits


def stable_webpage_short_id(
    canonical_url: str,
    *,
    taken: set[str] | frozenset[str] | None = None,
) -> str:
    """Return a stable short id for *canonical_url*.

    The id is deterministic for a given URL (seeded RNG), so repeated
    appearances of the same page across streaming chunks, turns and requests
    map to the same reference. Candidates that collide with an existing
    token in *taken* are skipped deterministically.
    """
    taken_lower = {token.lower() for token in (taken or set())}
    rng = random.Random(f"{_WEBPAGE_ID_SEED_PREFIX}{canonical_url}")
    for _ in range(128):
        code = "".join(rng.choices(_ALPHABET, k=WEBPAGE_SHORT_ID_LENGTH))
        candidate = f"{WEBPAGE_SHORT_ID_PREFIX}{code}"
        if candidate.lower() not in taken_lower:
            return candidate

    # Practically unreachable with a 36^4 code space; fall back to a longer
    # deterministic suffix rather than risking a collision.
    digest = f"{zlib.crc32(canonical_url.encode('utf-8')):08X}"
    return f"{WEBPAGE_SHORT_ID_PREFIX}{digest}"


def _unique_token(token: str, taken: set[str]) -> str:
    """Return *token* unchanged unless its lower-case form is already taken."""
    if token.lower() not in taken:
        return token
    # Existing webpage short id collided with another source: mint a fresh
    # deterministic one using the caller's token as seed material.
    rng = random.Random(f"{_WEBPAGE_ID_SEED_PREFIX}collision:{token}")
    for _ in range(128):
        candidate = f"{WEBPAGE_SHORT_ID_PREFIX}{''.join(rng.choices(_ALPHABET, k=WEBPAGE_SHORT_ID_LENGTH))}"
        if candidate.lower() not in taken:
            return candidate
    return f"{WEBPAGE_SHORT_ID_PREFIX}{token[-WEBPAGE_SHORT_ID_LENGTH:]}"


def prepare_citation_documents(
    documents: list[Document],
) -> list[Document]:
    """Normalize a mixed document list for citation extraction.

    Returns a new list; input ``Document`` objects are not mutated (webpage
    entries are replaced with normalized copies).
    """
    # Local document tokens are reserved first so webpage ids never collide
    # with identifiers the model/history already uses for local sources.
    taken_tokens: set[str] = {
        doc.id.lower() for doc in documents if doc.type != "webpage" and doc.id
    }

    prepared: list[Document] = []
    seen_canonical_urls: dict[str, Document] = {}

    for doc in documents:
        if doc.type != "webpage":
            prepared.append(doc)
            continue

        canonical_url = canonicalize_web_url(doc.url or doc.id_)
        if canonical_url is None:
            logger.info(
                "Dropping webpage citation source with invalid or unsafe URL: %r",
                doc.id_,
            )
            continue

        if canonical_url in seen_canonical_urls:
            logger.debug("Deduplicating repeated webpage source %s", canonical_url)
            continue

        short_id = doc.shorter_id or stable_webpage_short_id(
            canonical_url, taken=taken_tokens
        )
        short_id = _unique_token(short_id, taken_tokens)
        taken_tokens.add(short_id.lower())

        metadata = dict(doc._metadata or {})
        metadata[MetadataKeys.URL.value] = canonical_url
        # Ensure the title survives on the normalized copy even when the
        # original Document was built before title metadata was populated.
        if not metadata.get("title") and doc.title:
            metadata["title"] = doc.title

        normalized = replace(
            doc,
            id_=canonical_url,
            document_id=canonical_url,
            shorter_id=short_id,
            _metadata=metadata,
        )
        seen_canonical_urls[canonical_url] = normalized
        prepared.append(normalized)

    return prepared
