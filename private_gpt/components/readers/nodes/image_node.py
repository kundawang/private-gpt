import re
from typing import Any

from llama_index.core.schema import DEFAULT_TEXT_NODE_TMPL
from pydantic import Field

from private_gpt.components.readers.nodes.tree_node import TreeMetadataMode, TreeNode

IMAGE_PLACEHOLDER = "[Image not available]"
IMAGE_NOT_PROCESSABLE = "[Image not processable]"

# Alt texts that name the kind of thing rather than describe it. They are
# filler produced by readers (Docling writes `![Image](...)`) and are not a
# description an embedding can use.
_FILLER_ALT_TEXTS = frozenset(
    {
        "image",
        "images",
        "img",
        "picture",
        "photo",
        "figure",
        "fig",
        "graphic",
        "slide",
        "image not available",
        "image not processable",
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/gif",
        "image/webp",
        "image/svg+xml",
        "image/bmp",
        "image/tiff",
    }
)

# A markdown image. Its alt text is kept (it may be the description of an
# inline image); the data URI or path it points at is not.
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
# `data:image/png;base64,<payload>` (and any other data URI).
_DATA_URI = re.compile(r"\bdata:[^\s)]+", re.IGNORECASE)
# Internal storage URIs (``s3://``, ``file://``, ``attachment://``, ...) and
# internal artifact paths. None of them may reach an embedding: they name
# storage the model cannot read. Public links are left alone: a document may
# legitimately mention one, and it is text the reader wrote.
_URI = re.compile(
    r"\b(?:s3|file|attachment|artifact|blob|local|internal)://\S*"
    r"|\b(?:s3|file|artifact|attachment|blob|local):(?://)?\S+"
    r"|(?:^|\s)/(?:v1/)?artifacts/\S+",
    re.IGNORECASE,
)
# A bare base64 payload long enough not to be a word.
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{80,}={0,2}(?![A-Za-z0-9+/])")
# A value that is only an image path or file name, not a description.
_IMAGE_PATH = re.compile(
    r"^(?:\.{0,2}/)?(?:[\w.\-]+/)*[\w.\-]+\.(?:png|jpe?g|gif|webp|bmp|svg|tiff?)"
    r"(?:\?\S*)?$",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")


def sanitize_embedding_text(text: str, image: str = "") -> str:
    """Remove anything that must never reach an embedding model.

    Data URIs, base64 payloads and internal storage URIs (``s3://``,
    ``file://``, ``/v1/artifacts/...``) carry no meaning for a text embedding,
    and the payloads are far larger than any context window. Image markup is
    dropped together with the path it points at. Unlike
    :func:`normalize_image_description`, text that is only a file name
    survives: file names are useful for retrieval.
    """
    if not text:
        return ""

    value = _MARKDOWN_IMAGE.sub(r"\1 ", text)
    value = _DATA_URI.sub(" ", value)
    if image:
        value = value.replace(image, " ")
    value = _URI.sub(" ", value)
    value = _BASE64.sub(" ", value)
    return _WHITESPACE.sub(" ", value).strip()


def normalize_image_description(text: str | None, image: str = "") -> str:
    """Return the text of an image description, safe to send to an embedding.

    Readers leave image markup, data URIs, base64 payloads and internal
    storage paths in ``alt``/``description``. None of that carries meaning for
    an embedding (and base64 would blow up the vector text), so it is removed.
    Placeholders and filler alt texts are not descriptions: they normalise to
    the empty string, which keeps the node out of the index.
    """
    value = sanitize_embedding_text(text or "", image)
    if not value:
        return ""

    if not any(character.isalnum() for character in value):
        return ""
    words = [
        word
        for word in re.split(r"[\s,.;:()\[\]#_-]+", value)
        if word and not word.isdigit()
    ]
    if value.lower() in _FILLER_ALT_TEXTS or (
        words and all(word.lower() in _FILLER_ALT_TEXTS for word in words)
    ):
        # Only filler ("Image", "Figure 1", "picture"): names the kind of
        # thing, does not describe this one.
        return ""
    if _IMAGE_PATH.match(value):
        return ""
    return value


class ImageNode(TreeNode):
    """Chunk tree node."""

    alt_text: str = Field(default="", description="Alt text for the image.")
    content_type: str = Field(default="text/plain", description="Type of content.")
    image: str = Field(default="", description="Image b64 content of the node.")
    description: str | None = Field(
        default=None,
        description="Description of the image, if any.",
    )

    text_seperator: str = Field(
        default="",
        description="Separator between text fields when converting to string.",
    )
    text_template: str = Field(
        default=DEFAULT_TEXT_NODE_TMPL,
        description=(
            "Template for how text is formatted, with {content} and "
            "{metadata_str} placeholders."
        ),
    )

    def __setattr__(self, name: str, value: Any) -> None:
        """Drop a cached vector when the description it was built from changes.

        A description can be set or corrected after the image was embedded.
        Keeping the old vector would keep answering searches with the old
        description, so the node is left without one and the next indexing
        pass rebuilds it. Only a change of ``description`` (or of the alt text
        standing in for it) invalidates: loading the node back must keep its
        vector, and so must the same value being written again.
        """
        invalidates = name == "description" or (
            name == "alt_text" and self.__dict__.get("description") is None
        )
        if (
            invalidates
            and name in self.__dict__
            and self.__dict__[name] != value
            and self.__dict__.get("embedding") is not None
        ):
            # __dict__ bypasses this method, so this does not recurse.
            self.__dict__["embedding"] = None
        super().__setattr__(name, value)

    @property
    def embedding_text(self) -> str:
        """The description used for the text embedding of this image.

        ``description`` wins over ``alt_text``, but an unusable one (a path, a
        data URI, a placeholder) falls back to the other before giving up.
        """
        for candidate in (self.description, self.alt_text):
            normalized = normalize_image_description(candidate, self.image)
            if normalized:
                return normalized
        return ""

    def set_description(self, description: str | None) -> None:
        """Set the description and invalidate the cached embedding."""
        self.description = description

    def get_content_internal(
        self, metadata_mode: TreeMetadataMode = TreeMetadataMode.NONE
    ) -> str:
        """Get object content."""
        if metadata_mode == TreeMetadataMode.EMBED:
            # An image without a usable description has nothing to embed and
            # stays out of the index. Never fall back to `image`: it holds the
            # base64 payload or the internal URI of the image.
            content = self.embedding_text
            if not content:
                return ""
            metadata_str = self.get_metadata_str(mode=metadata_mode).strip()
            return self.text_template.format(
                content=content,
                separator=self.metadata_separator if metadata_str else "",
                metadata_str=metadata_str,
            )

        if (
            metadata_mode == TreeMetadataMode.ALL
            or metadata_mode == TreeMetadataMode.LLM
            or metadata_mode == TreeMetadataMode.USER
        ):
            content = (
                f"![{self.alt_text}]({self.image})" if self.image else self.alt_text
            )
        else:
            content = self.description if self.description else self.alt_text

        if metadata_mode == TreeMetadataMode.LLM and (
            content in (IMAGE_PLACEHOLDER, IMAGE_NOT_PROCESSABLE)
        ):
            content = ""

        child_content = ""
        if (
            metadata_mode != TreeMetadataMode.NONE
            and metadata_mode != TreeMetadataMode.RAG
        ):
            if self.children:
                child_content = self.text_seperator.join(
                    child.get_content(metadata_mode) for child in self.children
                )

        text = self.text_seperator.join(filter(None, [content, child_content]))
        metadata_str = self.get_metadata_str(mode=metadata_mode).strip()
        return self.text_template.format(
            content=text,
            separator=self.metadata_separator if metadata_str and content else "",
            metadata_str=metadata_str,
        )

    def set_content(self, value: str) -> None:
        """Set the content of the node."""
        self.alt_text = value
