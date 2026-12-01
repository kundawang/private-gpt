from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

OPENAI_API_HOST = "api.openai.com"

#: Path segment conventionally used by OpenAI-compatible APIs. The root-style
#: ``/tokenize`` endpoints shipped by vLLM and llama.cpp live outside this
#: segment, so a trailing ``/v1`` is stripped before probing those endpoints.
V1_PATH_SEGMENT = "v1"


def _with_scheme(value: str) -> str:
    value = value.strip()
    if "://" in value:
        return value
    return f"https://{value}"


def normalize_api_base(value: str) -> str:
    parts = urlsplit(_with_scheme(value).rstrip("/"))
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            "",
            "",
        )
    )


def strip_trailing_path_segment(url: str, segment: str = V1_PATH_SEGMENT) -> str:
    """Remove exactly one trailing path segment equal to ``segment``.

    ``str.rstrip("v1")`` removes *any* trailing character belonging to the
    set ``{v, 1}``, which corrupts legitimate bases such as
    ``https://host/api/dev`` (becomes ``/api/de``) or
    ``https://host/models-v1`` (becomes ``/models-``). This helper is
    segment-aware: only a final path component that matches ``segment``
    (case-insensitively) is removed. Query and fragment are dropped to keep
    the result a clean base URL.
    """
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if not path:
        return urlunsplit((parts.scheme, parts.netloc, "", "", ""))

    last_slash = path.rfind("/")
    last_segment = path[last_slash + 1 :]
    if last_segment.lower() == segment.lower():
        path = path[:last_slash]
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def normalize_tokenizer_api_base(value: str) -> str:
    """Normalize an ``api_base`` for the root-style remote ``/tokenize`` API.

    The configured base is normalized and a single trailing ``/v1`` segment
    is removed so that vLLM/llama.cpp-style root ``/tokenize`` endpoints are
    addressed correctly. Bases whose final segment merely *contains* ``v`` or
    ``1`` (e.g. ``/dev``, ``/model-v1``, ``/v10``) are preserved untouched.
    """
    return strip_trailing_path_segment(normalize_api_base(value))


def api_base_host(value: str | None) -> str | None:
    if not value:
        return None
    parts = urlsplit(_with_scheme(value))
    return parts.hostname.lower() if parts.hostname else None


def is_openai_api_base(value: str | None) -> bool:
    return api_base_host(value) == OPENAI_API_HOST
