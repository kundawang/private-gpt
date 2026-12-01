"""Tests for the remote ``/tokenize`` tokenizer.

Two local, thread-backed mock services emulate the two wire protocols the
tokenizer supports:

* ``vllm``   -- vLLM style: ``{"model": ..., "prompt": ...}`` /
  ``{"model": ..., "tokens": ...}``;
* ``llama_cpp`` -- llama.cpp server style: ``{"content": ...}`` /
  ``{"tokens": ...}``.

The matrix covers the acceptance criteria:

* both request formats through the restricted probe and through sync/async
  encode/decode (with identical results);
* ``api_base`` values whose path tail is ``/v1`` (the historical
  ``rstrip("v1")`` corruption is also covered by direct normalization tests
  for paths such as ``/api/dev`` and ``/model-v1``);
* error responses (404/422/500) and probe/encode failure fallback;
* timeouts for the data path (sync + async) and for the probe itself;
* endpoint detection for a server that only mounts ``/v1/tokenize``;
* probe security: redirects to another origin are never followed and the API
  key is never written to logs;
* discovery integration: ``_get_tokenizer_mode`` (and the registry factory)
  selects ``remote`` against a working mock service.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from private_gpt.chat.input_models import ModelInfoOutput
from private_gpt.components.llm.discovery import _get_tokenizer_mode
from private_gpt.components.llm.tokenizers.registry import TokenizerRegistry
from private_gpt.components.llm.tokenizers.remote import (
    DIALECT_LLAMA_CPP,
    DIALECT_VLLM,
    RemoteTokenizeTokenizer,
)
from private_gpt.components.model_discovery.url_utils import (
    normalize_tokenizer_api_base,
)

MODEL_ID = "mock-model"
API_KEY = "sk-test-secret-key-0123456789"

# Marker texts understood by the mock services.
SLOW_TEXT = "__slow__"
ERROR_TEXT = "__error__"
REDIRECT_TEXT = "__redirect__"


def fake_tokens(text: str, dialect: str) -> list[int]:
    """Deterministic, dialect-distinct fake token ids (non-whitespace chars)."""
    offset = 1000 if dialect == DIALECT_VLLM else 2000
    return [ord(ch) + offset for ch in text if not ch.isspace()]


def fake_detokenize(ids: list[int], dialect: str) -> str:
    offset = 1000 if dialect == DIALECT_VLLM else 2000
    return "".join(chr(token_id - offset) for token_id in ids)


@dataclass
class RequestRecord:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any] | None


class MockTokenizerState:
    """Shared mutable behaviour/recording state for one mock service."""

    def __init__(
        self,
        dialect: str,
        *,
        serve_root_tokenize: bool = True,
        serve_v1_tokenize: bool = True,
        fail_all_status: int | None = None,
        delay_all: float = 0.0,
        slow_delay: float = 0.5,
        error_status: int = 500,
        redirect_all: str | None = None,
        redirect_on_marker: str | None = None,
    ) -> None:
        self.dialect = dialect
        self.serve_root_tokenize = serve_root_tokenize
        self.serve_v1_tokenize = serve_v1_tokenize
        self.fail_all_status = fail_all_status
        self.delay_all = delay_all
        self.slow_delay = slow_delay
        self.error_status = error_status
        self.redirect_all = redirect_all
        self.redirect_on_marker = redirect_on_marker
        self.records: list[RequestRecord] = []
        self._lock = threading.Lock()

    def record(self, record: RequestRecord) -> None:
        with self._lock:
            self.records.append(record)

    def tokenize_paths(self) -> list[str]:
        return [
            r.path.split("?", 1)[0]
            for r in self.records
            if r.method == "POST" and r.path.split("?", 1)[0].endswith("/tokenize")
        ]

    def bodies_for(self, text: str) -> list[dict[str, Any] | None]:
        return [
            r.body
            for r in self.records
            if r.method == "POST"
            and r.body is not None
            and (r.body.get("prompt") == text or r.body.get("content") == text)
        ]

    def authorization_headers(self) -> list[str | None]:
        return [r.headers.get("Authorization") for r in self.records]


def _make_handler(state: MockTokenizerState) -> type[BaseHTTPRequestHandler]:
    class MockTokenizerHandler(BaseHTTPRequestHandler):
        # Keep the default HTTP/1.0 close-each-connection behaviour so timed-out
        # clients do not leave keep-alive sockets around.
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args
            return

        def _send_json(self, status: int, payload: Any) -> None:
            data = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                # The client (e.g. a timeout test) may already have gone away.
                pass

        def _send_redirect(self, location: str) -> None:
            try:
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return None
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {"_raw": raw.decode("utf-8", errors="replace")}
            return payload if isinstance(payload, dict) else {"_raw": payload}

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/models", "/v1/models"):
                self._send_json(
                    200,
                    {"data": [{"id": MODEL_ID, "object": "model"}]},
                )
                return
            self._send_json(404, {"error": {"message": f"unknown GET {path}"}})

        def do_POST(self) -> None:
            body = self._read_body()
            headers = dict(self.headers)
            state.record(
                RequestRecord(method="POST", path=self.path, headers=headers, body=body)
            )
            path = self.path.split("?", 1)[0].rstrip("/")

            if state.redirect_all is not None and path.endswith("/tokenize"):
                self._send_redirect(state.redirect_all)
                return

            try:
                if path.endswith("/detokenize"):
                    self._handle_detokenize(path, body or {})
                elif path.endswith("/tokenize"):
                    self._handle_tokenize(path, body or {})
                elif path.endswith("/chat/completions") or path.endswith("/responses"):
                    # Discovery's API-type probes are expected to 404 here.
                    self._send_json(404, {"error": {"message": "not implemented"}})
                else:
                    self._send_json(404, {"error": {"message": f"unknown POST {path}"}})
            except Exception as exc:  # mock server must stay up
                self._send_json(
                    500, {"error": {"message": f"mock handler error: {exc}"}}
                )

        def _handle_tokenize(self, path: str, body: dict[str, Any]) -> None:
            if path == "/tokenize" and not state.serve_root_tokenize:
                self._send_json(404, {"detail": "root /tokenize disabled"})
                return
            if path == "/v1/tokenize" and not state.serve_v1_tokenize:
                self._send_json(404, {"detail": "/v1/tokenize disabled"})
                return

            if state.fail_all_status is not None:
                self._send_json(
                    state.fail_all_status,
                    {"error": {"message": "configured failure"}},
                )
                return

            text = (
                body.get("prompt")
                if state.dialect == DIALECT_VLLM
                else body.get("content")
            )
            if state.dialect == DIALECT_VLLM:
                if text is None:
                    self._send_json(422, {"detail": [{"msg": "'prompt' required"}]})
                    return
            else:
                # llama.cpp treats a missing content as tokenizing empty text.
                if text is None:
                    self._send_json(200, {"tokens": []})
                    return

            assert isinstance(text, str)

            if state.redirect_on_marker is not None and text == REDIRECT_TEXT:
                self._send_redirect(state.redirect_on_marker)
                return

            if state.delay_all:
                time.sleep(state.delay_all)
            if text == SLOW_TEXT:
                time.sleep(state.slow_delay)
            if text == ERROR_TEXT:
                self._send_json(
                    state.error_status,
                    {"error": {"message": "tokenize failure marker"}},
                )
                return

            tokens = fake_tokens(text, state.dialect)
            self._send_json(200, {"tokens": tokens, "count": len(tokens)})

        def _handle_detokenize(self, path: str, body: dict[str, Any]) -> None:
            del path
            ids = body.get("tokens")
            if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
                self._send_json(422, {"detail": "'tokens' must be a list of ints"})
                return
            text = fake_detokenize(ids, state.dialect)
            key = "text" if state.dialect == DIALECT_VLLM else "content"
            self._send_json(200, {key: text})

    return MockTokenizerHandler


class MockTokenizerService:
    """A running :class:`ThreadingHTTPServer` backed by a mock state."""

    def __init__(self, dialect: str, **state_kwargs: Any) -> None:
        self.state = MockTokenizerState(dialect, **state_kwargs)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            name=f"mock-tokenizer-{dialect}",
            daemon=True,
        )
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def __enter__(self) -> MockTokenizerService:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


@pytest.fixture
def vllm_service() -> Any:
    service = MockTokenizerService(DIALECT_VLLM)
    yield service
    service.stop()


@pytest.fixture
def llama_service() -> Any:
    service = MockTokenizerService(DIALECT_LLAMA_CPP)
    yield service
    service.stop()


def _model_info() -> ModelInfoOutput:
    return ModelInfoOutput(
        id=MODEL_ID,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        display_name="Mock Model",
        type="model",
        max_tokens=None,
        max_input_tokens=None,
        capabilities=None,
    )


# ---------------------------------------------------------------------------
# URL normalization: the rstrip("v1") regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000"),
        ("http://127.0.0.1:8000/v1/", "http://127.0.0.1:8000"),
        ("http://host/openai/v1", "http://host/openai"),
        ("http://host/openai/v1/", "http://host/openai"),
        # Paths whose tail merely contains v/1 characters must be untouched.
        ("http://host/api/dev", "http://host/api/dev"),
        ("http://host/models-v1", "http://host/models-v1"),
        ("http://host/api/v10", "http://host/api/v10"),
        ("http://host/v", "http://host/v"),
        ("http://host/1", "http://host/1"),
        ("http://host", "http://host"),
        ("http://host/", "http://host"),
    ],
)
def test_normalize_tokenizer_api_base_is_segment_aware(raw: str, expected: str) -> None:
    assert normalize_tokenizer_api_base(raw) == expected


def test_tokenizer_keeps_configured_v1_base_as_probe_candidate() -> None:
    tokenizer = RemoteTokenizeTokenizer(MODEL_ID, "http://127.0.0.1:1234/v1")
    assert tokenizer.api_base == "http://127.0.0.1:1234"
    assert tokenizer.configured_api_base == "http://127.0.0.1:1234/v1"
    assert tokenizer._candidate_bases() == [
        "http://127.0.0.1:1234",
        "http://127.0.0.1:1234/v1",
    ]


# ---------------------------------------------------------------------------
# Two formats x root / trailing /v1 bases, sync + async parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_suffix", ["", "/v1"])
def test_vllm_format_sync_encode_uses_model_prompt(
    vllm_service: MockTokenizerService, base_suffix: str
) -> None:
    base = vllm_service.base_url + base_suffix
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, base, api_key=API_KEY, request_timeout=5.0
    )

    # The availability entry point used by the registry must verify the server.
    assert (
        RemoteTokenizeTokenizer.is_available(
            MODEL_ID, api_base=base, api_key=API_KEY, request_timeout=5.0
        )
        is True
    )

    text = "hello world"
    expected = fake_tokens(text, DIALECT_VLLM)
    assert tokenizer.encode(text) == expected
    # __call__ delegates to encode for a plain string -> one more data request.
    assert tokenizer(text).input_ids == expected

    # The detected dialect/endpoint must be the vLLM root /tokenize even when
    # the configured base ended with /v1 (correct segment-aware normalization).
    assert tokenizer._detected is not None
    assert tokenizer._detected.dialect == DIALECT_VLLM
    assert tokenizer._detected.base_url == vllm_service.base_url

    data_bodies = vllm_service.state.bodies_for(text)
    # One encode() + one __call__() => two detected single-format requests.
    assert len(data_bodies) == 2
    assert all(body == {"model": MODEL_ID, "prompt": text} for body in data_bodies)

    data_paths = [p for p in vllm_service.state.tokenize_paths() if p == "/tokenize"]
    assert data_paths, "expected the real encode to hit the normalized /tokenize"


@pytest.mark.parametrize("base_suffix", ["", "/v1"])
async def test_llama_cpp_format_async_encode_uses_content(
    llama_service: MockTokenizerService, base_suffix: str
) -> None:
    base = llama_service.base_url + base_suffix
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, base, api_key=API_KEY, request_timeout=5.0
    )

    assert await tokenizer.aprobe() is True
    assert tokenizer._detected is not None
    assert tokenizer._detected.dialect == DIALECT_LLAMA_CPP
    assert tokenizer._detected.base_url == llama_service.base_url

    text = "hello world"
    expected = fake_tokens(text, DIALECT_LLAMA_CPP)
    assert await tokenizer.aencode(text) == expected
    # acall delegates to aencode for a plain string -> one more data request.
    assert (await tokenizer.acall(text)).input_ids == expected

    data_bodies = llama_service.state.bodies_for(text)
    assert len(data_bodies) == 2
    assert all(body == {"content": text} for body in data_bodies)
    assert all("model" not in (body or {}) for body in data_bodies)


async def test_sync_and_async_results_match_and_decode_round_trips(
    vllm_service: MockTokenizerService,
    llama_service: MockTokenizerService,
) -> None:
    for service, dialect in (
        (vllm_service, DIALECT_VLLM),
        (llama_service, DIALECT_LLAMA_CPP),
    ):
        tokenizer = RemoteTokenizeTokenizer(
            MODEL_ID, service.base_url, api_key=API_KEY, request_timeout=5.0
        )
        text = "hello"
        expected = fake_tokens(text, dialect)

        sync_ids = tokenizer.encode(text)
        async_ids = await tokenizer.aencode(text)
        assert sync_ids == expected
        assert async_ids == expected

        # Sequence input is encoded item by item, preserving order/results.
        assert tokenizer(["he", "llo"]).input_ids == fake_tokens(
            "he", dialect
        ) + fake_tokens("llo", dialect)
        assert (await tokenizer.acall(["he", "llo"])).input_ids == (
            fake_tokens("he", dialect) + fake_tokens("llo", dialect)
        )

        assert tokenizer.decode(sync_ids) == text
        assert await tokenizer.adecode(async_ids) == text


# ---------------------------------------------------------------------------
# Endpoint detection: /v1-only deployment
# ---------------------------------------------------------------------------


def test_probe_discovers_v1_tokenize_endpoint_when_root_is_404(
    vllm_service: MockTokenizerService,
) -> None:
    vllm_service.state.serve_root_tokenize = False
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID,
        vllm_service.base_url + "/v1",
        api_key=API_KEY,
        request_timeout=5.0,
        probe_timeout=3.0,
    )

    assert tokenizer.probe() is True
    assert tokenizer._detected is not None
    assert tokenizer._detected.base_url == vllm_service.base_url + "/v1"
    assert tokenizer._detected.dialect == DIALECT_VLLM

    assert tokenizer.encode("hello") == fake_tokens("hello", DIALECT_VLLM)
    paths = vllm_service.state.tokenize_paths()
    assert "/tokenize" in paths  # root candidate was tried and 404'd
    assert "/v1/tokenize" in paths  # then the configured prefix worked


# ---------------------------------------------------------------------------
# Error responses and clear fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [404, 422, 500])
def test_error_responses_fail_probe_and_raise_from_encode(
    vllm_service: MockTokenizerService,
    status: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(
        logging.DEBUG, logger="private_gpt.components.llm.tokenizers.remote"
    )
    vllm_service.state.fail_all_status = status

    assert (
        RemoteTokenizeTokenizer.is_available(
            MODEL_ID,
            api_base=vllm_service.base_url,
            api_key=API_KEY,
            probe_timeout=1.0,
        )
        is False
    )

    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, vllm_service.base_url, api_key=API_KEY, request_timeout=1.0
    )
    assert tokenizer.probe() is False

    # Probe failed -> legacy dual-format fallback; every attempt gets the same
    # error status, so the underlying HTTP error is surfaced to the caller.
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        tokenizer.encode("hello")
    assert exc_info.value.response.status_code == status

    # The API key is sent to the configured host...
    assert f"Bearer {API_KEY}" in vllm_service.state.authorization_headers()
    # ...but never appears in captured log output.
    assert API_KEY not in caplog.text


def test_error_marker_returns_500_for_detected_call(
    llama_service: MockTokenizerService,
) -> None:
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, llama_service.base_url, api_key=API_KEY, request_timeout=2.0
    )
    assert tokenizer.probe() is True
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        tokenizer.encode(ERROR_TEXT)
    assert exc_info.value.response.status_code == 500


# ---------------------------------------------------------------------------
# Timeout semantics: data calls keep request_timeout; probe is bounded
# ---------------------------------------------------------------------------


def test_sync_encode_timeout_uses_request_timeout(
    vllm_service: MockTokenizerService,
) -> None:
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, vllm_service.base_url, request_timeout=0.1
    )
    # The probe text is served immediately, so detection succeeds.
    assert tokenizer.probe() is True

    started = time.monotonic()
    with pytest.raises(httpx.TimeoutException):
        tokenizer.encode(SLOW_TEXT)
    elapsed = time.monotonic() - started
    # The 0.1s request timeout must govern the data call (not the 120s default).
    assert elapsed < 2.0


async def test_async_encode_timeout_uses_request_timeout(
    llama_service: MockTokenizerService,
) -> None:
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, llama_service.base_url, request_timeout=0.1
    )
    assert await tokenizer.aprobe() is True

    started = time.monotonic()
    with pytest.raises(httpx.TimeoutException):
        await tokenizer.aencode(SLOW_TEXT)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0


def test_probe_times_out_bounded_and_reports_unavailable(
    vllm_service: MockTokenizerService,
) -> None:
    vllm_service.state.delay_all = 0.6
    started = time.monotonic()
    available = RemoteTokenizeTokenizer.is_available(
        MODEL_ID,
        api_base=vllm_service.base_url,
        api_key=API_KEY,
        probe_timeout=0.1,
    )
    elapsed = time.monotonic() - started
    assert available is False
    # Two dialect candidates x 0.1s each; must not hang on the long default.
    assert elapsed < 5.0


# ---------------------------------------------------------------------------
# Probe security: no redirects to a non-configured origin; no key in logs
# ---------------------------------------------------------------------------


def test_probe_does_not_follow_redirect_to_other_host(
    vllm_service: MockTokenizerService,
    llama_service: MockTokenizerService,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(
        logging.DEBUG, logger="private_gpt.components.llm.tokenizers.remote"
    )
    # The configured service redirects every tokenize probe to the *other*
    # mock service on a different origin (port).
    vllm_service.state.redirect_all = llama_service.base_url + "/tokenize"

    target_before = len(llama_service.state.records)
    available = RemoteTokenizeTokenizer.is_available(
        MODEL_ID,
        api_base=vllm_service.base_url,
        api_key=API_KEY,
        probe_timeout=2.0,
    )
    assert available is False
    # No redirect was followed: the redirect target received no request.
    assert len(llama_service.state.records) == target_before

    # The key was only ever sent to the configured (redirecting) host...
    assert f"Bearer {API_KEY}" in vllm_service.state.authorization_headers()
    # ...and never leaked into logs.
    assert API_KEY not in caplog.text


def test_redirect_response_on_data_call_is_not_followed(
    vllm_service: MockTokenizerService,
    llama_service: MockTokenizerService,
) -> None:
    vllm_service.state.redirect_on_marker = llama_service.base_url + "/tokenize"
    tokenizer = RemoteTokenizeTokenizer(
        MODEL_ID, vllm_service.base_url, api_key=API_KEY, request_timeout=2.0
    )
    assert tokenizer.probe() is True

    target_before = len(llama_service.state.records)
    with pytest.raises(Exception):  # noqa: B017 - 302 with empty body
        tokenizer.encode(REDIRECT_TEXT)
    assert len(llama_service.state.records) == target_before


# ---------------------------------------------------------------------------
# Discovery / registry integration: auto-discovery selects "remote"
# ---------------------------------------------------------------------------


def test_get_tokenizer_mode_selects_remote_for_both_formats(
    vllm_service: MockTokenizerService,
    llama_service: MockTokenizerService,
) -> None:
    model_info = _model_info()
    assert (
        _get_tokenizer_mode([model_info], vllm_service.base_url, API_KEY, timeout=5.0)
        == "remote"
    )
    assert (
        _get_tokenizer_mode([model_info], llama_service.base_url, API_KEY, timeout=5.0)
        == "remote"
    )


def test_registry_builds_working_remote_tokenizer(
    vllm_service: MockTokenizerService,
) -> None:
    tokenizer = TokenizerRegistry.get_tokenizer(
        tokenizer_mode="remote",
        model_id=MODEL_ID,
        api_base=vllm_service.base_url,
        api_key=API_KEY,
        request_timeout=5.0,
    )
    assert isinstance(tokenizer, RemoteTokenizeTokenizer)
    assert tokenizer.encode("hello") == fake_tokens("hello", DIALECT_VLLM)
    assert tokenizer.support_chat_template(tokenizer) is False


@pytest.mark.parametrize("base_suffix", ["", "/v1"])
def test_get_models_marks_discovered_model_with_remote_tokenizer(
    vllm_service: MockTokenizerService, base_suffix: str
) -> None:
    from private_gpt.components.llm.discovery import get_models

    configs = get_models(
        vllm_service.base_url + base_suffix,
        API_KEY,
        timeout=5.0,
        fetch_all_pages=False,
    )
    assert configs
    assert [config.name for config in configs] == [MODEL_ID]
    assert all(config.tokenizer_mode == "remote" for config in configs)

    # The discovery-time tokenizer check must have hit the normalized root
    # /tokenize even when the configured api_base carried a trailing /v1.
    tokenize_paths = vllm_service.state.tokenize_paths()
    assert "/tokenize" in tokenize_paths
    if base_suffix == "/v1":
        assert any(path == "/tokenize" for path in tokenize_paths)


def test_get_tokenizer_mode_falls_back_when_remote_unavailable(
    vllm_service: MockTokenizerService,
) -> None:
    vllm_service.state.fail_all_status = 500
    mode = _get_tokenizer_mode(
        [_model_info()], vllm_service.base_url, API_KEY, timeout=2.0
    )
    assert mode == "default"
