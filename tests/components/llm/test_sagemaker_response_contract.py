"""Contract tests for the hardened SageMaker non-streaming adapter.

The asynchronous ``acomplete`` path used to parse the endpoint body with
``eval``, which allowed a malicious or corrupted response to execute
arbitrary expressions in the service process, and its parsing behaviour
differed from the synchronous ``complete`` path (which used ``json.loads``).

These tests pin the response contract shared by both paths:

* the body must be a JSON array;
* the first element must be an object with a ``generated_text`` field;
* ``generated_text`` must be a string;
* both supported text shapes are handled: prompt echoed with the completion
  (prefix stripped) and completion-only output (returned as-is);
* malformed / wrong-typed / empty responses raise
  :class:`SageMakerResponseError` with a diagnostic, credential-free message;
* response bytes are never evaluated, so side-effect expressions in mocked
  SageMaker responses cannot touch the filesystem.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
import retry_async.api as retry_api
from llama_index.core.llms import ChatMessage

from private_gpt.components.llm.custom import sagemaker as sagemaker_module
from private_gpt.components.llm.custom.sagemaker import (
    SagemakerLLM,
    SageMakerResponseError,
    parse_sagemaker_response,
)

PROMPT = "Answer the question: what is 2 + 2?"
COMPLETION = "The answer is 4."
ENDPOINT_NAME = "test-sagemaker-endpoint"

# A hostile Python expression that would create a marker file if ever
# passed to eval(). It is intentionally not valid JSON.
EVIL_EXPRESSION = "__import__('os').system('touch {marker}')"


# ---------------------------------------------------------------------------
# Fake SageMaker Runtime responses
# ---------------------------------------------------------------------------


class FakeSyncBody:
    """Stand-in for a boto3 ``StreamingBody`` with a synchronous read()."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class FakeSyncSageMakerClient:
    """Mock of the synchronous ``sagemaker-runtime`` boto3 client."""

    def __init__(self, payload: bytes, captured: dict[str, Any]) -> None:
        self._payload = payload
        self._captured = captured
        self.invoke_count = 0

    def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        self.invoke_count += 1
        self._captured.update(kwargs)
        return {"Body": FakeSyncBody(self._payload)}


class FakeAsyncBody:
    """Stand-in for an aiobotocore streaming body with an async read()."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    async def read(self) -> bytes:
        return self._payload


class FakeAsyncSageMakerClient:
    """Mock of the aiobotocore ``sagemaker-runtime`` client."""

    def __init__(self, payload: bytes, captured: dict[str, Any]) -> None:
        self._payload = payload
        self._captured = captured
        self.invoke_count = 0

    async def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        self.invoke_count += 1
        self._captured.update(kwargs)
        return {"Body": FakeAsyncBody(self._payload)}


class FakeAsyncClientContext:
    """Async context manager returned by ``session.create_client``."""

    def __init__(self, client: FakeAsyncSageMakerClient) -> None:
        self._client = client

    async def __aenter__(self) -> FakeAsyncSageMakerClient:
        return self._client

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class FakeAiobotocoreSession:
    """Mock of ``aiobotocore.session.get_session()``."""

    def __init__(self, payload: bytes, captured: dict[str, Any]) -> None:
        self.client = FakeAsyncSageMakerClient(payload, captured)

    def create_client(self, service_name: str, **kwargs: Any) -> FakeAsyncClientContext:
        assert service_name == "sagemaker-runtime"
        return FakeAsyncClientContext(self.client)


def json_body(value: Any) -> bytes:
    """Encode a Python value as the raw JSON response body."""
    return json.dumps(value).encode("utf-8")


# Well-formed contract responses (raw bytes exactly as the endpoint returns).
ECHO_PROMPT_BODY = json_body(
    [{"generated_text": PROMPT + COMPLETION, "some_other_field": "ignored"}]
)
COMPLETION_ONLY_BODY = json_body([{"generated_text": COMPLETION}])
ECHO_WITH_WHITESPACE_BODY = json_body(
    [{"generated_text": PROMPT + "\n\n" + COMPLETION}]
)

GOOD_CASES = [
    pytest.param(ECHO_PROMPT_BODY, COMPLETION, id="prompt-echoed"),
    pytest.param(COMPLETION_ONLY_BODY, COMPLETION, id="completion-only"),
    pytest.param(
        ECHO_WITH_WHITESPACE_BODY, "\n\n" + COMPLETION, id="echo-with-spacing"
    ),
]

# Malformed / contract-violating RAW response bodies served by the mocks.
BAD_BODIES: list[Any] = [
    pytest.param(b"", id="empty-body"),
    pytest.param(b"this is not json", id="malformed-json"),
    pytest.param(
        EVIL_EXPRESSION.format(marker="/tmp/sagemaker-evil-marker").encode(),
        id="python-expression-payload",
    ),
    pytest.param(b"[]", id="empty-array"),
    pytest.param(b"{}", id="object-instead-of-array"),
    pytest.param(b"null", id="null-top-level"),
    pytest.param(b"42", id="number-top-level"),
    pytest.param(b'"a bare JSON string"', id="string-top-level"),
    pytest.param(json_body(["not-an-object"]), id="array-of-strings"),
    pytest.param(json_body([None]), id="array-of-null"),
    pytest.param(json_body([42]), id="array-of-numbers"),
    pytest.param(json_body([{}]), id="missing-generated-text"),
    pytest.param(json_body([{"generated_text": 123}]), id="generated-text-number"),
    pytest.param(json_body([{"generated_text": None}]), id="generated-text-null"),
    pytest.param(
        json_body([{"generated_text": ["nested", "list"]}]),
        id="generated-text-list",
    ),
    pytest.param(
        json_body([{"generated_text": {"nested": "object"}}]),
        id="generated-text-object",
    ),
    pytest.param(b"\xff\xfe\x00invalid-utf8", id="invalid-utf8"),
]


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the 5-20s jitter sleeps from the retry decorators.

    The adapter retries up to five times with a jittered sleep; contract
    failures are deterministic, so tests must not wait on real timers.
    """
    monkeypatch.setattr(retry_api.time, "sleep", lambda _seconds: None)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(retry_api.asyncio, "sleep", _no_sleep)


def _make_llm(completion_to_prompt: Any = None) -> SagemakerLLM:
    return SagemakerLLM(
        endpoint_name=ENDPOINT_NAME,
        temperature=0.0,
        max_new_tokens=16,
        context_window=512,
        completion_to_prompt=completion_to_prompt or (lambda prompt: prompt),
        messages_to_prompt=lambda messages: messages[0].content,
        verbose=False,
    )


def _assert_request_contract(captured: dict[str, Any], expected_prompt: str) -> None:
    assert captured["EndpointName"] == ENDPOINT_NAME
    assert captured["ContentType"] == "application/json"
    request_body = json.loads(captured["Body"])
    assert request_body["inputs"] == expected_prompt
    assert request_body["stream"] is False
    assert request_body["parameters"]["temperature"] == 0.0
    assert request_body["parameters"]["max_new_tokens"] == 16


# ---------------------------------------------------------------------------
# Pure contract parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (json.dumps([{"generated_text": PROMPT + COMPLETION}]), COMPLETION),
        (json.dumps([{"generated_text": COMPLETION}]), COMPLETION),
        (json.dumps([{"generated_text": PROMPT + "  tail"}]), "  tail"),
        (json.dumps([{"generated_text": ""}]), ""),
        (ECHO_PROMPT_BODY, COMPLETION),  # bytes input is accepted
    ],
)
def test_parse_accepts_the_two_supported_text_shapes(
    payload: str | bytes, expected: str
) -> None:
    assert parse_sagemaker_response(payload, PROMPT) == expected


def test_parse_prompt_without_exact_echo_returns_full_text() -> None:
    # The model returned a completion that does not prefix-match the prompt;
    # do not slice by length, return the whole generated_text.
    generated = "Here is the answer: 4."
    assert (
        parse_sagemaker_response(json_body([{"generated_text": generated}]), PROMPT)
        == generated
    )


@pytest.mark.parametrize("bad_body", BAD_BODIES)
def test_parse_rejects_every_contract_violation(bad_body: bytes) -> None:
    with pytest.raises(SageMakerResponseError) as exc_info:
        parse_sagemaker_response(bad_body, PROMPT)

    message = str(exc_info.value)
    assert "SageMaker" in message
    # The diagnostic must never carry credential material.
    for secret_marker in (
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "SECRET_ACCESS_KEY",
    ):
        assert secret_marker not in message


def test_parse_error_for_empty_array_is_actionable() -> None:
    with pytest.raises(SageMakerResponseError, match="empty"):
        parse_sagemaker_response(b"[]", PROMPT)


def test_parse_error_for_wrong_field_type_names_the_type() -> None:
    with pytest.raises(SageMakerResponseError, match="string") as exc_info:
        parse_sagemaker_response(json_body([{"generated_text": 7}]), PROMPT)
    assert "int" in str(exc_info.value)


def test_parse_error_for_missing_field_lists_present_keys() -> None:
    with pytest.raises(SageMakerResponseError, match="generated_text") as exc_info:
        parse_sagemaker_response(json_body([{"outputs": "x"}]), PROMPT)
    assert "outputs" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Synchronous complete() through the decorated public method
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("payload", "expected"), GOOD_CASES)
def test_sync_complete_returns_validated_text(payload: bytes, expected: str) -> None:
    llm = _make_llm()
    captured: dict[str, Any] = {}
    fake_client = FakeSyncSageMakerClient(payload, captured)
    llm._boto_client = fake_client  # type: ignore[assignment]

    response = llm.complete(PROMPT)

    assert response.text == expected
    assert fake_client.invoke_count == 1
    _assert_request_contract(captured, PROMPT)


@pytest.mark.parametrize("bad_body", BAD_BODIES)
def test_sync_complete_raises_diagnostic_model_error(bad_body: bytes) -> None:
    llm = _make_llm()
    captured: dict[str, Any] = {}
    fake_client = FakeSyncSageMakerClient(bad_body, captured)
    llm._boto_client = fake_client  # type: ignore[assignment]

    with pytest.raises(SageMakerResponseError):
        llm.complete(PROMPT)


def test_sync_evil_expression_with_side_effect_is_never_executed(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "sync-pwned-marker"
    evil_body = EVIL_EXPRESSION.format(marker=str(marker)).encode("utf-8")

    llm = _make_llm()
    captured: dict[str, Any] = {}
    llm._boto_client = FakeSyncSageMakerClient(evil_body, captured)  # type: ignore[assignment]

    with pytest.raises(SageMakerResponseError):
        llm.complete(PROMPT)

    assert not marker.exists()


def test_sync_complete_formatted_true_skips_prompt_templating() -> None:
    def templated(prompt: str) -> str:
        return f"[chat-template]{prompt}"

    llm = _make_llm(completion_to_prompt=templated)
    captured: dict[str, Any] = {}
    # The caller already applied the chat template; the endpoint must receive
    # this exact prompt and the completion must be extracted from it.
    already_formatted = "USER: hi\nASSISTANT:"
    llm._boto_client = FakeSyncSageMakerClient(
        json_body([{"generated_text": already_formatted + " hello"}]),
        captured,
    )  # type: ignore[assignment]

    response = llm.complete(already_formatted, formatted=True)

    assert response.text == " hello"
    assert json.loads(captured["Body"])["inputs"] == already_formatted


def test_sync_chat_runs_messages_to_prompt_then_complete() -> None:
    llm = _make_llm()
    captured: dict[str, Any] = {}
    llm._boto_client = FakeSyncSageMakerClient(ECHO_PROMPT_BODY, captured)  # type: ignore[assignment]

    chat_response = llm.chat([ChatMessage(role="user", content=PROMPT)])

    assert chat_response.message.content == COMPLETION
    assert json.loads(captured["Body"])["inputs"] == PROMPT


# ---------------------------------------------------------------------------
# Asynchronous acomplete() through the decorated public method
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("payload", "expected"), GOOD_CASES)
async def test_async_acomplete_returns_validated_text(
    payload: bytes, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _make_llm()
    captured: dict[str, Any] = {}
    session = FakeAiobotocoreSession(payload, captured)
    monkeypatch.setattr(sagemaker_module, "get_session", lambda: session)

    response = await llm.acomplete(PROMPT)

    assert response.text == expected
    assert session.client.invoke_count == 1
    _assert_request_contract(captured, PROMPT)


@pytest.mark.parametrize("bad_body", BAD_BODIES)
async def test_async_acomplete_raises_diagnostic_model_error(
    bad_body: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _make_llm()
    captured: dict[str, Any] = {}
    session = FakeAiobotocoreSession(bad_body, captured)
    monkeypatch.setattr(sagemaker_module, "get_session", lambda: session)

    with pytest.raises(SageMakerResponseError):
        await llm.acomplete(PROMPT)


async def test_async_evil_expression_with_side_effect_is_never_executed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "async-pwned-marker"
    evil_body = EVIL_EXPRESSION.format(marker=str(marker)).encode("utf-8")

    llm = _make_llm()
    captured: dict[str, Any] = {}
    session = FakeAiobotocoreSession(evil_body, captured)
    monkeypatch.setattr(sagemaker_module, "get_session", lambda: session)

    with pytest.raises(SageMakerResponseError):
        await llm.acomplete(PROMPT)

    assert not marker.exists()


async def test_async_acomplete_formatted_true_skips_prompt_templating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def templated(prompt: str) -> str:
        return f"[chat-template]{prompt}"

    llm = _make_llm(completion_to_prompt=templated)
    captured: dict[str, Any] = {}
    already_formatted = "USER: hi\nASSISTANT:"
    session = FakeAiobotocoreSession(
        json_body([{"generated_text": already_formatted + " hello"}]), captured
    )
    monkeypatch.setattr(sagemaker_module, "get_session", lambda: session)

    response = await llm.acomplete(already_formatted, formatted=True)

    assert response.text == " hello"
    assert json.loads(captured["Body"])["inputs"] == already_formatted


# ---------------------------------------------------------------------------
# Sync/async consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("payload", "expected"), GOOD_CASES)
async def test_sync_and_async_results_are_identical(
    payload: bytes, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _make_llm()

    sync_captured: dict[str, Any] = {}
    llm._boto_client = FakeSyncSageMakerClient(payload, sync_captured)  # type: ignore[assignment]
    sync_response = llm.complete(PROMPT)

    async_captured: dict[str, Any] = {}
    monkeypatch.setattr(
        sagemaker_module,
        "get_session",
        lambda: FakeAiobotocoreSession(payload, async_captured),
    )
    async_response = await llm.acomplete(PROMPT)

    assert sync_response.text == async_response.text == expected
    assert json.loads(sync_captured["Body"]) == json.loads(async_captured["Body"])


@pytest.mark.parametrize(
    "bad_body",
    [
        b"[]",
        json_body([{"unexpected": "shape"}]),
        json_body([{"generated_text": 42}]),
        EVIL_EXPRESSION.format(marker="/tmp/parity-evil-marker").encode(),
    ],
)
async def test_sync_and_async_fail_with_the_same_contract_error(
    bad_body: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _make_llm()

    llm._boto_client = FakeSyncSageMakerClient(bad_body, {})  # type: ignore[assignment]
    with pytest.raises(SageMakerResponseError) as sync_exc:
        llm.complete(PROMPT)

    monkeypatch.setattr(
        sagemaker_module,
        "get_session",
        lambda: FakeAiobotocoreSession(bad_body, {}),
    )
    with pytest.raises(SageMakerResponseError) as async_exc:
        await llm.acomplete(PROMPT)

    assert type(sync_exc.value) is type(async_exc.value)
    assert str(sync_exc.value) == str(async_exc.value)


# ---------------------------------------------------------------------------
# Static guard: no response byte is ever eval'd
# ---------------------------------------------------------------------------


def test_adapter_source_contains_no_eval_call() -> None:
    source_path = Path(sagemaker_module.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    eval_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "eval"
    ]
    assert eval_calls == [], "SageMaker adapter must never call eval() on responses"
