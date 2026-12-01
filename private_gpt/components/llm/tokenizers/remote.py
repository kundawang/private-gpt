"""Remote tokenizer backed by HTTP ``/tokenize`` and ``/detokenize`` endpoints.

Two wire dialects are supported:

- vLLM: ``POST /tokenize`` with ``{"model": ..., "prompt": ...}`` and
  ``POST /detokenize`` with ``{"model": ..., "tokens": ...}``;
- llama.cpp server: ``POST /tokenize`` with ``{"content": ...}`` and
  ``POST /detokenize`` with ``{"tokens": ...}``.

Because deployments differ in where the tokenize endpoints are mounted
(root ``/tokenize`` vs. OpenAI-style ``/v1/tokenize``) and in the request
shape they accept, the tokenizer runs a small *restricted probe* (a single
short tokenization of a fixed probe string) before its first real call. The
probe walks a short, ordered list of ``(base, dialect)`` candidates and
remembers the first combination that returns a non-empty token list. When no
candidate verifies, the tokenizer falls back to the original best-effort
dual-format request loop and lets the underlying HTTP error surface.

Security notes:

- The probe never follows redirects (``follow_redirects=False``), so it can
  never be redirected to a host that was not configured as ``api_base``.
- Logs only ever contain URLs, dialect names and exception classes; the
  ``Authorization`` header (and therefore the API key) is never logged.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from private_gpt.components.llm.tokenizers.tokenizer_base import (
    AsyncTokenizerBase,
    TokenizedInput,
)
from private_gpt.components.model_discovery.url_utils import (
    normalize_api_base,
    normalize_tokenizer_api_base,
)

if TYPE_CHECKING:
    from private_gpt.components.llm.tokenizers.tokenizer_base import (
        AudioLike,
        ImageLike,
        TextLike,
    )

logger = logging.getLogger(__name__)

#: Fixed, minimal text used by the availability/detection probe. It is a
#: normal word so every real tokenizer returns at least one token, while
#: servers that silently tokenize an empty/missing field return an empty list
#: and are correctly rejected.
PROBE_TEXT = "tokenizer probe"

#: Default total budget (seconds) for the whole restricted probe across all
#: endpoint/dialect candidates. The probe is meant to be cheap and bounded;
#: real encode/decode calls keep using ``request_timeout`` unchanged.
DEFAULT_PROBE_TIMEOUT = 3.0

DIALECT_VLLM = "vllm"
DIALECT_LLAMA_CPP = "llama_cpp"
_DIALECTS = (DIALECT_VLLM, DIALECT_LLAMA_CPP)


@dataclass(frozen=True)
class DetectedEndpoint:
    """The verified ``(base URL, wire dialect)`` used for remote calls."""

    base_url: str
    dialect: str

    @property
    def tokenize_url(self) -> str:
        return f"{self.base_url}/tokenize"

    @property
    def detokenize_url(self) -> str:
        return f"{self.base_url}/detokenize"


def redact_url_for_log(value: str | None) -> str:
    """Return ``value`` without any userinfo (``user:pass@``) component."""
    if not value:
        return "<empty>"
    try:
        parts = urlsplit(value)
        if parts.hostname is None:
            return value
        netloc = parts.hostname
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return "<unparseable-url>"


class RemoteTokenizeTokenizer(AsyncTokenizerBase):
    """Tokenizer backed by remote ``/tokenize`` and ``/detokenize`` endpoints.

    Supports the current wire formats exposed by:
    - vLLM: `POST /tokenize` with `{"model": ..., "prompt": ...}`
    - llama.cpp server: `POST /tokenize` with `{"content": ...}`
    """

    TOKENIZE_ENDPOINT = "/tokenize"
    DETOKENIZE_ENDPOINT = "/detokenize"

    def __init__(
        self,
        model_id: str,
        api_base: str,
        api_key: str | None = None,
        request_timeout: float = 120.0,
        probe_timeout: float | None = None,
    ) -> None:
        self.model_id = model_id
        # Segment-aware normalization: a trailing "/v1" segment is removed so
        # root-style /tokenize endpoints are reached, while paths that merely
        # end in characters "v"/"1" (e.g. /api/dev, /model-v1) are preserved.
        self.api_base = normalize_tokenizer_api_base(api_base)
        # The configured base normalized only for slashes/scheme; it retains a
        # trailing "/v1" and is used as a probe candidate for deployments that
        # mount /tokenize under the OpenAI-style prefix.
        self.configured_api_base = normalize_api_base(api_base)
        self.api_key = api_key
        self.request_timeout = request_timeout
        # None -> a short bounded probe timeout derived from request_timeout.
        self.probe_timeout = probe_timeout
        self._detected: DetectedEndpoint | None = None
        self._probe_completed = False

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        api_base: str,
        api_key: str | None = None,
        request_timeout: float = 120.0,
        probe_timeout: float | None = None,
        **kwargs: Any,
    ) -> RemoteTokenizeTokenizer:
        del kwargs
        return cls(
            model_id=model_id,
            api_base=api_base,
            api_key=api_key,
            request_timeout=request_timeout,
            probe_timeout=probe_timeout,
        )

    @classmethod
    def is_available(cls, model_id: str, **kwargs: Any) -> bool:
        """Return True when a restricted probe verifies a remote tokenizer.

        Performs the same bounded probe as :meth:`probe` on a throwaway
        instance. Never raises: any configuration/network/protocol failure is
        logged at debug/warning level (without the API key) and results in
        ``False`` so discovery can fall back to another tokenizer mode.
        """
        api_base = kwargs.get("api_base")
        if not isinstance(api_base, str) or not api_base.strip():
            logger.debug(
                "RemoteTokenizeTokenizer unavailable for model '%s': no api_base",
                model_id,
            )
            return False

        probe_timeout = kwargs.get("probe_timeout")
        if probe_timeout is None:
            # Discovery callers may pass the generic discovery timeout as
            # ``timeout``; accept it as the probe budget.
            probe_timeout = kwargs.get("timeout")

        try:
            tokenizer = cls(
                model_id=model_id,
                api_base=api_base,
                api_key=kwargs.get("api_key"),
                request_timeout=float(kwargs.get("request_timeout", 120.0)),
                probe_timeout=(
                    float(probe_timeout) if probe_timeout is not None else None
                ),
            )
            return tokenizer.probe()
        except Exception as exc:  # availability probe must stay boolean
            logger.warning(
                "Remote tokenizer probe failed for model '%s' at %s: %s",
                model_id,
                redact_url_for_log(api_base),
                type(exc).__name__,
            )
            return False

    @property
    def all_special_tokens(self) -> list[str]:
        return []

    @property
    def all_special_ids(self) -> list[int]:
        return []

    @property
    def bos_token_id(self) -> int:
        raise NotImplementedError(
            "RemoteTokenizeTokenizer does not expose BOS token id"
        )

    @property
    def eos_token_id(self) -> int:
        raise NotImplementedError(
            "RemoteTokenizeTokenizer does not expose EOS token id"
        )

    @property
    def is_fast(self) -> bool:
        return False

    @property
    def vocab_size(self) -> int:
        return 0

    @property
    def max_token_id(self) -> int:
        return 0

    @property
    def is_multimodal(self) -> bool:
        return False

    def __call__(
        self,
        texts: TextLike | None = None,
        images: ImageLike | None = None,
        audios: AudioLike | None = None,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> TokenizedInput:
        del add_special_tokens, truncation, max_length, kwargs

        if images or audios:
            raise NotImplementedError(
                "RemoteTokenizeTokenizer only supports text tokenization"
            )
        if texts is None:
            return TokenizedInput(input_ids=[])

        if isinstance(texts, str):
            return TokenizedInput(input_ids=self.encode(texts))

        if isinstance(texts, Sequence):
            input_ids: list[int] = []
            for text in texts:
                input_ids.extend(self.encode(str(text)))
            return TokenizedInput(input_ids=input_ids)

        return TokenizedInput(input_ids=self.encode(str(texts)))

    def get_vocab(self) -> dict[str, int]:
        raise NotImplementedError(
            "RemoteTokenizeTokenizer does not expose a local vocabulary"
        )

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def support_chat_template(self, tokenizer: Any) -> bool:
        # Remote /tokenize servers only expose tokenization, not the model's
        # Jinja chat template; callers must use the local prompt formatter.
        del tokenizer
        return False

    def encode(self, text: str, add_special_tokens: bool | None = None) -> list[int]:
        del add_special_tokens
        detection = self._ensure_detected_sync()
        if detection is not None:
            response = self._post_tokenize_detected(text, detection)
        else:
            # Probe did not verify an endpoint/protocol: preserve the original
            # best-effort dual-format behavior and its error propagation.
            response = self._post_tokenize(text)
        return self._extract_tokens(response)

    def apply_chat_template(
        self,
        conversation: list[dict[str, str | list[dict[str, str]]]],
        tools: list[dict[str, Any]] | None = None,
        documents: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> list[int] | str:
        del conversation, tools, documents, kwargs
        raise NotImplementedError(
            "RemoteTokenizeTokenizer cannot render chat templates locally"
        )

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def decode(self, ids: list[int] | int, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        token_ids = [ids] if isinstance(ids, int) else ids
        detection = self._ensure_detected_sync()
        if detection is not None:
            response = self._post_detokenize_detected(token_ids, detection)
        else:
            response = self._post_detokenize(token_ids)
        return self._extract_text(response)

    def convert_ids_to_tokens(
        self,
        ids: list[int],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        del skip_special_tokens
        raise NotImplementedError(
            "RemoteTokenizeTokenizer does not expose piecewise token strings"
        )

    async def acall(
        self,
        texts: TextLike | None = None,
        images: ImageLike | None = None,
        audios: AudioLike | None = None,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> TokenizedInput:
        del add_special_tokens, truncation, max_length, kwargs

        if images or audios:
            raise NotImplementedError(
                "RemoteTokenizeTokenizer only supports text tokenization"
            )
        if texts is None:
            return TokenizedInput(input_ids=[])

        if isinstance(texts, str):
            return TokenizedInput(input_ids=await self.aencode(texts))

        if isinstance(texts, Sequence):
            input_ids: list[int] = []
            for text in texts:
                input_ids.extend(await self.aencode(str(text)))
            return TokenizedInput(input_ids=input_ids)

        return TokenizedInput(input_ids=await self.aencode(str(texts)))

    async def aencode(
        self, text: str, add_special_tokens: bool | None = None
    ) -> list[int]:
        del add_special_tokens
        detection = await self._aensure_detected()
        if detection is not None:
            response = await self._apost_tokenize_detected(text, detection)
        else:
            response = await self._apost_tokenize(text)
        return self._extract_tokens(response)

    async def adecode(
        self, ids: list[int] | int, skip_special_tokens: bool = True
    ) -> str:
        del skip_special_tokens
        token_ids = [ids] if isinstance(ids, int) else ids
        detection = await self._aensure_detected()
        if detection is not None:
            response = await self._apost_detokenize_detected(token_ids, detection)
        else:
            response = await self._apost_detokenize(token_ids)
        return self._extract_text(response)

    async def aapply_chat_template(
        self,
        conversation: list[dict[str, str | list[dict[str, str]]]],
        tools: list[dict[str, Any]] | None = None,
        documents: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> list[int] | str:
        del conversation, tools, documents, kwargs
        raise NotImplementedError(
            "RemoteTokenizeTokenizer cannot render chat templates locally"
        )

    # ------------------------------------------------------------------
    # Restricted endpoint/protocol probe
    # ------------------------------------------------------------------

    def probe(self) -> bool:
        """Run the restricted probe and cache the verified endpoint.

        Returns ``True`` when at least one candidate returned usable tokens.
        Safe to call repeatedly; the probe runs at most once per instance.
        """
        if self._probe_completed:
            return self._detected is not None

        detection = self._run_probe()
        self._record_probe_result(detection)
        return detection is not None

    async def aprobe(self) -> bool:
        """Async variant of :meth:`probe`."""
        if self._probe_completed:
            return self._detected is not None

        detection = await self._arun_probe()
        self._record_probe_result(detection)
        return detection is not None

    def _record_probe_result(self, detection: DetectedEndpoint | None) -> None:
        self._detected = detection
        self._probe_completed = True
        if detection is None:
            logger.warning(
                "Remote tokenizer probe could not verify a /tokenize endpoint "
                "for model '%s' at %s; falling back to best-effort request "
                "formats. The tokenizer will report the underlying HTTP error "
                "if tokenization still fails.",
                self.model_id,
                redact_url_for_log(self.api_base),
            )
        else:
            logger.info(
                "Remote tokenizer probe selected dialect=%s endpoint=%s",
                detection.dialect,
                redact_url_for_log(detection.tokenize_url),
            )

    def _ensure_detected_sync(self) -> DetectedEndpoint | None:
        if not self._probe_completed:
            self.probe()
        return self._detected

    async def _aensure_detected(self) -> DetectedEndpoint | None:
        if not self._probe_completed:
            await self.aprobe()
        return self._detected

    def _probe_timeout_seconds(self) -> float:
        """Total probe budget in seconds (split across all candidates)."""
        if self.probe_timeout is not None and self.probe_timeout > 0:
            return float(self.probe_timeout)
        return min(float(self.request_timeout), DEFAULT_PROBE_TIMEOUT)

    def _candidate_bases(self) -> list[str]:
        bases = [self.api_base]
        if self.configured_api_base != self.api_base:
            bases.append(self.configured_api_base)
        return bases

    def _probe_attempts(self) -> list[tuple[str, str, dict[str, Any]]]:
        attempts: list[tuple[str, str, dict[str, Any]]] = []
        for base in self._candidate_bases():
            for dialect in _DIALECTS:
                attempts.append(
                    (
                        f"{base}{self.TOKENIZE_ENDPOINT}",
                        dialect,
                        self._tokenize_payload(PROBE_TEXT, dialect),
                    )
                )
        return attempts

    def _run_probe(self) -> DetectedEndpoint | None:
        deadline = time.monotonic() + self._probe_timeout_seconds()
        attempts = self._probe_attempts()
        try:
            with httpx.Client(follow_redirects=False) as client:
                for url, dialect, payload in attempts:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    detection = self._probe_attempt(
                        client, url, dialect, payload, timeout=remaining
                    )
                    if detection is not None:
                        return detection
        except httpx.HTTPError as exc:
            logger.debug(
                "Remote tokenizer probe client failed for %s: %s",
                redact_url_for_log(self.api_base),
                type(exc).__name__,
            )
        return None

    async def _arun_probe(self) -> DetectedEndpoint | None:
        deadline = time.monotonic() + self._probe_timeout_seconds()
        attempts = self._probe_attempts()
        try:
            async with httpx.AsyncClient(follow_redirects=False) as client:
                for url, dialect, payload in attempts:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    detection = await self._aprobe_attempt(
                        client, url, dialect, payload, timeout=remaining
                    )
                    if detection is not None:
                        return detection
        except httpx.HTTPError as exc:
            logger.debug(
                "Remote tokenizer async probe client failed for %s: %s",
                redact_url_for_log(self.api_base),
                type(exc).__name__,
            )
        return None

    def _probe_attempt(
        self,
        client: httpx.Client,
        url: str,
        dialect: str,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> DetectedEndpoint | None:
        try:
            response = client.post(
                url, json=payload, headers=self._headers(), timeout=timeout
            )
        except httpx.HTTPError as exc:
            logger.debug(
                "Tokenizer probe %s %s failed: %s",
                dialect,
                redact_url_for_log(url),
                type(exc).__name__,
            )
            return None
        return self._evaluate_probe_response(response, url, dialect)

    async def _aprobe_attempt(
        self,
        client: httpx.AsyncClient,
        url: str,
        dialect: str,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> DetectedEndpoint | None:
        try:
            response = await client.post(
                url, json=payload, headers=self._headers(), timeout=timeout
            )
        except httpx.HTTPError as exc:
            logger.debug(
                "Tokenizer async probe %s %s failed: %s",
                dialect,
                redact_url_for_log(url),
                type(exc).__name__,
            )
            return None
        return self._evaluate_probe_response(response, url, dialect)

    def _evaluate_probe_response(
        self,
        response: httpx.Response,
        url: str,
        dialect: str,
    ) -> DetectedEndpoint | None:
        # Never follow redirects (the client is configured not to); treat
        # redirects and error statuses as unsuccessful candidates.
        if response.is_redirect or response.status_code >= 400:
            logger.debug(
                "Tokenizer probe %s %s returned HTTP %s",
                dialect,
                redact_url_for_log(url),
                response.status_code,
            )
            return None
        try:
            payload = response.json()
        except ValueError:
            logger.debug(
                "Tokenizer probe %s %s returned non-JSON response",
                dialect,
                redact_url_for_log(url),
            )
            return None
        tokens = self._coerce_nonempty_tokens(payload)
        if tokens is None:
            logger.debug(
                "Tokenizer probe %s %s did not return non-empty tokens",
                dialect,
                redact_url_for_log(url),
            )
            return None
        base_url = url[: -len(self.TOKENIZE_ENDPOINT)]
        return DetectedEndpoint(base_url=base_url, dialect=dialect)

    # ------------------------------------------------------------------
    # Request builders and HTTP calls
    # ------------------------------------------------------------------

    def _tokenize_payload(self, text: str, dialect: str) -> dict[str, Any]:
        if dialect == DIALECT_VLLM:
            return {"model": self.model_id, "prompt": text}
        return {"content": text}

    def _detokenize_payload(self, token_ids: list[int], dialect: str) -> dict[str, Any]:
        if dialect == DIALECT_VLLM:
            return {"model": self.model_id, "tokens": token_ids}
        return {"tokens": token_ids}

    def _post_tokenize_detected(self, text: str, detection: DetectedEndpoint) -> Any:
        response = httpx.post(
            detection.tokenize_url,
            json=self._tokenize_payload(text, detection.dialect),
            headers=self._headers(),
            timeout=self.request_timeout,
            follow_redirects=False,
        )
        response.raise_for_status()
        return response.json()

    def _post_detokenize_detected(
        self, token_ids: list[int], detection: DetectedEndpoint
    ) -> Any:
        response = httpx.post(
            detection.detokenize_url,
            json=self._detokenize_payload(token_ids, detection.dialect),
            headers=self._headers(),
            timeout=self.request_timeout,
            follow_redirects=False,
        )
        response.raise_for_status()
        return response.json()

    async def _apost_tokenize_detected(
        self, text: str, detection: DetectedEndpoint
    ) -> Any:
        async with httpx.AsyncClient(follow_redirects=False) as client:
            response = await client.post(
                detection.tokenize_url,
                json=self._tokenize_payload(text, detection.dialect),
                headers=self._headers(),
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            return response.json()

    async def _apost_detokenize_detected(
        self, token_ids: list[int], detection: DetectedEndpoint
    ) -> Any:
        async with httpx.AsyncClient(follow_redirects=False) as client:
            response = await client.post(
                detection.detokenize_url,
                json=self._detokenize_payload(token_ids, detection.dialect),
                headers=self._headers(),
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            return response.json()

    def _post_tokenize(self, text: str) -> Any:
        tokenize_url = self._build_url(self.TOKENIZE_ENDPOINT)
        last_error: Exception | None = None

        for payload in (
            {"model": self.model_id, "prompt": text},
            {"content": text},
        ):
            try:
                response = httpx.post(
                    tokenize_url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self.request_timeout,
                    follow_redirects=False,
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError as e:
                last_error = e

        if last_error is None:
            raise ValueError("Remote tokenization failed without an HTTP error")
        raise last_error

    def _post_detokenize(self, token_ids: list[int]) -> Any:
        detokenize_url = self._build_url(self.DETOKENIZE_ENDPOINT)
        last_error: Exception | None = None

        for payload in (
            {"model": self.model_id, "tokens": token_ids},
            {"tokens": token_ids},
        ):
            try:
                response = httpx.post(
                    detokenize_url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self.request_timeout,
                    follow_redirects=False,
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError as e:
                last_error = e

        if last_error is None:
            raise ValueError("Remote detokenization failed without an HTTP error")
        raise last_error

    async def _apost_tokenize(self, text: str) -> Any:
        tokenize_url = self._build_url(self.TOKENIZE_ENDPOINT)
        last_error: Exception | None = None

        async with httpx.AsyncClient(follow_redirects=False) as client:
            for payload in (
                {"model": self.model_id, "prompt": text},
                {"content": text},
            ):
                try:
                    response = await client.post(
                        tokenize_url,
                        json=payload,
                        headers=self._headers(),
                        timeout=self.request_timeout,
                    )
                    response.raise_for_status()
                    return response.json()
                except httpx.HTTPError as e:
                    last_error = e

        if last_error is None:
            raise ValueError("Remote tokenization failed without an HTTP error")
        raise last_error

    async def _apost_detokenize(self, token_ids: list[int]) -> Any:
        detokenize_url = self._build_url(self.DETOKENIZE_ENDPOINT)
        last_error: Exception | None = None

        async with httpx.AsyncClient(follow_redirects=False) as client:
            for payload in (
                {"model": self.model_id, "tokens": token_ids},
                {"tokens": token_ids},
            ):
                try:
                    response = await client.post(
                        detokenize_url,
                        json=payload,
                        headers=self._headers(),
                        timeout=self.request_timeout,
                    )
                    response.raise_for_status()
                    return response.json()
                except httpx.HTTPError as e:
                    last_error = e

        if last_error is None:
            raise ValueError("Remote detokenization failed without an HTTP error")
        raise last_error

    def _build_url(self, path: str) -> str:
        return f"{self.api_base}/{path.lstrip('/')}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _coerce_nonempty_tokens(payload: Any) -> list[int] | None:
        if isinstance(payload, dict):
            tokens = payload.get("tokens")
            if (
                isinstance(tokens, list)
                and len(tokens) > 0
                and all(
                    isinstance(token, int) and not isinstance(token, bool)
                    for token in tokens
                )
            ):
                return tokens
        return None

    @staticmethod
    def _extract_tokens(payload: Any) -> list[int]:
        if isinstance(payload, dict):
            tokens = payload.get("tokens")
            if isinstance(tokens, list) and all(
                isinstance(token, int) for token in tokens
            ):
                return tokens
        raise ValueError(
            "Remote tokenizer response did not contain a valid 'tokens' field"
        )

    @staticmethod
    def _extract_text(payload: Any) -> str:
        if isinstance(payload, dict):
            for key in ("content", "text"):
                value = payload.get(key)
                if isinstance(value, str):
                    return value
        raise ValueError(
            "Remote detokenize response did not contain a supported text field"
        )
