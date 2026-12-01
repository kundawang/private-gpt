import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider
from private_gpt.components.web.web_search.providers.cached import CachedProvider


class CountingMockProvider(BaseWebSearchProvider):
    """Mock provider that counts upstream calls and tags results by source."""

    def __init__(
        self,
        name: str,
        delay: float = 0.0,
        fail_times: int = 0,
    ) -> None:
        self._name = name
        self._delay = delay
        self._fail_times = fail_times
        self.calls = 0

    async def make_query(
        self, query: str, num_links: int = 10, **kwargs: Any
    ) -> list[WebSearchResult]:
        self.calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._fail_times > 0:
            self._fail_times -= 1
            raise RuntimeError(f"{self._name} upstream failure")
        return [
            WebSearchResult(
                idx=i + 1,
                title=f"{self._name} result {i + 1} for '{query}'",
                url=f"https://{self._name}.example.com/{i + 1}",
                description=f"Result {i + 1} from {self._name}",
                age="1 day ago",
            )
            for i in range(num_links)
        ]

    async def close(self) -> None:
        pass


def _cache_files(cache_dir: Path) -> list[Path]:
    return list(cache_dir.glob("*.json"))


def _assert_valid_cache_file(path: Path) -> None:
    """The file must be complete, valid JSON with the expected payload."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    assert isinstance(payload["created_at"], int | float)
    assert isinstance(payload["results"], list)
    for item in payload["results"]:
        assert set(item) == {"idx", "title", "url", "description", "age"}


class TestConcurrentSameQuery:
    async def test_ten_concurrent_queries_trigger_single_upstream_call(self, tmp_path):
        provider = CountingMockProvider("alpha", delay=0.05)
        cached = CachedProvider(provider, cache_dir=tmp_path)

        results = await asyncio.gather(
            *[cached.make_query("private gpt") for _ in range(10)]
        )

        assert provider.calls == 1
        first = results[0]
        for r in results:
            assert [x.model_dump() for x in r] == [x.model_dump() for x in first]

    async def test_concurrent_queries_leave_one_complete_cache_file(self, tmp_path):
        provider = CountingMockProvider("alpha", delay=0.05)
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await asyncio.gather(*[cached.make_query("private gpt") for _ in range(10)])

        files = _cache_files(tmp_path)
        assert len(files) == 1
        for f in files:
            _assert_valid_cache_file(f)
        # No temporary files left behind by the atomic write.
        assert list(tmp_path.glob("*.tmp")) == []
        assert list(tmp_path.glob(".*.tmp")) == []

    async def test_sequential_repeat_is_served_from_cache(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await cached.make_query("private gpt")
        await cached.make_query("private gpt")

        assert provider.calls == 1


class TestSourceIsolation:
    async def test_two_providers_sharing_cache_dir_do_not_leak_results(self, tmp_path):
        provider_a = CountingMockProvider("alpha")
        provider_b = CountingMockProvider("beta")
        cached_a = CachedProvider(provider_a, cache_dir=tmp_path, namespace="alpha")
        cached_b = CachedProvider(provider_b, cache_dir=tmp_path, namespace="beta")

        results_a = await cached_a.make_query("private gpt")
        results_b = await cached_b.make_query("private gpt")

        # Each provider was queried exactly once for the same query string.
        assert provider_a.calls == 1
        assert provider_b.calls == 1
        # Results come from their own source, not from the other's cache.
        assert all(r.url.startswith("https://alpha.") for r in results_a)
        assert all(r.url.startswith("https://beta.") for r in results_b)
        # Two isolated cache entries in the shared directory.
        files = _cache_files(tmp_path)
        assert len(files) == 2
        for f in files:
            _assert_valid_cache_file(f)

    async def test_second_provider_reads_its_own_cache_on_repeat(self, tmp_path):
        provider_a = CountingMockProvider("alpha")
        provider_b = CountingMockProvider("beta")
        cached_a = CachedProvider(provider_a, cache_dir=tmp_path, namespace="alpha")
        cached_b = CachedProvider(provider_b, cache_dir=tmp_path, namespace="beta")

        await cached_a.make_query("private gpt")
        await cached_b.make_query("private gpt")
        repeat_a = await cached_a.make_query("private gpt")
        repeat_b = await cached_b.make_query("private gpt")

        assert provider_a.calls == 1
        assert provider_b.calls == 1
        assert all(r.url.startswith("https://alpha.") for r in repeat_a)
        assert all(r.url.startswith("https://beta.") for r in repeat_b)

    async def test_default_namespace_isolates_by_provider_class(self, tmp_path):
        class AlphaProvider(CountingMockProvider):
            pass

        class BetaProvider(CountingMockProvider):
            pass

        provider_a = AlphaProvider("alpha")
        provider_b = BetaProvider("beta")
        cached_a = CachedProvider(provider_a, cache_dir=tmp_path)
        cached_b = CachedProvider(provider_b, cache_dir=tmp_path)

        results_a = await cached_a.make_query("private gpt")
        results_b = await cached_b.make_query("private gpt")

        assert provider_a.calls == 1
        assert provider_b.calls == 1
        assert all(r.url.startswith("https://alpha.") for r in results_a)
        assert all(r.url.startswith("https://beta.") for r in results_b)


class TestExtendedParams:
    async def test_distinct_params_trigger_distinct_upstream_calls(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await cached.make_query("private gpt")
        await cached.make_query("private gpt", freshness="pw")
        await cached.make_query("private gpt", language="es")
        await cached.make_query("private gpt", offset=5)
        await cached.make_query("private gpt", safesearch=False)
        await cached.make_query("private gpt", result_filter="news")
        await cached.make_query("private gpt", num_links=3)
        # Extra provider-specific kwargs also change the result.
        await cached.make_query("private gpt", country="es")

        assert provider.calls == 8
        assert len(_cache_files(tmp_path)) == 8

    async def test_same_extended_params_hit_cache(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await cached.make_query(
            "private gpt", freshness="pw", language="es", country="es"
        )
        await cached.make_query(
            "private gpt", freshness="pw", language="es", country="es"
        )

        assert provider.calls == 1

    async def test_concurrent_same_extended_params_single_upstream_call(self, tmp_path):
        provider = CountingMockProvider("alpha", delay=0.05)
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await asyncio.gather(
            *[
                cached.make_query("private gpt", freshness="pd", language="en")
                for _ in range(10)
            ]
        )

        assert provider.calls == 1


class TestExpiryAndCorruption:
    async def test_expired_entry_is_refetched(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path, ttl_seconds=60)

        await cached.make_query("private gpt")
        assert provider.calls == 1

        # Age the entry beyond the TTL.
        (cache_file,) = _cache_files(tmp_path)
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        payload["created_at"] = time.time() - 3600
        cache_file.write_text(json.dumps(payload), encoding="utf-8")

        await cached.make_query("private gpt")
        assert provider.calls == 2
        _assert_valid_cache_file(cache_file)

    async def test_corrupt_entry_is_discarded_and_refetched(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await cached.make_query("private gpt")
        (cache_file,) = _cache_files(tmp_path)
        # Simulate a half-written / corrupted file.
        cache_file.write_text(
            '{"created_at": 123, "results": [{"idx":', encoding="utf-8"
        )

        results = await cached.make_query("private gpt")

        assert provider.calls == 2
        assert len(results) > 0
        _assert_valid_cache_file(cache_file)

    async def test_entry_without_timestamp_is_refetched(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path)

        await cached.make_query("private gpt")
        (cache_file,) = _cache_files(tmp_path)
        cache_file.write_text(json.dumps({"results": []}), encoding="utf-8")

        await cached.make_query("private gpt")
        assert provider.calls == 2


class TestFailureRetry:
    async def test_failed_request_is_not_cached_and_is_retried(self, tmp_path):
        provider = CountingMockProvider("alpha", fail_times=1)
        cached = CachedProvider(provider, cache_dir=tmp_path)

        with pytest.raises(RuntimeError, match="upstream failure"):
            await cached.make_query("private gpt")

        # The failure left no cache entry behind.
        assert _cache_files(tmp_path) == []

        results = await cached.make_query("private gpt")
        assert provider.calls == 2
        assert len(results) > 0
        assert len(_cache_files(tmp_path)) == 1

    async def test_concurrent_failure_does_not_poison_cache(self, tmp_path):
        provider = CountingMockProvider("alpha", delay=0.02, fail_times=1)
        cached = CachedProvider(provider, cache_dir=tmp_path)

        # Ten concurrent callers: the leader fails (its caller sees the
        # exception), the waiters retry through the lock and succeed with
        # the (now healthy) provider.
        outcomes = await asyncio.gather(
            *[cached.make_query("private gpt") for _ in range(10)],
            return_exceptions=True,
        )

        errors = [o for o in outcomes if isinstance(o, RuntimeError)]
        successes = [o for o in outcomes if isinstance(o, list)]
        assert len(errors) == 1
        assert len(successes) == 9
        assert all(len(r) > 0 for r in successes)
        assert provider.calls == 2
        files = _cache_files(tmp_path)
        assert len(files) == 1
        for f in files:
            _assert_valid_cache_file(f)


class TestCacheFormatCompatibility:
    async def test_payload_format_and_ttl_fields(self, tmp_path):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path, ttl_seconds=3600)

        await cached.make_query("private gpt", num_links=2)

        (cache_file,) = _cache_files(tmp_path)
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        assert set(payload) == {"created_at", "results"}
        assert payload["created_at"] <= time.time()
        assert len(payload["results"]) == 2
        _assert_valid_cache_file(cache_file)

    async def test_preexisting_valid_entry_is_served_without_upstream_call(
        self, tmp_path
    ):
        provider = CountingMockProvider("alpha")
        cached = CachedProvider(provider, cache_dir=tmp_path, ttl_seconds=3600)

        # Write a well-formed entry by hand at the expected key.
        key = cached._generate_cache_key(
            query="private gpt",
            num_links=10,
            offset=0,
            result_filter="web",
            safesearch=True,
            freshness=None,
            spellcheck=True,
            language=None,
            extra_params={},
        )
        payload = {
            "created_at": time.time(),
            "results": [
                {
                    "idx": 1,
                    "title": "Seeded result",
                    "url": "https://seeded.example.com/",
                    "description": "Seeded from a previous run",
                    "age": "2 days ago",
                }
            ],
        }
        (tmp_path / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")

        results = await cached.make_query("private gpt")

        assert provider.calls == 0
        assert [r.title for r in results] == ["Seeded result"]
