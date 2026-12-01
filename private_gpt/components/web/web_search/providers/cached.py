import asyncio
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider

logger = logging.getLogger(__name__)


class CachedProvider(BaseWebSearchProvider):
    """Wrapper que añade caché basada en ficheros con TTL a cualquier provider.

    Garantías:
    - La clave de caché incluye el nombre del provider (o un namespace
      explícito) y todos los parámetros que alteran el resultado, de modo
      que varios providers pueden compartir el mismo directorio de caché
      sin contaminarse entre sí.
    - Las peticiones concurrentes a la misma clave ejecutan una única
      llamada upstream (single-flight); el resto espera y lee el resultado.
    - La escritura es atómica (fichero temporal + os.replace), por lo que
      un lector nunca observa un fichero a medio escribir.
    - Las entradas expiradas o corruptas se descartan y se vuelven a pedir;
      los fallos del provider no se cachean y se reintentan en la siguiente
      llamada.
    """

    def __init__(
        self,
        provider: BaseWebSearchProvider,
        cache_dir: str | Path = ".cache/web_search",
        ttl_seconds: int = 86400,
        namespace: str | None = None,
    ) -> None:
        self._provider = provider
        self._namespace = namespace or type(provider).__name__
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl_seconds = ttl_seconds
        self._locks: dict[str, asyncio.Lock] = {}
        logger.debug(
            "Initialized CachedProvider cache at %s with TTL=%ss (namespace=%s)",
            self._cache_dir.absolute(),
            self._ttl_seconds,
            self._namespace,
        )

    async def validate(self) -> None:
        await self._provider.validate()

    # ---------- Cache utils ----------

    def _generate_cache_key(
        self,
        query: str,
        num_links: int,
        offset: int,
        result_filter: str,
        safesearch: bool,
        freshness: str | None,
        spellcheck: bool,
        language: str | None,
        extra_params: dict[str, Any] | None = None,
    ) -> str:
        params = {
            "provider": self._namespace,
            "query": query.strip().lower(),
            "num_links": num_links,
            "offset": offset,
            "result_filter": result_filter,
            "safesearch": safesearch,
            "freshness": freshness,
            "spellcheck": spellcheck,
            "language": language,
            "extra_params": extra_params or {},
        }
        params_str = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(params_str.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        return self._cache_dir / f"{cache_key}.json"

    def _is_expired(self, created_ts: float) -> bool:
        return (time.time() - created_ts) > self._ttl_seconds

    def _remove_cache_file(self, cache_path: Path) -> None:
        try:
            cache_path.unlink(missing_ok=True)
        except OSError:
            logger.debug("Failed to delete cache file %s", cache_path)

    def _load_from_cache(self, cache_key: str) -> list[WebSearchResult] | None:
        cache_path = self._get_cache_path(cache_key)
        if not cache_path.exists():
            return None

        try:
            with open(cache_path, encoding="utf-8") as f:
                payload = json.load(f)

            created_at = payload.get("created_at")
            if created_at is None or self._is_expired(created_at):
                self._remove_cache_file(cache_path)
                logger.debug("Cache expired for %s", cache_path.name)
                return None

            items = payload.get("results", [])
            results = [WebSearchResult(**item) for item in items]
            logger.debug(
                "Cache hit: loaded %d results from %s",
                len(results),
                cache_path.name,
            )
            return results
        except Exception as e:
            # Entrada corrupta o ilegible: se descarta para que la siguiente
            # escritura la reemplace con un contenido completo y válido.
            logger.warning("Discarding unreadable cache file %s: %s", cache_path, e)
            self._remove_cache_file(cache_path)
            return None

    def _save_to_cache(self, cache_key: str, results: list[WebSearchResult]) -> None:
        cache_path = self._get_cache_path(cache_key)
        tmp_path: Path | None = None
        try:
            data = [
                {
                    "idx": r.idx,
                    "title": r.title,
                    "url": r.url,
                    "description": r.description,
                    "age": r.age,
                }
                for r in results
            ]
            payload = {
                "created_at": time.time(),
                "results": data,
            }
            # Escritura atómica: se vuelca a un fichero temporal del mismo
            # directorio y se publica con os.replace, de modo que ningún
            # lector puede observar un fichero parcialmente escrito.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._cache_dir,
                prefix=f".{cache_key}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, cache_path)
            logger.debug("Cached %d results to %s", len(results), cache_path.name)
        except Exception as e:
            logger.warning("Failed to save cache to %s: %s", cache_path, e)
            if tmp_path is not None:
                self._remove_cache_file(tmp_path)

    def _get_lock(self, cache_key: str) -> asyncio.Lock:
        lock = self._locks.get(cache_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[cache_key] = lock
        return lock

    def _release_lock(self, cache_key: str, lock: asyncio.Lock) -> None:
        # Limpieza best-effort: solo se elimina si nadie más lo está usando.
        if not lock.locked() and self._locks.get(cache_key) is lock:
            self._locks.pop(cache_key, None)

    async def make_query(
        self,
        query: str,
        num_links: int = 10,
        offset: int = 0,
        result_filter: str = "web",
        safesearch: bool = True,
        freshness: str | None = None,
        spellcheck: bool = True,
        language: str | None = None,
        **kwargs: Any,
    ) -> list[WebSearchResult]:
        cache_key = await asyncio.to_thread(
            self._generate_cache_key,
            query=query,
            num_links=num_links,
            offset=offset,
            result_filter=result_filter,
            safesearch=safesearch,
            freshness=freshness,
            spellcheck=spellcheck,
            language=language,
            extra_params=kwargs,
        )

        cached_results = await asyncio.to_thread(self._load_from_cache, cache_key)
        if cached_results is not None:
            return cached_results

        # Single-flight: solo la primera corutina que adquiere el lock de la
        # clave llama al provider; las demás esperan y leen de la caché.
        lock = self._get_lock(cache_key)
        try:
            async with lock:
                cached_results = await asyncio.to_thread(
                    self._load_from_cache, cache_key
                )
                if cached_results is not None:
                    return cached_results

                logger.debug("Cache miss for query '%s' - calling provider", query)
                # Si el provider falla, la excepción se propaga sin cachear
                # nada, por lo que la siguiente llamada reintenta upstream.
                results = await self._provider.make_query(
                    query=query,
                    num_links=num_links,
                    offset=offset,
                    result_filter=result_filter,
                    safesearch=safesearch,
                    freshness=freshness,
                    spellcheck=spellcheck,
                    language=language,
                    **kwargs,
                )

                await asyncio.to_thread(self._save_to_cache, cache_key, results)
                return results
        finally:
            self._release_lock(cache_key, lock)

    async def close(self) -> None:
        await self._provider.close()
