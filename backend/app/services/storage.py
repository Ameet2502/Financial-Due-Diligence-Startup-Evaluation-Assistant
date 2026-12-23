"""File storage for uploaded PDFs.

* supabase: private Supabase Storage bucket, accessed only by the backend
  with the secret key (sent on the `apikey` header as Supabase requires for
  sb_secret_ keys; legacy service_role JWTs also go on Authorization).
* local: a folder on disk, for local development and tests.
Storage paths are always `<user_id>/<document_id>.pdf`, never the uploaded
filename, so a malicious filename cannot escape the folder.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.errors import UpstreamError

logger = logging.getLogger(__name__)


class FileStorage(ABC):
    @abstractmethod
    def put(self, path: str, content: bytes) -> None: ...

    @abstractmethod
    def get(self, path: str) -> bytes: ...

    @abstractmethod
    def delete(self, path: str) -> None: ...


class LocalStorage(FileStorage):
    def __init__(self, root: str) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, path: str) -> Path:
        full = (self._root / path).resolve()
        if self._root not in full.parents:
            raise ValueError("Invalid storage path.")
        return full

    def put(self, path: str, content: bytes) -> None:
        full = self._resolve(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(content)

    def get(self, path: str) -> bytes:
        return self._resolve(path).read_bytes()

    def delete(self, path: str) -> None:
        self._resolve(path).unlink(missing_ok=True)


class SupabaseStorage(FileStorage):
    def __init__(self, supabase_url: str, secret_key: str, bucket: str) -> None:
        headers = {"apikey": secret_key}
        if secret_key.startswith("eyJ"):  # legacy service_role JWT
            headers["Authorization"] = f"Bearer {secret_key}"
        self._bucket = bucket
        self._client = httpx.Client(
            base_url=f"{supabase_url.rstrip('/')}/storage/v1", headers=headers, timeout=60.0
        )

    @retry(retry=retry_if_exception_type(httpx.TransportError), stop=stop_after_attempt(3),
           wait=wait_exponential(min=1, max=8), reraise=True)
    def _request(self, method: str, url: str, **kwargs) -> httpx.Response:  # type: ignore[no-untyped-def]
        return self._client.request(method, url, **kwargs)

    def put(self, path: str, content: bytes) -> None:
        resp = self._request(
            "POST", f"/object/{self._bucket}/{path}", content=content,
            headers={"Content-Type": "application/pdf", "x-upsert": "true"},
        )
        if resp.status_code >= 400:
            logger.error("storage upload failed", extra={"status": resp.status_code})
            raise UpstreamError(f"File storage upload failed ({resp.status_code}).")

    def get(self, path: str) -> bytes:
        resp = self._request("GET", f"/object/{self._bucket}/{path}")
        if resp.status_code >= 400:
            raise UpstreamError(f"File storage download failed ({resp.status_code}).")
        return resp.content

    def delete(self, path: str) -> None:
        resp = self._request("DELETE", f"/object/{self._bucket}", json={"prefixes": [path]})
        if resp.status_code >= 400:
            logger.warning("storage delete failed", extra={"status": resp.status_code, "path": path})


def build_storage(settings: Settings) -> FileStorage:
    if settings.storage_backend == "local":
        return LocalStorage(settings.local_storage_dir)
    return SupabaseStorage(
        settings.supabase_url, settings.supabase_secret_key.get_secret_value(), settings.storage_bucket
    )
