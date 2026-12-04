"""Local embedding function for schema retrieval.

Wraps Chroma's bundled ONNX MiniLM-L6-v2 model so embeddings are computed on
the machine (no table or column names leave it). The only change is how the
model file is downloaded on first use: it goes through the operating system's
certificate store (`truststore`), which is required on managed corporate
networks that re-sign TLS traffic, and the download is verified against the
model's published SHA-256. The function is registered with Chroma so persisted
collections can be re-opened by name.
"""

import hashlib
import ssl
from pathlib import Path

import httpx
import truststore
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
from tenacity import retry, stop_after_attempt, wait_random


class _SystemTrustONNXModel(ONNXMiniLM_L6_V2):
    """MiniLM model whose one-time weight download trusts the OS certificate store."""
    def __init__(self) -> None:
        super().__init__()
        self._ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    @retry(reraise=True, stop=stop_after_attempt(3), wait=wait_random(min=1, max=3))
    def _download(self, url: str, fname: str, chunk_size: int = 1024 * 1024) -> None:
        """Download the model file, retrying up to 3 times.

        Raises ValueError (and deletes the file) if the SHA-256 does not match, so a
        truncated or tampered download is never loaded.
        """
        timeout = httpx.Timeout(180.0, connect=20.0)
        with httpx.stream(
            "GET",
            url,
            timeout=timeout,
            verify=self._ssl_context,
            follow_redirects=True,
        ) as response:
            response.raise_for_status()
            with open(fname, "wb") as model_file:
                for chunk in response.iter_bytes(chunk_size=chunk_size):
                    model_file.write(chunk)

        with open(fname, "rb") as model_file:
            checksum = hashlib.file_digest(model_file, "sha256").hexdigest()
        if checksum != self._MODEL_SHA256:
            Path(fname).unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded file {fname} does not match expected SHA256"
            )


@register_embedding_function
class QueryMindEmbeddingFunction(EmbeddingFunction[Documents]):
    """Chroma embedding function backed by the local MiniLM model.

    Stateless and config-free, so Chroma can rebuild it from its registered name.
    """
    def __init__(self) -> None:
        self._model = _SystemTrustONNXModel()

    def __call__(self, input: Documents) -> Embeddings:
        """Embed a batch of texts; returns one vector per input."""
        return self._model(input)

    @staticmethod
    def name() -> str:
        """Registry name Chroma stores with the collection."""
        return "querymind_local_minilm"

    def get_config(self) -> dict[str, str]:
        """No configuration: the model is fixed."""
        return {}

    @staticmethod
    def build_from_config(config: dict[str, str]) -> "QueryMindEmbeddingFunction":
        """Rebuild from persisted config; rejects non-empty config to catch version drift."""
        if config:
            raise ValueError("QueryMind local embedding config must be empty")
        return QueryMindEmbeddingFunction()
