"""spaCy Adapter: native bypass execution, model-source resolution and Doc (de)serialization."""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Tuple

import spacy
from spacy.language import Language
from spacy.tokens import Doc, DocBin

from .memory_manager import CacheEntry, estimate_size

logger = logging.getLogger(__name__)

#: Docs with at most this many tokens are cached as ``Doc`` copies, larger ones as DocBin bytes.
DOC_CACHE_TOKEN_THRESHOLD = 2_000
#: Rough in-memory cost of one token (TokenC + arrays) used for cache accounting.
_BYTES_PER_TOKEN = 160


@dataclass
class ModelSource:
    """How worker processes can rebuild the pipeline without pickling ``nlp``.

    Attributes:
        kind: ``"package"`` (installed model name) or ``"path"`` (directory on disk).
        location: Package name or directory path.
        disable: Components to disable when loading.
        temp_dir: Temporary directory owned by the engine (removed on cleanup).
    """

    kind: str
    location: str
    disable: Tuple[str, ...] = field(default_factory=tuple)
    temp_dir: Optional[str] = None


class SpacyAdapter:
    """Bridges the engine and a spaCy ``Language`` object.

    Args:
        nlp: The pipeline used in the main process.
    """

    def __init__(self, nlp: Language) -> None:
        if not isinstance(nlp, Language):
            raise TypeError(f"nlp must be a spacy.Language, got {type(nlp).__name__}")
        self.nlp = nlp
        self._source: Optional[ModelSource] = None

    # ------------------------------------------------------------ model source
    @property
    def model_name(self) -> str:
        """``<lang>_<name>`` as stored in ``nlp.meta``."""
        meta = self.nlp.meta or {}
        return f"{meta.get('lang', self.nlp.lang)}_{meta.get('name', 'pipeline')}"

    def resolve_model_source(self) -> ModelSource:
        """Returns (and memoizes) a way for workers to load the same pipeline.

        An installed package is used when its component list matches ``nlp``;
        otherwise (blank or customised pipelines) ``nlp`` is serialized once to a
        temporary directory with ``nlp.to_disk``.

        Returns:
            The :class:`ModelSource`.
        """
        if self._source is not None:
            return self._source
        disable = tuple(self.nlp.disabled)
        name = self.model_name
        meta = self.nlp.meta or {}
        if spacy.util.is_package(name):
            try:
                pkg_path = Path(spacy.util.get_package_path(name))
                meta_files = list(pkg_path.glob("*/meta.json")) + list(pkg_path.glob("meta.json"))
                pkg_meta = spacy.util.load_meta(meta_files[0]) if meta_files else {}
                pkg_components = pkg_meta.get("components") or pkg_meta.get("pipeline", [])
                same_pipeline = list(pkg_components) == list(self.nlp.component_names)
                same_version = str(pkg_meta.get("version")) == str(meta.get("version"))
                if same_pipeline and same_version:
                    self._source = ModelSource("package", name, disable)
                    logger.info("Workers will load installed package %s", name)
                    return self._source
            except Exception as exc:  # noqa: BLE001 - fall back to to_disk
                logger.debug("Package check failed for %s: %s", name, exc)
        tmp = tempfile.mkdtemp(prefix="neural_engine_model_")
        model_dir = Path(tmp) / "model"
        self.nlp.to_disk(model_dir)
        self._source = ModelSource("path", str(model_dir), disable, temp_dir=tmp)
        logger.info("Workers will load pipeline serialized at %s", model_dir)
        return self._source

    def estimate_worker_memory_mb(self) -> float:
        """Estimates the RSS of one worker (interpreter + spaCy + model).

        Returns:
            Estimated memory in MB.
        """
        source = self.resolve_model_source()
        path: Optional[Path] = None
        if source.kind == "path":
            path = Path(source.location)
        else:
            try:
                path = Path(spacy.util.get_package_path(source.location))
            except Exception:  # noqa: BLE001
                path = None
        size_mb = 0.0
        if path is not None and path.exists():
            size_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)
        return 150.0 + 2.5 * size_mb

    def cleanup(self) -> None:
        """Removes the temporary model directory, if one was created."""
        if self._source is not None and self._source.temp_dir:
            shutil.rmtree(self._source.temp_dir, ignore_errors=True)
            self._source = None

    # --------------------------------------------------------------- execution
    def run_native(
        self,
        texts: List[str],
        extractor: Optional[Callable[[Doc], Any]] = None,
        batch_size: Optional[int] = None,
    ) -> List[Any]:
        """Processes texts in-process with ``nlp.pipe()`` (bypass path).

        Args:
            texts: Texts to process.
            extractor: Optional function applied to each ``Doc``.
            batch_size: ``nlp.pipe`` batch size (spaCy default if ``None``).

        Returns:
            ``Doc`` objects, or extractor results, in input order.
        """
        kwargs = {"batch_size": batch_size} if batch_size else {}
        docs: Iterable[Doc] = self.nlp.pipe(texts, **kwargs)
        if extractor is None:
            return list(docs)
        return [extractor(doc) for doc in docs]

    def docs_from_docbin(self, payload: bytes, tensors: Optional[List[Any]] = None) -> List[Doc]:
        """Rebuilds ``Doc`` objects from DocBin bytes using ``nlp.vocab``.

        ``DocBin`` does not serialize ``doc.tensor``; when the worker sent the
        tensors separately they are restored here, so the result matches native
        spaCy exactly (``similarity()``, ``.vector`` of models without static vectors).

        Args:
            payload: Bytes produced by ``DocBin.to_bytes()``.
            tensors: Optional ``doc.tensor`` arrays, one per document.

        Returns:
            The deserialized documents.
        """
        docs = list(DocBin().from_bytes(payload).get_docs(self.nlp.vocab))
        if tensors is not None:
            if len(tensors) != len(docs):
                raise ValueError("tensor count does not match document count")
            for doc, tensor in zip(docs, tensors):
                doc.tensor = tensor
        return docs

    # ------------------------------------------------------------ cache codec
    @staticmethod
    def encode_doc(doc: Doc) -> CacheEntry:
        """Encodes a ``Doc`` for the Smart Cache.

        Small docs are stored as an independent copy (cheap to restore), large
        ones as DocBin bytes (compact, exact accounting).

        Args:
            doc: Document to cache.

        Returns:
            A :class:`CacheEntry`.
        """
        if len(doc) <= DOC_CACHE_TOKEN_THRESHOLD:
            size = len(doc) * _BYTES_PER_TOKEN + 2 * len(doc.text) + 512
            if doc.tensor is not None and hasattr(doc.tensor, "nbytes"):
                size += int(doc.tensor.nbytes)
            return CacheEntry("doc", doc.copy(), size)
        payload = DocBin(docs=[doc], store_user_data=True).to_bytes()
        tensor = doc.tensor if getattr(doc.tensor, "size", 0) else None
        size = len(payload) + 33 + (int(tensor.nbytes) if tensor is not None else 0)
        return CacheEntry("docbin", (payload, tensor), size)

    def decode_doc(self, entry: CacheEntry) -> Doc:
        """Restores an independent ``Doc`` from a cache entry."""
        if entry.kind == "doc":
            return entry.payload.copy()
        payload, tensor = entry.payload
        return self.docs_from_docbin(payload, None if tensor is None else [tensor.copy()])[0]

    @staticmethod
    def encode_value(value: Any) -> CacheEntry:
        """Encodes an extractor result for the Smart Cache."""
        return CacheEntry("obj", value, estimate_size(value))
