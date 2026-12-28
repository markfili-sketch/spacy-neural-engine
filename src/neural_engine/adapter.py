"""spaCy Adapter: native bypass execution, model-source resolution and Doc (de)serialization."""

from __future__ import annotations

import hashlib
import logging
import shutil
import zlib
import tempfile
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy
import spacy
import srsly
from spacy.language import Language
from spacy.tokens import Doc, DocBin

from . import dependencies
from .memory_manager import CacheEntry, estimate_size

logger = logging.getLogger(__name__)

#: Docs with at most this many tokens are cached as ``Doc`` copies, larger ones as DocBin bytes.
DOC_CACHE_TOKEN_THRESHOLD = 2_000
#: Rough in-memory cost of one token (TokenC + arrays) used for cache accounting.
_BYTES_PER_TOKEN = 160
#: First guess of a worker's RAM: this many MB before the model, plus a factor per MB on disk.
#: Static vectors are one array (same size in RAM), strings and vector keys become hash tables of
#: small objects. Fitted on seven models, then checked on two others: ``benchmarks/worker_memory.py``.
WORKER_BASE_MB = 130.0
WORKER_MEMORY_FACTORS = {"vectors": 1.0, "strings": 12.0, "weights": 2.5, "other": 5.0}
_STRING_FILES = ("strings.json", "key2row")


class ProjectionWarning(UserWarning):
    """The projection leaves out components that can change the results of the ones it runs."""


@dataclass
class ModelSource:
    """How worker processes can rebuild the pipeline without pickling ``nlp``.

    Attributes:
        kind: ``"package"`` (installed model name) or ``"path"`` (directory on disk).
        location: Package name or directory path.
        disable: Components to disable when loading.
        temp_dir: Temporary directory owned by the engine (removed on cleanup).
        fingerprint: For ``"package"`` sources, the :func:`model_fingerprint` of the
            caller's ``nlp``. Each worker checks that the package it loaded has the
            same fingerprint and refuses to start otherwise.
    """

    kind: str
    location: str
    disable: Tuple[str, ...] = field(default_factory=tuple)
    temp_dir: Optional[str] = None
    fingerprint: Optional[str] = None


#: Larger tokenizer states (Chinese dictionaries: 65 MB) are hashed as they are: they are written in
#: a fixed order, and canonicalizing them takes about 4 s instead of less than 1 s. Were the order
#: to differ, the workers would only fall back to a serialized copy of the pipeline.
RAW_TOKENIZER_BYTES = 5_000_000
_SCALARS = (str, int, float, bool, type(None))


def _canonical(value: Any) -> Any:
    """Makes deserialized component state independent of set iteration order."""
    if isinstance(value, dict):
        return sorted(((repr(k), _canonical(v)) for k, v in value.items()), key=lambda kv: kv[0])
    if isinstance(value, (list, tuple)):
        items = [_canonical(v) for v in value]
        # lists of plain values are often serialized sets (e.g. the sentencizer's
        # punct_chars), whose order changes from one process to the next
        return sorted(items, key=repr) if all(isinstance(v, _SCALARS) for v in value) else items
    if isinstance(value, (bytes, bytearray)):
        return _canonical_bytes(bytes(value))
    return value


def _canonical_bytes(data: bytes) -> bytes:
    """Digest of serialized state; msgpack payloads are canonicalized first."""
    try:
        decoded = srsly.msgpack_loads(data)
    except Exception:  # noqa: BLE001 - not msgpack: hash the raw bytes
        return hashlib.blake2b(data, digest_size=16).digest()
    return hashlib.blake2b(repr(_canonical(decoded)).encode(), digest_size=16).digest()


def model_fingerprint(nlp: Language) -> str:
    """Hash of a pipeline's weights, settings and vectors.

    Covers the tokenizer (rules, special cases, user dictionary) and every component
    (disabled ones included) through ``to_bytes`` without the vocab, so model weights, labels, patterns and lookup tables are all part of it,
    plus the shape and a CRC32 checksum of the static vectors. Different weights,
    settings or vectors give a different fingerprint. Of a custom component without
    ``to_bytes`` only the type name is covered, and its code never is. Serialized state is canonicalized, so the order of
    sets does not matter. Measured cost on the Italian models: about 0.1 s for
    ``*_sm``/``*_md`` and about 0.35 s for ``*_lg`` (500k vectors).

    Args:
        nlp: The pipeline.

    Returns:
        A hex digest.
    """
    digest = hashlib.blake2b(digest_size=16)
    digest.update(repr(list(nlp.component_names)).encode())
    for name, component in [("tokenizer", nlp.tokenizer), *nlp.components]:
        digest.update(name.encode())
        to_bytes = getattr(component, "to_bytes", None)
        if to_bytes is None:
            digest.update(type(component).__qualname__.encode())
            continue
        try:
            data = to_bytes(exclude=["vocab"])
        except TypeError:  # components whose to_bytes takes no exclude argument
            data = to_bytes()
        if name == "tokenizer" and len(data) > RAW_TOKENIZER_BYTES:
            digest.update(hashlib.blake2b(data, digest_size=16).digest())
        else:
            digest.update(_canonical_bytes(data))
    vectors = nlp.vocab.vectors
    digest.update(repr(tuple(vectors.shape)).encode())
    if vectors.size:
        data = numpy.ascontiguousarray(vectors.data)
        digest.update(zlib.crc32(memoryview(data).cast("B")).to_bytes(4, "big"))
    return digest.hexdigest()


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
        #: Active components excluded by the projection (empty = full pipeline).
        self.projection_disabled: Tuple[str, ...] = ()

    # ------------------------------------------------------------- projection
    def set_projection(self, projection: Optional[Sequence[str]]) -> Tuple[str, ...]:
        """Restricts execution to the given components (and what they depend on).

        Every component listed must be an active pipe. The components it cannot work
        without are kept automatically: shared embedding layers (``tok2vec`` /
        ``transformer``) and what :mod:`~neural_engine.dependencies` knows (e.g.
        ``attribute_ruler`` needs ``tagger``). A :class:`ProjectionWarning` names the
        excluded components that can still influence the results.

        Args:
            projection: Component names to run, or ``None`` for the full pipeline.

        Returns:
            The components that will run, in pipeline order.

        Raises:
            ValueError: If a name is not an active component or the list is empty.
        """
        active = list(self.nlp.pipe_names)
        if projection is None:
            self.projection_disabled = ()
            return tuple(active)
        wanted = list(dict.fromkeys(projection))
        if not wanted:
            raise ValueError("projection must name at least one component")
        unknown = [name for name in wanted if name not in active]
        if unknown:
            raise ValueError(f"projection names unknown or disabled components {unknown}; active pipes: {active}")
        keep, notes = dependencies.resolve(self.nlp, wanted)
        added = [name for name in active if name in keep and name not in wanted]
        if added:
            logger.info("Projection %s also runs %s, which it depends on", wanted, added)
        if notes:
            warnings.warn(f"projection {wanted}: {'; '.join(notes)}. Add them to the projection to rule "
                          "this out.", ProjectionWarning, stacklevel=3)
        enabled = tuple(name for name in active if name in keep)
        self.projection_disabled = tuple(name for name in active if name not in keep)
        return enabled

    def custom_components(self) -> Tuple[str, ...]:
        """Components that will run and are neither spaCy's nor one of its plugins'."""
        return tuple(name for name in self.active_components if dependencies.is_custom(self.nlp, name))

    @property
    def active_components(self) -> Tuple[str, ...]:
        """Components that run, after the projection."""
        return tuple(n for n in self.nlp.pipe_names if n not in self.projection_disabled)

    # ------------------------------------------------------------ model source
    @property
    def model_name(self) -> str:
        """``<lang>_<name>`` as stored in ``nlp.meta``."""
        meta = self.nlp.meta or {}
        return f"{meta.get('lang', self.nlp.lang)}_{meta.get('name', 'pipeline')}"

    def resolve_model_source(self) -> ModelSource:
        """Returns (and memoizes) a way for workers to load the same pipeline.

        An installed package is used when its name, version and component list
        match ``nlp``; the workers then also compare its :func:`model_fingerprint`
        with the one of ``nlp`` (a fine-tuned or edited model with the same name and
        version is caught there, see :meth:`use_disk_source`). Otherwise (blank or
        customised pipelines) ``nlp`` is serialized once to a temporary directory
        with ``nlp.to_disk``.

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
                    self._source = ModelSource("package", name, disable, fingerprint=model_fingerprint(self.nlp))
                    logger.info("Workers will load installed package %s", name)
                    return self._source
            except Exception as exc:  # noqa: BLE001 - fall back to to_disk
                logger.debug("Package check failed for %s: %s", name, exc)
        return self.use_disk_source()

    def use_disk_source(self) -> ModelSource:
        """Serializes ``nlp`` to a temporary directory and makes workers load it.

        Used directly for pipelines that are not an installed package, and when a
        worker reports that the installed package differs from ``nlp``.

        Returns:
            The new :class:`ModelSource`.
        """
        if self._source is not None and self._source.kind == "path":
            return self._source
        disable = tuple(self.nlp.disabled)
        tmp = tempfile.mkdtemp(prefix="neural_engine_model_")
        model_dir = Path(tmp) / "model"
        self.nlp.to_disk(model_dir)
        self._source = ModelSource("path", str(model_dir), disable, temp_dir=tmp)
        logger.info("Workers will load pipeline serialized at %s", model_dir)
        return self._source

    def model_size_mb(self) -> Dict[str, float]:
        """MB on disk of the pipeline the workers load, by :data:`WORKER_MEMORY_FACTORS` group."""
        source = self.resolve_model_source()
        sizes = dict.fromkeys(WORKER_MEMORY_FACTORS, 0.0)
        try:
            path = Path(source.location) if source.kind == "path" else Path(spacy.util.get_package_path(source.location))
            files = [f for f in path.rglob("*") if f.is_file()]
        except Exception as exc:  # noqa: BLE001 - an estimate must not stop the engine
            logger.debug("Model size unknown for %s: %s", source.location, exc)
            return sizes
        for file in files:
            if file.parent.name == "vocab" and file.name == "vectors":
                group = "vectors"
            elif file.parent.name == "vocab" and file.name in _STRING_FILES:
                group = "strings"
            else:
                group = "weights" if file.name == "model" else "other"
            sizes[group] += file.stat().st_size / (1024 * 1024)
        return sizes

    def estimate_worker_memory_mb(self) -> float:
        """Estimates the RSS of one worker (interpreter + spaCy + model).

        Used only until a worker has been measured on this machine.

        Returns:
            Estimated memory in MB.
        """
        sizes = self.model_size_mb()
        return WORKER_BASE_MB + sum(WORKER_MEMORY_FACTORS[group] * mb for group, mb in sizes.items())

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
        if self.projection_disabled:
            with self.nlp.select_pipes(disable=list(self.projection_disabled)):
                docs: List[Doc] = list(self.nlp.pipe(texts, **kwargs))
        else:
            docs = list(self.nlp.pipe(texts, **kwargs))
        if extractor is None:
            return docs
        return [extractor(doc) for doc in docs]

    def worker_source(self) -> ModelSource:
        """Model source for workers, with the projection's components disabled."""
        source = self.resolve_model_source()
        if not self.projection_disabled:
            return source
        return replace(source, disable=tuple(dict.fromkeys((*source.disable, *self.projection_disabled))))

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
