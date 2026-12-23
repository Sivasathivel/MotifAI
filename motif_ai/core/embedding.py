"""Text embedding for agent memory.

:class:`Embedder` is the contract any embedding model must meet, including one
supplied by a host such as AgentOS.  :class:`FastEmbedEmbedder` is the default:
``bge-small-en-v1.5`` (English) on ONNX Runtime, loaded from the files shipped
in the ``motif-ai-model-bge-small`` package.  It never downloads anything.
"""

from __future__ import annotations

import os
import threading
from typing import List, Optional, Protocol, Sequence

_CHUNK_OVERLAP_TOKENS = 32
_SPECIAL_TOKENS = 2  # [CLS] and [SEP]


class Embedder(Protocol):
    """Contract for an embedding model.

    Attributes
    ----------
    model_id, model_version:
        Together with ``dimension`` they identify a vector space.  Vectors from
        different spaces are stored apart and never compared.
    dimension:
        Length of every vector.
    max_tokens:
        Input limit; longer text must be split by :meth:`chunk`.
    symmetric:
        ``True`` when :meth:`embed_query` and :meth:`embed_documents` give the
        same vector for the same text, so a query vector can be reused when the
        message is stored.

    Implementations must be safe to call from several threads.
    """

    model_id: str
    model_version: str
    dimension: int
    max_tokens: int
    symmetric: bool

    def chunk(self, text: str) -> List[str]: ...

    def embed_documents(self, texts: Sequence[str]) -> List[Sequence[float]]: ...

    def embed_query(self, text: str) -> Sequence[float]: ...


def split_by_token_offsets(
    text: str, offsets: Sequence[tuple], size: int, overlap: int
) -> List[str]:
    """Split ``text`` into overlapping pieces of at most ``size`` tokens.

    ``offsets`` holds the ``(start, end)`` character span of every token.
    Pieces start and end between words where possible: a word cut in half can
    tokenise into more tokens on its own and push a piece over the limit.
    """
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    if len(offsets) <= size:
        return [text] if text.strip() else []

    def between_words(index: int) -> bool:
        position = offsets[index][0]
        return not (position and text[position - 1].isalnum() and text[position].isalnum())

    def back_to_word_start(index: int, lowest: int) -> int:
        """The nearest word boundary in ``(lowest, index]``, else ``index``."""
        return next((i for i in range(index, lowest, -1) if between_words(i)), index)

    chunks = []
    start = 0
    while True:
        end = start + size  # first token not in this piece
        if end >= len(offsets):
            chunks.append(text[offsets[start][0]:offsets[-1][1]])
            return chunks
        end = back_to_word_start(end, start + size // 2)
        chunks.append(text[offsets[start][0]:offsets[end - 1][1]])
        next_start = max(end - overlap, start + 1)
        start = back_to_word_start(next_start, start)


class FastEmbedEmbedder:
    """The default embedder: ``bge-small-en-v1.5`` through ``fastembed``.

    Parameters
    ----------
    model_dir:
        Directory holding the ONNX model and tokenizer files.  Defaults to the
        files in the installed ``motif-ai-model-bge-small`` package.
    threads:
        ONNX Runtime threads; ``None`` lets the runtime decide.
    """

    model_id = "BAAI/bge-small-en-v1.5"
    dimension = 384
    max_tokens = 512
    symmetric = True

    def __init__(self, model_dir: Optional[str] = None, threads: Optional[int] = None) -> None:
        from fastembed import TextEmbedding
        from tokenizers import Tokenizer

        if model_dir is None:
            import motif_ai_model_bge_small as bundled

            model_dir = str(bundled.model_dir())
            self.model_version = bundled.MODEL_VERSION
        else:
            self.model_version = "local"

        self._model = TextEmbedding(
            self.model_id,
            specific_model_path=model_dir,
            local_files_only=True,
            threads=threads,
        )
        # A separate tokenizer without truncation, used only to size chunks.
        self._tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def chunk(self, text: str) -> List[str]:
        offsets = self._tokenizer.encode(text, add_special_tokens=False).offsets
        return split_by_token_offsets(
            text, offsets, self.max_tokens - _SPECIAL_TOKENS, _CHUNK_OVERLAP_TOKENS
        )

    def embed_documents(self, texts: Sequence[str]) -> List[Sequence[float]]:
        return list(self._model.embed(list(texts)))

    def embed_query(self, text: str) -> Sequence[float]:
        return next(iter(self._model.query_embed(text)))


_default_embedder: Optional[Embedder] = None
_default_embedder_threads: Optional[int] = None     # the thread count it was loaded with
_embedder_threads: Optional[int] = None             # process-wide hint for the first load
_default_embedder_lock = threading.Lock()


def embedder_threads() -> Optional[int]:
    """The ONNX thread count the default embedder was loaded with, or the one it will be loaded
    with; ``None`` means the runtime decides."""
    with _default_embedder_lock:
        return _default_embedder_threads if _default_embedder is not None else _embedder_threads


def _check_threads(threads: Optional[int]) -> None:
    if threads is not None and (not isinstance(threads, int) or isinstance(threads, bool)
                                or threads < 1):
        raise ValueError(f"threads must be a positive integer or None, got {threads!r}")


def set_embedder_threads(threads: Optional[int]) -> None:
    """Set how many ONNX threads the bundled embedder uses when it is first loaded (MEMCHG-4).

    ``None`` lets the runtime decide, as before.  The embedder is loaded once per process, so
    this must be called before then: after that, asking for a different value raises
    ``RuntimeError`` (the model cannot change its thread count).
    """
    global _embedder_threads
    _check_threads(threads)
    with _default_embedder_lock:
        if _default_embedder is not None and threads != _default_embedder_threads:
            raise RuntimeError(
                f"the embedder is already loaded with threads={_default_embedder_threads}; "
                "set_embedder_threads() must run before it is first used")
        _embedder_threads = threads


def default_embedder(threads: Optional[int] = None) -> Embedder:
    """The bundled embedding model.  Loaded once per process and shared: an
    :class:`Embedder` must be thread-safe, and every memory store would
    otherwise load its own copy.

    ``threads`` (or, when it is ``None``, :func:`set_embedder_threads`) sets the ONNX thread
    count for the first load; once the model is loaded the argument is ignored.
    """
    global _default_embedder, _default_embedder_threads
    _check_threads(threads)
    with _default_embedder_lock:
        if _default_embedder is None:
            wanted = threads if threads is not None else _embedder_threads
            _default_embedder = FastEmbedEmbedder(threads=wanted)
            _default_embedder_threads = wanted
        return _default_embedder
