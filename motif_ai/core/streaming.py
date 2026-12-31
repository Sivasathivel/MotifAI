"""Streaming support for the state protocol.

:class:`StreamSplitter` reads a reply chunk by chunk and releases the text the user
should see, holding back only what could still turn out to be the start of a
``<motif_state>`` or ``<motif_recall>`` tag.  :class:`StreamedReply` runs one streamed
model call on a background thread, so that the caller can get the visible reply as soon
as the state block starts and the rest of the block is collected afterwards.

The splitter and :func:`~motif_ai.core.state_protocol.parse_reply` agree: for a reply
whose state block comes last, the visible text from the splitter equals ``parse_reply``'s
text (compared after stripping).  Text that follows the state block is not shown.

One judgement is made early: a model sometimes wraps the block in a code fence.  The
fence that opens it is released only once the next text shows it is not followed by the
block, and is dropped if it is; it is taken for a wrapper when the code fences so far in
the reply balance.  An answer with an unbalanced fence could be misjudged.

See ``docs/design/agent-memory.md``.
"""

from __future__ import annotations

import contextvars
import logging
import re
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional

from motif_ai.core.exceptions import IncompleteReplyError
from motif_ai.core.providers.base import MediaDelta
from motif_ai.core.thread_count import track

logger = logging.getLogger(__name__)

STATE_OPEN = "<motif_state>"
RECALL_OPEN = "<motif_recall>"
RECALL_CLOSE = "</motif_recall>"
_TAGS = (STATE_OPEN, RECALL_OPEN)
_MAX_RECALL_CHARS = 2000   # text kept inside a recall tag; a longer "query" is cut

# Something at the end of the text that might be the opening of a code fence.
_FENCE_TAIL = re.compile(r"`{1,3}[A-Za-z]*[ \t]*\n?[ \t]*\Z")


def _tag_prefix_length(text: str) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a tag."""
    longest = 0
    for tag in _TAGS:
        for size in range(min(len(tag) - 1, len(text)), longest, -1):
            if text.endswith(tag[:size]):
                longest = size
                break
    return longest


class StreamSplitter:
    """Incremental version of :func:`~motif_ai.core.state_protocol.parse_reply`'s text.

    Feed chunks with :meth:`feed`; each call returns the text that is now safe to show.
    Call :meth:`finish` at the end of the stream.

    ``visible_complete`` becomes true when a state block starts (everything after it is
    the block) or a recall request at the start of the reply is complete.  A recall
    request is a ``<motif_recall>query</motif_recall>`` before any other text, if
    ``detect_recall`` is set; it is then found in ``recall_query``.  Recall tags
    anywhere else are removed from the visible text.
    """

    def __init__(self, detect_recall: bool = True) -> None:
        self.detect_recall = detect_recall
        self.recall_query: Optional[str] = None
        self.state_text = ""            # everything after the opening state tag
        self.state_started = False
        self._mode = "text"             # text | recall | state | stopped
        self._recall_is_request = False
        self._recall_buffer = ""
        self._held = ""                 # not yet released: might be part of a tag or a fence
        self._emitted = ""              # everything released so far
        self._started = False           # has any non-whitespace text been seen?

    @property
    def visible_complete(self) -> bool:
        return self._mode in ("state", "stopped")

    # ------------------------------------------------------------------

    def feed(self, chunk: str) -> str:
        out: List[str] = []
        data = chunk
        while data:
            if self._mode in ("state", "stopped"):
                if self._mode == "state":
                    self.state_text += data
                break
            if self._mode == "recall":
                data = self._feed_recall(data)
                continue
            data = self._feed_text(data, out)
        return "".join(out)

    def finish(self) -> str:
        """Release what is still held back, at the end of the stream."""
        if self._mode == "text":
            text, self._held = self._held, ""
            self._emitted += text
            return text
        if self._mode == "recall" and self._recall_buffer:
            self._recall_buffer = ""  # an unterminated tag is removed, as parse_reply does
        return ""

    # ------------------------------------------------------------------

    def _feed_recall(self, data: str) -> str:
        """Inside a recall tag.  Returns the data that follows it, if it has closed."""
        self._recall_buffer += data
        end = self._recall_buffer.find(RECALL_CLOSE)
        if end == -1:
            if len(self._recall_buffer) > _MAX_RECALL_CHARS:  # bound the memory; keep the tail
                self._recall_buffer = self._recall_buffer[-len(RECALL_CLOSE):]
            return ""
        query = self._recall_buffer[:end][:_MAX_RECALL_CHARS]
        rest = self._recall_buffer[end + len(RECALL_CLOSE):]
        self._recall_buffer = ""
        if self._recall_is_request:
            self.recall_query = query.strip()
            self._mode = "stopped"
            return ""
        self._mode = "text"
        return rest

    def _feed_text(self, data: str, out: List[str]) -> str:
        """Text mode.  Returns data left over after a recall tag, to be processed next."""
        self._held += data
        if not self._started and not self._held.strip():
            return ""  # leading whitespace: wait to see whether a recall request follows
        found = [(self._held.find(tag), tag) for tag in _TAGS if tag in self._held]
        if found:
            index, tag = min(found)
            before, after = self._held[:index], self._held[index + len(tag):]
            self._held = ""
            if tag == STATE_OPEN:
                self._release(out, self._without_fence_opener(before))
                self._mode = "state"
                self.state_started = True
                self.state_text += after
                return ""
            at_start = not self._started and not before.strip()
            self._release(out, "" if at_start else before)
            self._recall_is_request = at_start and self.detect_recall
            self._mode = "recall"
            return after
        # Hold back what could still become a tag, and a code-fence opener right before it
        # (or at the end): if a state tag follows, the fence only wrapped the block.
        keep = _tag_prefix_length(self._held)
        head = self._held[: len(self._held) - keep]
        fence = _FENCE_TAIL.search(head)
        if fence:
            keep += len(head) - fence.start()
        cut = len(self._held) - keep
        releasable, self._held = self._held[:cut], self._held[cut:]
        self._release(out, releasable)
        return ""

    def _release(self, out: List[str], text: str) -> None:
        if text:
            if text.strip():
                self._started = True
            self._emitted += text
            out.append(text)

    def _without_fence_opener(self, before: str) -> str:
        """Drop a code fence the model opened just to wrap the state block."""
        fence = _FENCE_TAIL.search(before)
        if fence and (self._emitted + before).count("```") % 2 == 1:
            return before[: fence.start()]
        return before


# ---------------------------------------------------------------------------
# One streamed call, read on a background thread
# ---------------------------------------------------------------------------

@dataclass
class VisibleReply:
    """The part of a reply the user sees, and a recall request if the model made one."""

    text: str
    recall_query: Optional[str] = None


class _StepBreak:
    """Between two model calls of one turn (a tool ran in between): what was read so far was said while
    the model was still working, and is not the reply."""

    def __repr__(self) -> str:
        return "STEP_BREAK"


STEP_BREAK = _StepBreak()


@dataclass(frozen=True)
class FinalReply:
    """The last item of ``AgentNode.stream_execute(final=True)``: the whole reply the text came from (it holds what
    the provider wants kept with the turn: ``provider_state``, ``meta``).  A reader takes it, it is not text."""

    message: Any
    steps: Any = None                  # the messages of the tool loop that came before it (see ``agent_memory``)


class StreamedReply:
    """Reads one streamed model reply on a background thread.

    ``visible`` is a future that resolves with a :class:`VisibleReply` as soon as the state
    block starts (or the stream ends, or a recall request is complete), so the caller can
    carry on while the thread collects the rest of the block.  If a recall request is
    seen, reading stops at once.  An error before that point is raised by ``visible``;
    an error later is kept in ``error``.  If text had already been released, the error raised is
    :class:`~motif_ai.core.exceptions.IncompleteReplyError`, which carries that text.

    ``on_text`` receives each piece of visible text as it is released.  ``on_complete``
    is called on the reading thread when everything has been read, with this object;
    ``raw`` then holds the whole reply and ``state_text`` the part after the state tag.
    """

    def __init__(
        self,
        chunks: Iterator[str],
        detect_recall: bool = True,
        on_text: Optional[Callable[[str], None]] = None,
        on_complete: Optional[Callable[["StreamedReply"], None]] = None,
        forward_events: bool = False,
    ) -> None:
        self._chunks = chunks
        self._forward = forward_events
        self._detect_recall = detect_recall
        self._on_text = on_text
        self._on_complete = on_complete
        self.visible: "Future[VisibleReply]" = Future()
        self.finished = threading.Event()
        self.raw = ""
        self.state_text = ""
        self.reply: Any = None                  # the whole reply, when the chunks end with a ``FinalReply``
        self.steps: Any = None                  # and the tool loop's earlier steps
        self.saw_media = False                  # a piece of media came by (it is not text: never split or kept in ``raw``)
        self.error: Optional[BaseException] = None
        self.stop = threading.Event()
        self._callbacks_lock = threading.Lock()
        self._callbacks: List[Callable[["StreamedReply"], None]] = []
        self._is_finished = False
        self.started_at = time.perf_counter()
        self.visible_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        # Not a daemon thread: at exit Python waits for it, so a state block that is still
        # arriving is stored before the memory store is closed.
        # Runs in a copy of the caller's context, so the events of its model request belong to the call.
        self._thread = threading.Thread(
            target=contextvars.copy_context().run, args=(self._counted_run,),
            name="motif-stream-reader", daemon=False)
        self._thread.start()

    def _counted_run(self) -> None:
        with track("stream_reader"):
            self._run()

    def _run(self) -> None:
        splitter = StreamSplitter(self._detect_recall)
        parts: List[str] = []
        shown: List[str] = []

        def emit(text: str) -> None:
            if text:
                shown.append(text)
                if self._on_text is not None:
                    try:
                        self._on_text(text)
                    except Exception:  # a consumer's problem must not stop the reading
                        logger.debug("on_text callback failed", exc_info=True)

        def resolve() -> None:
            if not self.visible.done():
                self.visible_at = time.perf_counter() - self.started_at
                self.visible.set_result(VisibleReply("".join(shown), splitter.recall_query))

        try:
            for chunk in self._chunks:
                if self.stop.is_set():
                    break
                if isinstance(chunk, FinalReply):
                    self.reply = chunk.message
                    self.steps = chunk.steps
                    continue
                if chunk is STEP_BREAK:               # earlier text stays on the screen, not in the reply
                    if self._on_text is not None:
                        try:
                            self._on_text("\n\n")
                        except Exception:
                            logger.debug("on_text callback failed", exc_info=True)
                    parts.clear()
                    shown.clear()
                    splitter = StreamSplitter(self._detect_recall)
                    continue
                if not isinstance(chunk, str):        # media and tool events: not text, so not split and not in the reply
                    self.saw_media = self.saw_media or isinstance(chunk, MediaDelta)
                    if self._forward and self._on_text is not None:
                        try:
                            self._on_text(chunk)
                        except Exception:
                            logger.debug("on_text callback failed", exc_info=True)
                    continue
                parts.append(chunk)
                emit(splitter.feed(chunk))
                if splitter.visible_complete:
                    resolve()
                    if splitter.recall_query is not None:
                        break  # a recall request: nothing more is needed from this reply
            else:
                emit(splitter.finish())
        except BaseException as exc:  # noqa: BLE001 - reported through the future or ``error``
            self.error = exc
        finally:
            close = getattr(self._chunks, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
            self.raw = "".join(parts)
            self.state_text = splitter.state_text
            self.finished_at = time.perf_counter() - self.started_at
            if not self.visible.done():
                if self.error is not None:
                    # The visible reply was not finished.  What arrived is not an answer.
                    failure = self.error
                    if shown:
                        failure = IncompleteReplyError(
                            f"The reply was cut off: {failure}", partial="".join(shown),
                            reason=getattr(failure, "reason", "dropped"))
                        failure.__cause__ = self.error
                    self.visible.set_exception(failure)
                else:
                    resolve()
            with self._callbacks_lock:
                self._is_finished = True
                callbacks, self._callbacks = self._callbacks, []
            self.finished.set()
            if self._on_complete is not None:
                callbacks.insert(0, self._on_complete)
            for callback in callbacks:
                self._call(callback)

    def _call(self, callback: Callable[["StreamedReply"], None]) -> None:
        try:
            callback(self)
        except Exception:
            logger.exception("Completing a streamed reply failed")

    def when_finished(self, callback: Callable[["StreamedReply"], None]) -> None:
        """Call ``callback(self)`` once the whole reply has been read: on the reading thread,
        or at once, on the calling thread, if that has already happened."""
        with self._callbacks_lock:
            if not self._is_finished:
                self._callbacks.append(callback)
                return
        self._call(callback)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait until the whole reply has been read."""
        return self.finished.wait(timeout)
