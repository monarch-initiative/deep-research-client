"""Reading a streamed chat-completions response, for the providers that share the format.

Perplexity and OpenRouter both answer ``POST .../chat/completions`` with a
server-sent-event stream of OpenAI-style chunks. What differs between them is
small -- whose name goes in a message, whether a delta may repeat the text so
far, how an error event should be raised -- so each provider subclasses
:class:`ChatStreamState` to say so, and everything else lives here once.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from ..exceptions import ProviderTransientError

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)


@dataclass
class ChatStreamState:
    """What has been gathered from a chat-completions event stream so far."""

    #: The service's name as it reads in a message ("Perplexity sent ...").
    label: str = "The provider"
    #: Whether a delta that begins with all the text so far replaces it rather
    #: than being appended. Perplexity sometimes repeats the whole answer in
    #: every chunk; a service that only sends true deltas must leave this off,
    #: or a delta that happens to repeat the opening text would erase it.
    cumulative_deltas: bool = False

    content: str = ""
    citations: List[Any] = field(default_factory=list)
    search_results: List[Any] = field(default_factory=list)
    #: ``delta.annotations`` entries in arrival order (OpenRouter's citations).
    annotations: List[Any] = field(default_factory=list)
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    #: The service's ID for this response, and the model and upstream host it
    #: says answered, each as last reported.
    response_id: Optional[str] = None
    model: Optional[str] = None
    upstream: Optional[str] = None

    def error_from_event(self, error: Any) -> Exception:
        """Build the exception for an error the server sent as a stream event.

        Args:
            error: The chunk's ``error`` value, an object or a bare string.

        Returns:
            The exception to raise; subclasses return a typed one where the
            event carries a status code.
        """
        message = error.get("message", error) if isinstance(error, dict) else error
        return ValueError(f"{self.label} sent an error event: {str(message)[:200]}")

    def add_line(self, line: str) -> None:
        """Fold one server-sent-event line into the state.

        True deltas are appended:

        >>> state = ChatStreamState(label="Perplexity", cumulative_deltas=True)
        >>> for text in ["Hel", "lo"]:
        ...     state.add_line('data: {"choices": [{"delta": {"content": "%s"}}]}' % text)
        >>> state.content
        'Hello'

        Perplexity is inconsistent about chunk shape: some streams repeat the
        whole answer so far in every chunk. So the longest full
        ``message.content`` seen is kept, and with ``cumulative_deltas`` a
        ``delta.content`` that is itself the accumulated text plus more
        replaces it:

        >>> state = ChatStreamState(label="Perplexity", cumulative_deltas=True)
        >>> for text in ["Hel", "Hello"]:
        ...     state.add_line('data: {"choices": [{"delta": {"content": "%s"}}]}' % text)
        >>> state.content
        'Hello'
        >>> state.add_line("data: [DONE]")
        >>> state.content
        'Hello'
        >>> state.finish_reason is None
        True
        >>> state.add_line('data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}')
        >>> state.finish_reason
        'stop'

        Without it the same two chunks are two pieces of text:

        >>> state = ChatStreamState()
        >>> for text in ["Hel", "Hello"]:
        ...     state.add_line('data: {"choices": [{"delta": {"content": "%s"}}]}' % text)
        >>> state.content
        'HelHello'

        Comment lines (``: OPENROUTER PROCESSING`` keep-alives) are skipped,
        and annotations are gathered in the order they arrive:

        >>> state = ChatStreamState()
        >>> state.add_line(": OPENROUTER PROCESSING")
        >>> state.add_line('data: {"choices": [{"delta": {"annotations": [{"type": "url_citation"}]}}]}')
        >>> state.annotations
        [{'type': 'url_citation'}]

        An error the server sends as an event, after a 200 response, is raised
        with its own message rather than ignored:

        >>> ChatStreamState(label="Perplexity").add_line('data: {"error": {"message": "quota exceeded"}}')
        Traceback (most recent call last):
        ...
        ValueError: Perplexity sent an error event: quota exceeded
        """
        if not line.startswith("data:"):
            return
        body = line[len("data:"):].strip()
        if not body or body == "[DONE]":
            return
        try:
            chunk = json.loads(body)
        except json.JSONDecodeError as e:
            raise ValueError(f"Unreadable {self.label} stream line: {body[:200]!r}") from e

        error = chunk.get("error")
        if error:
            raise self.error_from_event(error)

        # Citations and search results arrive on intermediate chunks, and the
        # final chunk does not always repeat them.
        if chunk.get("citations"):
            self.citations = chunk["citations"]
        if chunk.get("search_results"):
            self.search_results = chunk["search_results"]
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        if chunk.get("id"):
            self.response_id = chunk["id"]
        if chunk.get("model"):
            self.model = chunk["model"]
        if chunk.get("provider"):
            self.upstream = chunk["provider"]

        choices = chunk.get("choices") or []
        if not choices:
            return
        choice = choices[0]
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        message = (choice.get("message") or {}).get("content")
        if message:
            if len(message) > len(self.content):
                self.content = message
            return
        delta_body = choice.get("delta") or {}
        if delta_body.get("annotations"):
            self.annotations.extend(delta_body["annotations"])
        delta = delta_body.get("content")
        if delta:
            # Deliberate trade-off: in a true-delta stream, a delta that happens
            # to begin with all the text so far is read as cumulative and the
            # earlier text is replaced. That needs the accumulated text to be a
            # prefix of the next piece, which is only plausible in the first
            # chunk or two (e.g. content "#" then delta "# Report").
            if self.cumulative_deltas and self.content and delta.startswith(self.content):
                self.content = delta
            else:
                self.content += delta


async def read_chat_stream[S: ChatStreamState](
    lines: AsyncIterator[str], state: S, provider: str
) -> S:
    """Consume a chat-completions event stream line by line.

    The body is never buffered whole: cumulative streams can run to hundreds
    of megabytes for a report of a few tens of kilobytes. The server sometimes
    resets the connection just after the report is complete, so a dropped
    connection is tolerated once the final chunk (the one carrying a
    ``finish_reason``) has arrived. A drop before that means the report is
    incomplete, and the error is raised rather than returning a partial report.
    The same holds for a stream that ends cleanly without its final chunk --
    a proxy closing gracefully, say -- which raises too. Both are raised as
    :class:`ProviderTransientError`, since running the request again may well
    succeed, and say how much had arrived. A final chunk whose
    ``finish_reason`` is anything but ``"stop"`` (``"length"`` when the model
    ran out of output tokens) also means the report was cut short.

    Args:
        lines: The response body, one line at a time.
        state: A fresh state to fold the lines into.
        provider: Name of the provider, for the errors raised.

    Returns:
        ``state``, holding everything the stream carried.
    """
    try:
        async for line in lines:
            state.add_line(line)
    except (httpx.RemoteProtocolError, httpx.ReadError) as e:
        if state.finish_reason is None:
            raise ProviderTransientError(
                provider,
                f"connection dropped after {len(state.content)} characters, "
                f"before the final chunk ({e})",
            ) from e
        logger.warning(
            f"{state.label} stream ended abruptly after the final chunk "
            f"(finish_reason={state.finish_reason!r}, {len(state.content)} characters); "
            f"keeping the report ({e})"
        )
    if state.finish_reason is None:
        raise ProviderTransientError(
            provider,
            f"stream ended after {len(state.content)} characters without its "
            f"final chunk; the report is incomplete",
        )
    if state.finish_reason != "stop":
        raise ValueError(
            f"{state.label} stopped with finish_reason={state.finish_reason!r} after "
            f"{len(state.content)} characters; the report is incomplete"
        )
    return state


def strip_think(content: str) -> str:
    """Remove a leading ``<think>...</think>`` reasoning block.

    >>> strip_think("<think>\\nplanning\\n</think>\\n\\n# Report")
    '# Report'
    >>> strip_think("# Report mentioning <think>tags</think>")
    '# Report mentioning <think>tags</think>'
    """
    return _THINK_BLOCK.sub("", content, count=1)


def report_from(content: str, label: str) -> str:
    """Turn streamed content into the report, refusing reasoning-only output.

    A reasoning model writes a ``<think>`` block before the report. If the
    stream stops inside that block (a token limit hit while reasoning, say),
    or nothing follows it, there is no report, and returning the reasoning
    as one would pass off an unfinished run as a finished one.

    Args:
        content: Everything the stream carried as answer text.
        label: The service's name, for the errors raised.

    Returns:
        The report, without any leading reasoning block.

    >>> report_from("<think>plan</think>\\n# Report", "Perplexity")
    '# Report'
    >>> report_from("<think>still planning", "Perplexity")
    Traceback (most recent call last):
    ...
    ValueError: Perplexity response ended inside its <think> reasoning block; no report was written
    >>> report_from("<think>plan</think>\\n", "Perplexity")
    Traceback (most recent call last):
    ...
    ValueError: Perplexity response contained only a <think> reasoning block; no report was written
    """
    report = strip_think(content)
    if report.lstrip().startswith("<think>") and "</think>" not in report:
        raise ValueError(
            f"{label} response ended inside its <think> reasoning block; no report was written"
        )
    if not report.strip():
        raise ValueError(
            f"{label} response contained only a <think> reasoning block; no report was written"
        )
    return report
