"""Perplexity AI provider."""

import logging
import re
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Dict, Any

import httpx

from . import ResearchProvider
from ._chat_stream import ChatStreamState, read_chat_stream, report_from, strip_think
from ..exceptions import (
    ProviderError,
    ProviderNotConfiguredError,
    ProviderTimeoutError,
)
from ..models import ResearchResult, ProviderConfig
from ..provider_params import PerplexityParams
from ..model_cards import ProviderModelCards, create_perplexity_model_cards
from ..system_prompts import DEFAULT_RESEARCH_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

#: Default read timeout when ``ProviderConfig.timeout`` is unset, named once so
#: the HTTP client, the timeout message and ``timeout_meaning`` cannot drift.
#: The request is streamed (see research), so it bounds the gap between chunks,
#: not the whole run.
_DEFAULT_READ_TIMEOUT = 600


@dataclass
class _StreamState(ChatStreamState):
    """What has been gathered from a Perplexity event stream so far.

    Perplexity is inconsistent about chunk shape -- some streams repeat the
    whole answer so far in every chunk, others send true deltas -- so deltas
    are read as possibly cumulative (see :meth:`ChatStreamState.add_line`).

    >>> state = _StreamState()
    >>> for text in ["Hel", "Hello"]:
    ...     state.add_line('data: {"choices": [{"delta": {"content": "%s"}}]}' % text)
    >>> state.content
    'Hello'
    >>> _StreamState().add_line('data: {"error": {"message": "quota exceeded"}}')
    Traceback (most recent call last):
    ...
    ValueError: Perplexity sent an error event: quota exceeded
    """

    label: str = "Perplexity"
    cumulative_deltas: bool = True


async def _read_stream(lines: AsyncIterator[str]) -> _StreamState:
    """Consume a Perplexity event stream; see :func:`read_chat_stream`."""
    return await read_chat_stream(lines, _StreamState(), "perplexity")


_strip_think = strip_think


def _report_from(content: str) -> str:
    """Turn streamed content into the report; see :func:`report_from`.

    >>> _report_from("<think>plan</think>\\n# Report")
    '# Report'
    """
    return report_from(content, "Perplexity")


def _titled_citations(citations: List[Any], search_results: List[Any]) -> List[Any]:
    """Attach titles from ``search_results`` to the URLs in ``citations``.

    ``citations`` keeps its order, because the report's ``[n]`` markers
    number into it; ``search_results`` only supplies titles.

    >>> _titled_citations(["https://a.example", "https://b.example"],
    ...                   [{"url": "https://b.example", "title": "B"}])
    ['https://a.example', {'url': 'https://b.example', 'title': 'B'}]
    >>> _titled_citations([], [{"url": "https://b.example", "title": "B"}])
    [{'url': 'https://b.example', 'title': 'B'}]
    """
    if not citations:
        return list(search_results)
    titles = {
        r["url"]: r["title"]
        for r in search_results
        if isinstance(r, dict) and r.get("url") and r.get("title")
    }
    return [
        {"url": c, "title": titles[c]} if isinstance(c, str) and c in titles else c
        for c in citations
    ]


class PerplexityProvider(ResearchProvider):
    """Provider for Perplexity AI API."""

    credential_label = "Perplexity AI"
    credential_env_var = "PERPLEXITY_API_KEY"
    timeout_meaning = (
        "the longest gap allowed between streamed chunks, not a limit on the "
        f"whole run (default {_DEFAULT_READ_TIMEOUT} s)"
    )

    def __init__(self, config: ProviderConfig, params: Optional[PerplexityParams] = None):
        """Initialize Perplexity provider.

        Args:
            config: Provider configuration
            params: Perplexity-specific parameters
        """
        self.params = params or PerplexityParams()
        super().__init__(config, self.params.model)
        self.api_url = "https://api.perplexity.ai/chat/completions"

        logger.debug(f"Initializing Perplexity provider with model: {self.model}")
        if config.api_key:
            key_preview = config.api_key[:8] + "..." if len(config.api_key) > 8 else "***"
            logger.debug(f"API key configured (starts with: {key_preview})")

    def get_default_model(self) -> str:
        """Get default Perplexity model."""
        return "sonar-deep-research"

    @classmethod
    def model_cards(cls) -> ProviderModelCards:
        """Get model cards for Perplexity provider."""
        return create_perplexity_model_cards()

    async def research(self, query: str) -> ResearchResult:
        """Perform research using Perplexity AI API."""
        logger.info(f"Starting Perplexity research query (model: {self.model})")
        logger.debug(f"Query: {query[:100]}{'...' if len(query) > 100 else ''}")

        if not self.is_available():
            raise ProviderNotConfiguredError(self.name, self.unavailable_reason())

        # Use custom system prompt or default
        system_prompt = self.params.system_prompt or DEFAULT_RESEARCH_SYSTEM_PROMPT

        # Prepare request payload with all Perplexity-specific parameters
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            "temperature": self.params.temperature,
        }

        # Add Perplexity-specific parameters
        if self.params.reasoning_effort != "medium":
            payload["reasoning_effort"] = self.params.reasoning_effort
            logger.debug(f"Reasoning effort: {self.params.reasoning_effort}")

        if self.params.search_recency_filter:
            payload["search_recency_filter"] = self.params.search_recency_filter
            logger.debug(f"Search recency filter: {self.params.search_recency_filter}")

        if self.params.search_domain_filter:
            payload["search_domain_filter"] = self.params.search_domain_filter
            logger.info(f"Domain filtering enabled: {len(self.params.search_domain_filter)} domains")
            logger.debug(f"Domain filter: {', '.join(self.params.search_domain_filter)}")

        # Always pass return_citations since it affects response format
        payload["return_citations"] = self.params.return_citations

        # Stream the response: sonar-deep-research can take several minutes and
        # sends nothing until it is done, so a single blocking POST gets cut off
        # by any proxy with an idle timeout. Streamed chunks keep the line busy.
        payload["stream"] = True

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream"
        }

        try:
            logger.debug(f"Making streaming API request to Perplexity (model: {self.model})")
            # The read timeout is the longest gap allowed between chunks; connect
            # gets its own short limit so a bad network fails fast.
            timeout = httpx.Timeout(self.config.timeout or _DEFAULT_READ_TIMEOUT, connect=30)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    self.api_url,
                    json=payload,
                    headers=headers
                ) as response:
                    if response.is_error:
                        await response.aread()
                    response.raise_for_status()
                    stream = await _read_stream(response.aiter_lines())

            logger.info("Perplexity API request completed successfully")

            if not stream.content:
                raise ValueError("No response content received from Perplexity")
            markdown_content = _report_from(stream.content)
            logger.debug(f"Extracted markdown content: {len(markdown_content)} characters")
            data = {"citations": _titled_citations(stream.citations, stream.search_results)}

            # Extract citations from the response (both from content and metadata)
            citations = self._extract_citations(markdown_content, data)
            logger.info(f"Extracted {len(citations)} citations from response")

            return ResearchResult(
                markdown=markdown_content,
                citations=citations,
                provider=self.name,
                query=query
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"Perplexity API HTTP error: {e.response.status_code}")
            logger.debug("Error details:", exc_info=True)
            raise ValueError(f"Perplexity API HTTP error: {e.response.status_code} - {e.response.text}")
        except httpx.TimeoutException as e:
            # Before the generic handler, which would re-raise as a ValueError
            # whose message is often empty (str(ReadTimeout) frequently is), so
            # the user saw "Perplexity API error: " with nothing after it. A
            # ProviderTimeoutError reaches the CLI's timeout path instead. On a
            # streamed run this fires when the gap between chunks exceeds the
            # read timeout, which is what the timeout bounds.
            timeout_s = self.config.timeout or _DEFAULT_READ_TIMEOUT
            logger.error("Perplexity API timed out after %ss", timeout_s)
            logger.debug("Error details:", exc_info=True)
            raise ProviderTimeoutError(
                self.name, f"no response within {timeout_s}s ({type(e).__name__})"
            ) from e
        except ProviderError:
            # Already typed (e.g. a dropped stream is transient); wrapping it in
            # a bare ValueError would hide that from retry and fallback logic.
            raise
        except Exception as e:
            logger.error(f"Perplexity API request failed: {e}")
            logger.debug("Error details:", exc_info=True)
            raise ValueError(f"Perplexity API error: {e}")

    def _extract_citations(self, content: str, response_data: Optional[Dict[str, Any]] = None) -> List[str]:
        """Extract citations from Perplexity response content and metadata."""
        citations = []

        # First, try to extract citations from response metadata (if available)
        if response_data and "citations" in response_data:
            metadata_citations = response_data["citations"]
            for citation in metadata_citations:
                if isinstance(citation, dict):
                    # Handle structured citation objects
                    if "url" in citation:
                        title = citation.get("title", "")
                        url = citation["url"]
                        if title:
                            citations.append(f"{title} - {url}")
                        else:
                            citations.append(url)
                elif isinstance(citation, str):
                    citations.append(citation)

        # Extract from content as fallback
        # Look for URLs
        url_pattern = re.compile(r'https?://[^\s\)\]]+')
        urls = url_pattern.findall(content)
        citations.extend(urls)

        # Look for parenthetical citations like (Source: ...)
        source_refs = re.findall(r'\(Source: ([^)]+)\)', content)
        citations.extend(source_refs)

        # Look for "according to" patterns
        according_to_refs = re.findall(r'according to ([^,.]+)', content, re.IGNORECASE)
        citations.extend(according_to_refs)

        # Remove duplicates while preserving order
        seen = set()
        unique_citations = []
        for citation in citations:
            citation = citation.strip()
            if citation and citation not in seen:
                seen.add(citation)
                unique_citations.append(citation)

        return unique_citations