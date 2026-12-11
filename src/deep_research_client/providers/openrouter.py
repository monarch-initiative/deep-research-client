"""OpenRouter provider: research on any model OpenRouter serves.

`OpenRouter <https://openrouter.ai>`_ puts several hundred models behind one
OpenAI-style chat-completions endpoint and one key. This provider sends the
question to the chosen model as a streamed chat completion and returns the
answer with the web sources OpenRouter reports for it.

Where the searching comes from depends on the model:

* Perplexity's Sonar models (``perplexity/...``) search by themselves. They
  are sent as they are, and domain filters go in Perplexity's own
  ``search_domain_filter``, which OpenRouter passes through.
* Every other model gets OpenRouter's ``web`` plugin, which runs a search
  and hands the model the results. Without it a general model answers from
  memory and cites nothing, which is not research; ``web_search=false``
  turns it off for a caller who wants exactly that.

Either way the sources arrive as ``url_citation`` annotations on the stream,
one per chunk, and for the Sonar models a report's ``[n]`` markers number
into them in order. What is described here was read off the live API (the
recorded stream in ``tests/input/openrouter_stream.sse`` is one such answer),
not only its documentation.

The stream is read by the same code as Perplexity's (:mod:`._chat_stream`).
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from . import ResearchProvider
from ._chat_stream import ChatStreamState, read_chat_stream, report_from
from ..exceptions import (
    ProviderError,
    ProviderTimeoutError,
    ProviderTransientError,
    classify_status,
)
from ..model_cards import ProviderModelCards, create_openrouter_model_cards
from ..models import ProviderConfig, ProviderHealth, ResearchResult
from ..provider_params import OpenRouterParams
from ..system_prompts import DEFAULT_RESEARCH_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

__all__ = [
    "OPENROUTER_DEFAULT_BASE_URL",
    "OPENROUTER_DEFAULT_TIMEOUT",
    "OpenRouterProvider",
    "annotation_citations",
    "build_payload",
    "openrouter_error",
    "searches_natively",
]

#: OpenRouter's API root; ``ProviderConfig.base_url`` overrides it.
OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
#: Default deadline for a whole run when ``ProviderConfig.timeout`` is unset,
#: named once so the deadline and ``timeout_meaning`` cannot drift.
OPENROUTER_DEFAULT_TIMEOUT = 1800
#: Seconds allowed for a health probe's requests.
_PROBE_TIMEOUT = 30
#: The name every message uses for the service.
_LABEL = "OpenRouter"


def openrouter_error(provider: str, status_code: Optional[int], error: Any) -> ProviderError:
    """Turn an OpenRouter error body into a typed provider error.

    OpenRouter reports a failure the same way whether it refuses the request
    outright or fails partway through a stream that began with ``200``: an
    ``error`` object whose ``code`` is the HTTP status. Typing it by that code
    is what lets a spent balance (402) reach the fallback logic as a billing
    failure rather than as a string.

    Args:
        provider: Name of the provider that failed.
        status_code: HTTP status of the response, used when the body names none.
        error: The body's ``error`` value: an object, or occasionally a string.

    Returns:
        The typed error; a plain :class:`ProviderError` for a status that
        means the request itself was wrong (an unknown model, say).

    >>> type(openrouter_error("openrouter", 402, {"code": 402, "message": "Insufficient credits"})).__name__
    'ProviderBillingError'
    >>> type(openrouter_error("openrouter", None, {"code": 429, "message": "Rate limit exceeded"})).__name__
    'ProviderRateLimitError'
    >>> type(openrouter_error("openrouter", None, {"code": 408, "message": "timed out"})).__name__
    'ProviderTransientError'
    >>> error = openrouter_error("openrouter", 400, {"code": 400, "message": "x/y is not a valid model ID"})
    >>> type(error).__name__, error.status_code, error.detail
    ('ProviderError', 400, 'x/y is not a valid model ID')

    When the model's host refused the request, OpenRouter's own message is
    only "Provider returned error" and the host's reason is in the metadata:

    >>> openrouter_error("openrouter", 400, {"code": 400, "message": "Provider returned error", "metadata": {
    ...     "raw": '{"type": "error", "error": {"message": "Only one of `allowed_domains` and `blocked_domains` can be provided."}}'
    ... }}).detail
    'Provider returned error: Only one of `allowed_domains` and `blocked_domains` can be provided.'
    """
    if isinstance(error, dict):
        code = error.get("code")
        message = str(error.get("message") or error)
        reason = _upstream_reason(error.get("metadata"))
        if reason:
            message = f"{message}: {reason}"
    else:
        code, message = None, str(error)
    status = code if isinstance(code, int) else status_code
    if status is None:
        return ProviderError(provider, message)
    if status == 408:
        # The upstream model took too long to start; asking again may work.
        return ProviderTransientError(provider, message, status)
    return classify_status(provider, status, message) or ProviderError(provider, message, status)


def _upstream_reason(metadata: Any) -> Optional[str]:
    """Pull the model host's own explanation out of an error's metadata.

    Args:
        metadata: The error's ``metadata`` value, if it has one.

    Returns:
        The host's message where ``metadata.raw`` is its JSON error body, the
        raw text where it is not JSON, and None where there is none.

    >>> _upstream_reason({"raw": "upstream closed the connection"})
    'upstream closed the connection'
    >>> _upstream_reason({"provider_name": "Azure"}) is None
    True
    """
    raw = metadata.get("raw") if isinstance(metadata, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    inner = body.get("error") if isinstance(body, dict) else None
    if isinstance(inner, dict) and inner.get("message"):
        return str(inner["message"])
    return raw.strip()


@dataclass
class _StreamState(ChatStreamState):
    """An OpenRouter stream: true deltas, and errors typed by their code."""

    label: str = _LABEL
    provider: str = "openrouter"

    def error_from_event(self, error: Any) -> Exception:
        """Type an error sent as a stream event; see :func:`openrouter_error`."""
        return openrouter_error(self.provider, None, error)


def searches_natively(model: str) -> bool:
    """Say whether a model does its own web search, with no plugin needed.

    Perplexity's models always search. Adding OpenRouter's ``web`` plugin to
    one runs a second search beside the model's own and mixes that search's
    sources into the list the report's ``[n]`` markers number into.

    Args:
        model: An OpenRouter model ID.

    Returns:
        True for a Perplexity model.

    >>> searches_natively("perplexity/sonar-deep-research")
    True
    >>> searches_natively("anthropic/claude-sonnet-5.5")
    False
    """
    return model.startswith("perplexity/")


def build_payload(model: str, query: str, params: OpenRouterParams) -> Dict[str, Any]:
    """Build the chat-completions request body for one research question.

    Args:
        model: The OpenRouter model ID to ask.
        query: The research question.
        params: The caller's settings.

    Returns:
        The request body.

    Raises:
        ValueError: If a setting cannot take effect -- a domain filter or
            plugin option while the model has no web search to apply it to --
            so that it is refused rather than silently dropped.

    A general model gets the web plugin, which carries the domain filters:

    >>> body = build_payload("anthropic/claude-sonnet-5.5", "q", OpenRouterParams(
    ...     allowed_domains=["nih.gov"], max_results=8))
    >>> body["plugins"]
    [{'id': 'web', 'max_results': 8, 'include_domains': ['nih.gov']}]

    A Perplexity model searches by itself, so it gets no plugin and the
    filters go in its own parameter, exclusions marked with ``-``:

    >>> body = build_payload("perplexity/sonar", "q", OpenRouterParams(
    ...     allowed_domains=["nih.gov"], blocked_domains=["reddit.com"]))
    >>> "plugins" in body, body["search_domain_filter"]
    (False, ['nih.gov', '-reddit.com'])

    Optional settings are sent only when given, since not every model accepts
    every one:

    >>> sorted(build_payload("perplexity/sonar", "q", OpenRouterParams()))
    ['messages', 'model', 'stream']
    >>> build_payload("perplexity/sonar", "q", OpenRouterParams(reasoning_effort="high"))["reasoning"]
    {'effort': 'high'}

    A model ID ending in ``:online`` is OpenRouter's shorthand for the same
    plugin. Sending both runs one search, not two, and the plugin entry is
    what carries the settings (checked live, 2026-12-11), so such a model is
    treated like any other. Turning the search off for one is a contradiction:

    >>> build_payload("openai/gpt-5-nano:online", "q", OpenRouterParams(web_search=False))
    Traceback (most recent call last):
    ...
    ValueError: web_search=false cannot apply to openai/gpt-5-nano:online: the :online suffix asks OpenRouter to search; drop the suffix

    On a Perplexity model the suffix would add a second search beside the
    model's own, so it is refused unless ``web_search=true`` asks for exactly
    that:

    >>> build_payload("perplexity/sonar:online", "q", OpenRouterParams())
    Traceback (most recent call last):
    ...
    ValueError: perplexity/sonar:online searches by itself, and the :online suffix adds a second search whose sources share the list its [n] markers number into; drop the suffix, or pass web_search=true to ask for both
    >>> build_payload("perplexity/sonar:online", "q", OpenRouterParams(web_search=True))["plugins"]
    [{'id': 'web'}]

    A filter with nothing to filter is an error:

    >>> build_payload("anthropic/claude-sonnet-5.5", "q", OpenRouterParams(
    ...     web_search=False, allowed_domains=["nih.gov"]))
    Traceback (most recent call last):
    ...
    ValueError: allowed_domains needs web search, which web_search=false turned off for anthropic/claude-sonnet-5.5
    """
    if model.endswith(":online") and params.web_search is False:
        raise ValueError(
            f"web_search=false cannot apply to {model}: the :online suffix asks "
            f"OpenRouter to search; drop the suffix"
        )
    native = searches_natively(model)
    if native and model.endswith(":online") and params.web_search is None:
        raise ValueError(
            f"{model} searches by itself, and the :online suffix adds a second "
            f"search whose sources share the list its [n] markers number into; "
            f"drop the suffix, or pass web_search=true to ask for both"
        )
    use_plugin = params.web_search if params.web_search is not None else not native

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": params.system_prompt or DEFAULT_RESEARCH_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        "stream": True,
    }
    if params.temperature is not None:
        payload["temperature"] = params.temperature
    if params.max_tokens is not None:
        payload["max_tokens"] = params.max_tokens
    if params.reasoning_effort is not None:
        payload["reasoning"] = {"effort": params.reasoning_effort}

    if use_plugin:
        plugin: Dict[str, Any] = {"id": "web"}
        if params.search_engine is not None:
            plugin["engine"] = params.search_engine
        if params.max_results is not None:
            plugin["max_results"] = params.max_results
        if params.allowed_domains:
            plugin["include_domains"] = params.allowed_domains
        if params.blocked_domains:
            plugin["exclude_domains"] = params.blocked_domains
        payload["plugins"] = [plugin]
    else:
        plugin_only: Dict[str, Any] = {
            "search_engine": params.search_engine,
            "max_results": params.max_results,
        }
        if not native:
            plugin_only["allowed_domains"] = params.allowed_domains or None
            plugin_only["blocked_domains"] = params.blocked_domains or None
        unused = [name for name, value in plugin_only.items() if value is not None]
        if unused:
            why = (
                f"which {model} does itself, without the web plugin that setting belongs to"
                if native and params.web_search is None
                else f"which web_search=false turned off for {model}"
            )
            raise ValueError(f"{', '.join(unused)} needs web search, {why}")

    if native and (params.allowed_domains or params.blocked_domains):
        payload["search_domain_filter"] = [
            *params.allowed_domains,
            *(f"-{domain}" for domain in params.blocked_domains),
        ]
    return payload


def annotation_citations(annotations: List[Any]) -> List[str]:
    """List the sources named by a stream's ``url_citation`` annotations.

    Order is kept, because a Sonar report's ``[n]`` markers number into it. A
    URL annotated twice is listed once, at its first position.

    Args:
        annotations: ``delta.annotations`` entries in arrival order.

    Returns:
        One ``Title - URL`` string per source, or the bare URL without a title.

    >>> annotation_citations([
    ...     {"type": "url_citation", "url_citation": {"url": "https://a.example", "title": "A\\n  page"}},
    ...     {"type": "url_citation", "url_citation": {"url": "https://b.example"}},
    ...     {"type": "url_citation", "url_citation": {"url": "https://a.example", "title": "A again"}},
    ...     {"type": "file", "file": {}},
    ... ])
    ['A page - https://a.example', 'https://b.example']
    """
    citations: Dict[str, str] = {}
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.get("type") != "url_citation":
            continue
        source = annotation.get("url_citation") or {}
        url = source.get("url")
        if not url or url in citations:
            continue
        title = " ".join(str(source.get("title") or "").split())
        citations[url] = f"{title} - {url}" if title else url
    return list(citations.values())


class OpenRouterProvider(ResearchProvider):
    """Provider for models served through OpenRouter."""

    credential_label = "OpenRouter"
    credential_env_var = "OPENROUTER_API_KEY"
    timeout_meaning = (
        "how long the whole run may take, from sending the question to the "
        f"last chunk of the answer (default {OPENROUTER_DEFAULT_TIMEOUT} s)"
    )

    def __init__(self, config: ProviderConfig, params: Optional[OpenRouterParams] = None):
        """Initialize the OpenRouter provider.

        Args:
            config: Provider configuration; ``base_url`` overrides the API root.
            params: OpenRouter-specific parameters.
        """
        self.params = params or OpenRouterParams()
        super().__init__(config, self.params.model)
        self.base_url = (config.base_url or OPENROUTER_DEFAULT_BASE_URL).rstrip("/")
        logger.debug(f"Initializing OpenRouter provider with model: {self.model}")

    def get_default_model(self) -> str:
        """Get the default OpenRouter model."""
        return "perplexity/sonar-deep-research"

    @classmethod
    def model_cards(cls) -> ProviderModelCards:
        """Get model cards for the OpenRouter provider."""
        return create_openrouter_model_cards()

    def _headers(self) -> Dict[str, str]:
        """Build the request headers."""
        return {"Authorization": f"Bearer {self.config.api_key}"}

    @staticmethod
    def _error_body(response: httpx.Response) -> Any:
        """Read the ``error`` value out of a failed response, or its raw text."""
        try:
            body = response.json()
        except ValueError:
            return response.text
        return body.get("error", body) if isinstance(body, dict) else body

    async def check_health(self) -> ProviderHealth:
        """Probe the key and read the balance; neither call is billed.

        ``GET /key`` proves the key is accepted and shows what is left of the
        key's own spending limit, if it has one. ``GET /credits`` shows the
        account's balance. A run needs room under both, so capacity is
        reported as verified only when both were read. Once the key is
        accepted, a balance that cannot be read -- refused, dropped, or not in
        the documented shape -- leaves the provider reachable with capacity
        unverified, unless the key's own limit is already spent.

        Returns:
            Health record for this provider
        """
        if not self.is_available():
            return ProviderHealth(
                provider=self.name, configured=False, reachable=False,
                detail=self.unavailable_reason(),
            )

        async def get(client: httpx.AsyncClient, path: str) -> Dict[str, Any]:
            """Fetch one account endpoint's ``data``, raising a typed error."""
            response = await client.get(f"{self.base_url}/{path}", headers=self._headers())
            if response.is_error:
                raise openrouter_error(self.name, response.status_code, self._error_body(response))
            # An answer that is not the documented shape is reported like any
            # other failed probe: `providers --check` covers every provider,
            # and one odd answer must not end the whole listing.
            try:
                data = response.json()["data"]
            except (ValueError, KeyError, TypeError) as e:
                raise ProviderError(self.name, f"unreadable answer from /{path}") from e
            if not isinstance(data, dict):
                raise ProviderError(self.name, f"unreadable answer from /{path}")
            return data

        balance: Optional[float] = None
        try:
            async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
                key = await get(client, "key")
                # By here the key is known to work, so nothing that goes wrong
                # with the balance makes the provider unreachable.
                try:
                    credits = await get(client, "credits")
                    total, used = credits.get("total_credits"), credits.get("total_usage")
                    if not isinstance(total, (int, float)) or not isinstance(used, (int, float)):
                        raise ProviderError(self.name, "unreadable answer from /credits")
                    balance = total - used
                except ProviderError as e:
                    status = f"{e.status_code} " if e.status_code else ""
                    balance_note = f"account balance not readable ({status}{e.detail})"
                except httpx.HTTPError as e:
                    balance_note = f"account balance not readable ({type(e).__name__})"
        except ProviderError as e:
            return ProviderHealth(
                provider=self.name, configured=True, reachable=False, detail=e.diagnosis
            )
        except httpx.HTTPError as e:
            return ProviderHealth(
                provider=self.name, configured=True, reachable=False,
                detail=f"{type(e).__name__}: {e}",
            )

        key_left = key.get("limit_remaining")
        if not isinstance(key_left, (int, float)):
            key_left = None
        notes = [f"account balance ${balance:.2f}" if balance is not None else balance_note]
        if key_left is not None:
            notes.append(f"key limit has ${key_left:.2f} left")
        detail = "; ".join(notes)
        key_has_room = key_left is None or key_left > 0
        if balance is None and key_has_room:
            return ProviderHealth(provider=self.name, configured=True, reachable=True, detail=detail)
        has_room = key_has_room and (balance is None or balance > 0)
        return ProviderHealth(
            provider=self.name, configured=True, reachable=has_room,
            capacity_verified=has_room, detail=detail,
        )

    async def research(self, query: str) -> ResearchResult:
        """Perform research by asking a model through OpenRouter.

        Args:
            query: The research question.

        Returns:
            The model's report, the sources OpenRouter reported for it, and
            what the run used and cost.
        """
        self.require_available()
        payload = build_payload(self.model, query, self.params)
        searching = "plugins" in payload or searches_natively(self.model)
        logger.info(f"Starting OpenRouter research query (model: {self.model})")
        if not searching:
            logger.warning(
                f"OpenRouter: web search is off for {self.model}; the answer comes "
                f"from the model's memory and will carry no sources"
            )

        deadline = self.config.timeout or OPENROUTER_DEFAULT_TIMEOUT
        state = _StreamState(provider=self.name)
        try:
            # The deadline is on the whole run, not on the gap between chunks:
            # OpenRouter sends keep-alive lines while a model works, so a gap
            # limit alone would never end a run that had stalled upstream.
            async with asyncio.timeout(deadline):
                async with httpx.AsyncClient(timeout=httpx.Timeout(deadline, connect=30)) as client:
                    async with client.stream(
                        "POST",
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers={**self._headers(), "Accept": "text/event-stream"},
                    ) as response:
                        if response.is_error:
                            await response.aread()
                            raise openrouter_error(
                                self.name, response.status_code, self._error_body(response)
                            )
                        await read_chat_stream(response.aiter_lines(), state, self.name)
        except (TimeoutError, httpx.TimeoutException) as e:
            raise ProviderTimeoutError(
                self.name,
                f"no finished answer within {deadline}s "
                f"({len(state.content)} characters had arrived)",
            ) from e

        if not state.content:
            raise ValueError(f"No response content received from {_LABEL}")
        markdown = report_from(state.content, _LABEL)
        citations = annotation_citations(state.annotations)
        logger.info(f"OpenRouter research completed with {len(citations)} citations")
        if searching and not citations:
            logger.warning("OpenRouter reported no sources for this answer")

        run_metadata: Dict[str, Any] = {"web_search": searching}
        if state.upstream:
            run_metadata["upstream_provider"] = state.upstream
        if state.usage:
            run_metadata["usage"] = state.usage
        return ResearchResult(
            markdown=markdown,
            citations=citations,
            provider=self.name,
            query=query,
            # The model OpenRouter says answered, which for a routed request
            # (``openrouter/auto``) is not the one that was asked for.
            model=state.model or self.model,
            run_metadata=run_metadata,
            provider_job_id=state.response_id,
        )
