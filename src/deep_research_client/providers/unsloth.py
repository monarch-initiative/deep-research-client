"""Unsloth Studio provider: deep research on a local, open model.

`Unsloth Studio <https://unsloth.ai>`_ is a desktop app that serves local
models (GGUF through llama.cpp, among others). Besides an OpenAI-compatible
``/v1`` endpoint it has a Deep Research feature: the loaded model writes a
plan, then searches the web and reads pages step by step, and writes a report
whose inline links point only at sources it collected. This provider drives
that feature over Studio's HTTP API, so the retrieval is Studio's, the model
is whatever Studio has loaded, and nothing leaves the machine except the web
searches and page fetches themselves.

The research-run routes are the ones Studio's own interface uses. They are not
a documented public API, so this module follows what Studio v0.1.924-beta
(unsloth 2026.11.11) serves, read from its ``/openapi.json`` and exercised
against a running instance:

1. ``POST /api/chat/threads`` and ``PUT .../messages/{id}`` store the question
   as a chat message, because a run is always attached to one.
2. ``POST /api/chat/research-runs`` starts the run; the model writes a plan.
3. The run waits in ``awaiting_approval``. A person approves the plan in the
   interface; here ``POST .../approve`` does, since nobody is watching.
4. ``GET /api/chat/research-runs/{id}`` is polled until the run is
   ``completed``, ``failed`` or ``cancelled``.

Nothing here depends on where Studio runs or which backend holds the model;
the address is configuration, and the model is read from Studio. Requests to
it can go unanswered for a minute or more while a run is working (seen from
WSL to Studio on Windows), so a connection that times out, or a status check
that gets no answer, is retried rather than treated as a failure (see
:data:`UNSLOTH_BUSY_GRACE`).

A report records Studio's ID for the model that wrote it as its ``model``,
with the interface, its version and the quantization in ``run_metadata``.

Deleting a run's chat thread deletes the run with it, so a result carries the
run's ID only when ``keep_thread`` leaves something for the ID to point at.

To use Studio only as the model behind this package's own agent, point the
ToolUniverse provider at its ``/v1`` endpoint instead; see
docs/reference/providers.md.
"""

import asyncio
from datetime import datetime
import ipaddress
import logging
import re
import time
from typing import Annotated, Any, Iterable, Optional
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from . import ResearchProvider
from ..exceptions import (
    MAX_DETAIL_CHARS,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderTimeoutError,
    ProviderTransientError,
    classify_status,
    truncate_detail,
)
from ..model_cards import ProviderModelCards, create_unsloth_model_cards
from ..models import ProviderConfig, ProviderHealth, ResearchResult
from ..provider_params import UnslothParams

logger = logging.getLogger(__name__)

__all__ = [
    "STUDIO_INTERFACE",
    "StudioRun",
    "StudioSetup",
    "UNSLOTH_DEFAULT_BASE_URL",
    "UnslothProvider",
    "cited_sources",
    "link_bare_citations",
    "loaded_chat_models",
    "loaded_model",
    "run_result",
    "sends_key_unencrypted",
    "studio_root",
    "uncited_sources",
]

#: Where Studio's desktop app listens unless told otherwise.
UNSLOTH_DEFAULT_BASE_URL = "http://127.0.0.1:8888"
#: Default deadline for a whole run when ``ProviderConfig.timeout`` is unset,
#: named once so the deadline and ``timeout_meaning`` cannot drift.
UNSLOTH_DEFAULT_TIMEOUT = 1800
#: Seconds allowed for one HTTP request. Every call here is a short read or
#: write of run state; the research itself happens inside Studio.
UNSLOTH_REQUEST_TIMEOUT = 30
#: Seconds to wait for a connection before trying a fresh one.
UNSLOTH_CONNECT_TIMEOUT = 10
#: How long connections to Studio may keep timing out before the provider
#: gives up on it. Stretches of over a minute were observed during runs.
UNSLOTH_BUSY_GRACE = 300
#: How long the first call of a run waits for an answer. Before anything has
#: been started, silence more likely means Studio is not running than that it
#: is busy; on WSL with mirrored networking a closed port times out instead
#: of refusing. Long enough to ride out one stray connection timeout.
UNSLOTH_FIRST_CONTACT_GRACE = 20
#: Seconds allowed for reading Studio's version, which a run can do without.
UNSLOTH_VERSION_LOOKUP_TIMEOUT = 5
#: Seconds to pause before retrying a request. A timeout spaces retries out by
#: itself, but a reset or dropped connection fails at once, and without a
#: pause the retries would run back to back for the whole grace.
UNSLOTH_RETRY_PAUSE = 1.0
#: How long each cleanup call waits for an answer. Cleanup runs after the
#: deadline has passed or the run has ended, so it gets a short budget of its
#: own rather than holding up the result for the full busy grace.
UNSLOTH_CLEANUP_GRACE = 60

#: Failures that leave it unknown whether Studio received the request. A read
#: can simply be asked again; a write cannot, since it may have been applied.
_UNANSWERED_REQUEST = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError)

#: What Studio puts in ``owned_by`` on every row of its model list.
_STUDIO_OWNER = "unsloth-studio"
#: The status a reverse proxy returns when the server behind it did not answer in time.
_GATEWAY_TIMEOUT = 504
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
#: A bracketed label that is not already part of a link: ``[Some title]``.
#: What follows rules out an inline link ``[a](u)``, a reference link
#: ``[a][1]`` and a reference definition ``[a]: u``; what precedes rules out
#: an image ``![a]`` and a label nested in a link ``[[a]](u)``.
_UNLINKED_LABEL = re.compile(r"(?<![\[!])\[([^\[\]]+)\](?![(\[:])")
#: Fenced blocks and inline code spans, whose text is shown as written.
_CODE = re.compile(r"(```.*?```|`[^`\n]+`)", re.DOTALL)
_PMC_ID = re.compile(r"PMC\d+")
_TYPOGRAPHIC_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def _empty_text_for_null(value: Any) -> Any:
    """Read a null as an empty string."""
    return "" if value is None else value


def _empty_list_for_null(value: Any) -> Any:
    """Read a null as an empty list."""
    return [] if value is None else value


#: Text Studio may send as null. Studio writes other empty fields that way
#: (``error``, ``ragScope``), and every poll parses the whole run, so a null
#: here must not end a run that is going fine.
_Text = Annotated[str, BeforeValidator(_empty_text_for_null)]


class StudioSource(BaseModel):
    """A web page a research run collected.

    >>> StudioSource.model_validate({"url": "https://a.example", "title": None}).title
    ''
    """

    model_config = ConfigDict(extra="ignore")

    url: str
    title: _Text = ""


class StudioStep(BaseModel):
    """One search or page fetch a research run performed."""

    model_config = ConfigDict(extra="ignore")

    title: _Text = ""
    status: _Text = ""
    result: Optional[dict[str, Any]] = None


class StudioRun(BaseModel):
    """A research run as ``GET /api/chat/research-runs/{id}`` returns it.

    Only the fields this provider reads are declared; Studio returns more, and
    may add to them.

    >>> run = StudioRun.model_validate({"id": "r1", "status": "awaiting_approval",
    ...                                 "planRevision": 1, "planHash": "ab"})
    >>> (run.status, run.plan_revision, run.report, run.sources)
    ('awaiting_approval', 1, None, [])
    >>> empty = StudioRun.model_validate({"id": "r1", "status": "planning", "steps": None, "sources": None})
    >>> (empty.steps, empty.sources)
    ([], [])
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    status: str
    plan: Optional[dict[str, Any]] = None
    plan_revision: Optional[int] = Field(default=None, alias="planRevision")
    plan_hash: Optional[str] = Field(default=None, alias="planHash")
    error: Optional[Any] = None
    report: Optional[str] = None
    steps: Annotated[list[StudioStep], BeforeValidator(_empty_list_for_null)] = Field(default_factory=list)
    sources: Annotated[list[StudioSource], BeforeValidator(_empty_list_for_null)] = Field(default_factory=list)


#: The interface's name as recorded on a report. The provider name says which
#: wrapper ran; this says what served the model.
STUDIO_INTERFACE = "Unsloth Studio"


class StudioSetup(BaseModel):
    """What produced a report: the model that wrote it and the Studio that served it.

    A report from a local model is only interpretable with both. The same
    model ID covers quantizations that differ in quality, and Studio's own
    research prompts and tools change between its releases.

    >>> StudioSetup(llm="unsloth/gemma-4-E4B-it-qat-GGUF", quantization="UD-Q4_K_XL",
    ...             interface_version="v0.1.924-beta").provenance()
    {'interface': 'Unsloth Studio', 'interface_version': 'v0.1.924-beta', 'llm': 'unsloth/gemma-4-E4B-it-qat-GGUF', 'quantization': 'UD-Q4_K_XL'}
    """

    llm: str = Field(description="Studio's ID for the model that did the work")
    quantization: Optional[str] = Field(default=None, description="Quantization in memory, when Studio reports it")
    interface_version: Optional[str] = Field(default=None, description="Studio's release, e.g. v0.1.924-beta")
    unsloth_version: Optional[str] = Field(default=None, description="Version of the unsloth package Studio runs on")

    def provenance(self) -> dict[str, str]:
        """Return the fields for a report's ``run_metadata``, leaving out what Studio did not report."""
        fields = {
            "interface": STUDIO_INTERFACE,
            "interface_version": self.interface_version,
            "unsloth_version": self.unsloth_version,
            "llm": self.llm,
            "quantization": self.quantization,
        }
        return {key: value for key, value in fields.items() if value is not None}


def _may_retry(error: httpx.TransportError, method: str) -> bool:
    """Say whether a request that failed in transit can safely be sent again.

    >>> _may_retry(httpx.ConnectTimeout("timed out"), "POST")
    True
    >>> _may_retry(httpx.ReadTimeout("timed out"), "GET")
    True
    >>> _may_retry(httpx.ReadTimeout("timed out"), "POST")
    False
    >>> _may_retry(httpx.WriteError("broken pipe"), "GET")
    False
    """
    if isinstance(error, httpx.ConnectTimeout):
        return True
    return method == "GET" and isinstance(error, _UNANSWERED_REQUEST)


def studio_root(base_url: Optional[str]) -> str:
    """Return Studio's root URL, accepting the OpenAI-style ``/v1`` form too.

    The research routes live under ``/api`` and the model list under ``/v1``,
    so the root is what is configured; a URL copied from an OpenAI-compatible
    client's settings ends in ``/v1`` and means the same server.

    >>> studio_root(None)
    'http://127.0.0.1:8888'
    >>> studio_root("http://localhost:8888/v1/")
    'http://localhost:8888'
    >>> studio_root("http://studio.lan:9000")
    'http://studio.lan:9000'
    """
    return (base_url or UNSLOTH_DEFAULT_BASE_URL).rstrip("/").removesuffix("/v1")


def _is_this_machine(host: str) -> bool:
    """Say whether a URL's host is this machine: ``localhost`` or a loopback address."""
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a hostname, which is another machine as far as can be told here
        return False
    # An IPv4 address written inside an IPv6 one (::ffff:127.0.0.1) is judged as the IPv4 address.
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def sends_key_unencrypted(root: str) -> bool:
    """Say whether the API key would cross a network in the clear.

    Plain ``http`` to the same machine is how the desktop app is normally
    reached and exposes nothing. Plain ``http`` to another host sends the
    bearer key where others on the network can read it.

    >>> [sends_key_unencrypted(url) for url in
    ...  ("http://127.0.0.1:8888", "http://localhost:8888", "http://[::1]:8888", "https://studio.example")]
    [False, False, False, False]
    >>> [sends_key_unencrypted(url) for url in ("http://studio.lan:9000", "http://127.example.com")]
    [True, True]

    Every way of writing the loopback address counts as this machine:

    >>> [sends_key_unencrypted(f"http://{host}:8888") for host in
    ...  ("127.0.0.53", "[0:0:0:0:0:0:0:1]", "[::ffff:127.0.0.1]")]
    [False, False, False]
    >>> sends_key_unencrypted("http://127.999.0.1:8888")
    True
    """
    parts = urlsplit(root)
    return parts.scheme == "http" and not _is_this_machine(parts.hostname or "")


def loaded_chat_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the distinct chat models Studio has loaded, from its ``/v1/models`` list.

    The list holds more rows than there are models. Image, speech and other
    non-chat models carry a ``task``. A loaded model can also appear again
    under an alias (``alias_for``) and as ``<id>:<quant>`` naming the
    quantization in memory. Neither is a second model, so neither is counted.

    >>> rows = [{"id": "unsloth/gemma", "loaded": True, "quant": "Q4_K_M"},
    ...         {"id": "unsloth/gemma:Q4_K_M", "loaded": True},
    ...         {"id": "gemma", "loaded": True, "alias_for": "unsloth/gemma"},
    ...         {"id": "unsloth/z-image", "loaded": True, "task": "text-to-image"},
    ...         {"id": "unsloth/phi-4", "loaded": False}]
    >>> [row["id"] for row in loaded_chat_models(rows)]
    ['unsloth/gemma']
    """
    rows = [m for m in models if m.get("loaded") and not m.get("task") and not m.get("alias_for")]
    ids = {row["id"] for row in rows}
    return [row for row in rows if row["id"].rpartition(":")[0] not in ids]


def loaded_model(
    models: list[dict[str, Any]], requested: Optional[str], provider: str = "unsloth",
) -> dict[str, Any]:
    """Pick the model a run will use from Studio's ``/v1/models`` list.

    A research run needs its model loaded before it starts. Loading one is
    slow and takes the GPU, so it is left to the person at the machine: this
    names the loaded model, or says what to load, and never loads anything
    itself. Studio can hold several chat models at once; then the caller has
    to say which, because a guess would put the wrong model's name on the
    report.

    Args:
        models: The ``data`` list of a ``/v1/models`` response.
        requested: The ``llm`` parameter, or None to take the loaded model.
        provider: Provider name for the error.

    Returns:
        The list's row for the model: its ``id``, and ``quant`` when Studio
        reports the quantization.

    Raises:
        ProviderNotConfiguredError: If nothing is loaded, several models are
            loaded and none was requested, or the requested one is not loaded.

    >>> models = [{"id": "unsloth/gemma", "loaded": True, "quant": "Q4_K_M"},
    ...           {"id": "unsloth/gemma:Q4_K_M", "loaded": True},
    ...           {"id": "unsloth/phi-4", "loaded": False},
    ...           {"id": "unsloth/z-image", "loaded": True, "task": "text-to-image"}]
    >>> loaded_model(models, None)
    {'id': 'unsloth/gemma', 'loaded': True, 'quant': 'Q4_K_M'}
    >>> loaded_model(models, "unsloth/gemma:Q4_K_M")["id"]
    'unsloth/gemma:Q4_K_M'

    An alias names a model too, but the report should carry the model's own
    ID and quantization, so the row it stands for is returned:

    >>> aliased = models + [{"id": "gemma", "loaded": True, "alias_for": "unsloth/gemma"}]
    >>> loaded_model(aliased, "gemma")
    {'id': 'unsloth/gemma', 'loaded': True, 'quant': 'Q4_K_M'}
    >>> def refusal(models, requested):
    ...     try:
    ...         loaded_model(models, requested)
    ...     except ProviderNotConfiguredError as error:
    ...         return error.detail
    >>> refusal(models, "unsloth/phi-4")
    "model 'unsloth/phi-4' is not loaded in Unsloth Studio (loaded: unsloth/gemma); load it there, or drop the llm parameter"
    >>> refusal([{"id": "unsloth/phi-4", "loaded": False}], None)
    'no chat model is loaded in Unsloth Studio; load one there first'
    >>> refusal(models + [{"id": "unsloth/qwen", "loaded": True}], None)
    'Unsloth Studio has more than one chat model loaded (unsloth/gemma, unsloth/qwen); name one with the llm parameter'
    """
    distinct = loaded_chat_models(models)
    names = ", ".join(row["id"] for row in distinct)
    if not distinct:
        raise ProviderNotConfiguredError(
            provider, "no chat model is loaded in Unsloth Studio; load one there first"
        )
    if requested is None:
        if len(distinct) > 1:
            raise ProviderNotConfiguredError(
                provider,
                f"Unsloth Studio has more than one chat model loaded ({names}); "
                "name one with the llm parameter",
            )
        return distinct[0]
    # An alias or a quantization-pinned ID names a loaded model as well as its own row does.
    by_id = {m["id"]: m for m in models if m.get("loaded") and not m.get("task")}
    if requested not in by_id:
        raise ProviderNotConfiguredError(
            provider,
            f"model '{requested}' is not loaded in Unsloth Studio "
            f"(loaded: {names}); load it there, or drop the llm parameter",
        )
    row = by_id[requested]
    return by_id.get(row.get("alias_for"), row)


def _title_key(title: str) -> str:
    """Fold case, spacing and typographic quotes, which models change when copying a title."""
    return " ".join(title.translate(_TYPOGRAPHIC_QUOTES).casefold().split())


def _naming_one_url(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Map each key to its URL, leaving out a key that goes with more than one.

    >>> _naming_one_url([("a", "u1"), ("b", "u2"), ("a", "u3"), ("b", "u2")])
    {'b': 'u2'}
    """
    urls: dict[str, set[str]] = {}
    for key, url in pairs:
        urls.setdefault(key, set()).add(url)
    return {key: next(iter(found)) for key, found in urls.items() if len(found) == 1}


def link_bare_citations(report: str, sources: list[StudioSource]) -> str:
    """Link citations the model wrote as a bare ``[label]`` naming a collected source.

    Studio rewrites the model's citations into links to collected sources, but
    leaves one as it stands when it does not recognise it, and small models
    often cite by a page's title or its PubMed Central ID instead. Two kinds
    of label are unambiguous and get the source's URL:

    - one equal to a collected source's title, apart from case, spacing and
      quote style;
    - one containing PMC IDs that all belong to a single collected source.

    Anything else is left alone: a guess would attach a statement to a page
    that may not support it.

    >>> sources = [StudioSource(url="https://a.example/1", title="LRRK2 in Parkinson's Disease - PMC"),
    ...            StudioSource(url="https://pmc.ncbi.nlm.nih.gov/articles/PMC13568663/", title="GBA1 variants"),
    ...            StudioSource(url="https://pmc.ncbi.nlm.nih.gov/articles/PMC222/", title="Other")]
    >>> link_bare_citations("Kinase [LRRK2 in Parkinson\u2019s disease - PMC]. See [1] and [A](https://x.example).", sources)
    'Kinase [LRRK2 in Parkinson\u2019s disease - PMC](https://a.example/1). See [1] and [A](https://x.example).'
    >>> link_bare_citations("Risk rises [PMC13568663, NRR-D-25-01082].", sources)
    'Risk rises [PMC13568663, NRR-D-25-01082](https://pmc.ncbi.nlm.nih.gov/articles/PMC13568663/).'

    A label naming two collected sources, or one that was not collected, stays as written:

    >>> link_bare_citations("Both [PMC13568663, PMC222] and [PMC999].", sources)
    'Both [PMC13568663, PMC222] and [PMC999].'

    So does a title two collected pages share, since it does not say which one was meant:

    >>> same_title = [StudioSource(url="https://a.example/1", title="LRRK2 review"),
    ...               StudioSource(url="https://b.example/2", title="LRRK2 Review")]
    >>> link_bare_citations("Shown in [LRRK2 review].", same_title)
    'Shown in [LRRK2 review].'

    Brackets that are already part of a link, or sit inside code, are not citations to repair:

    >>> a = [StudioSource(url="https://a.example/1", title="A")]
    >>> for text in ("[A]: https://z.example", "[[A]](https://z.example)", "[A][1]", "![A](a.png)", "`x[A]`"):
    ...     assert link_bare_citations(text, a) == text
    >>> link_bare_citations("`x[A]` but [A].", a)
    '`x[A]` but [A](https://a.example/1).'
    """
    by_title = _naming_one_url((_title_key(source.title), source.url) for source in sources if source.title)
    by_pmc_id = _naming_one_url(
        (pmc_id, source.url) for source in sources for pmc_id in _PMC_ID.findall(source.url)
    )

    def linked(match: re.Match[str]) -> str:
        label = match.group(1)
        url = by_title.get(_title_key(label))
        if url is None:
            named = {by_pmc_id.get(pmc_id) for pmc_id in _PMC_ID.findall(label)}
            url = named.pop() if len(named) == 1 else None
        return f"{match.group(0)}({url})" if url else match.group(0)

    # Splitting on a pattern with one group alternates prose and code.
    pieces = _CODE.split(report)
    return "".join(
        piece if index % 2 else _UNLINKED_LABEL.sub(linked, piece)
        for index, piece in enumerate(pieces)
    )


def _link_targets(url: str) -> tuple[str, ...]:
    """Return the ways markdown can end a link whose target is exactly this URL."""
    return (f"]({url})", f"]({url} ", f"](<{url}>)")


def cited_sources(report: str, sources: list[StudioSource]) -> list[StudioSource]:
    """Return the collected sources the report links to, in order of first use.

    A run collects more pages than it cites: search hits it never opened are
    in ``sources`` too. Only a page the report links to backs a statement in
    it, so only those are citations.

    >>> sources = [StudioSource(url="https://a.example/1", title="A"),
    ...            StudioSource(url="https://b.example/2", title="B"),
    ...            StudioSource(url="https://c.example/3", title="C")]
    >>> report = "X [B](https://b.example/2). Y [A](https://a.example/1) and [B](https://b.example/2)."
    >>> [s.title for s in cited_sources(report, sources)]
    ['B', 'A']

    A URL is looked for whole, so one containing parentheses is still found:

    >>> wiki = StudioSource(url="https://en.wikipedia.org/wiki/LRRK2_(gene)", title="W")
    >>> [s.title for s in cited_sources("[W](https://en.wikipedia.org/wiki/LRRK2_(gene)).", [wiki])]
    ['W']

    Markdown's other ways of writing a link target count too: with a title, or in angle brackets.

    >>> [s.title for s in cited_sources('[b](<https://b.example/2>) [a](https://a.example/1 "A page")', sources)]
    ['B', 'A']

    A longer URL that merely starts with a source's URL is a different page:

    >>> cited_sources("[x](https://a.example/10)", sources)
    []

    When Studio collects the same URL twice, the first title wins (matching
    :func:`uncited_sources`):

    >>> dup = [StudioSource(url="https://a.example/1", title="First"),
    ...        StudioSource(url="https://a.example/1", title="Second")]
    >>> [s.title for s in cited_sources("[a](https://a.example/1)", dup)]
    ['First']
    """
    first_use = {
        source.url: min(
            (position for position in map(report.find, _link_targets(source.url)) if position >= 0),
            default=-1,
        )
        for source in sources
    }
    cited = {url: position for url, position in first_use.items() if position >= 0}
    by_url: dict[str, StudioSource] = {}
    for source in sources:
        by_url.setdefault(source.url, source)
    return [by_url[url] for url in sorted(cited, key=cited.__getitem__)]


def uncited_sources(sources: list[StudioSource], cited: list[StudioSource]) -> list[StudioSource]:
    """Return the collected sources the report does not cite, once each, in collection order.

    These stay out of the citations: nothing in the report rests on them, and a
    reference check run over them would be judging pages the model never used.
    Studio can collect one page twice, from two searches, so they are kept once
    by URL (first occurrence).

    >>> sources = [StudioSource(url="https://a.example", title="A"),
    ...            StudioSource(url="https://a.example", title="A again"),
    ...            StudioSource(url="https://b.example", title="B"),
    ...            StudioSource(url="https://b.example", title="B again"),
    ...            StudioSource(url="https://c.example", title="")]
    >>> [(s.url, s.title) for s in uncited_sources(sources, sources[:1])]
    [('https://b.example', 'B'), ('https://c.example', '')]
    >>> uncited_sources(sources[:2], sources[:1])
    []
    >>> uncited_sources([], [])
    []
    """
    seen = {source.url for source in cited}
    kept: list[StudioSource] = []
    for source in sources:
        if source.url not in seen:
            seen.add(source.url)
            kept.append(source)
    return kept


def run_result(
    run: StudioRun,
    query: str,
    *,
    provider: str,
    setup: StudioSetup,
    instance_url: str,
    start_time: datetime,
    end_time: datetime,
    run_kept: bool = False,
) -> ResearchResult:
    """Turn a finished research run into a research result.

    Args:
        run: The run in a terminal state.
        query: The question that was asked.
        provider: Provider name to record.
        setup: The model that did the work and the Studio that served it.
            The model's own ID is recorded as the result's ``model``, so a
            report's header names what wrote it; the interface and its
            version go in ``run_metadata``.
        instance_url: Studio's root URL.
        start_time: When the provider started.
        end_time: When the run finished.
        run_kept: Whether the run still exists in Studio. Its ID is recorded
            as ``provider_job_id`` only then; the ID of a deleted run would
            be a handle on nothing.

    Returns:
        The report, with the sources it links to as citations.

    Raises:
        ValueError: If the run failed, was cancelled, or wrote no report.

    >>> now = datetime(2026, 11, 24)
    >>> def result(run, run_kept=False):
    ...     return run_result(StudioRun.model_validate(run), "q", provider="unsloth",
    ...                       setup=StudioSetup(llm="unsloth/gemma", quantization="Q4_K_M"),
    ...                       instance_url="http://127.0.0.1:8888",
    ...                       start_time=now, end_time=now, run_kept=run_kept)
    >>> done = result({"id": "r1", "status": "completed", "report": "See [A](https://a.example).",
    ...                "sources": [{"url": "https://a.example", "title": "A"},
    ...                            {"url": "https://b.example", "title": "B"}]})
    >>> (done.citations, done.provider_job_id, done.run_metadata["sources_collected"])
    (['A - https://a.example'], None, 2)

    The collected pages the report does not link to are kept as well, apart
    from the citations, since a page a small model found and then left out is
    still a lead:

    >>> done.run_metadata["sources_uncited"]
    [{'title': 'B', 'url': 'https://b.example'}]
    >>> result({"id": "r0", "status": "completed", "report": "Text."}).run_metadata["sources_uncited"]
    []
    >>> (done.model, done.run_metadata["interface"], done.run_metadata["quantization"])
    ('unsloth/gemma', 'Unsloth Studio', 'Q4_K_M')
    >>> result({"id": "r1", "status": "completed", "report": "Text."}, run_kept=True).provider_job_id
    'r1'
    >>> result({"id": "r1", "status": "failed", "error": "model stopped responding"})
    Traceback (most recent call last):
    ...
    ValueError: Unsloth Studio research run r1 failed: model stopped responding
    >>> result({"id": "r1", "status": "completed", "report": " "})
    Traceback (most recent call last):
    ...
    ValueError: Unsloth Studio research run r1 completed without a report
    """
    if run.status != "completed":
        reason = f": {run.error}" if run.error else ""
        raise ValueError(f"Unsloth Studio research run {run.id} {run.status}{reason}")
    if not run.report or not run.report.strip():
        raise ValueError(f"Unsloth Studio research run {run.id} completed without a report")
    report = link_bare_citations(run.report, run.sources)
    cited = cited_sources(report, run.sources)
    uncited = uncited_sources(run.sources, cited)
    return ResearchResult(
        markdown=report,
        citations=[f"{s.title} - {s.url}" if s.title else s.url for s in cited],
        provider=provider,
        query=query,
        title=(run.plan or {}).get("title"),
        model=setup.llm,
        start_time=start_time,
        end_time=end_time,
        duration_seconds=(end_time - start_time).total_seconds(),
        provider_job_id=run.id if run_kept else None,
        provider_instance_url=instance_url,
        run_metadata={
            **setup.provenance(),
            "steps": [
                {
                    "action": step.result.get("action"),
                    "input": step.result.get("input"),
                    # A fetch can fail; without this the record would say
                    # the model read a page it never got.
                    "status": step.status,
                    "sources_found": step.result.get("sourceCount"),
                }
                for step in run.steps
                if step.result
            ],
            "sources_collected": len(run.sources),
            "sources_cited": len(cited),
            "sources_uncited": [{"title": s.title, "url": s.url} for s in uncited],
        },
    )


class UnslothProvider(ResearchProvider):
    """Run Unsloth Studio's Deep Research on the model it has loaded.

    ``ProviderConfig.api_key`` is a Studio API key (``sk-unsloth-...``, made in
    Studio's settings) and ``base_url`` is where Studio listens. Auto-detection
    reads them from ``UNSLOTH_API_KEY`` and ``UNSLOTH_BASE_URL``.

    >>> provider = UnslothProvider(ProviderConfig(name="unsloth", api_key="sk-unsloth-x"))
    >>> (provider.is_available(), provider.base_url, provider.model)
    (True, 'http://127.0.0.1:8888', 'unsloth-studio-research')
    >>> UnslothProvider(ProviderConfig(name="unsloth")).unavailable_reason()
    'no Unsloth Studio API key configured (set UNSLOTH_API_KEY)'
    """

    credential_env_var = "UNSLOTH_API_KEY"
    credential_label = "Unsloth Studio (local models)"
    credential_noun = "Unsloth Studio"
    #: What a run produces depends on whichever local model is loaded, often a
    #: small one. A hosted provider that failed must not be quietly replaced
    #: by that; naming this provider as a fallback still works.
    automatic_fallback = False
    timeout_meaning = (
        "how long the whole research run may take before it is cancelled in "
        f"Studio (default {UNSLOTH_DEFAULT_TIMEOUT} s)"
    )

    def __init__(self, config: ProviderConfig, params: Optional[UnslothParams] = None):
        """Initialize the provider without contacting Studio.

        Args:
            config: Provider configuration; ``api_key`` is a Studio API key
            params: Optional Unsloth parameters

        Raises:
            ValueError: If ``model`` names anything but the one research
                model. A Studio model ID belongs in ``llm``, where it is
                checked against what is loaded; accepted as ``model`` it would
                be recorded on the report without having been used.
        """
        self.params = params or UnslothParams()
        super().__init__(config, self.params.model)
        if self.model != self.get_default_model():
            raise ValueError(
                f"Unsloth has one research model, '{self.get_default_model()}', not '{self.model}'. "
                "To name the Studio model that does the work, use the llm parameter (--param llm=...)"
            )

    @property
    def base_url(self) -> str:
        """Studio's root URL, without a trailing slash or ``/v1``."""
        return studio_root(self.config.base_url)

    def get_default_model(self) -> str:
        """Return the research model card identity, distinct from the LLM ID."""
        return "unsloth-studio-research"

    @classmethod
    def model_cards(cls) -> ProviderModelCards:
        """Return the model card describing Studio's Deep Research."""
        return create_unsloth_model_cards()

    def _client(self) -> httpx.AsyncClient:
        """Build an HTTP client authenticated with the configured key.

        Every use of the key goes through here, a health check as much as a
        run, so this is where sending it in the clear is warned about.
        """
        if sends_key_unencrypted(self.base_url):
            logger.warning(
                f"Sending the Unsloth Studio API key over unencrypted http to {self.base_url}; "
                "use https, or a tunnel, to reach a Studio on another machine"
            )
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            timeout=httpx.Timeout(UNSLOTH_REQUEST_TIMEOUT, connect=UNSLOTH_CONNECT_TIMEOUT),
        )

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        """Read Studio's error body, in either of the two shapes it uses.

        >>> UnslothProvider._error_detail(httpx.Response(401, json={"detail": "Not authenticated"}))
        'Not authenticated'
        >>> UnslothProvider._error_detail(httpx.Response(401, json={"error": {"message": "Bad key"}}))
        'Bad key'
        >>> UnslothProvider._error_detail(httpx.Response(502, text="Bad Gateway"))
        'Bad Gateway'
        """
        is_json = response.headers.get("content-type", "").startswith("application/json")
        body = response.json() if is_json else None
        if isinstance(body, dict):
            if isinstance(body.get("detail"), str):
                return body["detail"]
            if isinstance(body.get("error"), dict) and isinstance(body["error"].get("message"), str):
                return body["error"]["message"]
        return truncate_detail(response.text, MAX_DETAIL_CHARS)

    def _not_studio(self) -> ProviderNotConfiguredError:
        """Build the error for an answer that cannot have come from Unsloth Studio."""
        return ProviderNotConfiguredError(
            self.name,
            f"{self.base_url} did not answer like Unsloth Studio; check UNSLOTH_BASE_URL "
            "(Studio moves to the next free port when its own is taken)",
        )

    def _decoded(self, response: httpx.Response) -> Any:
        """Decode a successful response, or say that it is not Studio's.

        Another program on the port can answer 200 with a web page. Read as
        JSON that would surface as a decoding error that says nothing about
        the cause.

        Raises:
            ProviderNotConfiguredError: If the body is not JSON

        >>> provider = UnslothProvider(ProviderConfig(name="unsloth", api_key="k"))
        >>> provider._decoded(httpx.Response(200, json={"status": "deleted"}))
        {'status': 'deleted'}
        >>> provider._decoded(httpx.Response(204)) is None
        True
        >>> try:
        ...     provider._decoded(httpx.Response(200, html="<html>Jupyter</html>"))
        ... except ProviderNotConfiguredError as error:
        ...     print(error.detail)
        http://127.0.0.1:8888 did not answer like Unsloth Studio; check UNSLOTH_BASE_URL (Studio moves to the next free port when its own is taken)
        """
        if not response.content:
            return None
        if not response.headers.get("content-type", "").startswith("application/json"):
            raise self._not_studio()
        return response.json()

    def _model_rows(self, payload: Any) -> list[dict[str, Any]]:
        """Return the rows of a ``/v1/models`` answer, or say that it is not Studio's.

        Any OpenAI-compatible server answers this route with a model list, so
        the shape alone does not show it is Studio. Studio marks every row
        ``owned_by: unsloth-studio``; a list of models owned by something
        else comes from another server, such as Ollama, which has no research
        runs to offer.

        Raises:
            ProviderNotConfiguredError: If the payload is not Studio's model list

        >>> provider = UnslothProvider(ProviderConfig(name="unsloth", api_key="k"))
        >>> provider._model_rows({"data": [{"id": "m", "owned_by": "unsloth-studio", "loaded": True}]})
        [{'id': 'm', 'owned_by': 'unsloth-studio', 'loaded': True}]
        >>> provider._model_rows({"data": []})
        []
        >>> for other in ({"models": []}, {"data": [{"id": "llama3.1:8b", "owned_by": "library"}]}):
        ...     try:
        ...         provider._model_rows(other)
        ...     except ProviderNotConfiguredError as error:
        ...         print(error.detail[:52])
        http://127.0.0.1:8888 did not answer like Unsloth St
        http://127.0.0.1:8888 did not answer like Unsloth St
        """
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise self._not_studio()
        rows = payload["data"]
        if rows and not any(row.get("owned_by") == _STUDIO_OWNER for row in rows):
            raise self._not_studio()
        return rows

    async def _call(
        self,
        client: httpx.AsyncClient,
        method: str,
        path: str,
        body: Optional[dict[str, Any]] = None,
        *,
        grace: float = UNSLOTH_BUSY_GRACE,
    ) -> Any:
        """Make one API call, waiting out a Studio that is not answering.

        A connection that timed out is retried for any request: it was never
        sent, so repeating it is safe for writes as well as reads. A read that
        got no answer is retried too, so one slow poll does not end a healthy
        run. Any other transport failure is raised as a provider error rather
        than a raw ``httpx`` exception; a refused connection means Studio is
        not running and fails at once.

        Args:
            client: The authenticated HTTP client
            method: HTTP method
            path: Path under Studio's root
            body: JSON body, if any
            grace: Seconds to go on retrying a Studio that does not answer

        Returns:
            The decoded JSON response, or None when the body is empty

        Raises:
            ProviderNotConfiguredError: If the connection is refused, or the
                answer is not JSON
            ProviderTransientError: If Studio does not answer for ``grace``
                seconds, or the request fails in transit
            ProviderError: For a failure status; a classified subtype for
                401/402/403/429/5xx
        """
        give_up_at = time.monotonic() + grace
        while True:
            try:
                response = await client.request(method, path, json=body)
            except httpx.ConnectError as error:
                raise ProviderNotConfiguredError(
                    self.name, f"cannot connect to Unsloth Studio at {self.base_url}; is it running?",
                ) from error
            except httpx.TransportError as error:
                if not _may_retry(error, method):
                    raise ProviderTransientError(
                        self.name, f"{method} {path} failed in transit ({type(error).__name__})",
                    ) from error
                if time.monotonic() >= give_up_at:
                    raise ProviderTransientError(
                        self.name,
                        f"Unsloth Studio at {self.base_url} did not answer "
                        f"for {grace} s ({type(error).__name__}); is it running?",
                    ) from error
                logger.debug(f"Unsloth Studio did not answer ({type(error).__name__}); retrying {method} {path}")
                await asyncio.sleep(UNSLOTH_RETRY_PAUSE)
                continue
            break
        if not response.is_success:
            detail = self._error_detail(response)
            classified = classify_status(self.name, response.status_code, detail)
            if classified is not None:
                raise classified
            raise ProviderError(
                self.name, f"Unsloth Studio API error: {response.status_code} - {detail}", response.status_code,
            )
        return self._decoded(response)

    async def _studio_health(self, client: httpx.AsyncClient) -> dict[str, Any]:
        """Read Studio's versions from ``/api/health``, or nothing if it will not say.

        Studio reports them to an authenticated caller only. They are
        provenance, not something a run needs: a Studio that has moved the
        route, or a key that may not read it, can still do the research. So a
        failure here is logged and the versions are left off the report,
        rather than stopping a run that would otherwise succeed.

        For the same reason it gets only a few seconds. Studio has just
        answered the model lookup, so a slow answer here is not worth holding
        up the research for, and the wait would count against the run's
        timeout.

        Returns:
            The health payload, or an empty dict when it could not be read
        """
        try:
            async with asyncio.timeout(UNSLOTH_VERSION_LOOKUP_TIMEOUT):
                health = await self._call(
                    client, "GET", "/api/health", grace=UNSLOTH_VERSION_LOOKUP_TIMEOUT,
                )
        except (ProviderError, TimeoutError) as error:
            reason = str(error) or f"no answer within {UNSLOTH_VERSION_LOOKUP_TIMEOUT} s"
            logger.warning(f"Could not read Unsloth Studio's version; the report will not record it: {reason}")
            return {}
        return health if isinstance(health, dict) else {}

    async def _resolve_setup(self, client: httpx.AsyncClient) -> StudioSetup:
        """Find the model the run will use and the Studio serving it, or raise naming what to load.

        The model lookup is a run's first call, so it gives up on a silent
        Studio quickly.
        """
        models = await self._call(client, "GET", "/v1/models", grace=UNSLOTH_FIRST_CONTACT_GRACE)
        row = loaded_model(self._model_rows(models), self.params.llm, self.name)
        health = await self._studio_health(client)
        return StudioSetup(
            llm=row["id"],
            quantization=row.get("quant"),
            interface_version=health.get("studio_version"),
            unsloth_version=health.get("version"),
        )

    def _run_request(self, thread_id: str, message_id: str, llm: str) -> dict[str, Any]:
        """Build the body that starts a research run.

        >>> provider = UnslothProvider(
        ...     ProviderConfig(name="unsloth", api_key="k"),
        ...     UnslothParams(max_steps=6, allowed_domains=["nih.gov"], temperature=0.1),
        ... )
        >>> request = provider._run_request("t1", "m1", "unsloth/gemma")
        >>> request["inferenceRequest"]
        {'model': 'unsloth/gemma', 'temperature': 0.1}
        >>> (request["budgets"], request["websitePolicy"])
        ({'maxSteps': 6, 'maxSources': 40}, {'allowedDomains': ['nih.gov'], 'blockedDomains': []})
        >>> "instructions" in request
        False
        """
        inference: dict[str, Any] = {"model": llm}
        if self.params.temperature is not None:
            inference["temperature"] = self.params.temperature
        request: dict[str, Any] = {
            "threadId": thread_id,
            "userMessageId": message_id,
            "inferenceRequest": inference,
            "budgets": {"maxSteps": self.params.max_steps, "maxSources": self.params.max_sources},
            "websitePolicy": {
                "allowedDomains": self.params.allowed_domains,
                "blockedDomains": self.params.blocked_domains,
            },
        }
        if self.params.system_prompt:
            request["instructions"] = self.params.system_prompt
        return request

    async def _start_run(self, client: httpx.AsyncClient, query: str, llm: str, thread_id: str) -> str:
        """Store the question as a chat message in a new thread and start a run on it.

        Returns:
            The run's ID
        """
        message_id = f"drc-{uuid4().hex}"
        created_at = int(time.time() * 1000)
        await self._call(client, "POST", "/api/chat/threads", {
            "id": thread_id,
            "title": f"deep-research-client: {query[:60]}",
            "modelType": "base",
            "modelId": llm,
            "createdAt": created_at,
        })
        await self._call(client, "PUT", f"/api/chat/threads/{thread_id}/messages/{message_id}", {
            "id": message_id,
            "threadId": thread_id,
            "role": "user",
            "content": [{"type": "text", "text": query}],
            "createdAt": created_at,
        })
        run = await self._call(
            client, "POST", "/api/chat/research-runs", self._run_request(thread_id, message_id, llm),
        )
        return run["id"]

    async def _approve(
        self, client: httpx.AsyncClient, run_path: str, plan: tuple[Optional[int], Optional[str]],
    ) -> Optional[tuple[Optional[int], Optional[str]]]:
        """Approve a plan, treating an unclear outcome as one to look up, not a failure.

        An approval is a write, so a reply that never arrives is not retried
        blindly; but its effect shows in the run's status, which is polled
        anyway. Ending the run over a lost reply would cancel research that
        had most likely started.

        Args:
            client: The authenticated HTTP client
            run_path: The run's API path
            plan: The plan's revision and hash

        Returns:
            The plan if it is settled, so it is not approved again: Studio
            accepted it, or refused it as not the plan awaiting approval
            (409: revised since). None if the reply was lost, whether in
            transit or at a proxy that gave up waiting (504), so the next
            poll decides whether to approve again; Studio v0.1.924-beta
            (unsloth 2026.11.11) accepts a repeated approval of the same plan.

        Raises:
            ProviderError: If Studio answers with any other failure, a server
                error of its own included
        """
        try:
            await self._call(client, "POST", f"{run_path}/approve", {
                "planRevision": plan[0], "planHash": plan[1],
            })
        except ProviderTransientError as error:
            # A 5xx is the same class but is an answer, not a lost reply:
            # approving again each poll would only repeat it until the deadline.
            # The exception is 504: a proxy in front of Studio saying that
            # Studio did not answer it in time, which is a lost reply.
            if error.status_code not in (None, _GATEWAY_TIMEOUT):
                raise
            logger.warning(f"No reply to the plan approval; checking the run instead: {error}")
            return None
        except ProviderError as error:
            if error.status_code != 409:
                raise
            logger.info("Studio reports the plan is no longer awaiting this approval; checking the run")
        return plan

    async def _wait_for_run(self, client: httpx.AsyncClient, run_id: str) -> StudioRun:
        """Approve the plan when it is ready, then poll until the run ends.

        A plan is approved once. Studio may still report ``awaiting_approval``
        on the poll after an approval, and approving the same revision again
        would be refused; a revised plan has a new revision and is approved
        in its turn.
        """
        path = f"/api/chat/research-runs/{run_id}"
        approved: Optional[tuple[Optional[int], Optional[str]]] = None
        while True:
            run = StudioRun.model_validate(await self._call(client, "GET", path))
            if run.status in _TERMINAL_STATUSES:
                return run
            plan = (run.plan_revision, run.plan_hash)
            if run.status == "awaiting_approval" and plan != approved:
                logger.info(f"Approving Unsloth Studio research plan: {(run.plan or {}).get('title')}")
                approved = await self._approve(client, path, plan)
            await asyncio.sleep(self.params.poll_interval)

    async def _tidy(
        self, client: httpx.AsyncClient, what: str, method: str, path: str, body: Optional[dict[str, Any]] = None,
    ) -> None:
        """Make one cleanup call, logging a failure instead of raising it.

        Cleanup runs after the outcome is already decided, and raising would
        replace that outcome: a finished report would be lost, or the error
        that ended the run hidden behind one about tidying up. The warning
        says what is left in Studio so it can be removed by hand.

        Args:
            client: The authenticated HTTP client
            what: What the call does, for the warning
            method: HTTP method
            path: Path under Studio's root
            body: JSON body, if any
        """
        try:
            await self._call(client, method, path, body, grace=UNSLOTH_CLEANUP_GRACE)
        except ValueError as error:  # every failure _call raises, ProviderError included
            logger.warning(f"Could not {what} in Unsloth Studio: {error}")

    async def _clean_up(self, client: httpx.AsyncClient, thread_id: str, unfinished_run_id: Optional[str]) -> None:
        """Cancel a run that did not finish and delete its thread, unless it is kept.

        The two are attempted independently: a cancel that fails, as it does
        for a run that ended a moment earlier, must not leave the thread
        behind.

        Args:
            client: The authenticated HTTP client
            thread_id: The chat thread made for the run; deleting one that
                was never created is harmless
            unfinished_run_id: The run to cancel, or None if it reached an end
        """
        if unfinished_run_id is not None:
            await self._tidy(
                client, f"cancel research run {unfinished_run_id}",
                "POST", f"/api/chat/research-runs/{unfinished_run_id}/cancel",
            )
        if not self.params.keep_thread:
            await self._tidy(
                client, f"delete chat thread {thread_id}",
                "DELETE", "/api/chat/threads", {"ids": [thread_id], "delete_files": False},
            )

    async def research(self, query: str) -> ResearchResult:
        """Run Studio's Deep Research on a question and return its report.

        The run is cancelled in Studio if it does not finish, whether it ran
        out of time or the caller stopped waiting, so it does not go on using
        the GPU. The chat thread made for it is deleted afterwards unless
        ``keep_thread`` is set.

        Args:
            query: The research question

        Returns:
            The report, with the sources it links to as citations

        Raises:
            ProviderNotConfiguredError: If no key is set or no model is loaded
            ProviderTimeoutError: If the run exceeds the timeout
            ValueError: If the query is empty or the run fails
        """
        if not query or not query.strip():
            raise ValueError("Research query must not be empty.")
        self.require_available()

        deadline = self.config.timeout or UNSLOTH_DEFAULT_TIMEOUT
        start_time = datetime.now()
        thread_id = f"drc-{uuid4().hex}"
        setup: Optional[StudioSetup] = None
        run_id: Optional[str] = None
        run: Optional[StudioRun] = None
        started = False
        async with self._client() as client:
            try:
                # The deadline covers finding the model and starting the run as
                # well as waiting for it: each can stall on a Studio that is
                # not answering, and the caller asked for one limit on all of it.
                async with asyncio.timeout(deadline):
                    setup = await self._resolve_setup(client)
                    logger.info(f"Starting Unsloth Studio research on {setup.llm}")
                    started = True
                    run_id = await self._start_run(client, query, setup.llm, thread_id)
                    run = await self._wait_for_run(client, run_id)
            except TimeoutError as error:
                which = f"run {run_id}" if run_id else "the run"
                raise ProviderTimeoutError(
                    self.name, f"{which} did not finish within {deadline}s",
                ) from error
            finally:
                if started:
                    await self._clean_up(client, thread_id, run_id if run is None else None)
        assert run is not None and setup is not None  # no exception, so both were set
        return run_result(
            run, query,
            provider=self.name, setup=setup, instance_url=self.base_url,
            start_time=start_time, end_time=datetime.now(), run_kept=self.params.keep_thread,
        )

    async def check_health(self) -> ProviderHealth:
        """Ask Studio for its models: is it running, is the key good, is one loaded.

        Returns:
            Health record for this provider
        """
        if not self.is_available():
            return ProviderHealth(
                provider=self.name, configured=False, reachable=False,
                detail=self.unavailable_reason(),
            )
        try:
            async with self._client() as client:
                response = await client.get("/v1/models")
        except httpx.TransportError as error:
            return ProviderHealth(
                provider=self.name, configured=True, reachable=False,
                detail=f"cannot reach Unsloth Studio at {self.base_url} ({type(error).__name__}); is it running?",
            )
        if not response.is_success:
            error_text = self._error_detail(response)
            classified = classify_status(self.name, response.status_code, error_text)
            detail = classified.diagnosis if classified else f"{response.status_code} {error_text}"
            return ProviderHealth(provider=self.name, configured=True, reachable=False, detail=detail)
        try:
            rows = self._model_rows(self._decoded(response))
        except ProviderNotConfiguredError as error:
            return ProviderHealth(provider=self.name, configured=True, reachable=False, detail=error.detail)
        loaded = [row["id"] for row in loaded_chat_models(rows)]
        if not loaded:
            # Not reachable in the sense the field has here: able to take work.
            return ProviderHealth(
                provider=self.name, configured=True, reachable=False,
                detail="key accepted, but no chat model is loaded in Unsloth Studio",
            )
        return ProviderHealth(
            provider=self.name, configured=True, reachable=True,
            detail=f"model loaded: {', '.join(loaded)}",
        )
