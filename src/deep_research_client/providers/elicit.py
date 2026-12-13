"""Elicit provider: research reports and paper search through Elicit's API v2.

Two models, two endpoints (https://docs.elicit.com/):

- ``Elicit Research Report`` (default, alias ``report``) creates a report
  session with ``POST /sessions/reports``, polls
  ``GET /sessions/reports/{id}`` until it settles, then fetches the body with
  ``?include=reportBody`` and the APA reference list from the session's
  ``txtUrl`` export.
- ``Elicit Paper Search`` (alias ``search``) makes one ``POST /search/papers``
  call and lists the papers it returns, without synthesis.

API access needs an Elicit Pro plan or above. Elicit allows 100 requests per
minute per IP and asks for report polling every 30-60 seconds.
"""

import asyncio
import dataclasses
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import httpx

from . import ResearchProvider
from ..article_ids import ArticleIds, DoiLookup, doi_from_url, doi_url, map_dois
from ..exceptions import (
    MAX_DETAIL_CHARS,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderQuotaError,
    ProviderTimeoutError,
    ProviderTransientError,
    classify_status,
    truncate_detail,
)
from ..model_cards import (
    ELICIT_REPORT_MODEL,
    ELICIT_SEARCH_MODEL,
    ProviderModelCards,
    create_elicit_model_cards,
)
from ..models import ProviderConfig, ProviderHealth, ResearchResult
from ..provider_params import ElicitParams

logger = logging.getLogger(__name__)

ELICIT_API_URL = "https://elicit.com/api/v2"

#: How long a report run may take before it is abandoned, when
#: ``ProviderConfig.timeout`` is unset. Elicit says reports usually take 5-15
#: minutes.
ELICIT_DEFAULT_TIMEOUT = 1800

#: Timeout on each HTTP request. Report polling is bounded by the run deadline
#: above, not by this.
_REQUEST_TIMEOUT = 60.0

#: Times to re-read a completed report whose reference export is still being
#: generated, and the wait between reads. Elicit asks for at least 60 s.
_EXPORT_RETRIES = 3
_EXPORT_RETRY_WAIT = 60

#: Consecutive failed reads of a session (network error or 5xx) tolerated
#: while it runs. Reads are idempotent, and giving up early would abandon a
#: report that is already spending plan quota.
_READ_RETRIES = 3

#: Elicit's anchors from report text to the extraction cells behind it, e.g.
#: ``{7a13...3306_12}``: meaningless outside Elicit's own viewer.
_CELL_ANCHOR = re.compile(r"\{[0-9a-f]{16,}_\d+\}")

#: A leading "[n] " or "n. " on a reference line, which the citation list
#: numbers itself.
_REFERENCE_NUMBER = re.compile(r"^\s*(?:\[\d+\]|\d+\.)\s+")

#: The doi.org URL that ends an APA reference, as Elicit's export writes it.
_TRAILING_DOI_URL = re.compile(r"\s*(https?://(?:dx\.)?doi\.org/\S+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Reference:
    """One entry of a report's reference list.

    Attributes:
        text: The APA reference, without its DOI URL.
        doi: The DOI as registered (decoded), if the entry has one.
        pmid: PubMed ID, when the DOI maps to one.
        pmcid: PMC accession, when the DOI maps to one.
    """

    text: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None

    def citation(self) -> str:
        """Render the entry as a citation line: PMID first, DOI kept alongside.

        >>> Reference("Anandarajah, A. (2004). Pathogenesis of psoriatic arthritis.",
        ...           doi="10.1097/01.bor.0000129718.13939.81<", pmid="15201594").citation()
        'PMID:15201594 Anandarajah, A. (2004). Pathogenesis of psoriatic arthritis. https://doi.org/10.1097/01.bor.0000129718.13939.81%3C'
        >>> Reference("Kent, S. (2017). PCSK9.", doi="10.1161/x", pmid="28283",
        ...           pmcid="PMC5").citation()
        'PMID:28283 Kent, S. (2017). PCSK9. https://doi.org/10.1161/x PMCID:PMC5'
        >>> Reference("No identifiers (1999). Book.").citation()
        'No identifiers (1999). Book.'
        """
        parts = [f"PMID:{self.pmid}"] if self.pmid else []
        parts.append(self.text)
        if self.doi:
            parts.append(doi_url(self.doi))
        if self.pmcid:
            parts.append(f"PMCID:{self.pmcid}")
        return " ".join(parts)

    def with_ids(self, ids: Optional[ArticleIds]) -> "Reference":
        """Return a copy carrying the PMID and PMCID found for its DOI."""
        if ids is None:
            return self
        merged = ArticleIds(self.doi or ids.doi, self.pmid, self.pmcid).merge(ids)
        return dataclasses.replace(self, pmid=merged.pmid, pmcid=merged.pmcid)


class ElicitProvider(ResearchProvider):
    """Provider for Elicit research reports and paper search."""

    credential_env_var = "ELICIT_API_KEY"
    credential_label = "Elicit"
    timeout_meaning = (
        "how long a report may take, polling included, before the run stops "
        f"waiting for it (default {ELICIT_DEFAULT_TIMEOUT} s); for the search "
        "model, the timeout on the one search request. Each request may run up "
        f"to {int(_REQUEST_TIMEOUT)} s past the report deadline, and the PMID "
        "lookup that follows (NCBI, Europe PMC) has its own 30 s per request"
    )

    def __init__(self, config: ProviderConfig, params: Optional[ElicitParams] = None):
        """Initialize the Elicit provider.

        Args:
            config: Provider configuration; ``api_key`` holds the Elicit key.
            params: Elicit parameters; the model picks report or search.

        Raises:
            ValueError: If the model is neither the report nor the search card.
        """
        self.params = params or ElicitParams()
        super().__init__(config, self.params.model)
        if self.model not in (ELICIT_REPORT_MODEL, ELICIT_SEARCH_MODEL):
            raise ValueError(
                f"Unknown Elicit model {self.model!r}: use 'report' "
                f"({ELICIT_REPORT_MODEL}) or 'search' ({ELICIT_SEARCH_MODEL})"
            )

    def get_default_model(self) -> str:
        """Get the default model, the research report."""
        return ELICIT_REPORT_MODEL

    @classmethod
    def model_cards(cls) -> ProviderModelCards:
        """Get model cards for the Elicit provider."""
        return create_elicit_model_cards()

    def _client(self, timeout: float = _REQUEST_TIMEOUT) -> httpx.AsyncClient:
        """Build an HTTP client authenticated with the configured key."""
        return httpx.AsyncClient(
            base_url=ELICIT_API_URL,
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            timeout=timeout,
        )

    @staticmethod
    def _error_body(response: httpx.Response) -> Optional[dict[str, Any]]:
        """The JSON object of an error response, or None when it has none.

        >>> ElicitProvider._error_body(httpx.Response(402, text="<html>Payment</html>")) is None
        True
        """
        if not response.headers.get("content-type", "").startswith("application/json"):
            return None
        body = response.json()
        return body if isinstance(body, dict) else None

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        """Read Elicit's error envelope, or the raw text when it is not one.

        Elicit wraps errors as ``{"error": {"code", "message"}}``, except a 429,
        which is ``{"error": "Rate limit exceeded", "message": ...}``.

        >>> ElicitProvider._error_detail(httpx.Response(
        ...     400, json={"error": {"code": "invalid_request", "message": "body.query: Required"}}))
        'invalid_request: body.query: Required'
        >>> ElicitProvider._error_detail(httpx.Response(
        ...     429, json={"error": "Rate limit exceeded", "message": "Try again in 5 minutes"}))
        'Rate limit exceeded: Try again in 5 minutes'
        >>> ElicitProvider._error_detail(httpx.Response(502, text="Bad gateway"))
        'Bad gateway'
        """
        body = ElicitProvider._error_body(response)
        if body is not None:
            error = body.get("error")
            if isinstance(error, dict):
                return f"{error.get('code')}: {error.get('message')}"
            if isinstance(error, str):
                return f"{error}: {body.get('message')}" if body.get("message") else error
        return truncate_detail(response.text, MAX_DETAIL_CHARS)

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Raise a typed error for a failed call.

        A 402 whose ``details.reason`` says the plan's credits or spend limit
        are used up becomes :class:`ProviderQuotaError`, carrying Elicit's
        ``resetsAt``; other statuses go through the shared classifier.

        Raises:
            ProviderError: A classified subtype for 401/402/403/429/5xx.
            ValueError: For any other failure status.
        """
        if response.is_success:
            return
        detail = self._error_detail(response)
        if response.status_code == 402:
            error = (self._error_body(response) or {}).get("error")
            details = error.get("details") if isinstance(error, dict) else None
            raise ProviderQuotaError(
                self.name, detail, 402, resets_at=(details or {}).get("resetsAt")
            )
        classified = classify_status(self.name, response.status_code, detail)
        if classified is not None:
            raise classified
        raise ValueError(f"Elicit API error: {response.status_code} - {detail}")

    async def research(self, query: str) -> ResearchResult:
        """Run an Elicit report or paper search for the query.

        Args:
            query: The research question.

        Returns:
            ResearchResult with the markdown report and its references.
        """
        if not self.is_available():
            raise ProviderNotConfiguredError(self.name, self.unavailable_reason())
        if not query.strip():
            raise ValueError("Research query must not be empty.")
        if self.model == ELICIT_SEARCH_MODEL:
            return await self._search(query)
        return await self._report(query)

    # -- paper search ---------------------------------------------------------

    def _search_payload(self, query: str) -> dict[str, Any]:
        """Build the ``POST /search/papers`` body from the params.

        >>> p = ElicitProvider(ProviderConfig(name="elicit", api_key="k"),
        ...                    ElicitParams(model="search", max_results=5, min_year=2020))
        >>> p._search_payload("statins")
        {'query': 'statins', 'corpus': 'elicit', 'searchMode': 'semantic', 'maxResults': 5, 'filters': {'minYear': 2020}}
        """
        payload: dict[str, Any] = {
            "query": query,
            "corpus": self.params.corpus,
            "searchMode": self.params.search_mode,
            "maxResults": self.params.max_results,
        }
        filters: dict[str, Any] = {}
        if self.params.min_year is not None:
            filters["minYear"] = self.params.min_year
        if self.params.max_year is not None:
            filters["maxYear"] = self.params.max_year
        if self.params.type_tags:
            filters["typeTags"] = list(self.params.type_tags)
        if filters:
            payload["filters"] = filters
        return payload

    async def _search(self, query: str) -> ResearchResult:
        """Search papers and format them as a markdown list."""
        timeout = self.config.timeout or _REQUEST_TIMEOUT
        async with self._client(timeout) as client:
            try:
                response = await client.post("/search/papers", json=self._search_payload(query))
            except httpx.TimeoutException as e:
                raise ProviderTimeoutError(
                    self.name, f"no search response within {timeout}s ({type(e).__name__})"
                ) from e
        self._raise_for_status(response)
        data = response.json()
        papers = data["papers"]
        for warning in data.get("warnings") or []:
            logger.warning("Elicit search warning: %s", warning.get("message"))
        logger.info("Elicit search returned %d papers", len(papers))
        lookup = await self._lookup_pubmed_ids(
            paper["doi"] for paper in papers if paper.get("doi") and not paper.get("pmid")
        )
        papers = [_paper_with_ids(paper, lookup.found) for paper in papers]
        return ResearchResult(
            markdown=format_search_report(query, papers),
            citations=[format_paper_citation(paper) for paper in papers],
            provider=self.name,
            query=query,
            model=self.model,
            run_metadata={
                "corpus": self.params.corpus,
                "paper_count": len(papers),
                "papers_with_pmid": sum(1 for paper in papers if paper.get("pmid")),
                "pmid_lookup_failed": sorted(lookup.unanswered),
            },
        )

    async def _lookup_pubmed_ids(self, dois: Iterable[str]) -> DoiLookup:
        """Map DOIs to PMIDs and PMCIDs, unless ``map_pubmed_ids`` is off.

        A separate client, so the Elicit key never goes to NCBI or Europe PMC.
        """
        wanted = list(dois)
        if not wanted or not self.params.map_pubmed_ids:
            return DoiLookup()
        async with httpx.AsyncClient() as plain:
            return await map_dois(plain, wanted, email=os.getenv("NCBI_EMAIL"))

    # -- research report ------------------------------------------------------

    async def _report(self, query: str) -> ResearchResult:
        """Create (or collect) a report session, wait for it, and fetch it."""
        deadline = time.monotonic() + (self.config.timeout or ELICIT_DEFAULT_TIMEOUT)
        async with self._client() as client:
            session_id = self.params.session_id or await self._create_report(client, query)
            await self._wait_for_report(client, session_id, deadline)
            session = await self._fetch_report(client, session_id, deadline)
            references = await self._fetch_references(client, session)
        lookup = await self._lookup_pubmed_ids(ref.doi for ref in references if ref.doi)
        references = [
            ref.with_ids(lookup.found.get(ref.doi.lower()) if ref.doi else None)
            for ref in references
        ]
        citations = [ref.citation() for ref in references]

        result = session["result"]
        markdown = format_report(result, citations)
        with_pmid = sum(1 for ref in references if ref.pmid)
        logger.info(
            "Elicit report %s complete: %d chars, %d references, %d with a PMID",
            session_id, len(markdown), len(references), with_pmid,
        )
        return ResearchResult(
            markdown=markdown,
            citations=citations,
            provider=self.name,
            query=query,
            model=self.model,
            provider_instance_url=ELICIT_API_URL,
            provider_job_id=session_id,
            provider_job_url=session.get("url"),
            run_metadata={
                "session_id": session_id,
                "title": result.get("title"),
                "max_search_papers": self.params.max_search_papers,
                "max_extract_papers": self.params.max_extract_papers,
                "reference_count": len(references),
                "references_with_doi": sum(1 for ref in references if ref.doi),
                "references_with_pmid": with_pmid,
                # DOIs whose PMID lookup failed after its retries: unknown, not
                # "has no PMID". Empty when every lookup was answered.
                "pmid_lookup_failed": sorted(lookup.unanswered),
            },
        )

    async def _create_report(self, client: httpx.AsyncClient, query: str) -> str:
        """Create a report session and return its ID.

        Creation is not idempotent, so a failure here is not retried: a
        timed-out create may still have started a session.

        Raises:
            ProviderTimeoutError: If Elicit does not answer in time; the
                session may exist anyway, so the message says to check.
        """
        try:
            response = await client.post(
                "/sessions/reports",
                json={
                    "researchQuestion": query,
                    "maxSearchPapers": self.params.max_search_papers,
                    "maxExtractPapers": self.params.max_extract_papers,
                },
            )
        except httpx.TimeoutException as e:
            raise ProviderTimeoutError(
                self.name,
                "no answer to the report create; a session may exist anyway, so "
                "check your Elicit sessions before re-running",
            ) from e
        self._raise_for_status(response)
        session_id = response.json()["sessionId"]
        logger.info("Elicit report session created: %s", session_id)
        return session_id

    async def _read_session(
        self, client: httpx.AsyncClient, session_id: str, include_body: bool = False
    ) -> dict[str, Any]:
        """Read a report session, riding out brief network errors and 5xx.

        Raises:
            ProviderTransientError: After :data:`_READ_RETRIES` consecutive
                failures; the message names the session so
                ``--param session_id=`` can collect it once Elicit answers.
        """
        params = {"include": "reportBody"} if include_body else None
        for attempt in range(_READ_RETRIES + 1):
            try:
                response = await client.get(f"/sessions/reports/{session_id}", params=params)
            except httpx.TransportError as e:
                failure = f"{type(e).__name__}: {e}"
            else:
                if response.status_code < 500:
                    self._raise_for_status(response)
                    return response.json()
                failure = f"{response.status_code} {self._error_detail(response)}"
            logger.warning(
                "Reading Elicit session %s failed (%s); attempt %d of %d",
                session_id, failure, attempt + 1, _READ_RETRIES + 1,
            )
            if attempt < _READ_RETRIES:
                await asyncio.sleep(self.params.poll_interval)
        raise ProviderTransientError(
            self.name,
            f"collect the report later with --param session_id={session_id}; "
            f"Elicit stopped answering ({failure})",
        )

    async def _wait_for_report(
        self, client: httpx.AsyncClient, session_id: str, deadline: float
    ) -> None:
        """Poll a report session until it completes.

        Raises:
            ProviderTimeoutError: If the deadline passes first; the message
                names the session so ``--param session_id=`` can collect it.
            ProviderQuotaError: If Elicit paused the session for quota.
            ProviderError: If the session failed.
        """
        while True:
            session = await self._read_session(client, session_id)
            status = session["status"]
            if status == "completed":
                return
            if status == "pausedForInsufficientQuota":
                raise ProviderQuotaError(
                    self.name,
                    "report paused for quota; resume it in Elicit, then collect it "
                    f"with --param session_id={session_id}",
                )
            if status == "failed":
                error = session.get("error") or {}
                raise ProviderError(
                    self.name,
                    f"report session {session_id} failed: "
                    f"{error.get('code')}: {error.get('message')}",
                )
            logger.info(
                "Elicit report %s: %s (%s)", session_id, status, session.get("executionStage")
            )
            if time.monotonic() + self.params.poll_interval > deadline:
                raise ProviderTimeoutError(
                    self.name,
                    f"report still {status}; collect it with --param session_id={session_id}",
                )
            await asyncio.sleep(self.params.poll_interval)

    async def _fetch_report(
        self, client: httpx.AsyncClient, session_id: str, deadline: float
    ) -> dict[str, Any]:
        """Fetch a completed report with its body, waiting for its exports.

        The APA reference export (``txtUrl``) can lag the report; Elicit asks
        callers to wait at least 60 s and retry. After a bounded number of
        retries, or at the deadline, the report is returned without it.
        """
        retries = 0
        while True:
            session = await self._read_session(client, session_id, include_body=True)
            if session.get("txtUrl") or session.get("exportsStatus") == "unavailable":
                return session
            if retries == _EXPORT_RETRIES or time.monotonic() + _EXPORT_RETRY_WAIT > deadline:
                logger.warning(
                    "Elicit report %s has no reference export yet (exportsStatus=%s); "
                    "returning the report without a reference list",
                    session_id, session.get("exportsStatus"),
                )
                return session
            retries += 1
            await asyncio.sleep(_EXPORT_RETRY_WAIT)

    async def _fetch_references(
        self, client: httpx.AsyncClient, session: dict[str, Any]
    ) -> list[Reference]:
        """Download the report's APA reference list, one reference per entry.

        The report is already in hand by now, so a failed download returns no
        references, with a warning, rather than discarding the report.
        """
        txt_url = session.get("txtUrl")
        if not txt_url:
            return []
        # A pre-signed export URL: sending the API key along is unnecessary.
        async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT, follow_redirects=True) as plain:
            try:
                response = await plain.get(txt_url)
            except httpx.TransportError as e:
                logger.warning("Elicit reference export unreachable (%s); no references", e)
                return []
        if not response.is_success:
            logger.warning(
                "Elicit reference export returned %d; no references", response.status_code
            )
            return []
        return parse_references(response.text)

    # -- health ---------------------------------------------------------------

    async def check_health(self) -> ProviderHealth:
        """Verify the key and read the plan's remaining usage with ``GET /usage``.

        Returns:
            Health record for this provider
        """
        if not self.is_available():
            return await super().check_health()
        async with self._client() as client:
            response = await client.get("/usage")
        if not response.is_success:
            detail = self._error_detail(response)
            classified = classify_status(self.name, response.status_code, detail)
            return ProviderHealth(
                provider=self.name,
                configured=True,
                reachable=False,
                detail=classified.diagnosis if classified else f"{response.status_code} {detail}",
            )
        usage = response.json()
        has_room = bool(usage.get("hasUsageRemaining"))
        return ProviderHealth(
            provider=self.name,
            configured=True,
            reachable=has_room,
            capacity_verified=has_room,
            detail=(
                f"key accepted; {usage.get('percentUsed')}% of plan usage spent, "
                f"period ends {usage.get('periodEnd')}"
            ),
        )


def format_paper_citation(paper: dict[str, Any]) -> str:
    """Format one Elicit search paper as a reference line.

    >>> format_paper_citation({"title": "SGLT2 inhibitors in HF", "authors": ["A Smith", "B Jones"],
    ...     "year": 2025, "venue": "Cureus", "doi": "10.7759/cureus.98140", "pmid": "41477427",
    ...     "urls": []})
    'A Smith, B Jones (2025). SGLT2 inhibitors in HF. Cureus. PMID:41477427. DOI: https://doi.org/10.7759/cureus.98140'
    >>> format_paper_citation({"title": "T", "authors": [], "year": None, "venue": None,
    ...     "doi": None, "pmid": None, "urls": ["https://example.org/t.pdf"]})
    'T. https://example.org/t.pdf'
    """
    authors = paper.get("authors") or []
    head = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")
    if paper.get("year"):
        head = f"{head} ({paper['year']})".strip()
    parts = [f"{head}." if head else "", f"{paper['title']}."]
    if paper.get("venue"):
        parts.append(f"{paper['venue']}.")
    ids = []
    if paper.get("pmid"):
        ids.append(f"PMID:{paper['pmid']}")
    if paper.get("doi"):
        ids.append(f"DOI: {doi_url(paper['doi'])}")
    if paper.get("pmcid"):
        ids.append(f"PMCID:{paper['pmcid']}")
    if not ids and paper.get("urls"):
        ids.append(paper["urls"][0])
    parts.append(". ".join(ids))
    return " ".join(part for part in parts if part)


def format_search_report(query: str, papers: list[dict[str, Any]]) -> str:
    """Format Elicit search results as a markdown report.

    >>> print(format_search_report("q", []))
    # Elicit paper search: q
    <BLANKLINE>
    No papers found.
    """
    lines = [f"# Elicit paper search: {query}", ""]
    if not papers:
        lines.append("No papers found.")
        return "\n".join(lines)
    lines += [f"{len(papers)} papers, in Elicit's relevance order. No synthesis.", ""]
    for i, paper in enumerate(papers, 1):
        lines.append(f"## {i}. {paper['title']}")
        lines.append("")
        meta = [", ".join((paper.get("authors") or [])[:3])]
        if paper.get("year"):
            meta.append(str(paper["year"]))
        if paper.get("venue"):
            meta.append(f"*{paper['venue']}*")
        if paper.get("studyTypeTags"):
            meta.append(", ".join(paper["studyTypeTags"]))
        lines.append(" · ".join(m for m in meta if m))
        ids = []
        if paper.get("pmid"):
            ids.append(f"PMID: [{paper['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{paper['pmid']}/)")
        if paper.get("doi"):
            ids.append(f"DOI: {doi_url(paper['doi'])}")
        if paper.get("pmcid"):
            ids.append(f"PMCID: {paper['pmcid']}")
        if not ids and paper.get("urls"):
            ids.append(paper["urls"][0])
        if ids:
            lines += ["", " · ".join(ids)]
        if paper.get("abstract"):
            lines += ["", f"> {paper['abstract']}"]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_report(result: dict[str, Any], references: list[str]) -> str:
    """Assemble a report's title, abstract, body and references as markdown.

    Elicit's body starts at its own top-level sections (``# Results``) and
    carries anchors to its extraction cells, which are stripped. Inline
    citations stay as Elicit writes them, ``[Author et al., 2017]``.

    >>> print(format_report(
    ...     {"title": "PCSK9", "abstract": "LOF lowers LDL.",
    ...      "reportBody": "# Results\\n\\n| Study | n |\\n|--|--|\\n| Kent | 9{ab12cd34ef56ab78_3} |"},
    ...     ["Kent, S. (2017). PCSK9. https://doi.org/10.1161/x"]))
    # PCSK9
    <BLANKLINE>
    LOF lowers LDL.
    <BLANKLINE>
    # Results
    <BLANKLINE>
    | Study | n |
    |--|--|
    | Kent | 9 |
    <BLANKLINE>
    ## References
    <BLANKLINE>
    1. Kent, S. (2017). PCSK9. https://doi.org/10.1161/x
    """
    parts = [f"# {result['title']}"]
    if result.get("abstract"):
        parts.append(result["abstract"].strip())
    parts.append(_CELL_ANCHOR.sub("", result["reportBody"]).strip())
    if references:
        parts.append(
            "## References\n\n"
            + "\n".join(f"{i}. {ref}" for i, ref in enumerate(references, 1))
        )
    return "\n\n".join(parts) + "\n"


def parse_references(text: str) -> list[Reference]:
    """Split Elicit's APA reference export into references, with their DOIs.

    Entries are separated by blank lines or sit one per line; a leading number
    is dropped, since the citation list numbers entries itself. A trailing
    doi.org URL becomes the entry's DOI, percent-decoded: Elicit writes a DOI
    ending in ``<`` as ``%3C``, and the identifier is the decoded form.

    >>> parse_references("Smith, A. (2020). One. J.\\n\\n[2] Jones, B. (2021). Two. K.\\n")
    [Reference(text='Smith, A. (2020). One. J.', doi=None, pmid=None, pmcid=None), Reference(text='Jones, B. (2021). Two. K.', doi=None, pmid=None, pmcid=None)]
    >>> [r.text for r in parse_references("Smith, A. (2020).\\r\\nOne. J.\\r\\n\\r\\nJones, B. (2021). Two. K.")]
    ['Smith, A. (2020). One. J.', 'Jones, B. (2021). Two. K.']
    >>> parse_references("Anandarajah. (2004). Pathogenesis of\\npsoriatic arthritis. "
    ...                  "https://doi.org/10.1097/01.bor.0000129718.13939.81%3C\\n\\nKent. (2017). X.")[0]
    Reference(text='Anandarajah. (2004). Pathogenesis of psoriatic arthritis.', doi='10.1097/01.bor.0000129718.13939.81<', pmid=None, pmcid=None)
    >>> parse_references("")
    []
    """
    text = text.replace("\r\n", "\n").strip()
    blank_line = re.compile(r"\n\s*\n")
    blocks = blank_line.split(text) if blank_line.search(text) else text.splitlines()
    references = []
    for block in blocks:
        entry = _REFERENCE_NUMBER.sub("", " ".join(block.split()))
        if not entry:
            continue
        match = _TRAILING_DOI_URL.search(entry)
        doi = doi_from_url(match.group(1)) if match else None
        if match and doi:
            entry = entry[: match.start()].rstrip()
        references.append(Reference(text=entry, doi=doi))
    return references


def _paper_with_ids(paper: dict[str, Any], found: dict[str, ArticleIds]) -> dict[str, Any]:
    """Return a search paper with the PMID and PMCID found for its DOI added.

    >>> _paper_with_ids({"doi": "10.1/X", "pmid": None},
    ...                 {"10.1/x": ArticleIds(doi="10.1/x", pmid="7", pmcid="PMC9")})
    {'doi': '10.1/X', 'pmid': '7', 'pmcid': 'PMC9'}
    >>> _paper_with_ids({"doi": None, "pmid": "5"}, {})
    {'doi': None, 'pmid': '5'}
    """
    ids = found.get(paper["doi"].lower()) if paper.get("doi") else None
    if ids is None:
        return paper
    return {**paper, "pmid": paper.get("pmid") or ids.pmid, "pmcid": ids.pmcid}
