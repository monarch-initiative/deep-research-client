"""Tests for the Elicit provider.

The HTTP exchanges are faked with ``httpx.MockTransport`` (requested for this
provider: a report run takes minutes and spends plan quota). Response bodies
follow the shapes a live call returned. One live test, against the cheap paper
search, runs only when ELICIT_API_KEY is set.
"""

import asyncio
import json
import os
from collections.abc import Callable

import httpx
import pytest
from typer.testing import CliRunner

from deep_research_client.cli import app
from deep_research_client.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
)
from deep_research_client.model_cards import ELICIT_REPORT_MODEL, ELICIT_SEARCH_MODEL
from deep_research_client.models import ProviderConfig
from deep_research_client.provider_params import (
    ELICIT_DEFAULT_EXTRACT_PAPERS,
    ELICIT_DEFAULT_SEARCH_PAPERS,
    ElicitParams,
)
from deep_research_client.providers import elicit as elicit_module
from deep_research_client.providers.elicit import ElicitProvider
from deep_research_client.validation.extraction import extract_references

SESSION_ID = "5a732375-3e3d-4a13-99a7-6dc541aa0cc7"
EXPORT_URL = "https://exports.example/report.txt?sig=abc"
ANCHOR = "{7a130d990b2c6cf5a03c5907972de4ebdb9dfe87487d82a626441d0df0c73306_3}"

PAPER = {
    "elicitId": "ss-283501124",
    "title": "The Effects of SGLT2 Inhibitors on Cardiovascular Outcomes in Heart Failure",
    "authors": ["Akshay Maharaj", "Sajay Bidhesi"],
    "year": 2025,
    "abstract": "SGLT2 inhibitors reduce heart failure hospitalisation.",
    "doi": "10.7759/cureus.98140",
    "pmid": "41477427",
    "venue": "Cureus",
    "citedByCount": 2,
    "urls": ["https://www.cureus.com/articles/394912.pdf"],
    "studyTypeTags": ["Meta-Analysis", "Systematic Review"],
    "journalQuartile": None,
    "fullTextUrl": None,
}

#: A real DOI that ends in "<"; Elicit's export writes it percent-encoded.
ANGLE_DOI = "10.1097/01.bor.0000129718.13939.81<"

REFERENCES_TXT = (
    "Zhenze Zhao, Yetsa A. Tuakli-Wosornu, & H. Hobbs. (2006).\n"
    "Molecular characterization of loss-of-function mutations in PCSK9.\n"
    "American Journal of Human Genetics. https://doi.org/10.1086/507488\n"
    "\n"
    "J. Cohen, A. Pertsemlidis, & H. Hobbs. (2005). Low LDL cholesterol in\n"
    "individuals of African descent. Nature Genetics. https://doi.org/10.1038/ng1509\n"
    "\n"
    "A. P. Anandarajah, & C. Ritchlin. (2004). Pathogenesis of psoriatic arthritis.\n"
    "Current Opinion in Rheumatology. https://doi.org/10.1097/01.bor.0000129718.13939.81%3C\n"
)

#: NCBI's ID converter knows only the PMC-deposited paper.
IDCONV_RESPONSE = {"status": "ok", "records": [
    {"doi": "10.1086/507488", "pmcid": "PMC1559546", "pmid": 16909389,
     "requested-id": "10.1086/507488"},
    {"doi": "10.1038/ng1509", "status": "error", "errmsg": "Identifier not found in PMC"},
    {"doi": ANGLE_DOI, "status": "error", "errmsg": "Identifier not found in PMC"},
]}

#: Europe PMC finds one of the other two, and not the third.
EUROPE_PMC_RESPONSE = {"hitCount": 1, "resultList": {"result": [
    {"id": "15201594", "source": "MED", "pmid": "15201594", "doi": ANGLE_DOI},
]}}


def _lookup_response(request: httpx.Request) -> httpx.Response | None:
    """Answer an NCBI or Europe PMC lookup, or None for any other request."""
    if request.url.host == "pmc.ncbi.nlm.nih.gov":
        return httpx.Response(200, json=IDCONV_RESPONSE)
    if request.url.host == "www.ebi.ac.uk":
        return httpx.Response(200, json=EUROPE_PMC_RESPONSE)
    return None


def _session(status: str, **extra) -> dict:
    """A report session as ``GET /sessions/reports/{id}`` returns it."""
    return {
        "type": "report",
        "sessionId": SESSION_ID,
        "status": status,
        "executionStage": "done" if status == "completed" else "gathering_sources",
        "url": f"https://elicit.com/review/{SESSION_ID}",
        "isPublic": False,
        "links": {"self": f"https://elicit.com/api/v2/sessions/reports/{SESSION_ID}"},
        **extra,
    }


COMPLETED_WITH_BODY = _session(
    "completed",
    result={
        "title": "PCSK9 loss of function",
        "summary": "Yes.",
        "abstract": "PCSK9 LOF variants lower LDL cholesterol.",
        "reportBody": (
            "# Results\n\n| Study | Design |\n|----|----|\n"
            f"| Zhao et al. (2006) | Family study{ANCHOR} |\n\n"
            "LDL-C was lower in carriers [Zhenze Zhao et al., 2006]."
        ),
    },
    txtUrl=EXPORT_URL,
    exportsStatus="ready",
)


def _provider(model: str | None = None, timeout: int | None = None, **params) -> ElicitProvider:
    """An Elicit provider with a fake key."""
    return ElicitProvider(
        ProviderConfig(name="elicit", api_key="elk_test", enabled=True, timeout=timeout),
        ElicitParams(model=model, **params),
    )


@pytest.fixture
def fake_http(monkeypatch) -> Callable:
    """Route every httpx client the provider builds through a handler.

    Also makes ``asyncio.sleep`` instant, so polling runs without waiting.
    Returns a function that installs the handler and returns the request log.
    """
    real_client = httpx.AsyncClient

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(elicit_module.asyncio, "sleep", no_sleep)

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def logging_handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        monkeypatch.setattr(
            elicit_module.httpx,
            "AsyncClient",
            lambda **kwargs: real_client(transport=httpx.MockTransport(logging_handler), **kwargs),
        )
        return seen

    return install


def _report_handler(statuses: list[dict]) -> Callable[[httpx.Request], httpx.Response]:
    """Serve create, a sequence of polls, the body fetch, and the export."""
    polls = iter(statuses)

    def handler(request: httpx.Request) -> httpx.Response:
        lookup = _lookup_response(request)
        if lookup is not None:
            return lookup
        if request.url.host == "exports.example":
            return httpx.Response(200, text=REFERENCES_TXT)
        if request.method == "POST" and request.url.path == "/api/v2/sessions/reports":
            return httpx.Response(202, json={**_session("processing"), "sessionId": SESSION_ID})
        if request.url.path == f"/api/v2/sessions/reports/{SESSION_ID}":
            if request.url.params.get("include") == "reportBody":
                return httpx.Response(200, json=COMPLETED_WITH_BODY)
            return httpx.Response(200, json=next(polls))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    return handler


# -- configuration ------------------------------------------------------------


def test_missing_key_names_the_variable():
    """A provider without a key says which variable to set."""
    provider = ElicitProvider(ProviderConfig(name="elicit", api_key=None))
    assert not provider.is_available()
    with pytest.raises(ProviderNotConfiguredError, match="ELICIT_API_KEY"):
        asyncio.run(provider.research("anything"))


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (None, ELICIT_REPORT_MODEL),
        ("report", ELICIT_REPORT_MODEL),
        ("search", ELICIT_SEARCH_MODEL),
        ("papers", ELICIT_SEARCH_MODEL),
        (ELICIT_SEARCH_MODEL, ELICIT_SEARCH_MODEL),
    ],
)
def test_model_aliases_pick_the_endpoint(model, expected):
    """The model, by name or alias, decides between report and search."""
    assert _provider(model).model == expected


def test_unknown_model_is_refused():
    """A model that is neither card fails at construction, naming both."""
    with pytest.raises(ValueError, match="'report'.*'search'"):
        _provider("gpt-4o")


# -- paper search -------------------------------------------------------------


def test_search_formats_papers_and_citations(fake_http):
    """A search lists each paper with its DOI and PMID, and cites each one."""
    seen = fake_http(lambda request: httpx.Response(200, json={"papers": [PAPER], "warnings": []}))
    provider = _provider("search", max_results=5, type_tags=["RCT"], min_year=2020)

    result = asyncio.run(provider.research("SGLT2 inhibitors heart failure"))

    (request,) = seen
    assert request.url == "https://elicit.com/api/v2/search/papers"
    assert request.headers["Authorization"] == "Bearer elk_test"
    assert json.loads(request.content) == {
        "query": "SGLT2 inhibitors heart failure",
        "corpus": "elicit",
        "searchMode": "semantic",
        "maxResults": 5,
        "filters": {"minYear": 2020, "typeTags": ["RCT"]},
    }
    assert "## 1. The Effects of SGLT2 Inhibitors" in result.markdown
    assert "https://doi.org/10.7759/cureus.98140" in result.markdown
    assert "https://pubmed.ncbi.nlm.nih.gov/41477427/" in result.markdown
    assert result.citations == [
        "Akshay Maharaj, Sajay Bidhesi (2025). The Effects of SGLT2 Inhibitors on "
        "Cardiovascular Outcomes in Heart Failure. Cureus. "
        "PMID:41477427. DOI: https://doi.org/10.7759/cureus.98140"
    ]
    assert result.model == ELICIT_SEARCH_MODEL


@pytest.mark.parametrize(
    ("status", "body", "error_class", "match"),
    [
        (401, {"error": {"code": "unauthorized", "message": "Invalid API key"}},
         ProviderAuthError, "Invalid API key"),
        (403, {"error": {"code": "forbidden", "message": "Plan does not include API access"}},
         ProviderAuthError, "Plan does not include API access"),
        (429, {"error": "Rate limit exceeded", "message": "Try again in 5 minutes"},
         ProviderRateLimitError, "Rate limit exceeded"),
        (400, {"error": {"code": "invalid_request", "message": "body.query: Required"}},
         ValueError, "invalid_request: body.query: Required"),
    ],
)
def test_search_errors_are_typed(fake_http, status, body, error_class, match):
    """Elicit's error envelope reaches the caller as the shared error types."""
    fake_http(lambda request: httpx.Response(status, json=body))
    with pytest.raises(error_class, match=match):
        asyncio.run(_provider("search").research("q"))


def test_exhausted_credits_raise_quota_error_with_reset_time(fake_http):
    """A 402 carries Elicit's reset time onto the quota error."""
    body = {"error": {
        "code": "quota_exceeded",
        "message": "Usage limit reached",
        "details": {"reason": "credits_exhausted", "resetsAt": "2027-01-12T22:00:00Z"},
    }}
    fake_http(lambda request: httpx.Response(402, json=body))
    with pytest.raises(ProviderQuotaError) as excinfo:
        asyncio.run(_provider("search").research("q"))
    assert excinfo.value.resets_at == "2027-01-12T22:00:00Z"


# -- research report ----------------------------------------------------------


def test_report_creates_polls_and_fetches(fake_http):
    """A report run creates a session, polls it, and assembles body and references."""
    seen = fake_http(_report_handler([_session("processing"), _session("completed")]))
    provider = _provider(max_search_papers=10, max_extract_papers=4)

    result = asyncio.run(provider.research("Does PCSK9 loss of function lower LDL?"))

    create = seen[0]
    assert json.loads(create.content) == {
        "researchQuestion": "Does PCSK9 loss of function lower LDL?",
        "maxSearchPapers": 10,
        "maxExtractPapers": 4,
    }
    assert [r.url.params.get("include") for r in seen[1:4]] == [None, None, "reportBody"]
    (export,) = [r for r in seen if r.url.host == "exports.example"]
    assert "Authorization" not in export.headers

    assert result.markdown.startswith("# PCSK9 loss of function\n\nPCSK9 LOF variants")
    assert ANCHOR not in result.markdown
    assert "| Zhao et al. (2006) | Family study |" in result.markdown
    assert "[Zhenze Zhao et al., 2006]" in result.markdown
    assert "## References" in result.markdown
    assert result.citations == [
        "PMID:16909389 Zhenze Zhao, Yetsa A. Tuakli-Wosornu, & H. Hobbs. (2006). Molecular "
        "characterization of loss-of-function mutations in PCSK9. American Journal "
        "of Human Genetics. https://doi.org/10.1086/507488 PMCID:PMC1559546",
        "J. Cohen, A. Pertsemlidis, & H. Hobbs. (2005). Low LDL cholesterol in "
        "individuals of African descent. Nature Genetics. https://doi.org/10.1038/ng1509",
        "PMID:15201594 A. P. Anandarajah, & C. Ritchlin. (2004). Pathogenesis of psoriatic "
        "arthritis. Current Opinion in Rheumatology. "
        "https://doi.org/10.1097/01.bor.0000129718.13939.81%3C",
    ]
    assert result.run_metadata["references_with_pmid"] == 2
    assert result.run_metadata["pmid_lookup_failed"] == []
    assert result.run_metadata["reference_count"] == 3
    assert result.provider_job_id == SESSION_ID
    assert result.provider_job_url == f"https://elicit.com/review/{SESSION_ID}"
    assert result.run_metadata["session_id"] == SESSION_ID


def test_session_id_param_collects_without_creating(fake_http):
    """Passing session_id collects an existing report and starts none."""
    seen = fake_http(_report_handler([_session("completed")]))

    result = asyncio.run(_provider(session_id=SESSION_ID).research("q"))

    assert all(r.method == "GET" for r in seen)
    assert result.provider_job_id == SESSION_ID


def test_report_waits_for_reference_export(fake_http):
    """A completed report whose export is still generating is re-read."""
    bodies = iter([
        {**COMPLETED_WITH_BODY, "txtUrl": None, "exportsStatus": "generating"},
        COMPLETED_WITH_BODY,
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "exports.example":
            return httpx.Response(200, text=REFERENCES_TXT)
        if request.url.params.get("include") == "reportBody":
            return httpx.Response(200, json=next(bodies))
        return httpx.Response(200, json=_session("completed"))

    fake_http(handler)
    result = asyncio.run(_provider(session_id=SESSION_ID, map_pubmed_ids=False).research("q"))
    assert len(result.citations) == 3


def test_report_defaults_ask_for_many_papers(fake_http):
    """Without params, a report asks Elicit for far more than its 50/10 defaults."""
    seen = fake_http(_report_handler([_session("completed")]))
    asyncio.run(_provider().research("q"))
    assert json.loads(seen[0].content) == {
        "researchQuestion": "q",
        "maxSearchPapers": ELICIT_DEFAULT_SEARCH_PAPERS,
        "maxExtractPapers": ELICIT_DEFAULT_EXTRACT_PAPERS,
    }
    assert (ELICIT_DEFAULT_SEARCH_PAPERS, ELICIT_DEFAULT_EXTRACT_PAPERS) > (50, 10)


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_search_papers", 1001), ("max_extract_papers", 81), ("max_extract_papers", 0)],
)
def test_paper_counts_outside_elicits_bounds_are_refused(field, value):
    """Counts Elicit would reject with a 400 fail before any request."""
    with pytest.raises(ValueError, match=field):
        ElicitParams(**{field: value})


def test_cited_dois_resolve_through_reference_extraction(fake_http):
    """The DOI a validator reads back from a citation is the registered one.

    A DOI ending in "<" is written as %3C in the URL; extraction must decode it,
    or validation looks up an identifier that does not exist.
    """
    fake_http(_report_handler([_session("completed")]))
    result = asyncio.run(_provider().research("q"))
    found = {ref.normalized_id for ref in extract_references(result.markdown, result.citations)}
    assert f"DOI:{ANGLE_DOI}" in found
    assert "PMID:15201594" in found
    assert not any("%3C" in ref for ref in found)


def test_pubmed_lookup_can_be_turned_off(fake_http):
    """With map_pubmed_ids=false, no request leaves for NCBI or Europe PMC."""
    seen = fake_http(_report_handler([_session("completed")]))
    result = asyncio.run(_provider(map_pubmed_ids=False).research("q"))
    assert {r.url.host for r in seen} == {"elicit.com", "exports.example"}
    assert not any(c.startswith("PMID:") for c in result.citations)


def test_pubmed_lookup_never_carries_the_elicit_key(fake_http):
    """The Elicit key goes to Elicit only."""
    seen = fake_http(_report_handler([_session("completed")]))
    asyncio.run(_provider().research("q"))
    lookups = [r for r in seen if r.url.host in ("pmc.ncbi.nlm.nih.gov", "www.ebi.ac.uk")]
    assert lookups
    assert all("Authorization" not in r.headers for r in lookups)


def test_unreachable_lookup_services_keep_doi_citations(fake_http):
    """When NCBI and Europe PMC are down, the report still comes back, DOI-cited."""
    report = _report_handler([_session("completed")])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            raise httpx.ConnectError("down")
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(503, text="maintenance")
        return report(request)

    fake_http(handler)
    result = asyncio.run(_provider().research("q"))
    assert len(result.citations) == 3
    assert all("https://doi.org/" in c and not c.startswith("PMID:") for c in result.citations)
    # Recorded as unknown, not as "no PMID".
    assert result.run_metadata["pmid_lookup_failed"] == sorted(
        ["10.1086/507488", "10.1038/ng1509", ANGLE_DOI]
    )


def test_search_maps_missing_pmids(fake_http):
    """A search paper with a DOI but no PMID gets one from the lookup."""
    paper = {**PAPER, "pmid": None, "doi": ANGLE_DOI}

    def handler(request: httpx.Request) -> httpx.Response:
        return _lookup_response(request) or httpx.Response(
            200, json={"papers": [paper], "warnings": []}
        )

    fake_http(handler)
    result = asyncio.run(_provider("search").research("q"))
    assert "PMID:15201594" in result.citations[0]
    assert "https://doi.org/10.1097/01.bor.0000129718.13939.81%3C" in result.citations[0]
    assert result.run_metadata["papers_with_pmid"] == 1


def test_failed_report_raises_with_elicit_error(fake_http):
    """A failed session surfaces Elicit's error code and message."""
    failed = _session("failed", error={"code": "internal_error", "message": "Search stage crashed"})
    fake_http(_report_handler([failed]))
    with pytest.raises(ProviderError, match="internal_error: Search stage crashed"):
        asyncio.run(_provider().research("q"))


def test_report_paused_for_quota_raises_quota_error(fake_http):
    """A session paused for quota names the session to collect later."""
    fake_http(_report_handler([_session("pausedForInsufficientQuota")]))
    with pytest.raises(ProviderQuotaError, match=SESSION_ID):
        asyncio.run(_provider().research("q"))


def test_report_past_deadline_raises_timeout_naming_session(fake_http):
    """A report still running at the deadline says how to collect it."""
    fake_http(_report_handler([_session("processing")] * 5))
    with pytest.raises(ProviderTimeoutError, match=f"session_id={SESSION_ID}"):
        asyncio.run(_provider(timeout=1).research("q"))


def test_polling_rides_out_brief_network_errors(fake_http):
    """A dropped connection or a 5xx mid-run does not abandon the report."""
    hiccups = iter([httpx.ConnectError("reset"), httpx.Response(503, text="busy")])
    report = _report_handler([_session("processing"), _session("completed")])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.host == "elicit.com":
            hiccup = next(hiccups, None)
            if isinstance(hiccup, Exception):
                raise hiccup
            if hiccup is not None:
                return hiccup
        return report(request)

    fake_http(handler)
    result = asyncio.run(_provider().research("q"))
    assert result.provider_job_id == SESSION_ID


def test_persistent_polling_failure_names_the_session(fake_http):
    """When Elicit stays down, the error says how to collect the report later."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=_session("processing"))
        return httpx.Response(502, text="Bad gateway")

    fake_http(handler)
    with pytest.raises(ProviderTransientError, match=f"session_id={SESSION_ID}"):
        asyncio.run(_provider().research("q"))


def test_failed_reference_download_keeps_the_report(fake_http):
    """An expired export link costs the reference list, not the report."""
    report = _report_handler([_session("completed")])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "exports.example":
            return httpx.Response(403, text="<Error>Request has expired</Error>")
        return report(request)

    fake_http(handler)
    result = asyncio.run(_provider().research("q"))
    assert result.citations == []
    assert "# PCSK9 loss of function" in result.markdown


def test_create_timeout_warns_a_session_may_exist(fake_http):
    """A timed-out create is typed, and says to check before re-running."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    fake_http(handler)
    with pytest.raises(ProviderTimeoutError, match="session may exist"):
        asyncio.run(_provider().research("q"))


def test_402_without_json_is_still_a_quota_error(fake_http):
    """A 402 from a proxy, as HTML, is still typed as quota."""
    fake_http(lambda request: httpx.Response(402, text="<html>Payment required</html>"))
    with pytest.raises(ProviderQuotaError):
        asyncio.run(_provider("search").research("q"))


def test_session_id_must_be_a_uuid():
    """A mistyped session id fails before any request is sent."""
    with pytest.raises(ValueError, match="session_id"):
        ElicitParams(session_id="not-a-session")


# -- health -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("has_room", "reachable"),
    [(True, True), (False, False)],
)
def test_health_reads_usage(fake_http, has_room, reachable):
    """The health probe reads /usage and reports whether the plan has room."""
    usage = {"hasUsageRemaining": has_room, "percentUsed": 4,
             "periodStart": "2026-12-12T22:00:00Z", "periodEnd": "2027-01-12T22:00:00Z"}
    fake_http(lambda request: httpx.Response(200, json=usage))
    health = asyncio.run(_provider().check_health())
    assert health.reachable is reachable
    assert health.capacity_verified is has_room
    assert "4% of plan usage spent" in health.detail


# -- CLI ----------------------------------------------------------------------


def test_cli_providers_shows_elicit_credential(monkeypatch):
    """`providers --provider elicit` names the key it needs."""
    monkeypatch.delenv("ELICIT_API_KEY", raising=False)
    result = CliRunner().invoke(app, ["providers", "--provider", "elicit"], env={})
    assert result.exit_code == 0, result.output
    assert "Provider: elicit - Not available" in result.stdout
    assert "ELICIT_API_KEY" in result.stdout


def test_cli_research_search_writes_report(fake_http, monkeypatch, tmp_path):
    """`research --provider elicit --model search` writes the formatted papers."""
    monkeypatch.setenv("ELICIT_API_KEY", "elk_test")
    fake_http(lambda request: httpx.Response(200, json={"papers": [PAPER], "warnings": []}))
    output = tmp_path / "report.md"

    result = CliRunner().invoke(app, [
        "research", "SGLT2 inhibitors heart failure",
        "--provider", "elicit", "--model", "search",
        "--param", "max_results=1", "--no-cache", "--output", str(output),
    ])

    assert result.exit_code == 0, result.output
    text = output.read_text(encoding="utf-8")
    assert "# Elicit paper search: SGLT2 inhibitors heart failure" in text
    assert "10.7759/cureus.98140" in text


# -- live ---------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not os.getenv("ELICIT_API_KEY"), reason="ELICIT_API_KEY not set")
def test_live_paper_search():
    """One small live paper search (the report endpoint spends plan quota)."""
    provider = ElicitProvider(
        ProviderConfig(name="elicit", api_key=os.environ["ELICIT_API_KEY"]),
        ElicitParams(model="search", max_results=2),
    )
    result = asyncio.run(provider.research("PCSK9 loss of function LDL cholesterol"))
    assert len(result.citations) == 2
    assert "## 1." in result.markdown
