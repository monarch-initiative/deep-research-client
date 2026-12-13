"""Tests for DOI to PMID/PMCID mapping and DOI URL handling.

NCBI and Europe PMC are faked with ``httpx.MockTransport``; the response shapes
are copied from live calls.
"""

import asyncio
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from deep_research_client import article_ids
from deep_research_client.article_ids import (
    EUROPE_PMC_BATCH_SIZE,
    LOOKUP_ATTEMPTS,
    DoiLookup,
    PMC_IDCONV_BATCH_SIZE,
    ArticleIds,
    doi_from_url,
    doi_url,
    map_dois,
)
from deep_research_client.providers.toxindex import KilnPublicationMetadata
from deep_research_client.validation.extraction import find_reference_ids

ANGLE_DOI = "10.1097/01.bor.0000129718.13939.81<"


def _query(request: httpx.Request) -> dict[str, str]:
    """The request's query parameters, decoded."""
    return {k: v[0] for k, v in parse_qs(urlsplit(str(request.url)).query).items()}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch) -> list[float]:
    """Make retry backoff instant, recording each wait."""
    waits: list[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(article_ids.asyncio, "sleep", record)
    return waits


def _run(handler, dois: list[str]) -> tuple[DoiLookup, list[httpx.Request]]:
    """Map DOIs against a fake transport; return the result and the requests."""
    seen: list[httpx.Request] = []

    def logging_handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    async def go() -> DoiLookup:
        async with httpx.AsyncClient(transport=httpx.MockTransport(logging_handler)) as client:
            return await map_dois(client, dois)

    return asyncio.run(go()), seen


def test_idconv_first_then_europe_pmc_for_the_rest():
    """PMC-deposited DOIs come from NCBI; the others from Europe PMC."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": [
                {"doi": "10.3389/FCVM.2022.875327", "pmcid": "PMC9116195", "pmid": 35600478,
                 "requested-id": "10.3389/fcvm.2022.875327"},
                {"doi": ANGLE_DOI, "status": "error", "errmsg": "Identifier not found in PMC"},
            ]})
        assert _query(request)["query"] == f'DOI:"{ANGLE_DOI}"'
        return httpx.Response(200, json={"resultList": {"result": [
            {"pmid": "15201594", "doi": ANGLE_DOI, "source": "MED"},
        ]}})

    lookup, seen = _run(handler, ["10.3389/fcvm.2022.875327", ANGLE_DOI])

    assert lookup.unanswered == set()
    assert lookup.found == {
        "10.3389/fcvm.2022.875327": ArticleIds("10.3389/fcvm.2022.875327", "35600478", "PMC9116195"),
        ANGLE_DOI: ArticleIds(ANGLE_DOI, "15201594", None),
    }
    assert [r.url.host for r in seen] == ["pmc.ncbi.nlm.nih.gov", "www.ebi.ac.uk"]
    assert _query(seen[0])["ids"] == f"10.3389/fcvm.2022.875327,{ANGLE_DOI}"


def test_pmcid_without_pmid_is_completed_from_europe_pmc():
    """A PMC article NCBI gives no PMID for keeps its PMCID and gains Europe PMC's PMID."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": [
                {"doi": "10.1/x", "pmcid": "PMC1", "requested-id": "10.1/x"},
            ]})
        return httpx.Response(200, json={"resultList": {"result": [
            {"pmid": "7", "doi": "10.1/X"},
        ]}})

    lookup, _ = _run(handler, ["10.1/x"])
    assert lookup.found == {"10.1/x": ArticleIds("10.1/x", "7", "PMC1")}


@pytest.mark.parametrize(
    ("count", "host", "batch_size"),
    [
        (PMC_IDCONV_BATCH_SIZE + 1, "pmc.ncbi.nlm.nih.gov", PMC_IDCONV_BATCH_SIZE),
        (EUROPE_PMC_BATCH_SIZE * 2 + 1, "www.ebi.ac.uk", EUROPE_PMC_BATCH_SIZE),
    ],
)
def test_lookups_are_batched(count, host, batch_size):
    """Each service gets at most its batch size of DOIs per request."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        return httpx.Response(200, json={"resultList": {"result": []}})

    dois = [f"10.1000/{i}" for i in range(count)]
    _, seen = _run(handler, dois)
    batches = [r for r in seen if r.url.host == host]
    sizes = [
        len(_query(r)["ids"].split(",")) if host == "pmc.ncbi.nlm.nih.gov"
        else _query(r)["query"].count("DOI:")
        for r in batches
    ]
    assert max(sizes) == batch_size
    assert sum(sizes) == count


def test_failed_services_record_the_doi_as_unanswered(no_backoff):
    """After its retries, a failed lookup lists the DOI as unanswered, and raises nothing."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            raise httpx.ConnectError("down")
        return httpx.Response(500, text="error")

    lookup, seen = _run(handler, ["10.1/X"])
    assert lookup == DoiLookup(found={}, unanswered={"10.1/x"})
    assert [r.url.host for r in seen] == (
        ["pmc.ncbi.nlm.nih.gov"] * LOOKUP_ATTEMPTS + ["www.ebi.ac.uk"] * LOOKUP_ATTEMPTS
    )
    assert no_backoff == [1.0, 2.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "transient",
    [
        httpx.Response(429, text="slow down"),
        httpx.Response(502, text="bad gateway"),
        httpx.Response(503, text="busy"),
        httpx.ConnectError("reset"),
        httpx.ReadTimeout("slow"),
    ],
    ids=["429", "502", "503", "connect-error", "timeout"],
)
def test_a_transient_failure_is_retried(transient):
    """One 429, 5xx, dropped connection or timeout is ridden out."""
    failures = iter([transient])

    def handler(request: httpx.Request) -> httpx.Response:
        failure = next(failures, None)
        if isinstance(failure, Exception):
            raise failure
        if failure is not None:
            return failure
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": [
                {"doi": "10.1/x", "pmid": 7, "requested-id": "10.1/x"},
            ]})
        raise AssertionError("Europe PMC is not needed once the converter answers")

    lookup, seen = _run(handler, ["10.1/x"])
    assert lookup == DoiLookup(found={"10.1/x": ArticleIds("10.1/x", "7", None)})
    assert len(seen) == 2


def test_a_service_that_stays_down_is_not_asked_again():
    """After one batch uses up its retries, later batches skip that service.

    Without this, an outage would cost every batch its retries: a 500-paper
    search would wait through 25 Europe PMC batches of them.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        raise httpx.ReadTimeout("hanging")

    dois = [f"10.1000/{i}" for i in range(EUROPE_PMC_BATCH_SIZE * 3)]
    lookup, seen = _run(handler, dois)
    assert sum(r.url.host == "www.ebi.ac.uk" for r in seen) == LOOKUP_ATTEMPTS
    assert lookup.unanswered == {doi.lower() for doi in dois}


def test_a_permanent_failure_does_not_stop_later_batches():
    """A 400 on one batch is that batch's problem; the next batch is still asked."""
    statuses = iter([400])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        status = next(statuses, 200)
        if status != 200:
            return httpx.Response(status, text="bad query")
        return httpx.Response(200, json={"resultList": {"result": []}})

    dois = [f"10.1000/{i}" for i in range(EUROPE_PMC_BATCH_SIZE * 2)]
    lookup, seen = _run(handler, dois)
    assert sum(r.url.host == "www.ebi.ac.uk" for r in seen) == 2
    assert len(lookup.unanswered) == EUROPE_PMC_BATCH_SIZE


def test_a_pmcid_with_an_unknown_pmid_is_both_found_and_unanswered():
    """The converter's PMCID is kept while the PMID stays unknown."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": [
                {"doi": "10.1/x", "pmcid": "PMC1", "requested-id": "10.1/x"},
            ]})
        return httpx.Response(503, text="busy")

    lookup, _ = _run(handler, ["10.1/x"])
    assert lookup == DoiLookup(
        found={"10.1/x": ArticleIds("10.1/x", None, "PMC1")}, unanswered={"10.1/x"}
    )


def test_europe_pmc_retry_settles_a_doi_the_converter_lacked():
    """A Europe PMC batch that fails once and then answers leaves nothing unanswered."""
    epmc = iter([httpx.Response(503, text="busy")])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        return next(epmc, None) or httpx.Response(200, json={"resultList": {"result": [
            {"pmid": "15201594", "doi": ANGLE_DOI},
        ]}})

    lookup, _ = _run(handler, [ANGLE_DOI])
    assert lookup == DoiLookup(found={ANGLE_DOI: ArticleIds(ANGLE_DOI, "15201594", None)})


@pytest.mark.parametrize("status", [400, 404])
def test_a_permanent_failure_is_not_retried(status):
    """A 4xx other than 429 will not change on retry, so it is asked once."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="no")

    lookup, seen = _run(handler, ["10.1/x"])
    assert [r.url.host for r in seen] == ["pmc.ncbi.nlm.nih.gov", "www.ebi.ac.uk"]
    assert lookup.unanswered == {"10.1/x"}


def test_a_doi_that_cannot_be_queried_is_unanswered():
    """A DOI with a quote cannot go to Europe PMC; unless the converter maps it, it is unknown."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        return httpx.Response(200, json={"resultList": {"result": []}})

    lookup, _ = _run(handler, ['10.1/a"b', "10.1/plain"])
    # 10.1/plain was answered (no PMID is a finding); the quoted DOI was never asked.
    assert lookup == DoiLookup(found={}, unanswered={'10.1/a"b'})


def test_html_maintenance_page_is_not_an_answer():
    """A 200 in HTML (a maintenance page) maps nothing and raises nothing."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>Down for maintenance</html>",
                              headers={"content-type": "text/html"})

    lookup, _ = _run(handler, ["10.1/x"])
    assert lookup.found == {}


def test_europe_pmc_hit_for_an_unrequested_doi_is_ignored():
    """A phrase query matching some other DOI does not answer for it, or crash."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        return httpx.Response(200, json={"resultList": {"result": [
            {"pmid": "1", "doi": "10.1/other"},
            {"pmid": "2", "doi": "10.1/X"},
        ]}})

    lookup, _ = _run(handler, ["10.1/x"])
    assert lookup.found == {"10.1/x": ArticleIds("10.1/x", "2", None)}


def test_dois_that_break_a_batch_are_kept_out_of_it():
    """A comma splits an ID converter list and a quote ends a Europe PMC phrase."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, json={"records": []})
        return httpx.Response(200, json={"resultList": {"result": []}})

    comma, quoted = "10.1002/(SICI)1,2", '10.1/a"b'
    _, seen = _run(handler, [comma, quoted, "10.1/plain"])
    (idconv,) = [r for r in seen if r.url.host == "pmc.ncbi.nlm.nih.gov"]
    (epmc,) = [r for r in seen if r.url.host == "www.ebi.ac.uk"]
    assert _query(idconv)["ids"] == f'{quoted},10.1/plain'
    assert _query(epmc)["query"] == f'DOI:"{comma}" OR DOI:"10.1/plain"'


@pytest.mark.parametrize(
    "doi",
    [
        ANGLE_DOI,
        "10.1002/(SICI)1097-4636(199706)35:4<461::AID-JBM6>3.0.CO;2-#",
        "10.1000/a?b=c",
        "10.1000/50%off",
        "10.1016/0092-8674(94)90302-6",
    ],
)
def test_doi_urls_round_trip(doi):
    """A DOI written into a URL reads back, from the URL and from extraction, unchanged."""
    url = doi_url(doi)
    assert doi_from_url(url) == doi
    assert [r.normalized_id for r in find_reference_ids(f"See {url} for details")] == [f"DOI:{doi}"]


def test_toxindex_decodes_and_reencodes_doi_urls():
    """ToxIndex stores the registered DOI and links it encoded."""
    publication = KilnPublicationMetadata(
        doi="https://doi.org/10.1097/01.bor.0000129718.13939.81%3C"
    )
    assert publication.doi == ANGLE_DOI
    assert publication.resolvable_url() == "https://doi.org/10.1097/01.bor.0000129718.13939.81%3C"
