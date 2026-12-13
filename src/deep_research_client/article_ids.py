"""Map DOIs to PubMed identifiers, and turn DOIs into URLs and back.

Providers that return only DOIs (Elicit's reports, for one) can be cited by
PMID once each DOI is looked up. Lookup goes to NCBI's PMC ID converter first,
in batches; it knows only articles deposited in PMC, so DOIs it does not map
are then searched in Europe PMC, which covers MEDLINE as well.

A DOI is any Unicode string after ``10.<prefix>/``, and some contain
characters that end or break a URL (``<``, ``#``, ``?``, spaces). Written into
a URL it must be percent-encoded, and read back out of one it must be decoded,
or the identifier changes: ``10.1097/01.bor.0000129718.13939.81<`` is a real
DOI, and ``...81%3C`` is not.

Only ``httpx`` and the standard library are used, so a provider can import
this without the ``validation`` extra.
"""

import logging
import re
from dataclasses import dataclass
from itertools import batched
from typing import Iterable, Optional
from urllib.parse import quote, unquote

import httpx

logger = logging.getLogger(__name__)

PMC_IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"

# NCBI caps the ID converter at 200 identifiers per request. Past that the
# service errors, which would otherwise turn a large bibliography into a
# report-wide "could not reach the service" that is not true.
PMC_IDCONV_BATCH_SIZE = 200

EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

#: DOIs per Europe PMC query, joined with OR. Small enough to keep the query
#: string short, large enough that a 50-reference report takes a few calls.
EUROPE_PMC_BATCH_SIZE = 20

_TOOL = "deep-research-client"

#: Characters left unencoded in a DOI URL. ``/`` separates prefix and suffix and
#: every resolver accepts it; parentheses, dots and the like are common in
#: DOIs, harmless in a URL path, and keep the link readable. Everything else -
#: ``<``, ``>``, ``#``, ``?``, ``%``, ``[``, ``]``, quotes, spaces - is encoded,
#: since each one ends a URL, a markdown link, or an identifier extractor.
_DOI_URL_SAFE = "/()-._;:~"

_DOI_URL = re.compile(r"^https?://(?:dx\.)?doi\.org/(?P<doi>\S+)$", re.IGNORECASE)


def doi_url(doi: str) -> str:
    """Build a doi.org URL for a DOI, percent-encoding what a URL cannot carry.

    Examples:
        >>> doi_url("10.1038/ng1509")
        'https://doi.org/10.1038/ng1509'
        >>> doi_url("10.1097/01.bor.0000129718.13939.81<")
        'https://doi.org/10.1097/01.bor.0000129718.13939.81%3C'
        >>> doi_url("10.1016/0092-8674(94)90302-6")
        'https://doi.org/10.1016/0092-8674(94)90302-6'
        >>> doi_url("10.1002/(SICI)1097-4636(199706)35:4<461::AID-JBM6>3.0.CO;2-#")
        'https://doi.org/10.1002/(SICI)1097-4636(199706)35:4%3C461::AID-JBM6%3E3.0.CO;2-%23'
    """
    return f"https://doi.org/{quote(doi, safe=_DOI_URL_SAFE)}"


def doi_from_url(url: str) -> Optional[str]:
    """Read the DOI out of a doi.org URL, undoing its percent-encoding.

    Examples:
        >>> doi_from_url("https://doi.org/10.1097/01.bor.0000129718.13939.81%3C")
        '10.1097/01.bor.0000129718.13939.81<'
        >>> doi_from_url("http://dx.doi.org/10.1038/ng1509")
        '10.1038/ng1509'
        >>> doi_from_url("https://example.org/10.1038/ng1509") is None
        True
    """
    match = _DOI_URL.match(url.strip())
    return unquote(match.group("doi")) if match else None


@dataclass(frozen=True)
class ArticleIds:
    """PubMed identifiers found for one DOI.

    Attributes:
        doi: The DOI as looked up.
        pmid: PubMed ID, digits only, if the article is in PubMed.
        pmcid: PMC accession (``PMC...``), if the article is in PMC.
    """

    doi: str
    pmid: Optional[str] = None
    pmcid: Optional[str] = None

    def merge(self, other: Optional["ArticleIds"]) -> "ArticleIds":
        """Fill this record's missing identifiers from another one.

        Examples:
            >>> ArticleIds("10.1/x", pmcid="PMC1").merge(ArticleIds("10.1/X", pmid="7"))
            ArticleIds(doi='10.1/x', pmid='7', pmcid='PMC1')
            >>> ArticleIds("10.1/x", pmid="7").merge(None)
            ArticleIds(doi='10.1/x', pmid='7', pmcid=None)
        """
        if other is None:
            return self
        return ArticleIds(
            doi=self.doi, pmid=self.pmid or other.pmid, pmcid=self.pmcid or other.pmcid
        )


async def map_dois(
    client: httpx.AsyncClient,
    dois: Iterable[str],
    email: Optional[str] = None,
) -> dict[str, ArticleIds]:
    """Look up PMIDs and PMCIDs for DOIs.

    Lookup is best effort: a DOI neither service knows is absent from the
    result, and so is one whose lookup failed, which is logged. Nothing here
    raises for a network or service error, because callers use it to enrich a
    report they already have.

    Args:
        client: HTTP client for the lookups; it needs no credentials.
        dois: DOIs as registered (decoded, not URL-escaped).
        email: Contact address, which NCBI asks callers to send.

    Returns:
        ``ArticleIds`` keyed by lowercased DOI, for each DOI with a PMID or PMCID.
    """
    wanted = {doi.lower(): doi for doi in dois}
    found = await _from_idconv(client, list(wanted.values()), email)
    missing = [doi for key, doi in wanted.items() if key not in found or not found[key].pmid]
    if missing:
        for key, ids in (await _from_europe_pmc(client, missing)).items():
            # A phrase query can match a DOI that was not asked about; only
            # the requested ones are answered.
            if key in wanted:
                found[key] = ArticleIds(doi=wanted[key]).merge(found.get(key)).merge(ids)
    logger.info("Mapped %d of %d DOIs to PubMed identifiers", len(found), len(wanted))
    return found


async def _get_json(client: httpx.AsyncClient, url: str, params: dict) -> Optional[dict]:
    """GET a JSON document, or None (logged) when the service cannot answer."""
    try:
        response = await client.get(url, params=params, timeout=30, follow_redirects=True)
    except httpx.TransportError as e:
        logger.warning("Could not reach %s: %s", url, e)
        return None
    if not response.is_success:
        logger.warning("%s returned %d", url, response.status_code)
        return None
    # A maintenance page can arrive as a 200 in HTML.
    if not response.headers.get("content-type", "").startswith("application/json"):
        logger.warning("%s answered with %s, not JSON", url, response.headers.get("content-type"))
        return None
    return response.json()


async def _from_idconv(
    client: httpx.AsyncClient, dois: list[str], email: Optional[str]
) -> dict[str, ArticleIds]:
    """Ask NCBI's PMC ID converter about DOIs, in batches."""
    found: dict[str, ArticleIds] = {}
    # The converter takes a comma-separated list, so a DOI containing a comma
    # (some older SICI DOIs do) is left to Europe PMC.
    for batch in batched([doi for doi in dois if "," not in doi], PMC_IDCONV_BATCH_SIZE):
        params = {"ids": ",".join(batch), "format": "json", "tool": _TOOL, "idtype": "doi"}
        if email:
            params["email"] = email
        payload = await _get_json(client, PMC_IDCONV_URL, params)
        if payload is None:
            continue
        found.update(parse_idconv_records(payload.get("records") or []))
    return found


def parse_idconv_records(records: list[dict]) -> dict[str, ArticleIds]:
    """Turn ID converter records for DOIs into ``ArticleIds`` keyed by DOI.

    Examples:
        >>> parse_idconv_records([
        ...     {"doi": "10.3389/FCVM.2022.875327", "pmcid": "PMC9116195", "pmid": 35600478,
        ...      "requested-id": "10.3389/fcvm.2022.875327"},
        ...     {"doi": "10.1038/ng1509", "status": "error", "errmsg": "Identifier not found in PMC"},
        ... ])
        {'10.3389/fcvm.2022.875327': ArticleIds(doi='10.3389/fcvm.2022.875327', pmid='35600478', pmcid='PMC9116195')}
    """
    found: dict[str, ArticleIds] = {}
    for record in records:
        if record.get("status") == "error" or not (record.get("pmid") or record.get("pmcid")):
            continue
        doi = record.get("requested-id") or record["doi"]
        found[doi.lower()] = ArticleIds(
            doi=doi,
            pmid=str(record["pmid"]) if record.get("pmid") else None,
            pmcid=record.get("pmcid"),
        )
    return found


async def _from_europe_pmc(client: httpx.AsyncClient, dois: list[str]) -> dict[str, ArticleIds]:
    """Search Europe PMC for DOIs, several per query."""
    found: dict[str, ArticleIds] = {}
    # A double quote would end the phrase and break the query for its whole
    # batch, so such a DOI is not looked up.
    for batch in batched([doi for doi in dois if '"' not in doi], EUROPE_PMC_BATCH_SIZE):
        params = {
            "query": europe_pmc_doi_query(batch),
            "format": "json",
            "resultType": "lite",
            "pageSize": 1000,
        }
        payload = await _get_json(client, EUROPE_PMC_SEARCH_URL, params)
        if payload is None:
            continue
        found.update(parse_europe_pmc_results(payload.get("resultList", {}).get("result") or []))
    return found


def europe_pmc_doi_query(dois: Iterable[str]) -> str:
    """Build a Europe PMC query matching any of the DOIs.

    Examples:
        >>> europe_pmc_doi_query(["10.1038/ng1509", "10.1097/x.81<"])
        'DOI:"10.1038/ng1509" OR DOI:"10.1097/x.81<"'
    """
    return " OR ".join(f'DOI:"{doi}"' for doi in dois)


def parse_europe_pmc_results(results: list[dict]) -> dict[str, ArticleIds]:
    """Turn Europe PMC search hits into ``ArticleIds`` keyed by DOI.

    A DOI can match more than one record (a preprint and its publication); the
    first one with a PMID wins, and a PMCID is kept from whichever has one.

    Examples:
        >>> parse_europe_pmc_results([
        ...     {"doi": "10.1101/x", "source": "PPR", "id": "PPR1"},
        ...     {"doi": "10.1097/01.bor.0000129718.13939.81<", "pmid": "15201594", "source": "MED"},
        ... ])
        {'10.1097/01.bor.0000129718.13939.81<': ArticleIds(doi='10.1097/01.bor.0000129718.13939.81<', pmid='15201594', pmcid=None)}
    """
    found: dict[str, ArticleIds] = {}
    for hit in results:
        doi = hit.get("doi")
        if not doi or not (hit.get("pmid") or hit.get("pmcid")):
            continue
        key = doi.lower()
        hit_ids = ArticleIds(doi=doi, pmid=hit.get("pmid"), pmcid=hit.get("pmcid"))
        found[key] = found[key].merge(hit_ids) if key in found else hit_ids
    return found
