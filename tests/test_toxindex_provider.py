"""Tests for the ToxIndex provider (issue #98).

Default mode (``document-search``) queries ToxIndex's licensed Kiln document
index via ``POST /v1/tools/document_search``; finished Sage conversations can
also be retrieved by ID via ``toxindex-conversation``. The parsing tests run on
real recorded API payloads in ``tests/input/toxindex_search.json`` and
``tests/input/toxindex_conversation.json`` (no mocks).
"""

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deep_research_client.cli import _settable_credential_hints, app
from deep_research_client.client import DeepResearchClient
from deep_research_client.exceptions import ProviderAuthError, ProviderNotConfiguredError
from deep_research_client.model_cards import get_provider_model_cards
from deep_research_client.models import CacheConfig, ProviderConfig
from deep_research_client.processing.result_formatter import ResultFormatter
from deep_research_client.provider_params import ToxIndexParams, get_provider_params_class
from deep_research_client.providers.toxindex import (
    TOXINDEX_DEFAULT_BASE_URL,
    KilnDocument,
    KilnIndexStatus,
    KilnPassage,
    KilnPublicationMetadata,
    KilnSearchResponse,
    SageMessages,
    ToxIndexProvider,
    _crawler_lookup_sql,
    _crawler_row_to_metadata,
    _openweb_lookup_sql,
    _parse_ndjson,
    _sccs_lookup_sql,
    _sccs_row_to_metadata,
    _works_lookup_sql,
    _works_row_to_metadata,
    kiln_search_result,
    prepare_search_query,
    sage_result,
)

CONVERSATION_FILE = Path(__file__).parent / "input" / "toxindex_conversation.json"
SEARCH_FILE = Path(__file__).parent / "input" / "toxindex_search.json"
DISMECH_QUERY_FILE = Path(__file__).parent / "input" / "issue_30_markdown_query.md"
CONVERSATION_ID = "6c906ccf-a1e9-4dc7-820f-5d4626155e9f"


@pytest.fixture
def conversation() -> SageMessages:
    """The recorded Sage conversation, parsed as the provider parses the API's answer."""
    return SageMessages.model_validate(json.loads(CONVERSATION_FILE.read_text(encoding="utf-8")))


@pytest.fixture
def search_response() -> KilnSearchResponse:
    """The recorded /tools/document_search response, parsed as the provider parses the API's answer."""
    return KilnSearchResponse.model_validate(json.loads(SEARCH_FILE.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Query condensation for Kiln full-text search
# ---------------------------------------------------------------------------


def test_prepare_search_query_passes_concise_text_through():
    assert prepare_search_query("bisphenol A genotoxicity") == "bisphenol A genotoxicity"


def test_prepare_search_query_condenses_dismech_markdown_template():
    raw = DISMECH_QUERY_FILE.read_text(encoding="utf-8")
    condensed = prepare_search_query(raw)

    assert len(condensed) <= 160
    assert "Contact Dermatitis" in condensed
    assert "pathophysiology" in condensed.casefold()
    assert "MONDO ID" not in condensed
    assert "if available" not in condensed
    assert "Structure your response" not in condensed


def test_prepare_search_query_strips_yaml_frontmatter():
    prompt = "---\ntitle: Test\n---\n# Subject\n- **Chemical:** Bisphenol A\n\nAssess genotoxicity."
    condensed = prepare_search_query(prompt)

    assert "title:" not in condensed
    assert "Bisphenol A" in condensed
    assert "Assess genotoxicity." in condensed


def test_prepare_search_query_respects_char_limit_at_word_boundary():
    prompt = "bisphenol A genotoxicity endocrine disruption human exposure risk assessment"
    condensed = prepare_search_query(prompt, char_limit=35)

    assert len(condensed) <= 35
    assert condensed == "bisphenol A genotoxicity endocrine"


@pytest.mark.parametrize("empty", ["", "   \n\t  ", "---\na: 1\n---\n"])
def test_prepare_search_query_rejects_empty_input(empty):
    with pytest.raises(ValueError, match="empty after sanitization"):
        prepare_search_query(empty)


# ---------------------------------------------------------------------------
# Kiln document_search result formatting & frontmatter metadata
# ---------------------------------------------------------------------------


def test_kiln_search_result_formats_documents_citations_and_metadata(search_response):
    query = "bisphenol A genotoxicity"
    result = kiln_search_result(
        search_response,
        query=query,
        search_query=query,
        base_url=TOXINDEX_DEFAULT_BASE_URL,
    )

    assert result.provider == "toxindex"
    assert result.model == "document-search"
    assert result.query == query
    assert result.provider_instance_url == TOXINDEX_DEFAULT_BASE_URL
    assert result.answer_successful is True
    assert len(result.citations) == len(search_response.documents)
    assert result.run_metadata["search_query"] == query
    assert result.run_metadata["query_condensed"] is False
    assert result.run_metadata["document_count"] == len(search_response.documents)
    assert result.run_metadata["passage_count"] == sum(
        len(doc.passages) for doc in search_response.documents
    )
    assert sum(result.run_metadata["bricks_matched"].values()) == len(search_response.documents)

    first = search_response.documents[0]
    assert f"## 1. {first.name}" in result.markdown
    assert f"`{first.brick}`" in result.markdown
    assert f"[{first.brick}/{first.id}] {first.name}" in result.citations[0]
    assert f"/kiln/document/{first.brick}/{first.id}" in result.citations[0]


def test_kiln_search_result_populates_report_header_frontmatter(search_response):
    raw_query = DISMECH_QUERY_FILE.read_text(encoding="utf-8")
    condensed = prepare_search_query(raw_query)
    result = kiln_search_result(
        search_response,
        query=raw_query,
        search_query=condensed,
        base_url=TOXINDEX_DEFAULT_BASE_URL,
    )
    formatted = ResultFormatter().format_full_markdown(result)

    assert "provider: toxindex" in formatted
    assert "model: document-search" in formatted
    assert f"provider_instance_url: {TOXINDEX_DEFAULT_BASE_URL}" in formatted
    assert "query_condensed: true" in formatted
    assert "answer_status: successful" in formatted
    assert f"citation_count: {len(search_response.documents)}" in formatted
    assert f"**Search query used:** `{condensed}`" in result.markdown


def test_kiln_search_result_resolves_publication_ids_and_deduplicates_across_bricks(search_response):
    """Duplicate hits across lit-fulltext and lit-pmc merge by canonical publication ID."""
    pmc_doc = search_response.documents[1]
    duplicate_pmc = KilnDocument(
        brick="lit-pmc",
        id=pmc_doc.id,
        name=pmc_doc.name,
        media_type="text/xml; charset=utf-8",
        sha256=pmc_doc.sha256,
        passages=[pmc_doc.passages[0], KilnPassage(at=99, text="Extra unique passage")],
    )
    combined = KilnSearchResponse(documents=[*search_response.documents, duplicate_pmc])
    metadata_by_sha256 = {
        search_response.documents[0].sha256: KilnPublicationMetadata(
            title="Risks of Environmental Genotoxicants",
            first_author="Sabry Mohamed Attia",
            publication_year=2016,
            venue_name="InTech eBooks",
            doi="10.5772/62454",
            openalex="W2443146661",
        ),
        pmc_doc.sha256: KilnPublicationMetadata(
            title="Toxicity of bisphenol A (BPA) and its derivatives",
            first_author="Kamila Rybczynska-Tkaczyk",
            publication_year=2023,
            venue_name="Environmental Science and Pollution Research",
            doi="10.1007/s11356-023-27747-y",
            pmid=37213006,
            pmcid="PMC10293331",
            openalex="W4377220984",
        ),
    }

    result = kiln_search_result(
        combined,
        query="bisphenol A genotoxicity",
        search_query="bisphenol A genotoxicity",
        metadata_by_sha256=metadata_by_sha256,
    )

    assert result.run_metadata["raw_hit_count"] == 3
    assert result.run_metadata["document_count"] == 2
    assert result.run_metadata["duplicates_merged"] == 1
    assert len(result.citations) == 2

    # First source (previously opaque hash PDF) now displays title + DOI + OpenAlex.
    assert "## 1. Risks of Environmental Genotoxicants" in result.markdown
    assert "`DOI:10.5772/62454`" in result.markdown
    assert "`OpenAlex:W2443146661`" in result.markdown
    assert "DOI:10.5772/62454" in result.citations[0]
    assert "https://doi.org/10.5772/62454" in result.citations[0]

    # Second source merged both bricks and kept the extra unique passage.
    assert "## 2. Toxicity of bisphenol A (BPA) and its derivatives" in result.markdown
    assert "`PMID:37213006`" in result.markdown
    assert "`PMCID:PMC10293331`" in result.markdown
    assert "`lit-fulltext`, `lit-pmc`" in result.markdown
    assert "Extra unique passage" in result.markdown
    assert "PMID:37213006" in result.citations[1]


def test_kiln_search_result_formats_crawler_source_urls():
    doc = KilnDocument(
        brick="crawler-atsdr-case-studies",
        id="7237d33b",
        name="index.html",
        media_type="text/html",
        sha256="7237d33b92ea" + "0" * 52,
        passages=[KilnPassage(at=1, text="Lead toxicity in drinking water...")],
    )
    meta = KilnPublicationMetadata(
        venue_name="www.atsdr.cdc.gov",
        publication_year=2023,
        url="https://www.atsdr.cdc.gov/csem/lead/index.html",
    )
    result = kiln_search_result(
        KilnSearchResponse(documents=[doc]),
        query="lead drinking water",
        search_query="lead drinking water",
        metadata_by_sha256={doc.sha256: meta},
    )

    assert "**Source URL:** https://www.atsdr.cdc.gov/csem/lead/index.html" in result.markdown
    assert "**Source domain:** www.atsdr.cdc.gov" in result.markdown
    assert result.citations == [
        "index.html (www.atsdr.cdc.gov, 2023) — https://www.atsdr.cdc.gov/csem/lead/index.html"
    ]


def test_kiln_search_result_matches_uppercase_sha256():
    """Uppercase hex SHA-256 on KilnDocument still resolves against lowercase metadata keys."""
    sha_lower = "a" * 64
    doc = KilnDocument(
        brick="lit-openweb",
        id="aaaaaaaa",
        name="a.pdf",
        sha256=sha_lower.upper(),
        passages=[KilnPassage(at=0, text="Passage text")],
    )
    assert doc.sha256 == sha_lower

    meta = KilnPublicationMetadata(title="Resolved Paper", doi="10.1000/test")
    result = kiln_search_result(
        KilnSearchResponse(documents=[doc]),
        query="test",
        search_query="test",
        metadata_by_sha256={sha_lower.upper(): meta},
    )

    assert "## 1. Resolved Paper" in result.markdown
    assert "`DOI:10.1000/test`" in result.markdown


def test_sql_builders_accept_valid_ids_and_reject_unsafe_values():
    valid_sha = "b" * 64
    injected = "' OR 1=1 --"

    openweb_sql = _openweb_lookup_sql([valid_sha.upper(), injected])
    assert openweb_sql is not None
    assert f"'{valid_sha}'" in openweb_sql
    assert injected not in openweb_sql
    assert _openweb_lookup_sql([injected]) is None

    works_sql = _works_lookup_sql(["W2443146661", injected], ["PMC10293331", "PMC;DROP"])
    assert works_sql is not None
    assert "openalex IN ('W2443146661')" in works_sql
    assert "pmcid IN ('PMC10293331')" in works_sql
    assert "DROP" not in works_sql
    assert _works_lookup_sql([injected], [injected]) is None

    sccs_sql = _sccs_lookup_sql([valid_sha, injected])
    assert sccs_sql is not None
    assert f"'{valid_sha}'" in sccs_sql
    assert injected not in sccs_sql

    crawler_sql = _crawler_lookup_sql({
        "crawler-epa-drinking-water": [valid_sha, injected],
        "crawler-bad;DROP": [valid_sha],
        "not-a-crawler": [valid_sha],
    })
    assert crawler_sql is not None
    assert "FROM crawler_epa_drinking_water__documents" in crawler_sql
    assert "DROP" not in crawler_sql
    assert "not_a_crawler" not in crawler_sql
    assert _crawler_lookup_sql({"not-a-crawler": [valid_sha]}) is None


def test_row_mappers_and_ndjson_handle_malformed_and_non_string_fields():
    rows = _parse_ndjson('{"a": 1}\nnot-json\n{"a": 2}\n')
    assert rows == [{"a": 1}, {"a": 2}]

    works_meta = _works_row_to_metadata({
        "title": "Paper",
        "pmid": "",
        "publication_year": "2016a",
        "doi": "https://doi.org/10.1000/xyz",
        "is_retracted": "false",
    })
    assert works_meta is not None
    assert works_meta.pmid is None
    assert works_meta.publication_year is None
    assert works_meta.is_retracted is None
    assert works_meta.doi == "10.1000/xyz"
    assert works_meta.resolvable_url() == "https://doi.org/10.1000/xyz"

    str_pmid_meta = _works_row_to_metadata({"title": "Str PMID", "pmid": "37213006"})
    assert str_pmid_meta is not None
    assert str_pmid_meta.pmid == 37213006

    sccs_mapped = _sccs_row_to_metadata({
        "document_sha256": "C" * 64,
        "title": "SCCS Opinion",
        "publication_date": 2021,
        "opinion_url": "https://ec.europa.eu/opinion.pdf",
    })
    assert sccs_mapped is not None
    assert sccs_mapped[0] == "c" * 64
    assert sccs_mapped[1].publication_year == 2021

    crawler_mapped = _crawler_row_to_metadata({
        "document_sha256": "D" * 64,
        "url": "https://www.epa.gov/doc.pdf",
        "source_domain": "www.epa.gov",
        "source_timestamp": 2024,
    })
    assert crawler_mapped is not None
    assert crawler_mapped[0] == "d" * 64
    assert crawler_mapped[1].publication_year == 2024
    assert _crawler_row_to_metadata({"document_sha256": "d" * 64, "url": None}) is None


def test_kiln_search_result_marks_empty_matches_unsuccessful():
    empty = KilnSearchResponse(
        documents=[],
        index=KilnIndexStatus(building="lit-pmc", complete=False, note="rebuilding slice 2/5"),
    )
    result = kiln_search_result(empty, query="nonexistent xyz", search_query="nonexistent xyz")

    assert result.answer_successful is False
    assert result.citations == []
    assert result.run_metadata["document_count"] == 0
    assert result.run_metadata["index_incomplete"] is True
    assert result.run_metadata["index_note"] == "rebuilding slice 2/5"
    assert "No licensed ToxIndex Kiln documents matched" in result.markdown
    assert "rebuilding slice 2/5" in result.markdown


# ---------------------------------------------------------------------------
# Sage conversation retrieval (existing behavior preserved)
# ---------------------------------------------------------------------------


def test_the_question_and_answer_come_from_the_first_user_and_last_assistant_messages(conversation):
    result = sage_result(conversation, CONVERSATION_ID)

    assert result.query.startswith("What data is available on human exposure to carbamate")
    assert result.markdown.startswith("# Carbamate exposure (trimmed)")
    assert result.provider == "toxindex"
    assert result.model == "sage"


def test_each_cited_tag_resolves_to_its_tool_call_once_in_order_of_use(conversation):
    """tc-45957cb5 is cited twice and listed once; tc-deadbeef has no tool result."""
    result = sage_result(conversation, CONVERSATION_ID)

    assert result.citations == [
        '[tc-45957cb5] tox_chemical_identity {"identifier": "carbamate"} '
        "(tool call toolu_vrtx_01ERSWx7NP76TWGxsHeiLmkY)"
    ]
    assert result.run_metadata["unresolved_citations"] == ["tc-deadbeef"]


def test_run_metadata_counts_tool_calls_and_failures(conversation):
    result = sage_result(conversation, CONVERSATION_ID)

    assert result.run_metadata["tool_calls"] == 3
    assert result.run_metadata["tools_used"] == {
        "tox_chemical_identity": 1, "ask_user": 1, "kiln_query": 1,
    }
    assert result.run_metadata["failed_tool_calls"] == 1
    assert result.provider_config == {
        "conversation_id": CONVERSATION_ID,
        "retrieval_mode": "toxindex_conversation",
    }


def test_duration_spans_the_question_to_the_answer(conversation):
    result = sage_result(conversation, CONVERSATION_ID)

    assert result.duration_seconds == pytest.approx(402.231)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data.update(messages=[]), "has no messages"),
        (lambda data: data.update(running=True), "is still running"),
        (lambda data: data["messages"].pop(), "does not end on an answer"),
        (lambda data: data["messages"].pop(0), "has no question in it"),
    ],
    ids=["empty", "running", "ends-on-tool-result", "no-question"],
)
def test_a_conversation_without_a_finished_answer_is_refused(change, message):
    data = json.loads(CONVERSATION_FILE.read_text(encoding="utf-8"))
    change(data)

    with pytest.raises(ValueError, match=message):
        sage_result(SageMessages.model_validate(data), CONVERSATION_ID)


# ---------------------------------------------------------------------------
# Provider availability, params, model cards, client & CLI registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("api_key", "expected"), [(None, False), ("a-real-looking-key", True)])
def test_availability_tracks_api_key(api_key, expected):
    provider = ToxIndexProvider(ProviderConfig(name="toxindex", api_key=api_key))

    assert provider.is_available() is expected


@pytest.mark.asyncio
async def test_research_without_key_raises_not_configured():
    provider = ToxIndexProvider(ProviderConfig(name="toxindex"))

    with pytest.raises(ProviderNotConfiguredError, match="TOXINDEX_API_KEY"):
        await provider.research("bisphenol A genotoxicity")


@pytest.mark.asyncio
async def test_research_with_sage_model_raises_and_says_what_to_do_instead():
    provider = ToxIndexProvider(
        ProviderConfig(name="toxindex", api_key="k"),
        ToxIndexParams(model="sage"),
    )

    with pytest.raises(NotImplementedError, match="toxindex-conversation"):
        await provider.research("Is bisphenol A genotoxic?")


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, "https://platform.toxindex.com/v1"),
        ("http://localhost:8080/v1/", "http://localhost:8080/v1"),
    ],
)
def test_base_url_defaults_and_drops_a_trailing_slash(base_url, expected):
    provider = ToxIndexProvider(ProviderConfig(name="toxindex", base_url=base_url))

    assert provider.base_url == expected


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("document-search", "document-search"),
        ("document_search", "document-search"),
        ("kiln-search", "document-search"),
        ("search", "document-search"),
        ("toxindex", "document-search"),
        ("sage", "sage"),
        ("toxindex-sage", "sage"),
    ],
)
def test_model_aliases_resolve_correctly(alias, expected):
    provider = ToxIndexProvider(ProviderConfig(name="toxindex"), ToxIndexParams(model=alias))

    assert provider.model == expected


def test_params_parse_comma_separated_bricks():
    params = ToxIndexParams(bricks="lit-pmc, sccs-opinions")
    assert params.bricks == ["lit-pmc", "sccs-opinions"]


def test_params_and_model_cards_are_registered():
    assert get_provider_params_class("toxindex") is ToxIndexParams
    cards = get_provider_model_cards("toxindex")
    assert cards is not None
    assert cards.default_model == "document-search"
    assert "sage" in cards.models


@pytest.mark.asyncio
async def test_health_without_a_key_names_the_variable_and_makes_no_call():
    health = await ToxIndexProvider(ProviderConfig(name="toxindex")).check_health()

    assert health.configured is False
    assert health.reachable is False
    assert "TOXINDEX_API_KEY" in health.detail


def test_the_client_omits_toxindex_without_a_key(monkeypatch):
    monkeypatch.delenv("TOXINDEX_API_KEY", raising=False)
    client = DeepResearchClient(cache_config=CacheConfig(enabled=False))

    assert client.registry.get_provider("toxindex") is None
    assert "toxindex" not in client.get_available_providers()
    assert "TOXINDEX_API_KEY" in client.unregistered_reason("toxindex")


def test_the_client_registers_toxindex_when_key_is_set(monkeypatch):
    monkeypatch.setenv("TOXINDEX_API_KEY", "from-the-environment")
    monkeypatch.setenv("TOXINDEX_BASE_URL", "http://localhost:8080/v1")
    client = DeepResearchClient(cache_config=CacheConfig(enabled=False))

    provider = client.registry.get_provider("toxindex")
    assert provider is not None
    assert "toxindex" in client.get_available_providers()
    assert provider.config.api_key == "from-the-environment"
    assert provider.base_url == "http://localhost:8080/v1"


def test_toxindex_declares_credential_env_var_and_no_stub_reason():
    assert ToxIndexProvider.credential_env_var == "TOXINDEX_API_KEY"
    assert ToxIndexProvider.stub_reason is None
    assert "toxindex" in _settable_credential_hints()


def test_providers_lists_toxindex_key_hint_on_bare_machine(bare_machine):
    result = CliRunner().invoke(app, ["providers"])

    assert result.exit_code == 0
    assert "TOXINDEX_API_KEY" in result.output


def test_retrieval_without_a_key_fails_before_any_call(monkeypatch):
    monkeypatch.delenv("TOXINDEX_API_KEY", raising=False)

    result = CliRunner().invoke(app, ["toxindex-conversation", CONVERSATION_ID])

    assert result.exit_code == 1
    assert "TOXINDEX_API_KEY is required" in result.output


# ---------------------------------------------------------------------------
# Live integration tests
# ---------------------------------------------------------------------------


needs_key = pytest.mark.skipif(
    not os.getenv("TOXINDEX_API_KEY"), reason="TOXINDEX_API_KEY is not set"
)


def _live_provider(
    api_key: str | None = None,
    params: ToxIndexParams | None = None,
) -> ToxIndexProvider:
    """A provider pointed at the real API, with the environment's key by default."""
    return ToxIndexProvider(
        ProviderConfig(
            name="toxindex",
            api_key=api_key or os.environ["TOXINDEX_API_KEY"],
            base_url=os.getenv("TOXINDEX_BASE_URL"),
        ),
        params=params,
    )


@pytest.mark.integration
@needs_key
@pytest.mark.asyncio
async def test_live_health_accepts_the_key_and_reports_reachable():
    health = await _live_provider().check_health()

    assert health.configured is True
    assert health.reachable is True
    assert health.detail.startswith("key accepted (")


@pytest.mark.integration
@needs_key
@pytest.mark.asyncio
async def test_live_document_search_returns_documents_and_citations():
    result = await _live_provider(params=ToxIndexParams(limit=3)).research(
        "bisphenol A genotoxicity"
    )

    assert result.provider == "toxindex"
    assert result.model == "document-search"
    assert result.answer_successful is True
    assert result.provider_instance_url is not None
    assert len(result.citations) >= 1
    assert result.run_metadata["document_count"] >= 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_bad_key_is_an_auth_error():
    provider = ToxIndexProvider(ProviderConfig(name="toxindex", api_key="not-a-key"))

    with pytest.raises(ProviderAuthError, match="invalid api key"):
        await provider.fetch_conversation(CONVERSATION_ID)


@pytest.mark.integration
@needs_key
@pytest.mark.asyncio
async def test_live_unknown_conversation_is_refused():
    """The API answers an unknown id with an empty 200, so the parser must catch it."""
    with pytest.raises(ValueError, match="has no messages"):
        await _live_provider().retrieve_conversation("00000000-0000-0000-0000-000000000000")
