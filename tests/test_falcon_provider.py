"""Tests for Falcon provider response handling."""

import asyncio
import base64
import pytest
from datetime import datetime
from pathlib import Path
from uuid import UUID

# Skip all tests in this module if edison_client is not installed
pytest.importorskip("edison_client")

import yaml

from deep_research_client.client import DeepResearchClient
from deep_research_client.processing import ResultFormatter
from deep_research_client.providers.falcon import EdisonTaskTimeoutError, FalconProvider
from deep_research_client.models import CacheConfig, ProviderConfig
from deep_research_client.provider_params import FalconParams


#: Edison task ids are UUIDs; its response models reject anything else.
TASK_ID = "44444444-4444-4444-4444-444444444444"


def create_mock_pqa_response(
    answer: str = "Test answer",
    formatted_answer: str = "Test formatted answer with references",
    has_successful_answer: bool | None = True
):
    """Create a mock PQATaskResponse for testing."""
    from edison_client.models.app import PQATaskResponse

    # Use model_construct to bypass validation for testing
    return PQATaskResponse.model_construct(
        status="completed",
        query="test query",
        user=None,
        created_at=datetime.now(),
        job_name="job-futurehouse-paperqa2-deep",
        public=False,
        shared_with=None,
        build_owner=None,
        environment_name=None,
        agent_name=None,
        task_id=None,
        answer=answer,
        formatted_answer=formatted_answer,
        answer_reasoning=None,
        has_successful_answer=has_successful_answer,
        total_cost=None,
        total_queries=None
    )


def create_verbose_response(environment_frame: dict):
    """Create a verbose Edison response for testing."""
    from edison_client.models.app import TaskResponseVerbose

    return TaskResponseVerbose.model_construct(
        status="completed",
        query="test query",
        user=None,
        created_at=datetime.now(),
        job_name="literature-20260216",
        share_status="private",
        permitted_accessors=None,
        build_owner=None,
        environment_name=None,
        agent_name=None,
        task_id=None,
        project_id=None,
        agent_state=None,
        environment_frame=environment_frame,
        metadata=None,
        deployment_config=None,
    )


def _lite_task(task_id: str, status: str):
    """Build the lite status response Edison returns while polling."""
    from edison_client.models.app import LiteTaskResponse

    return LiteTaskResponse(task_id=UUID(task_id), query="test query", status=status)


def test_extract_text_from_pqa_response():
    """Test extracting text content from PQATaskResponse."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    # Test with formatted_answer (preferred)
    response = [create_mock_pqa_response(
        answer="Plain answer",
        formatted_answer="Formatted answer with (smith2020study pages 1-5) citations"
    )]

    text = provider._extract_text_content(response)
    assert text == "Formatted answer with (smith2020study pages 1-5) citations"


def _answer_frame(answer: dict) -> dict:
    """Wrap an answer dict in the environment frame Edison returns."""
    return {"state": {"state": {"response": {"answer": answer}}}}


def test_the_echoed_prompt_is_not_repeated_in_the_output():
    """paper-qa restates the question atop formatted_answer; the report has it already.

    Issue #52: on a failed run the echo was ~200 lines of prompt around a
    one-paragraph answer, easy to skim past as if it were a report.
    """
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    response = [create_verbose_response(_answer_frame({
        "answer": "No contexts were retrieved.",
        "formatted_answer": (
            "Question: test query\n\nNo contexts were retrieved.\n\n"
            "References\n\n1. (smith2020 pages 1-2): Smith. A paper. 2020."
        ),
    }))]

    text = provider._extract_text_content(response)

    assert not text.startswith("Question:")
    assert "test query" not in text
    assert text.startswith("No contexts were retrieved.")
    assert "References" in text, "the references stay, for citation extraction"


def test_a_question_that_does_not_match_the_query_is_kept(caplog):
    """Only the exact echo goes: an unfamiliar format costs a duplicate, not the answer.

    It is logged, so a returning duplicate can be traced to a mismatch.
    """
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    formatted = "Question: something else\n\nThe answer."
    response = [create_verbose_response(_answer_frame({"formatted_answer": formatted}))]

    with caplog.at_level("DEBUG", logger="deep_research_client.providers.falcon"):
        assert provider._extract_text_content(response) == formatted

    assert "does not match the query" in caplog.text


@pytest.mark.parametrize(
    "answer,expected",
    [
        ({"formatted_answer": "A", "has_successful_answer": True}, True),
        ({"formatted_answer": "A", "has_successful_answer": False}, False),
        # The agent never completed: after a finished run, not an answer either.
        ({"formatted_answer": "A", "has_successful_answer": None}, False),
        # The key is missing: Edison said nothing, so neither do we.
        ({"formatted_answer": "A"}, None),
    ],
    ids=["sure", "unsure", "never-completed", "not-reported"],
)
def test_the_result_records_whether_edison_answered(answer, expected):
    """has_successful_answer is how a failed run like issue #52's shows up."""
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    response = [create_verbose_response(_answer_frame(answer))]

    result = provider._result_from_response(None, response, "test query")

    assert result.answer_successful is expected


@pytest.mark.parametrize(
    "flag,expected",
    [(True, True), (False, False), (None, None)],
    ids=["sure", "unsure", "unset-is-unknown"],
)
def test_a_non_verbose_response_passes_its_flag_through(flag, expected):
    """PQATaskResponse cannot tell a missing flag from None, so None stays unknown."""
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    response = [create_mock_pqa_response(has_successful_answer=flag)]

    result = provider._result_from_response(None, response, "test query")

    assert result.answer_successful is expected


def test_extract_text_from_verbose_response():
    """Verbose Edison responses should read formatted answers from the frame."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [
        create_verbose_response(
            {
                "state": {
                    "state": {
                        "response": {
                            "answer": {
                                "answer": "Plain answer",
                                "formatted_answer": "Formatted answer",
                            }
                        }
                    }
                }
            }
        )
    ]

    text = provider._extract_text_content(response)

    assert text == "Formatted answer"


def test_extract_text_fallback_to_answer():
    """Test fallback to answer field when formatted_answer is empty."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [create_mock_pqa_response(
        answer="Plain answer only",
        formatted_answer=""  # Empty formatted answer
    )]

    text = provider._extract_text_content(response)
    assert text == "Plain answer only"


def test_extract_text_raises_on_no_answer():
    """Test that extraction raises error when no answer is available."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [create_mock_pqa_response(
        answer="",
        formatted_answer="",
        has_successful_answer=False
    )]

    with pytest.raises(ValueError, match="PQATaskResponse has no answer"):
        provider._extract_text_content(response)


def test_extract_citations_from_paperqa_format():
    """Test extracting citations from PaperQA-style formatted answer."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [create_mock_pqa_response()]
    report_text = (
        "CRISPR is a gene editing tool (smith2020crispr pages 1-5). "
        "It was discovered in bacteria (jones2019discovery pages 10-15). "
        "Recent advances include (wang2021advances pages 3-7)."
    )

    citations = provider._extract_citations(response, report_text)

    assert len(citations) == 3
    assert "smith2020crispr pages 1-5" in citations
    assert "jones2019discovery pages 10-15" in citations
    assert "wang2021advances pages 3-7" in citations


def test_extract_citations_from_mixed_formats():
    """Test extracting citations from mixed citation formats."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [create_mock_pqa_response()]
    report_text = (
        "Gene editing (smith2020study pages 1-5) is important. "
        "See also [PMID:12345678] and [DOI:10.1234/test]. "
        "More info at https://example.com/paper."
    )

    citations = provider._extract_citations(response, report_text)

    # Should extract all citation types
    assert len(citations) >= 3
    assert any("smith2020study" in c for c in citations)
    assert any("PMID:12345678" in c for c in citations)
    assert any("https://example.com/paper" in c for c in citations)


def test_extract_citations_removes_duplicates():
    """Test that duplicate citations are removed."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [create_mock_pqa_response()]
    report_text = (
        "First mention (smith2020study pages 1-5). "
        "Second mention (smith2020study pages 1-5). "
        "Third mention (smith2020study pages 1-5)."
    )

    citations = provider._extract_citations(response, report_text)

    # Should only have one unique citation
    assert len(citations) == 1
    assert "smith2020study pages 1-5" in citations


def test_extract_no_citations():
    """Test handling text with no citations."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    response = [create_mock_pqa_response()]
    report_text = "This is plain text with no citations at all."

    citations = provider._extract_citations(response, report_text)

    assert citations == []


# Taken from a live Edison literature task (b715d80e-7b8e-4e34-902e-c62a55e64d8f,
# December 2026). Scanning this text once gave six "citations" for three papers:
# link text, a URL with and without its trailing comma, and only one of the
# three keys, since the others carry digits in their titles.
LIVE_EDISON_ANSWER = (
    "**CFAP410** (formerly **C21ORF2**) encodes a protein at the basal body of primary "
    "cilia. [Studies published in September and December 2024]"
    "(https://doi.org/10.1093/brain/awae331) found fewer, shorter cilia. "
    "(decker2025c21orf2mutationspoint pages 1-2, stadler2024thecterminusof pages 1-2, "
    "zelina2024alsassociatedc21orf2variant pages 1-2)\n\nReferences\n\n"
    "1. (decker2025c21orf2mutationspoint pages 1-2): Mathias De Decker. C21orf2 mutations "
    "point towards primary cilia dysfunction in amyotrophic lateral sclerosis. Brain, "
    "Dec 2024. URL: https://doi.org/10.1093/brain/awae331, doi:10.1093/brain/awae331.\n\n"
    "2. (stadler2024thecterminusof pages 1-2): Alexander Stadler. The c-terminus of "
    "cfap410 forms a tetrameric helical bundle. Open Biology, Sep 2024. "
    "URL: https://doi.org/10.1098/rsob.240128, doi:10.1098/rsob.240128.\n\n"
    "3. (zelina2024alsassociatedc21orf2variant pages 1-2): Pavol Zelina. Als-associated "
    "c21orf2 variant disrupts dna damage repair. Acta Neuropathologica Communications, "
    "Sep 2024. URL: https://doi.org/10.1186/s40478-024-01852-6, "
    "doi:10.1186/s40478-024-01852-6."
)
LIVE_EDISON_REFERENCES = LIVE_EDISON_ANSWER.split("References\n\n", 1)[1]


def test_citations_come_from_edisons_reference_list():
    """A verbose answer's reference list gives one citation per cited paper."""
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    response = [create_verbose_response(_answer_frame({
        "formatted_answer": LIVE_EDISON_ANSWER,
        "references": LIVE_EDISON_REFERENCES,
    }))]

    citations = provider._extract_citations(response, LIVE_EDISON_ANSWER)

    assert len(citations) == 3
    assert citations[0].startswith("(decker2025c21orf2mutationspoint pages 1-2): Mathias De Decker.")
    assert "doi:10.1098/rsob.240128" in citations[1]
    assert citations[2].endswith("doi:10.1186/s40478-024-01852-6.")


@pytest.mark.parametrize("references", [None, "", "\n\n"])
def test_citations_fall_back_to_the_text_without_a_reference_list(references):
    """With no usable reference list the report text is scanned instead."""
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    response = [create_verbose_response(_answer_frame({
        "formatted_answer": "Cilia (smith2020study pages 1-5).",
        "references": references,
    }))]

    assert provider._extract_citations(response, "Cilia (smith2020study pages 1-5).") == [
        "smith2020study pages 1-5"
    ]


def test_scanning_a_live_answer_finds_each_citation_once():
    """Grouped keys, keys with digits, link text and trailing commas, as Edison writes them."""
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))

    citations = provider._extract_citations([create_mock_pqa_response()], LIVE_EDISON_ANSWER)

    assert citations == [
        "decker2025c21orf2mutationspoint pages 1-2",
        "stadler2024thecterminusof pages 1-2",
        "zelina2024alsassociatedc21orf2variant pages 1-2",
        "https://doi.org/10.1093/brain/awae331",
        "https://doi.org/10.1098/rsob.240128",
        "https://doi.org/10.1186/s40478-024-01852-6",
    ]


def test_extract_output_data_from_environment_frame():
    """Output data entries should be found in the final Edison frame."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    environment_frame = {
        "state": {
            "info": {
                "output_data": [
                    {"entry_id": "data_entry:11111111-1111-1111-1111-111111111111"}
                ]
            }
        }
    }

    output_data = provider._extract_output_data(environment_frame)

    assert output_data == [
        {"entry_id": "data_entry:11111111-1111-1111-1111-111111111111"}
    ]


def test_extract_output_data_from_complex_nested_environment_frame():
    """Output data entries should be found in non-standard nested frame shapes."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    environment_frame = {
        "state": {"info": {"not_output_data": []}},
        "supplemental_data": [
            {"nested": {"output_data": [{"entry_id": "22222222-2222-2222-2222-222222222222"}]}},
            {"output_data": ["not-a-dict", {"data_storage_id": "33333333-3333-3333-3333-333333333333"}]},
        ],
    }

    output_data = provider._extract_output_data(environment_frame)

    assert output_data == [
        {"entry_id": "22222222-2222-2222-2222-222222222222"},
        {"data_storage_id": "33333333-3333-3333-3333-333333333333"},
    ]


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (
            {"entry_id": "data_entry:11111111-1111-1111-1111-111111111111"},
            UUID("11111111-1111-1111-1111-111111111111"),
        ),
        (
            {"data_storage_id": "22222222-2222-2222-2222-222222222222"},
            UUID("22222222-2222-2222-2222-222222222222"),
        ),
        (
            {"id": UUID("33333333-3333-3333-3333-333333333333")},
            UUID("33333333-3333-3333-3333-333333333333"),
        ),
        ({}, None),
        # A short alias, which edison-client 0.16 accepts but 0.11 cannot
        # fetch, is skipped rather than raised (issue #88).
        ({"entry_id": "data_entry:my-alias"}, None),
        ({"id": "not-a-uuid"}, None),
    ],
)
def test_get_data_storage_id_accepts_supported_id_shapes(item, expected):
    """Edison output entries can identify storage records with several keys."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    assert provider._get_data_storage_id(item) == expected


def test_extract_answer_artifacts_from_verbose_response():
    """Edison Literature answer artifacts should become durable artifacts."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    response = create_verbose_response(
        {
            "state": {
                "state": {
                    "response": {
                        "answer": {
                            "formatted_answer": "Formatted answer",
                            "artifacts": {"artifact-00": "| A | B |\n| - | - |"},
                        }
                    }
                }
            }
        }
    )

    artifacts = provider._extract_answer_artifacts(response)

    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.filename == "artifact-00.md"
    assert artifact.media_type == "text/markdown"
    assert artifact.source == "edison_answer_artifacts"


def test_extract_message_image_artifacts_from_verbose_response():
    """Verbose Edison message history images should become durable artifacts."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    image_payload = base64.b64encode(b"png-bytes").decode("ascii")
    response = create_verbose_response(
        {
            "state": {
                "state": {
                    "response": {
                        "answer": {
                            "formatted_answer": "Formatted answer",
                        }
                    }
                }
            }
        }
    )
    response = response.model_copy(
        update={
            "agent_state": [
                {
                    "state": {
                        "transition": {
                            "agent_state": {
                                "messages": [
                                    {
                                        "content": [
                                            {
                                                "type": "image_url",
                                                "image_url": {
                                                    "url": f"data:image/png;base64,{image_payload}",
                                                },
                                            }
                                        ]
                                    }
                                ]
                            }
                        }
                    }
                }
            ]
        }
    )

    artifacts = provider._extract_message_image_artifacts(response, used_filenames=set())

    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.filename == "image-1.png"
    assert artifact.media_type == "image/png"
    assert artifact.source == "edison_message_content"
    assert base64.b64decode(artifact.content_base64) == b"png-bytes"


def test_extract_message_image_artifacts_deduplicates_data_urls():
    """Repeated verbose Edison image URLs should only produce one artifact."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    image_payload = base64.b64encode(b"png-bytes").decode("ascii")
    response = create_verbose_response({"state": {}})
    response = response.model_copy(
        update={
            "agent_state": [
                {
                    "messages": [
                        {
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_payload}",
                                    },
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_payload}",
                                    },
                                },
                            ]
                        }
                    ]
                }
            ]
        }
    )

    artifacts = provider._extract_message_image_artifacts(response, used_filenames=set())

    assert [artifact.filename for artifact in artifacts] == ["image-1.png"]


def test_extract_message_image_artifacts_keeps_one_image_per_message():
    """A single Edison image-retrieval message should produce one representative image."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    first_payload = base64.b64encode(b"first-png").decode("ascii")
    second_payload = base64.b64encode(b"second-png").decode("ascii")
    response = create_verbose_response({"state": {}})
    response = response.model_copy(
        update={
            "agent_state": [
                {
                    "messages": [
                        {
                            "content": [
                                {"type": "text", "text": "Retrieved 2 image(s) from paper."},
                                {"type": "text", "text": "## Context ID: pqac-1\n\nTable 2 crop."},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{first_payload}",
                                    },
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{second_payload}",
                                    },
                                },
                            ]
                        }
                    ]
                }
            ]
        }
    )

    artifacts = provider._extract_message_image_artifacts(response, used_filenames=set())

    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.filename == "image-1.png"
    assert artifact.description == "## Context ID: pqac-1 Table 2 crop."
    assert base64.b64decode(artifact.content_base64) == b"first-png"


def test_extract_message_image_artifacts_honors_configured_limit():
    """Embedded Edison image recovery should stop at the configured maximum."""
    provider = FalconProvider(
        ProviderConfig(name="falcon", api_key="test-key"),
        FalconParams(max_embedded_images=1),
    )
    first_payload = base64.b64encode(b"first-png").decode("ascii")
    second_payload = base64.b64encode(b"second-png").decode("ascii")
    response = create_verbose_response({"state": {}})
    response = response.model_copy(
        update={
            "agent_state": [
                {
                    "messages": [
                        {
                            "content": [
                                {"type": "text", "text": "First image group"},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{first_payload}",
                                    },
                                },
                            ]
                        },
                        {
                            "content": [
                                {"type": "text", "text": "Second image group"},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{second_payload}",
                                    },
                                },
                            ]
                        },
                    ]
                }
            ]
        }
    )

    artifacts = provider._extract_message_image_artifacts(response, used_filenames=set())

    assert len(artifacts) == 1
    assert artifacts[0].description == "First image group"


def test_artifact_filename_handles_collisions_and_path_traversal():
    """Provider artifact filenames should be basename-only and unique."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    used_filenames: set[str] = set()

    first_name = provider._artifact_filename("../../../etc/passwd", used_filenames)
    assert ".." not in first_name
    assert "/" not in first_name
    assert "\\" not in first_name
    assert provider._artifact_filename(first_name, used_filenames) == f"{first_name}-2"
    assert provider._artifact_filename(r"..\..\evil.png", used_filenames) == "_evil.png"
    assert provider._artifact_filename("", used_filenames) == "artifact"


def test_artifacts_from_raw_fetch_response():
    """Raw Edison storage content should become a durable research artifact."""
    from edison_client.models.data_storage_methods import RawFetchResponse

    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    storage_id = UUID("11111111-1111-1111-1111-111111111111")

    artifacts = provider._artifacts_from_fetch_response(
        RawFetchResponse(
            filename=Path("figure.svg"),
            content="<svg></svg>",
            entry_id=storage_id,
            entry_name="Figure 1",
        ),
        source_item={"name": "Figure 1"},
        storage_id=storage_id,
        used_filenames=set(),
    )

    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.filename == "figure.svg"
    assert artifact.media_type == "image/svg+xml"
    assert artifact.is_image is True
    assert artifact.description == "Figure 1"
    assert artifact.data_storage_id == str(storage_id)


def test_artifacts_from_path_fetch_response(tmp_path):
    """Downloaded Edison files should become artifacts."""
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    storage_id = UUID("11111111-1111-1111-1111-111111111111")
    image_path = tmp_path / "plot.png"
    image_path.write_bytes(b"png bytes")

    artifacts = provider._artifacts_from_fetch_response(
        image_path,
        source_item={"description": "Generated plot"},
        storage_id=storage_id,
        used_filenames=set(),
    )

    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.filename == "plot.png"
    assert artifact.media_type == "image/png"
    assert artifact.description == "Generated plot"
    assert artifact.data_storage_id == str(storage_id)


def test_artifacts_from_list_fetch_response_handles_collisions(tmp_path):
    """Multiple downloaded paths with same names should all be preserved."""
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first_plot = first_dir / "plot.png"
    second_plot = second_dir / "plot.png"
    first_plot.write_bytes(b"first")
    second_plot.write_bytes(b"second")
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    artifacts = provider._artifacts_from_fetch_response(
        [first_plot, second_plot],
        source_item={},
        storage_id=UUID("11111111-1111-1111-1111-111111111111"),
        used_filenames=set(),
    )

    assert [artifact.filename for artifact in artifacts] == ["plot.png", "plot-2.png"]


def test_artifacts_from_directory_fetch_response(tmp_path):
    """Directory downloads should recursively produce one artifact per file."""
    output_dir = tmp_path / "downloaded"
    nested_dir = output_dir / "nested"
    nested_dir.mkdir(parents=True)
    (output_dir / "summary.md").write_text("# Summary", encoding="utf-8")
    (nested_dir / "figure.svg").write_text("<svg></svg>", encoding="utf-8")
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)

    artifacts = provider._artifacts_from_fetch_response(
        output_dir,
        source_item={"name": "Directory output"},
        storage_id=UUID("11111111-1111-1111-1111-111111111111"),
        used_filenames=set(),
    )

    assert [artifact.filename for artifact in artifacts] == ["nested_figure.svg", "summary.md"]
    assert [artifact.media_type for artifact in artifacts] == ["image/svg+xml", "text/markdown"]


def test_extract_artifacts_combines_answer_and_output_data_artifacts(tmp_path):
    """Full extraction should include direct answer artifacts and fetched output_data."""

    class FakeEdisonClient:
        def __init__(self, fetched_path: Path):
            self.fetched_path = fetched_path
            self.fetch_calls: list[UUID] = []

        def fetch_data_from_storage(self, data_storage_id: UUID):
            self.fetch_calls.append(data_storage_id)
            return self.fetched_path

    fetched_path = tmp_path / "artifact-00.md"
    fetched_path.write_text("Fetched artifact", encoding="utf-8")
    storage_id = UUID("11111111-1111-1111-1111-111111111111")
    response = [
        create_verbose_response(
            {
                "state": {
                    "info": {
                        "output_data": [
                            {"entry_id": f"data_entry:{storage_id}"},
                            {"entry_id": f"data_entry:{storage_id}"},
                        ]
                    },
                    "state": {
                        "response": {
                            "answer": {
                                "formatted_answer": "Formatted answer",
                                "artifacts": {"artifact-00": "Answer artifact"},
                            }
                        }
                    },
                }
            }
        )
    ]
    config = ProviderConfig(name="falcon", api_key="test-key")
    provider = FalconProvider(config)
    client = FakeEdisonClient(fetched_path)

    artifacts = provider._extract_artifacts(client, response)

    assert [artifact.filename for artifact in artifacts] == [
        "artifact-00.md",
        "artifact-00-2.md",
    ]
    assert client.fetch_calls == [storage_id]


def test_research_and_trajectory_return_same_artifacts(monkeypatch):
    """New Edison research should preserve the same artifacts as trajectory rehydration."""

    image_payload_one = base64.b64encode(b"first-png").decode("ascii")
    image_payload_two = base64.b64encode(b"second-png").decode("ascii")
    verbose_response = create_verbose_response(
        {
            "state": {
                "state": {
                    "response": {
                        "answer": {
                            "formatted_answer": "Formatted answer with [PMID:12345678]",
                            "artifacts": {"artifact-00": "| A | B |\n| - | - |"},
                        }
                    }
                }
            }
        }
    ).model_copy(
        update={
            "query": "Original Edison query",
            "agent_state": [
                {
                    "messages": [
                        {
                            "content": [
                                {"type": "text", "text": "Retrieved 2 image(s) from paper."},
                                {"type": "text", "text": "## Context ID: pqac-1\n\nTable 2 crop."},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_payload_one}",
                                    },
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_payload_two}",
                                    },
                                },
                            ]
                        }
                    ]
                }
            ],
        }
    )

    class FakeEdisonClient:
        def __init__(self, api_key: str):
            self.api_key = api_key
            self.created_tasks: list[dict] = []
            self.get_task_calls: list[tuple[str, bool]] = []

        def create_task(self, task_data: dict) -> str:
            self.created_tasks.append(task_data)
            return TASK_ID

        def get_task(self, task_id: str, verbose: bool = False, lite: bool = False):
            if lite:
                return _lite_task(task_id, "success")
            self.get_task_calls.append((task_id, verbose))
            return verbose_response

        def close(self) -> None:
            """Match the real client, which the provider closes after use."""
            self.closed = True

    created_clients: list[FakeEdisonClient] = []

    def fake_client_factory(api_key: str):
        client = FakeEdisonClient(api_key)
        created_clients.append(client)
        return client

    # The provider imports the SDK where it uses it, so patch it at its source.
    monkeypatch.setattr("edison_client.EdisonClient", fake_client_factory)

    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    research_result = asyncio.run(provider.research("fresh query"))
    trajectory_result = provider.retrieve_trajectory("trajectory-123")

    def artifact_signature(result):
        return [
            (artifact.filename, artifact.media_type, artifact.source, artifact.description)
            for artifact in result.artifacts
        ]

    assert research_result.markdown == trajectory_result.markdown
    assert research_result.citations == trajectory_result.citations
    assert artifact_signature(research_result) == artifact_signature(trajectory_result)
    assert [artifact.filename for artifact in research_result.artifacts] == [
        "artifact-00.md",
        "image-1.png",
    ]
    assert len(created_clients[0].created_tasks) == 1
    assert created_clients[0].get_task_calls == [(TASK_ID, True)]
    assert created_clients[1].get_task_calls == [("trajectory-123", True)]

    # Issue #50: both paths record Edison's task UUID as the provider-neutral
    # job id and keep it under the legacy trajectory_id key. A fresh run used
    # to record neither.
    assert research_result.provider_job_id == TASK_ID
    assert research_result.provider_config["trajectory_id"] == TASK_ID
    assert trajectory_result.provider_job_id == "trajectory-123"
    assert trajectory_result.provider_config["trajectory_id"] == "trajectory-123"
    assert trajectory_result.provider_config["retrieval_mode"] == "edison_trajectory"
    # Edison exposes no public job URL, so these stay unset rather than guessed.
    assert research_result.provider_job_url is None
    assert research_result.provider_instance_url is None


def test_trajectory_id_survives_the_client_and_reaches_frontmatter(monkeypatch):
    """Issue #50 / PR #120 review: the client must not clobber trajectory_id.

    ``DeepResearchClient.research`` rewrites ``provider_config`` after the
    provider returns. It used to replace it outright, dropping the
    ``trajectory_id`` the fresh-run path records, so a normal
    ``research --provider falcon`` run never wrote it to the frontmatter even
    though ``provider_job_id`` survived. This goes through the full client
    path, which the provider-level tests above do not.
    """
    verbose_response = create_verbose_response(
        _answer_frame({"formatted_answer": "An answer with [PMID:12345678]"})
    )

    class FakeEdisonClient:
        def __init__(self, api_key: str):
            self.api_key = api_key

        def create_task(self, task_data: dict) -> str:
            return TASK_ID

        def get_task(self, task_id: str, verbose: bool = False, lite: bool = False):
            if lite:
                return _lite_task(task_id, "success")
            return verbose_response

        def close(self) -> None:
            pass

    monkeypatch.setattr("edison_client.EdisonClient", FakeEdisonClient)

    client = DeepResearchClient(
        cache_config=CacheConfig(enabled=False),
        provider_configs={"falcon": ProviderConfig(name="falcon", api_key="test-key")},
    )
    result = client.research("What does hadA do?", provider="falcon")

    # The neutral field already survived (it is a dedicated model field); the
    # regression was trajectory_id, overwritten with the config keys.
    assert result.provider_job_id == TASK_ID
    assert result.provider_config["trajectory_id"] == TASK_ID
    # The authoritative config keys still win where they belong.
    assert "max_retries" in result.provider_config

    frontmatter = yaml.safe_load(
        ResultFormatter().format_full_markdown(result).split("---", 2)[1]
    )
    assert frontmatter["provider_job_id"] == TASK_ID
    assert frontmatter["trajectory_id"] == TASK_ID


def test_extract_artifacts_continues_past_a_non_uuid_storage_id(tmp_path):
    """One unreadable storage id must not cost the other artifacts (issue #88)."""

    class FakeEdisonClient:
        def __init__(self, fetched_path: Path):
            self.fetched_path = fetched_path
            self.fetch_calls: list[UUID] = []

        def fetch_data_from_storage(self, data_storage_id: UUID):
            self.fetch_calls.append(data_storage_id)
            return self.fetched_path

    fetched_path = tmp_path / "artifact-00.md"
    fetched_path.write_text("Fetched artifact", encoding="utf-8")
    storage_id = UUID("11111111-1111-1111-1111-111111111111")
    response = [
        create_verbose_response(
            {
                "state": {
                    "info": {
                        "output_data": [
                            {"entry_id": "data_entry:my-alias"},
                            {"entry_id": f"data_entry:{storage_id}"},
                        ]
                    },
                    "state": {"response": {"answer": {"formatted_answer": "Formatted answer"}}},
                }
            }
        )
    ]
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))
    client = FakeEdisonClient(fetched_path)

    artifacts = provider._extract_artifacts(client, response)

    assert [artifact.filename for artifact in artifacts] == ["artifact-00.md"]
    assert client.fetch_calls == [storage_id]


class _UnfinishedTaskClient:
    """An Edison client whose submitted task never leaves ``in progress``.

    ``on_poll`` lets a test end the wait some other way, by raising from the
    status check the way a Ctrl-C or a dropped connection would.
    """

    def __init__(self, on_poll=None, cancel_error: Exception | None = None):
        self.on_poll = on_poll
        self.cancel_error = cancel_error
        self.cancelled: list[str] = []
        self.closed = False

    def create_task(self, task_data: dict) -> str:
        return TASK_ID

    def get_task(self, task_id: str, verbose: bool = False, lite: bool = False):
        if self.on_poll is not None:
            self.on_poll()
        return _lite_task(task_id, "in progress")

    def cancel_task(self, task_id: str) -> bool:
        self.cancelled.append(task_id)
        if self.cancel_error is not None:
            raise self.cancel_error
        return True

    def close(self) -> None:
        self.closed = True


def _raise(exc: BaseException):
    """Return a callable that raises ``exc``."""
    def _do():
        raise exc
    return _do


@pytest.mark.parametrize(
    ("on_poll", "expected"),
    [
        (None, EdisonTaskTimeoutError),
        (_raise(KeyboardInterrupt()), KeyboardInterrupt),
    ],
)
def test_research_cancels_the_task_when_we_stop_waiting(monkeypatch, on_poll, expected):
    """Our timeout or an interrupt cancels the Edison job."""
    client = _UnfinishedTaskClient(on_poll=on_poll)
    monkeypatch.setattr("edison_client.EdisonClient", lambda api_key: client)
    monkeypatch.setattr(
        "deep_research_client.providers.falcon.TASK_POLL_INTERVAL_SECONDS", 0.01
    )
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key", timeout=1))

    with pytest.raises(expected):
        asyncio.run(provider.research("what causes scurvy"))

    assert client.cancelled == [TASK_ID]
    assert client.closed


def test_research_cancels_the_task_when_the_caller_cancels(monkeypatch):
    """Cancelling the coroutine, as ``asyncio.wait_for`` does, cancels the job."""
    client = _UnfinishedTaskClient()
    monkeypatch.setattr("edison_client.EdisonClient", lambda api_key: client)
    monkeypatch.setattr(
        "deep_research_client.providers.falcon.TASK_POLL_INTERVAL_SECONDS", 0.01
    )
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))

    async def _run_and_cancel():
        task = asyncio.ensure_future(provider.research("what causes scurvy"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel())

    assert client.cancelled == [TASK_ID]
    assert client.closed


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("connection dropped"),
        # A socket timeout is a TimeoutError too, but it is not our deadline.
        TimeoutError("timed out"),
    ],
)
def test_research_leaves_the_task_running_when_a_status_check_fails(monkeypatch, caplog, error):
    """Losing contact is not giving up: the job may still finish and be collected."""
    client = _UnfinishedTaskClient(on_poll=_raise(error))
    monkeypatch.setattr("edison_client.EdisonClient", lambda api_key: client)
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key"))

    with pytest.raises(type(error)):
        asyncio.run(provider.research("what causes scurvy"))

    assert client.cancelled == []
    assert client.closed
    assert f"edison-trajectory {TASK_ID}" in caplog.text


def test_a_failed_cancel_does_not_hide_why_the_wait_ended(monkeypatch):
    """The timeout reaches the caller even when Edison refuses the cancel."""
    client = _UnfinishedTaskClient(cancel_error=RuntimeError("cancel refused"))
    monkeypatch.setattr("edison_client.EdisonClient", lambda api_key: client)
    monkeypatch.setattr(
        "deep_research_client.providers.falcon.TASK_POLL_INTERVAL_SECONDS", 0.01
    )
    provider = FalconProvider(ProviderConfig(name="falcon", api_key="test-key", timeout=1))

    with pytest.raises(EdisonTaskTimeoutError, match=TASK_ID):
        asyncio.run(provider.research("what causes scurvy"))

    assert client.cancelled == [TASK_ID]


@pytest.mark.integration
def test_cancel_task_stops_a_live_edison_task():
    """Submit a real literature task, then cancel it once Edison is running it.

    Edison only cancels a task that is in progress, not one still queued, so
    this waits for the job to start before cancelling. Costs one short run.
    """
    import os
    import time

    from edison_client import EdisonClient, JobNames
    from edison_client.models.rest import ExecutionStatus

    api_key = os.environ.get("EDISON_API_KEY")
    if not api_key:
        pytest.skip("EDISON_API_KEY not set")

    provider = FalconProvider(ProviderConfig(name="falcon", api_key=api_key))
    client = EdisonClient(api_key=api_key)
    try:
        task_id = client.create_task(
            {"name": JobNames.LITERATURE, "query": "What causes scurvy?"}
        )
        deadline = time.monotonic() + 300
        status = client.get_task(task_id, lite=True).status
        while status == ExecutionStatus.QUEUED.value and time.monotonic() < deadline:
            time.sleep(5)
            status = client.get_task(task_id, lite=True).status
        # A task still queued cannot be cancelled and will run and bill
        # unwatched, so name it for the Edison dashboard.
        assert status == ExecutionStatus.IN_PROGRESS.value, (
            f"Edison task {task_id} never started ({status}); stop it from the dashboard"
        )

        provider._cancel_task(client, task_id)

        assert client.get_task(task_id, lite=True).status == ExecutionStatus.CANCELLED.value
    finally:
        client.close()
