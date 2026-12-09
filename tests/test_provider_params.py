"""Tests for provider-specific parameters and harmonization."""

import pytest

from deep_research_client.provider_params import (
    BaseProviderParams,
    AstaParams,
    OpenAIParams,
    OpenScientistParams,
    PerplexityParams,
    FalconParams,
    create_provider_params,
)


def test_base_params_allowed_domains():
    """Test that BaseProviderParams includes allowed_domains."""
    params = BaseProviderParams(
        allowed_domains=["wikipedia.org", "github.com"])

    assert params.allowed_domains == ["wikipedia.org", "github.com"]


def test_base_params_allowed_domains_default():
    """Test that allowed_domains defaults to empty list."""
    params = BaseProviderParams()

    assert params.allowed_domains == []


def test_openai_params_allowed_domains():
    """Test that OpenAI params supports allowed_domains."""
    params = OpenAIParams(
        allowed_domains=["pubmed.ncbi.nlm.nih.gov", "clinicaltrials.gov"]
    )

    assert params.allowed_domains == [
        "pubmed.ncbi.nlm.nih.gov", "clinicaltrials.gov"]
    assert params.temperature == 0.1  # Default value


def test_perplexity_params_allowed_domains_sync():
    """Test that Perplexity syncs allowed_domains to search_domain_filter."""
    params = PerplexityParams(
        allowed_domains=["wikipedia.org", "github.com"]
    )

    # Both should be populated after validation
    assert params.allowed_domains == ["wikipedia.org", "github.com"]
    assert params.search_domain_filter == ["wikipedia.org", "github.com"]


def test_perplexity_params_search_domain_filter_only():
    """Test that Perplexity can use search_domain_filter alone."""
    params = PerplexityParams(
        search_domain_filter=["wikipedia.org", "-reddit.com"]
    )

    # search_domain_filter should be set, allowed_domains empty
    assert params.search_domain_filter == ["wikipedia.org", "-reddit.com"]
    assert params.allowed_domains == []


def test_perplexity_params_both_filters():
    """Test that search_domain_filter takes precedence when both are provided."""
    params = PerplexityParams(
        allowed_domains=["wikipedia.org"],
        search_domain_filter=["github.com", "-reddit.com"]
    )

    # search_domain_filter should be used as-is when explicitly provided
    assert params.search_domain_filter == ["github.com", "-reddit.com"]
    assert params.allowed_domains == ["wikipedia.org"]


def test_perplexity_params_denylist():
    """Test that Perplexity supports denylist with - prefix."""
    params = PerplexityParams(
        search_domain_filter=["-reddit.com", "-quora.com"]
    )

    assert params.search_domain_filter == ["-reddit.com", "-quora.com"]


def test_perplexity_params_mixed_allowdeny():
    """Test that Perplexity supports mixed allow/deny lists."""
    params = PerplexityParams(
        search_domain_filter=["github.com", "stackoverflow.com", "-reddit.com"]
    )

    assert len(params.search_domain_filter) == 3
    assert "github.com" in params.search_domain_filter
    assert "-reddit.com" in params.search_domain_filter


def test_create_provider_params_openai():
    """Test creating OpenAI params via factory function."""
    params = create_provider_params(
        "openai",
        model="o3-deep-research-2025-06-26",
        provider_params={"allowed_domains": ["wikipedia.org"]}
    )

    assert isinstance(params, OpenAIParams)
    assert params.model == "o3-deep-research-2025-06-26"
    assert params.allowed_domains == ["wikipedia.org"]


def test_create_provider_params_perplexity():
    """Test creating Perplexity params via factory function."""
    params = create_provider_params(
        "perplexity",
        provider_params={
            "allowed_domains": ["github.com"],
            "reasoning_effort": "high"
        }
    )

    assert isinstance(params, PerplexityParams)
    assert params.allowed_domains == ["github.com"]
    assert params.search_domain_filter == ["github.com"]  # Should be synced
    assert params.reasoning_effort == "high"


def test_create_provider_params_invalid():
    """Test that invalid parameters are rejected."""
    with pytest.raises(ValueError, match="Invalid parameters"):
        create_provider_params(
            "openai",
            provider_params={"invalid_param": "value"}
        )


def test_falcon_params_allowed_domains():
    """Test that Falcon params inherits allowed_domains (though not used by API)."""
    params = FalconParams(
        allowed_domains=["wikipedia.org"]
    )

    # Should be accepted even if Falcon doesn't support it yet
    assert params.allowed_domains == ["wikipedia.org"]


def test_asta_params_defaults():
    """Test Asta-specific parameter defaults."""
    params = AstaParams()

    assert params.query_char_limit == 500
    assert params.paper_limit == 50
    assert params.snippet_limit == 20
    assert params.snippet_paper_limit == 50
    assert params.restrict_snippets_to_papers is False
    assert params.paper_fields.startswith("title,abstract")


def test_create_provider_params_asta():
    """Test creating Asta params via the factory function."""
    params = create_provider_params(
        "asta",
        model="Asta Scientific Corpus Retrieval",
        provider_params={
            "query_char_limit": 750,
            "paper_limit": 4,
            "snippet_limit": 3,
            "publication_date_range": "2022:",
        }
    )

    assert isinstance(params, AstaParams)
    assert params.model == "Asta Scientific Corpus Retrieval"
    assert params.query_char_limit == 750
    assert params.paper_limit == 4
    assert params.snippet_limit == 3
    assert params.publication_date_range == "2022:"


def test_create_provider_params_openscientist():
    """Test creating OpenScientist params via the factory function."""
    params = create_provider_params(
        "openscientist",
        model="os",
        provider_params={
            "max_iterations": 7,
            "use_hypotheses": True,
            "investigation_mode": "coinvestigate",
            "poll_interval": 15,
            "timeout": 900,
            "save_artifacts": False,
            "artifact_max_bytes": 1024,
        }
    )

    assert isinstance(params, OpenScientistParams)
    assert params.model == "os"
    assert params.max_iterations == 7
    assert params.use_hypotheses is True
    assert params.investigation_mode == "coinvestigate"
    assert params.poll_interval == 15
    assert params.timeout == 900
    assert params.save_artifacts is False
    assert params.artifact_max_bytes == 1024


def test_allowed_domains_max_limit_documented():
    """Test that documentation mentions 20 domain limit."""
    # Check that the field description mentions the limit
    field_info = BaseProviderParams.model_fields["allowed_domains"]
    description = field_info.description or ""
    assert "20" in description or "max" in description.lower()


def test_perplexity_sync_preserves_denylist():
    """Test that syncing doesn't corrupt denylist entries."""
    # If only allowed_domains is provided (no deny entries)
    params = PerplexityParams(allowed_domains=["github.com"])

    # search_domain_filter should be pure allowlist
    assert all(not domain.startswith("-")
               for domain in params.search_domain_filter)


@pytest.mark.parametrize(
    ("provider", "field", "raw", "expected"),
    [
        ("mock", "allowed_domains", "pubmed.ncbi.nlm.nih.gov,orpha.net", ["pubmed.ncbi.nlm.nih.gov", "orpha.net"]),
        ("mock", "allowed_domains", '["orpha.net", "example.org"]', ["orpha.net", "example.org"]),
        ("mock", "allowed_domains", "", []),
        ("unsloth", "blocked_domains", "reddit.com, quora.com", ["reddit.com", "quora.com"]),
        ("claude_code", "allowed_tools", "WebSearch, WebFetch", ["WebSearch", "WebFetch"]),
        ("claude_code", "add_dirs", "/tmp/a, /tmp/b", ["/tmp/a", "/tmp/b"]),
        ("claude_code", "extra_args", '["--flag", "a,b"]', ["--flag", "a,b"]),
        ("antigravity", "add_dirs", "/tmp/x,/tmp/y", ["/tmp/x", "/tmp/y"]),
        ("antigravity", "extra_args", "--foo,--bar", ["--foo", "--bar"]),
        ("claude_managed", "allowed_hosts", "pubmed.ncbi.nlm.nih.gov,europepmc.org", ["pubmed.ncbi.nlm.nih.gov", "europepmc.org"]),
        ("openscientist", "artifact_include_globs", "*.png, *.csv", ["*.png", "*.csv"]),
        ("perplexity", "search_domain_filter", "github.com, -reddit.com", ["github.com", "-reddit.com"]),
        ("consensus", "study_types", "rct, meta-analysis", ["rct", "meta-analysis"]),
        ("tooluniverse", "tools", "tool_a, tool_b", ["tool_a", "tool_b"]),
        ("toxindex", "bricks", "lit-pmc, sccs-opinions", ["lit-pmc", "sccs-opinions"]),
    ],
)
def test_create_provider_params_coerces_string_values_for_list_fields(
    provider, field, raw, expected
):
    """CLI --param strings (comma-separated or JSON lists) validate for list fields (#136)."""
    params = create_provider_params(provider, provider_params={field: raw})
    assert getattr(params, field) == expected


def test_create_provider_params_rejects_malformed_json_list():
    with pytest.raises(ValueError, match="Invalid JSON list"):
        create_provider_params("mock", provider_params={"allowed_domains": '["unclosed'})


def test_direct_model_construction_coerces_list_fields():
    """Coercion lives on BaseProviderParams so direct construction works too."""
    from deep_research_client.provider_params import ClaudeCodeParams, MockParams, ToxIndexParams

    assert MockParams(allowed_domains="a.org, b.org").allowed_domains == ["a.org", "b.org"]
    assert ClaudeCodeParams(add_dirs="/a,/b").add_dirs == ["/a", "/b"]
    # Optional[List[str]] defaulting to None maps empty string back to None.
    assert ToxIndexParams(bricks="").bricks is None


@pytest.mark.parametrize(
    ("param_args", "expected"),
    [
        (
            ["--param", "allowed_domains=pubmed.ncbi.nlm.nih.gov,orpha.net"],
            ["pubmed.ncbi.nlm.nih.gov", "orpha.net"],
        ),
        (
            ["--param", 'allowed_domains=["orpha.net"]'],
            ["orpha.net"],
        ),
        (
            [
                "--param", "allowed_domains=pubmed.ncbi.nlm.nih.gov",
                "--param", "allowed_domains=orpha.net",
            ],
            ["pubmed.ncbi.nlm.nih.gov", "orpha.net"],
        ),
        (
            [
                "--param", "allowed_domains=a.org,b.org",
                "--param", "allowed_domains=c.org",
            ],
            ["a.org", "b.org", "c.org"],
        ),
    ],
    ids=["comma-separated", "json-list", "repeated-flag", "mixed-csv-and-repeated"],
)
def test_cli_research_param_accepts_list_typed_fields(tmp_path, param_args, expected):
    """End-to-end CLI --param sets allowed_domains via CSV, JSON, or repeated flags (#136)."""
    from typer.testing import CliRunner
    import yaml

    from deep_research_client.cli import app

    output = tmp_path / "report.md"
    result = CliRunner().invoke(
        app,
        [
            "research",
            "test",
            "--provider", "mock",
            "--no-cache",
            "--no-validate-references",
            "--output", str(output),
            *param_args,
        ],
        env={"ENABLE_MOCK_PROVIDER": "true"},
    )
    assert result.exit_code == 0, result.output
    frontmatter = yaml.safe_load(output.read_text(encoding="utf-8").split("---")[1])
    assert frontmatter["provider_config"]["parameters"]["allowed_domains"] == expected


def test_cli_research_param_rejects_malformed_json_and_keeps_scalar_last_wins(tmp_path):
    """Malformed JSON list fails cleanly at CLI; repeated scalar keeps last-wins."""
    from typer.testing import CliRunner
    import yaml

    from deep_research_client.cli import app

    bad = CliRunner().invoke(
        app,
        [
            "research", "test", "--provider", "mock", "--no-cache",
            "--param", 'allowed_domains=["unclosed',
        ],
        env={"ENABLE_MOCK_PROVIDER": "true"},
    )
    assert bad.exit_code == 1
    assert "Invalid JSON list" in bad.stderr

    output = tmp_path / "scalar.md"
    ok = CliRunner().invoke(
        app,
        [
            "research", "test", "--provider", "mock", "--no-cache",
            "--no-validate-references", "--output", str(output),
            "--param", "response_delay=0.2",
            "--param", "response_delay=0.0",
        ],
        env={"ENABLE_MOCK_PROVIDER": "true"},
    )
    assert ok.exit_code == 0, ok.output
    frontmatter = yaml.safe_load(output.read_text(encoding="utf-8").split("---")[1])
    assert frontmatter["provider_config"]["parameters"]["response_delay"] == 0.0


def test_cli_parse_empty_optional_list_preserves_none():
    """Single or repeated empty --param bricks= flows through BaseProviderParams and maps to None."""
    from deep_research_client.cli import _parse_cli_params

    for param_strs in (["bricks="], ["bricks=", "bricks="]):
        raw = _parse_cli_params(param_strs, provider_name="toxindex")
        params = create_provider_params("toxindex", provider_params=raw)
        assert params.bricks is None


def test_cli_and_python_api_agree_on_artifact_glob_fields():
    """ArtifactSelectionParams fields keep split_name_list semantics on CLI and Python API."""
    from deep_research_client.cli import _parse_cli_params
    from deep_research_client.provider_params import OpenScientistParams

    # Single flag: exact match with direct construction (deduplicates, no JSON parsing).
    for raw_val in (" a , , a ", '["a,b"]'):
        cli_dict = _parse_cli_params(
            [f"artifact_include_globs={raw_val}"],
            provider_name="openscientist",
        )
        cli_params = create_provider_params("openscientist", provider_params=cli_dict)
        py_params = OpenScientistParams(artifact_include_globs=raw_val)
        assert cli_params.artifact_include_globs == py_params.artifact_include_globs

    # Repeated flag: combines as comma-separated string and still deduplicates via split_name_list.
    repeated_dict = _parse_cli_params(
        ["artifact_include_globs= a ", "artifact_include_globs=a, b"],
        provider_name="openscientist",
    )
    repeated_params = create_provider_params("openscientist", provider_params=repeated_dict)
    assert repeated_params.artifact_include_globs == ["a", "b"]


def test_parse_cli_params_warns_on_repeated_scalar(caplog):
    """Repeated scalar --param logs a warning and keeps the last value."""
    import logging

    from deep_research_client.cli import _parse_cli_params

    with caplog.at_level(logging.WARNING, logger="deep_research_client"):
        parsed = _parse_cli_params(
            ["response_delay=0.2", "response_delay=0.0"],
            provider_name="mock",
        )
    assert parsed["response_delay"] == "0.0"
    assert any("response_delay" in rec.message and "more than once" in rec.message for rec in caplog.records)


def test_cache_key_normalizes_equivalent_list_param_spellings(tmp_path):
    """Equivalent list-param spellings produce identical cache keys."""
    from deep_research_client.cache import CacheManager
    from deep_research_client.client import DeepResearchClient
    from deep_research_client.models import CacheConfig

    cache = CacheManager(CacheConfig(enabled=True, directory=str(tmp_path)))

    def key_for(provider_name: str, provider_params: dict) -> str:
        effective = DeepResearchClient._get_cache_provider_params(provider_name, provider_params)
        return cache._get_cache_filename("q", provider_name, "m", effective)

    domain_keys = {
        key_for("mock", {"allowed_domains": "a.org,b.org"}),
        key_for("mock", {"allowed_domains": "a.org, b.org"}),
        key_for("mock", {"allowed_domains": ["a.org", "b.org"]}),
        key_for("mock", {"allowed_domains": '["a.org","b.org"]'}),
    }
    assert len(domain_keys) == 1

    artifact_keys = {
        key_for("openscientist", {"artifact_include_globs": " a , , a "}),
        key_for("openscientist", {"artifact_include_globs": ["a"]}),
    }
    assert len(artifact_keys) == 1
