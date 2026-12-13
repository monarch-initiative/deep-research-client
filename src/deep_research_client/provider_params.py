"""Provider-specific parameter models using Pydantic for validation."""

import json
import types
from typing import Any, ClassVar, Dict, List, Literal, Optional, Type, Union, get_args, get_origin
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

from .artifact_selection import DEFAULT_MAX_BYTES, split_name_list
from .toolsets.tooluniverse import ToolUniverseMixin, ToolUniverseSelection


def _is_list_annotation(annotation: Any) -> bool:
    """Return True if a field type annotation accepts ``list`` (including ``Optional[list[...]]``).

    Checks only ``list`` (not ``tuple``, ``Sequence``, or ``set``).

    >>> _is_list_annotation(list[str])
    True
    >>> _is_list_annotation(Optional[List[str]])
    True
    >>> _is_list_annotation(Optional[str])
    False
    """
    origin = get_origin(annotation)
    if origin is list:
        return True
    if origin is Union or origin is types.UnionType:
        return any(_is_list_annotation(arg) for arg in get_args(annotation))
    return False


def parse_list_param(value: str) -> list[Any]:
    """Parse a CLI/string value for a list-typed provider parameter.

    Accepts either a JSON list (useful when an item itself contains a comma) or
    a comma-separated string with surrounding whitespace stripped from each item.

    >>> parse_list_param("pubmed.ncbi.nlm.nih.gov, orpha.net")
    ['pubmed.ncbi.nlm.nih.gov', 'orpha.net']
    >>> parse_list_param('["orpha.net", "a,b"]')
    ['orpha.net', 'a,b']
    >>> parse_list_param("")
    []
    """
    stripped = value.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON list: {value!r} ({exc.msg})") from exc
        if not isinstance(parsed, list):
            raise ValueError(f"Expected a JSON list, got {type(parsed).__name__}: {value!r}")
        return parsed
    return [part.strip() for part in stripped.split(",") if part.strip()]


def _has_before_field_validator(cls: type[BaseModel], field_name: str) -> bool:
    """Return True if ``cls`` defines a ``mode='before'`` field validator for ``field_name``."""
    return any(
        dec.info.mode == "before"
        and (field_name in dec.info.fields or "*" in dec.info.fields)
        for dec in cls.__pydantic_decorators__.field_validators.values()
    )


def _compute_coercible_list_fields(cls: type[BaseModel]) -> frozenset[str]:
    """Return field names on ``cls`` eligible for default string-to-list coercion."""
    return frozenset(
        field_name
        for field_name, field_info in cls.model_fields.items()
        if _is_list_annotation(field_info.annotation)
        and not _has_before_field_validator(cls, field_name)
    )


class BaseProviderParams(BaseModel):
    """Base provider parameters that all providers can accept."""

    _coercible_list_fields: ClassVar[frozenset[str]] = frozenset()

    model: Optional[str] = Field(
        default=None, description="Model to use for this provider")
    system_prompt: Optional[str] = Field(
        default=None,
        description="Custom system prompt to override the default research prompt"
    )
    allowed_domains: List[str] = Field(
        default_factory=list,
        description=(
            "Harmonized parameter: Filter web search to specific domains (max 20). "
            "Only include results from these domains. "
            "Example: ['wikipedia.org', 'github.com']. "
            "Use domain names without protocols (http/https)."
        )
    )

    model_config = ConfigDict(
        extra="forbid",  # Reject unknown fields
        validate_assignment=True  # Validate on assignment
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        cls._coercible_list_fields = _compute_coercible_list_fields(cls)

    @model_validator(mode="before")
    @classmethod
    def _coerce_list_fields(cls, data: Any) -> Any:
        """Coerce string values for list-typed fields before Pydantic validation (#136)."""
        if not isinstance(data, dict):
            return data
        updated: Optional[dict[str, Any]] = None
        for field_name, value in data.items():
            if not isinstance(value, str) or field_name not in cls._coercible_list_fields:
                continue
            field_info = cls.model_fields[field_name]
            if updated is None:
                updated = dict(data)
            parsed = parse_list_param(value)
            # Preserve None for Optional[List[...]] fields whose default is None.
            updated[field_name] = None if not parsed and field_info.default is None else parsed
        return updated if updated is not None else data


# __pydantic_init_subclass__ only runs for subclasses, so initialize the base class explicitly.
BaseProviderParams._coercible_list_fields = _compute_coercible_list_fields(BaseProviderParams)


class PerplexityParams(BaseProviderParams):
    """Parameters specific to Perplexity AI provider.

    Note: Both `allowed_domains` (harmonized) and `search_domain_filter` (Perplexity-specific)
    are supported. If `allowed_domains` is provided and `search_domain_filter` is empty,
    `allowed_domains` will be used. The Perplexity-specific `search_domain_filter` supports
    both allowlist and denylist (prefix with '-' to exclude).
    """

    reasoning_effort: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Reasoning effort level for Perplexity"
    )
    search_recency_filter: Optional[str] = Field(
        default=None,
        description="Filter sources by recency (e.g., 'month', 'week', 'year')"
    )
    search_domain_filter: List[str] = Field(
        default_factory=list,
        description=(
            "Provider-specific alias: Filter search results by domains or URLs. "
            "Supports allowlist (include) and denylist (exclude) modes. "
            "Maximum 20 domains/URLs per request.\n"
            "Examples:\n"
            "  Allowlist: ['wikipedia.org', 'github.com'] - only these domains\n"
            "  Denylist: ['-reddit.com', '-quora.com'] - exclude these domains\n"
            "  Mixed: ['github.com', 'stackoverflow.com', '-reddit.com']\n"
            "Can use domain names (e.g., 'wikipedia.org') or specific URLs.\n"
            "Use simple domain names without protocols (http/https).\n"
            "Note: You can also use the harmonized `allowed_domains` parameter instead."
        )
    )
    return_citations: bool = Field(
        default=True,
        description="Whether to return structured citations"
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Temperature for response generation"
    )

    @model_validator(mode='after')
    def sync_domain_filters(self):
        """Sync allowed_domains with search_domain_filter.

        If allowed_domains is provided but search_domain_filter is empty,
        use allowed_domains as search_domain_filter.
        """
        if self.allowed_domains and not self.search_domain_filter:
            self.search_domain_filter = self.allowed_domains
        return self


class OpenAIParams(BaseProviderParams):
    """Parameters specific to OpenAI provider.

    Supports the harmonized `allowed_domains` parameter (inherited from BaseProviderParams)
    to filter web search results to specific domains (max 20).
    """

    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Temperature for response generation"
    )
    max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description="Maximum tokens in response"
    )
    top_p: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Top-p sampling parameter"
    )


class FalconParams(BaseProviderParams):
    """Parameters specific to Falcon provider."""

    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Temperature for response generation"
    )
    max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description="Maximum tokens in response"
    )
    max_embedded_images: int = Field(
        default=8,
        ge=0,
        le=100,
        description=(
            "Maximum number of embedded Edison image artifacts to preserve from "
            "verbose message history. Set to 0 to disable recovery of embedded images."
        )
    )


class AstaParams(BaseProviderParams):
    """Parameters specific to the Asta provider."""

    query_char_limit: int = Field(
        default=500,
        ge=50,
        le=5000,
        description=(
            "Maximum number of characters to send to Asta after Markdown sanitization. "
            "Longer queries are truncated near a word boundary."
        )
    )

    paper_limit: int = Field(
        default=50,
        ge=1,
        le=50,
        description="Maximum number of papers to retrieve from Asta relevance search"
    )
    snippet_limit: int = Field(
        default=20,
        ge=1,
        le=20,
        description="Maximum number of evidence snippets to retrieve from Asta"
    )
    snippet_paper_limit: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Maximum number of retrieved paper IDs to constrain snippet search"
    )
    restrict_snippets_to_papers: bool = Field(
        default=False,
        description=(
            "When true, restrict snippet search to the initially retrieved papers. "
            "Leave false to search the broader corpus and avoid excluding snippet-only sources."
        )
    )
    paper_fields: str = Field(
        default=(
            "title,abstract,authors,year,url,venue,journal,tldr,publicationDate,"
            "citationCount,influentialCitationCount,externalIds"
        ),
        description="Comma-separated Asta paper fields to request"
    )
    publication_date_range: str = Field(
        default="",
        description="Optional Asta publication date filter in <start>:<end> format"
    )
    venues: str = Field(
        default="",
        description="Optional comma-separated venue filter for Asta searches"
    )
    inserted_before: str = Field(
        default="",
        description="Optional snippet cutoff for papers inserted before YYYY[-MM[-DD]]"
    )


class ConsensusParams(BaseProviderParams):
    """Parameters specific to Consensus provider."""

    year_min: Optional[int] = Field(
        default=None,
        description="Minimum publication year for papers"
    )
    year_max: Optional[int] = Field(
        default=None,
        description="Maximum publication year for papers"
    )
    study_types: List[str] = Field(
        default_factory=list,
        description="Filter by study types (e.g., 'RCT', 'Systematic Review')"
    )
    sample_size_min: Optional[int] = Field(
        default=None,
        gt=0,
        description="Minimum sample size for studies"
    )


#: Papers an Elicit report searches and extracts from by default. Elicit's own
#: defaults (50 and 10) left every report in the dismech trial citing exactly 10
#: papers; its schema allows up to 1000 and 80.
ELICIT_DEFAULT_SEARCH_PAPERS = 500
ELICIT_DEFAULT_EXTRACT_PAPERS = 40


class ElicitParams(BaseProviderParams):
    """Parameters for the Elicit provider.

    The model picks the Elicit endpoint: the default ``report`` runs an
    asynchronous research report (``POST /sessions/reports``, then polling);
    ``search`` makes one synchronous paper search (``POST /search/papers``) and
    lists the papers. Report parameters are ignored by search and vice versa.

    >>> ElicitParams().max_search_papers
    500
    >>> ElicitParams(max_extract_papers=81)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    pydantic_core._pydantic_core.ValidationError: 1 validation error for ElicitParams
    max_extract_papers
      Input should be less than or equal to 80 ...
    >>> ElicitParams(model="search", type_tags="RCT, Systematic Review").type_tags
    ['RCT', 'Systematic Review']
    """

    max_search_papers: int = Field(
        default=ELICIT_DEFAULT_SEARCH_PAPERS,
        ge=1,
        le=1000,
        description=(
            "Report mode: papers the report gathers in its search stage "
            f"(Elicit allows 1-1000; Elicit's own default is 50, ours {ELICIT_DEFAULT_SEARCH_PAPERS})"
        ),
    )
    max_extract_papers: int = Field(
        default=ELICIT_DEFAULT_EXTRACT_PAPERS,
        ge=1,
        le=80,
        description=(
            "Report mode: papers the report reads in full, extracts from and cites "
            f"(Elicit allows 1-80; Elicit's own default is 10, ours {ELICIT_DEFAULT_EXTRACT_PAPERS})"
        ),
    )
    map_pubmed_ids: bool = Field(
        default=True,
        description=(
            "Look up PMIDs and PMCIDs for cited DOIs (NCBI ID converter, then Europe PMC), "
            "so citations lead with a PMID"
        ),
    )
    poll_interval: int = Field(
        default=30,
        ge=10,
        le=300,
        description="Report mode: seconds between status checks (Elicit asks for 30-60)",
    )
    session_id: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
        description=(
            "Report mode: collect an existing report session (a UUID) instead of starting one, "
            "e.g. after a run timed out or was paused for quota"
        ),
    )
    max_results: int = Field(
        default=20,
        ge=1,
        le=10000,
        description="Search mode: papers to return (plan caps apply: Pro 300, Scale 500)",
    )
    corpus: Literal["elicit", "pubmed"] = Field(
        default="elicit",
        description="Search mode: corpus to search",
    )
    search_mode: Literal["semantic", "keyword"] = Field(
        default="semantic",
        description="Search mode: semantic search, or keyword syntax (Lucene for elicit, PubMed for pubmed)",
    )
    min_year: Optional[int] = Field(
        default=None, description="Search mode: earliest publication year"
    )
    max_year: Optional[int] = Field(
        default=None, description="Search mode: latest publication year"
    )
    type_tags: List[
        Literal["Review", "Meta-Analysis", "Systematic Review", "RCT", "Longitudinal"]
    ] = Field(
        default_factory=list,
        description="Search mode: keep only papers with these study types",
    )

    @model_validator(mode="after")
    def _filters_need_semantic_search(self) -> "ElicitParams":
        """Refuse filters with keyword search, which Elicit rejects with a 400.

        >>> ElicitParams(search_mode="keyword", min_year=2020)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        pydantic_core._pydantic_core.ValidationError: 1 validation error for ElicitParams
          Value error, min_year, max_year and type_tags need search_mode=semantic: ...
        """
        has_filters = self.min_year is not None or self.max_year is not None or self.type_tags
        if self.search_mode == "keyword" and has_filters:
            raise ValueError(
                "min_year, max_year and type_tags need search_mode=semantic: "
                "Elicit does not take filters with keyword search"
            )
        return self


class MockParams(BaseProviderParams):
    """Parameters specific to Mock provider for testing."""

    response_delay: float = Field(
        default=0.1,
        ge=0.0,
        le=10.0,
        description="Artificial delay in seconds to simulate API call"
    )
    response_length: Literal["short", "medium", "long"] = Field(
        default="medium",
        description="Length of mock response"
    )
    include_error: bool = Field(
        default=False,
        description="Whether to simulate an error response"
    )
    error_type: Optional[
        Literal["auth", "billing", "quota", "rate_limit", "transient", "not_configured", "timeout"]
    ] = Field(
        default=None,
        description=(
            "Simulate a specific typed provider failure instead of a generic "
            "error. Lets provider fallback be exercised without a real outage: "
            "auth/billing/quota/not_configured mean this provider cannot do the "
            "work, while rate_limit/transient mean wait and retry the same one, "
            "and timeout means the run exceeded its deadline (a TimeoutError)."
        ),
    )
    custom_response: Optional[str] = Field(
        default=None,
        description="Custom response text instead of default"
    )
    unsuccessful_answer: bool = Field(
        default=False,
        description=(
            "Return a response the provider marks as not an answer, the way "
            "falcon does when retrieval finds nothing. Lets the unsuccessful-"
            "answer handling (warning, frontmatter, no caching, exit code) be "
            "exercised without a real failed run. Replaces the whole response, "
            "so custom_response and answer_policy have no effect while it is set."
        ),
    )
    answer_policy: Literal["none", "first", "last", "echo"] = Field(
        default="none",
        description=(
            "How to respond to a multiple-choice prompt, for exercising the "
            "evaluation harness without paying a provider. The mock cannot know "
            "which option is correct, so it answers by position - and because "
            "option order is deterministic for a given task, the score such an "
            "arm should get is computable in advance and can be asserted "
            "exactly. 'none' answers nothing (the default, and what a report "
            "provider does); 'first' always picks option A; 'last' always picks "
            "the final option, which is the abstention when one is offered; "
            "'echo' restates every option before answering A, reproducing the "
            "habit real research tools have of quoting the question back."
        ),
    )


class ArtifactSelectionParams(BaseProviderParams):
    """Artifact-bundle knobs shared by providers that return a file bundle.

    A provider that downloads a bundle of files (an OpenScientist artifacts
    ZIP, for example) has to decide which members are artifacts worth keeping
    and which are agent scaffolding. Subclass this instead of
    :class:`BaseProviderParams` to get that decision under caller control;
    :class:`~.artifact_selection.ArtifactSelectionPolicy.from_params` reads
    these fields and documents the precedence between them.

    The defaults keep the curated set: figures, small structured data, and
    rendered reports. Runtime records — logs, agent transcripts, captured
    stdout/stderr — are dropped unless asked for, because they are large and
    usually uninteresting. They are provenance for some consumers, which is
    what ``artifact_keep_runtime`` is for.

    List fields accept a comma-separated string, so they are reachable through
    a CLI ``--param key=value`` pair:
    ``--param 'artifact_include_globs=provenance/*.json,figures/*'`` (quoted,
    so the shell does not expand the ``*`` against the working directory
    first)
    """

    save_artifacts: bool = Field(
        default=True,
        description=(
            "Download and preserve useful provider artifacts such as figures, "
            "small structured data files, and rendered reports."
        )
    )
    artifact_max_bytes: int = Field(
        default=DEFAULT_MAX_BYTES,
        ge=1,
        le=50 * 1024 * 1024,
        description=(
            "Maximum uncompressed bytes to preserve for a single artifact file. "
            "Applies to every artifact, including ones matched by "
            "artifact_include_globs."
        )
    )
    artifact_keep_runtime: bool = Field(
        default=False,
        description=(
            "Keep runtime records normally treated as noise: logs, agent "
            "transcripts, and captured stdout/stderr. Also extends the "
            "extension allowlist with .log, .txt, .jsonl, and .ndjson."
        )
    )
    artifact_extra_extensions: List[str] = Field(
        default_factory=list,
        description=(
            "Additional file extensions to preserve, with or without a leading "
            "dot (e.g. '.yaml,txt'). Extends the built-in allowlist rather than "
            "replacing it."
        )
    )
    artifact_include_globs: List[str] = Field(
        default_factory=list,
        description=(
            "fnmatch patterns, matched against the lowercased bundle-relative "
            "path, that are preserved regardless of the default filters. '*' "
            "crosses directory separators, so '*.json' matches nested files. "
            "The size limit still applies. A comma separates patterns, so one "
            "cannot contain a comma: pass a list for 'data[a,b]/*'."
        )
    )
    artifact_exclude_globs: List[str] = Field(
        default_factory=list,
        description=(
            "fnmatch patterns that are always dropped. Takes precedence over "
            "artifact_include_globs and over every default. A comma separates "
            "patterns, so one cannot contain a comma: pass a list instead."
        )
    )

    @field_validator(
        "artifact_extra_extensions",
        "artifact_include_globs",
        "artifact_exclude_globs",
        mode="before",
    )
    @classmethod
    def split_comma_separated(cls, value: Any) -> Any:
        """Accept a comma-separated string for list-valued artifact fields.

        CLI ``--param`` pairs arrive as strings, so without this the artifact
        knobs would be unreachable from the command line.

        Delegates to :func:`~.artifact_selection.split_name_list`, which
        ``ArtifactSelectionPolicy.from_params`` also uses, so the two doors
        into the same settings cannot come to read a string differently.

        Args:
            value: Raw field value, possibly a comma-separated string.

        Returns:
            A list of trimmed entries when given a string; the value unchanged
            otherwise, so pydantic still reports genuinely bad input.
        """
        if isinstance(value, str):
            return list(split_name_list(value))
        return value


class OpenScientistParams(ArtifactSelectionParams):
    """Parameters specific to OpenScientist research provider.

    OpenScientist runs iterative hypothesis-driven research jobs that
    take 10-60+ minutes to complete. The provider submits a job, polls
    for completion, and downloads the final report.

    Artifact selection is inherited from :class:`ArtifactSelectionParams`.
    OpenScientist writes its agent transcripts to
    ``provenance/iter<N>_transcript.json`` and
    ``provenance/report_transcript.json``; ``artifact_keep_runtime=True``
    preserves them.
    """

    max_iterations: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum research iterations per job (API enforces 1-20)"
    )
    use_hypotheses: bool = Field(
        default=False,
        description="Enable hypothesis tracking tools during research"
    )
    investigation_mode: str = Field(
        default="autonomous",
        description="Investigation mode: 'autonomous' (fully automated) or 'coinvestigate' (interactive)"
    )
    poll_interval: int = Field(
        default=30,
        ge=5,
        le=300,
        description="Seconds between status poll requests"
    )
    timeout: int = Field(
        default=3600,
        ge=60,
        le=7200,
        description="Maximum seconds to wait for job completion"
    )


class DeeperMedParams(BaseProviderParams):
    """Parameters specific to the DeepER-Med provider stub.

    There are no provider-specific parameters yet. The upstream system
    (arXiv:2604.15456) is not publicly callable, so its tunable surface is
    unknown; only the inherited base fields are accepted. Fields will be added
    here once an API is published.
    """


class RssAgentParams(BaseProviderParams):
    """Parameters specific to the RSS Agent (rss_agent_claude) provider.

    Tuning fields left as None keep the pipeline's own defaults; each maps to
    the ``run_pipeline.sh`` environment variable of the same name in upper case.
    """

    repo_dir: Optional[str] = Field(
        default=None,
        description="Path to the rss_agent_claude checkout (defaults to RSS_AGENT_DIR)"
    )
    python_bin: Optional[str] = Field(
        default=None,
        description=(
            "Python interpreter with rss_agent_claude's requirements installed "
            "(defaults to RSS_AGENT_PYTHON, then 'python')"
        )
    )
    ranking_prompt_file: Optional[str] = Field(
        default=None,
        description=(
            "Claude scoring prompt to use instead of the one generated from the "
            "query, e.g. the checkout's config/ranking_prompt.txt"
        )
    )
    workdir_base: Optional[str] = Field(
        default=None,
        description="Directory to create the per-run workspace in (defaults to the system temp dir)"
    )
    min_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Minimum final score for an article to appear in the digest"
    )
    top_picks_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Score at or above which an article is a Top Pick"
    )
    max_age_days: Optional[int] = Field(
        default=None, ge=1,
        description="Only consider articles published within this many days"
    )
    max_llm: Optional[int] = Field(
        default=None, ge=1,
        description="Maximum number of articles sent to Claude for scoring"
    )
    semantic_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Minimum embedding similarity to the interest profile"
    )
    crossref_days_back: Optional[int] = Field(
        default=None, ge=1,
        description="How many days back the Crossref queries look"
    )
    skip_crossref: bool = Field(default=False, description="Skip Crossref keyword search")
    skip_biorxiv: bool = Field(default=False, description="Skip bioRxiv preprints")
    skip_nature: bool = Field(default=False, description="Skip Nature-family journal queries")
    skip_asm: bool = Field(default=False, description="Skip ASM journal queries")


class ToxIndexParams(BaseProviderParams):
    """Parameters specific to the ToxIndex provider.

    Default mode (``document-search``) runs full-text search over licensed Kiln
    reference and regulatory document bricks (``POST /v1/tools/document_search``).
    """

    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of matching documents to return from ToxIndex Kiln search",
    )
    bricks: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional list of Kiln brick slugs to restrict search to (e.g. "
            "['lit-pmc', 'sccs-opinions']). Omit to search every licensed brick."
        ),
    )
    query_char_limit: int = Field(
        default=160,
        ge=20,
        le=500,
        description=(
            "Maximum number of characters sent to ToxIndex full-text search after "
            "condensing Markdown or long research prompts near a word boundary."
        ),
    )


class CyberianParams(ToolUniverseMixin, BaseProviderParams):
    """Parameters specific to Cyberian agent-based research provider.

    Cyberian uses AI agents to perform iterative research workflows,
    unlike API-based providers.
    """

    workflow_file: Optional[str] = Field(
        default=None,
        description="Path to cyberian workflow YAML file (defaults to deep-research.yaml)"
    )
    agent_type: Optional[str] = Field(
        default="claude",
        description="Type of agent to use (claude, aider, cursor, goose, codex)"
    )
    port: Optional[int] = Field(
        default=3284,
        description="Port for agentapi server"
    )
    skip_permissions: bool = Field(
        default=True,
        description="Skip permission checks when starting agents"
    )
    manage_server: bool = Field(
        default=True,
        description=(
            "Start/stop the agentapi server from deep-research-client. "
            "Set false to use an already-running server (e.g., with custom flags)."
        )
    )
    sources: Optional[str] = Field(
        default=None,
        description="Source guidance for the research workflow"
    )
    workdir_base: Optional[str] = Field(
        default=None,
        description=(
            "Base directory for cyberian working dirs. "
            "When set, workspaces are created under this path instead of system temp."
        )
    )
    max_iterations: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Maximum iterations for looping tasks (e.g., iterate subtask). "
            "Useful for testing or limiting long-running workflows. "
            "NOTE: Requires cyberian >= 0.3.0 to take effect."
        )
    )

    @model_validator(mode="after")
    def validate_tooluniverse_host(self) -> "CyberianParams":
        """Require a fresh managed Claude workspace for MCP configuration."""
        if self.tooluniverse and (self.effective_agent_type.lower() != "claude" or not self.manage_server):
            raise ValueError("Cyberian ToolUniverse requires agent_type='claude' and manage_server=true")
        return self

    @property
    def effective_agent_type(self) -> str:
        """Resolve an explicit None from the declared agent_type default."""
        agent_type = self.agent_type or type(self).model_fields["agent_type"].default
        if not isinstance(agent_type, str) or not agent_type:
            raise ValueError("Cyberian requires a non-empty agent_type")
        return agent_type


class ClaudeCodeParams(ToolUniverseMixin, BaseProviderParams):
    """Parameters specific to the Claude Code research provider.

    Claude Code is invoked as a local command-line tool (the ``claude`` binary)
    rather than via an HTTP API. The provider shells out to it in
    non-interactive "print" mode and lets Claude Code use its own agentic tools
    (web search, file reading, etc.) to perform the research.
    """

    claude_executable: str = Field(
        default="claude",
        description="Path or name of the Claude Code executable to invoke"
    )
    skip_permissions: bool = Field(
        default=False,
        description=(
            "Pass --dangerously-skip-permissions, which bypasses ALL permission "
            "checks and lets the agent use every tool (file edits, shell, etc.). "
            "SECURITY: this overrides allowed_tools entirely, so the allowlist no "
            "longer restricts anything. Defaults to False so the read-only "
            "allowed_tools allowlist governs tool access. Enable only in trusted, "
            "sandboxed environments where running arbitrary tools on an "
            "agent-driven (possibly untrusted) query is acceptable."
        )
    )
    allowed_tools: List[str] = Field(
        default_factory=lambda: ["WebSearch", "WebFetch"],
        description=(
            "Allowlist of Claude Code tool names passed via --allowedTools. In "
            "non-interactive mode, tools not on this list are auto-denied (without "
            "blocking), so this is the primary tool-authority control. Defaults to "
            "a read-only research set (WebSearch, WebFetch) so the out-of-the-box "
            "behavior cannot mutate the filesystem or run shell commands even on an "
            "untrusted query. Widen it for tasks that need more, or set it empty "
            "AND skip_permissions=True to allow all tools. Has no effect when "
            "skip_permissions is True."
        )
    )
    permission_mode: Optional[str] = Field(
        default=None,
        description=(
            "Optional Claude Code --permission-mode value (e.g. 'plan', "
            "'acceptEdits'). Ignored when skip_permissions is true."
        )
    )
    add_dirs: List[str] = Field(
        default_factory=list,
        description="Additional directories to grant Claude Code tool access to (--add-dir)"
    )
    working_dir: Optional[str] = Field(
        default=None,
        description=(
            "Working directory in which to run the claude process. When unset, "
            "the run uses a fresh empty temporary directory (removed afterwards) "
            "so it does not pick up agent-instruction files (CLAUDE.md, AGENTS.md) "
            "from the caller's directory. Set to '.' to run in the current "
            "directory, or to a path to grant the agent workspace access."
        )
    )
    timeout: int = Field(
        default=1800,
        ge=1,
        description=(
            "Maximum seconds to wait for the claude run before killing it. "
            "Overridden by ProviderConfig.timeout when that is set."
        )
    )
    min_report_chars: int = Field(
        default=200,
        ge=0,
        description=(
            "Minimum plausible length, in characters, of the returned report. A "
            "shorter result raises rather than writing a well-formed file with no "
            "research in it, which is otherwise a silent and expensive no-op. Set "
            "to 0 to disable the check when short answers are expected."
        )
    )
    extra_args: List[str] = Field(
        default_factory=list,
        description=(
            "Extra command-line arguments appended verbatim to the claude invocation. "
            "Escape hatch for flags not otherwise modeled (e.g. ['--max-turns', '20'])."
        )
    )


class ClaudeManagedParams(ArtifactSelectionParams):
    """Parameters for the Claude Managed Agents provider.

    The provider runs a coordinator agent that plans, fans sub-questions out to
    retriever agents in a workflow run, and writes the report from the evidence
    they save, with an outcome rubric that a separate grader checks after each
    turn. ``model`` is the coordinator's model: a Claude model ID or one of the
    card aliases (``opus``, ``sonnet``). ``retriever_model`` is the retrievers'.
    Artifact selection is inherited from :class:`ArtifactSelectionParams`, with
    one provider default: no session file is returned as an artifact unless
    named by ``artifact_include_globs``. The coordinator's ``PLAN.md`` stays in
    the session, and the retrievers' evidence files (around 200 a run) are
    read for the evidence check and the citation list but not saved
    (``*.md`` saves all of them).

    >>> params = ClaudeManagedParams(max_cost_usd=2.5)
    >>> (params.retriever_model, params.max_iterations, params.max_cost_usd)
    ('claude-haiku-5-5', 5, 2.5)
    """

    retriever_model: str = Field(
        default="claude-haiku-5-5",
        min_length=1,
        description=(
            "Model for the retriever agents, which read sources and save their text. "
            "Most of a run's tokens are theirs, so a small model keeps it cheap"
        )
    )
    writer_model: str = Field(
        default="claude-sonnet-5-5",
        min_length=1,
        description=(
            "Model for the section writers, each of which writes one report section "
            "from the findings cards for it, so no single context holds every source"
        )
    )
    task_file: Optional[str] = Field(
        default=None,
        description=(
            "Jinja template for the task sent to the coordinator, with a query "
            "variable (defaults to the bundled managed-task.md)"
        )
    )
    rubric_file: Optional[str] = Field(
        default=None,
        description=(
            "Markdown rubric the grader scores the outputs against (defaults to the "
            "bundled managed-rubric.md)"
        )
    )
    max_iterations: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Most grader revision cycles before the session stops (API limit 20)"
    )
    max_cost_usd: Optional[float] = Field(
        default=20.0,
        gt=0,
        description=(
            "Hard ceiling on the session's list cost in USD. The session stops at "
            "the cap and whatever it has written is returned, marked unsuccessful. "
            "None removes the cap."
        )
    )
    allowed_hosts: List[str] = Field(
        default_factory=list,
        description=(
            "Hosts the sandbox, web search and web fetch may reach. Empty means "
            "unrestricted networking, which research usually needs; listing hosts "
            "switches the environment to limited networking."
        )
    )
    max_repair_rounds: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "How many times DRC sends a failed evidence check (a quotation not in its "
            "cited evidence, or a cited identifier with no evidence file) back into the "
            "session for the coordinator to fix. A report still failing after these "
            "rounds is marked unsuccessful. 0 marks it unsuccessful without a repair"
        )
    )
    poll_interval: float = Field(
        default=15.0,
        ge=1.0,
        description="Seconds between session status checks"
    )
    timeout: int = Field(
        default=3600,
        ge=60,
        description=(
            "Maximum seconds to wait for the session before interrupting it. "
            "Overridden by ProviderConfig.timeout when that is set."
        )
    )
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Reattach to an existing session instead of starting one: wait for it to "
            "finish, then collect, check and repair its outputs as for a new run. For "
            "recovering a run whose client lost contact with a session that went on "
            "without it. The session runs on whatever agent it was created with"
        )
    )
    delete_session: bool = Field(
        default=False,
        description=(
            "Delete the session once its outputs are downloaded. Kept by default: "
            "its event history records every search and fetch the agent made."
        )
    )


class AntigravityParams(BaseProviderParams):
    """Parameters specific to the Google Antigravity research provider.

    Antigravity is invoked as a local command-line tool (the ``agy`` binary)
    in non-interactive "print" mode, letting its agentic tools (``search_web``,
    ``read_url_content``, a browser family) perform the research. No tool
    allowlist flag exists: ``agy``'s default headless permission mode already
    runs read-only retrieval freely while soft-denying file/shell mutation, so
    the out-of-the-box behaviour is read-only without any flag.
    """

    agy_executable: str = Field(
        default="agy",
        description="Path or name of the Antigravity (agy) executable to invoke"
    )
    skip_permissions: bool = Field(
        default=False,
        description=(
            "Pass --dangerously-skip-permissions, which auto-approves ALL tool "
            "requests (file writes, shell, etc.). SECURITY: this overrides the "
            "read-only default, under which agy soft-denies mutating tools in "
            "headless mode. Leave False unless running a trusted query in a "
            "sandboxed environment."
        )
    )
    disable_slash_commands: bool = Field(
        default=True,
        description=(
            "Pass --disable-slash-commands so a (possibly untrusted) query "
            "cannot trigger slash-command or skill expansion in print mode."
        )
    )
    effort: Optional[Literal["low", "medium", "high", "xhigh", "max"]] = Field(
        default=None,
        description=(
            "Reasoning effort passed via --effort. Which levels a model accepts "
            "depends on the model; None lets agy use its default."
        )
    )
    print_timeout: Optional[str] = Field(
        default=None,
        pattern=r"^\d+[smh]?$",
        description=(
            "Value for agy's --print-timeout, digits with an optional s/m/h "
            "suffix (e.g. '15m', '900s', '0'). None uses agy's default of no "
            "limit, so the outer `timeout` governs instead; a too-short cap "
            "truncates a long agentic run mid-report."
        )
    )
    settings_override: Optional[str] = Field(
        default=None,
        description=(
            "Raw JSON passed to agy's --settings (session-only settings.json "
            "keys, never saved). Escape hatch for pinning an explicit tool "
            "permission policy; the default read-only behaviour needs none."
        )
    )
    add_dirs: List[str] = Field(
        default_factory=list,
        description="Additional directories to add to the agy workspace (--add-dir)"
    )
    working_dir: Optional[str] = Field(
        default=None,
        description=(
            "Working directory in which to run the agy process. When unset, the "
            "run uses a fresh empty temporary directory (removed afterwards) so "
            "it does not pick up agent-instruction files (CLAUDE.md, AGENTS.md) "
            "from the caller's directory, which agy would otherwise read and act "
            "on, exhausting the run on a tool its read-only mode denies. Set to "
            "'.' to run in the current directory, or to a path to grant the agent "
            "workspace access."
        )
    )
    timeout: int = Field(
        default=1800,
        ge=1,
        description=(
            "Maximum seconds to wait for the agy run before killing it. "
            "Overridden by ProviderConfig.timeout when that is set."
        )
    )
    health_probe_timeout: int = Field(
        default=30,
        ge=1,
        description="Seconds to wait for the `agy models` health probe to answer"
    )
    min_report_chars: int = Field(
        default=200,
        ge=0,
        description=(
            "Minimum plausible length, in characters, of the returned report. A "
            "shorter result raises rather than writing a well-formed file with no "
            "research in it (a soft-denied final tool can leave an empty but "
            "successful run). Set to 0 to disable when short answers are expected."
        )
    )
    extra_args: List[str] = Field(
        default_factory=list,
        description=(
            "Extra command-line arguments appended verbatim to the agy invocation. "
            "Escape hatch for flags not otherwise modeled."
        )
    )


class BiomniParams(ToolUniverseMixin, BaseProviderParams):
    """Parameters specific to the Biomni biomedical co-scientist provider.

    Biomni runs locally in its upstream software environment: this wrapper
    constructs a ``biomni.agent.A1`` agent that drives an underlying LLM and
    executes generated code against a large biomedical data lake.

    Note the two distinct model concepts: the harmonized ``model`` field selects
    the *research model card* (``biomni-a1``), while ``llm`` selects the
    *underlying LLM* that Biomni drives (e.g. a Claude model). Leave ``llm`` as
    ``None`` to use Biomni's own default.
    """

    llm: Optional[str] = Field(
        default=None,
        description=(
            "Underlying LLM for the Biomni agent (e.g. 'claude-sonnet-4-20250514'). "
            "Distinct from the harmonized `model` field, which selects the research "
            "model card. Defaults to Biomni's own default when unset."
        )
    )
    source: Optional[str] = Field(
        default=None,
        description=(
            "LLM provider Biomni should use ('Anthropic', 'OpenAI', 'Gemini', "
            "'AzureOpenAI', 'Bedrock', 'Ollama', ...). Defaults to Biomni's "
            "inference from the llm name when unset. Non-default backends may "
            "require their corresponding LangChain adapter."
        )
    )
    path: Optional[str] = Field(
        default=None,
        description=(
            "Biomni workspace root. A1 creates its biomni_data directory beneath "
            "it and auto-downloads the ~11GB lake on first run. Defaults to the "
            "BIOMNI_DATA_PATH env var, else './biomni_data'."
        )
    )
    timeout: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Timeout in seconds for each generated code execution (A1's "
            "timeout_seconds), not a whole-run deadline. When set, takes precedence "
            "over ProviderConfig.timeout; otherwise falls back to it and then to "
            "the provider's default."
        )
    )
    use_tool_retriever: bool = Field(
        default=True,
        description="Let Biomni retrieve the most relevant tools for each task."
    )
    skip_data_lake: bool = Field(
        default=False,
        description=(
            "Skip loading/downloading the large data lake (passes an empty "
            "expected_data_lake_files list to A1). Useful for lightweight tasks "
            "and tests, at the cost of database-backed capabilities."
        )
    )


class ToolUniverseParams(ToolUniverseSelection, BaseProviderParams):
    """Parameters for a local ToolUniverse co-scientist.

    ``model`` selects the research model card; ``llm`` selects the underlying
    OpenAI-compatible model. The agent executes Python and calls the explicitly
    selected scientific tools. ToolUniverse's optional scientific dependencies
    and tool-specific credentials must be supplied separately when needed.

    >>> params = ToolUniverseParams(llm="custom-model", max_steps=5)
    >>> (params.model, params.llm, params.max_steps)
    (None, 'custom-model', 5)
    >>> "PubMed_get_article" in params.tools
    True
    """

    llm: str = Field(
        default="gpt-4.1-mini", min_length=1,
        description="Underlying model ID on the configured OpenAI-compatible server",
    )
    max_steps: int = Field(
        default=20, ge=1, le=100,
        description="Maximum agent steps; an exhausted run raises instead of returning a report",
    )
    request_timeout: int = Field(
        default=120, ge=1,
        description=(
            "Timeout per LLM HTTP request, independent of ProviderConfig.timeout. "
            "This provider does not yet support a whole-run deadline."
        ),
    )

    @model_validator(mode="after")
    def validate_tool_selection(self) -> "ToolUniverseParams":
        """Reject unsupported domain filtering; tool validation is inherited."""
        if self.allowed_domains:
            raise ValueError("ToolUniverse does not support allowed_domains; select tools instead")
        return self


class UnslothParams(BaseProviderParams):
    """Parameters for Unsloth Studio's Deep Research on a local model.

    ``model`` selects the research model card; ``llm`` names the Studio model
    that does the work. ``system_prompt`` is passed to Studio as extra
    instructions for the run, alongside its own research prompts, and
    ``allowed_domains`` restricts its searches and page fetches.

    >>> params = UnslothParams(max_steps=6, allowed_domains=["nih.gov"])
    >>> (params.llm, params.max_steps, params.max_sources, params.keep_thread)
    (None, 6, 40, False)
    """

    llm: Optional[str] = Field(
        default=None, min_length=1,
        description=(
            "Studio model ID that must be the loaded one (e.g. "
            "'unsloth/gemma-4-E4B-it-qat-GGUF'). Default: whichever chat model is loaded"
        ),
    )
    max_steps: int = Field(
        default=12, ge=1, le=30,
        description="Most searches and page fetches the run may make",
    )
    max_sources: int = Field(
        default=40, ge=1, le=100,
        description="Most web pages the run may collect",
    )
    blocked_domains: List[str] = Field(
        default_factory=list,
        description="Domains the run must not search or fetch",
    )
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description="Sampling temperature for the model; Studio's research default applies when unset",
    )
    keep_thread: bool = Field(
        default=False,
        description=(
            "Keep the chat thread the run creates in Studio, so it can be read "
            "there afterwards. By default it is deleted when the run ends"
        ),
    )
    poll_interval: float = Field(
        default=5.0, gt=0.0, le=60.0,
        description="Seconds between checks on the run's progress",
    )

    @field_validator("system_prompt")
    @classmethod
    def validate_instructions_length(cls, value: Optional[str]) -> Optional[str]:
        """Reject instructions longer than Studio accepts, before a run starts."""
        if value is not None and len(value) > 32000:
            raise ValueError("Unsloth Studio accepts at most 32000 characters of instructions")
        return value


class OpenRouterParams(BaseProviderParams):
    """Parameters for the OpenRouter provider.

    ``model`` is any OpenRouter model ID (``anthropic/claude-sonnet-5.5``),
    not only the ones with a model card. The harmonized ``allowed_domains``
    is honoured for every model that searches: through the ``web`` plugin, or
    through a Perplexity model's own domain filter.
    """

    web_search: Optional[bool] = Field(
        default=None,
        description=(
            "Whether to add OpenRouter's web plugin, which searches and hands "
            "the model the results. Unset: on for every model except "
            "Perplexity's, which search by themselves. false: the model "
            "answers from memory, with no sources. true on a Perplexity model "
            "runs a second search beside its own, and the two sets of sources "
            "share one list, so the report's [n] markers no longer number "
            "into it reliably."
        ),
    )
    search_engine: Optional[str] = Field(
        default=None,
        description=(
            "Search engine for the web plugin (e.g. 'native', 'exa', "
            "'parallel'). Unset: OpenRouter chooses, using the model host's "
            "own search where it has one"
        ),
    )
    max_results: Optional[int] = Field(
        default=None, ge=1, le=100,
        description="How many search results the web plugin gives the model (OpenRouter's default is 5)",
    )
    blocked_domains: List[str] = Field(
        default_factory=list,
        description="Domains the search must not return results from",
    )
    reasoning_effort: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]] = Field(
        default=None,
        description="Reasoning effort, for models that take one. Unset: the model's default",
    )
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description="Temperature for response generation. Unset: the model's default",
    )
    max_tokens: Optional[int] = Field(
        default=None, gt=0,
        description="Maximum tokens in the response. Unset: the model's default",
    )


# Registry mapping provider names to their parameter models
PROVIDER_PARAMS_REGISTRY: dict[str, Type[BaseProviderParams]] = {
    "perplexity": PerplexityParams,
    "openai": OpenAIParams,
    "falcon": FalconParams,
    "asta": AstaParams,
    "consensus": ConsensusParams,
    "elicit": ElicitParams,
    "mock": MockParams,
    "cyberian": CyberianParams,
    "openscientist": OpenScientistParams,
    "claude_code": ClaudeCodeParams,
    "claude_managed": ClaudeManagedParams,
    "antigravity": AntigravityParams,
    "biomni": BiomniParams,
    "tooluniverse": ToolUniverseParams,
    "unsloth": UnslothParams,
    "openrouter": OpenRouterParams,
    "deeper_med": DeeperMedParams,
    "toxindex": ToxIndexParams,
    "rss_agent": RssAgentParams,
}


def get_provider_params_class(provider_name: str) -> type[BaseProviderParams]:
    """Get the parameter model class for a provider.

    Args:
        provider_name: Name of the provider

    Returns:
        Parameter model class for the provider

    Raises:
        ValueError: If provider is not found in registry
    """
    params_class = PROVIDER_PARAMS_REGISTRY.get(provider_name)
    if not params_class:
        raise ValueError(
            f"No parameter model found for provider: {provider_name}")
    return params_class


def is_list_param_field(provider_name: str, field_name: str) -> bool:
    """Return True if ``field_name`` is a list-typed parameter on ``provider_name``.

    >>> is_list_param_field("mock", "allowed_domains")
    True
    >>> is_list_param_field("mock", "response_delay")
    False
    >>> is_list_param_field("nonexistent", "allowed_domains")
    False
    """
    params_class = PROVIDER_PARAMS_REGISTRY.get(provider_name)
    if params_class is None:
        return False
    field_info = params_class.model_fields.get(field_name)
    if field_info is None:
        return False
    return _is_list_annotation(field_info.annotation)


def uses_default_list_coercion(provider_name: str, field_name: str) -> bool:
    """Return True if ``field_name`` uses :class:`BaseProviderParams` default list coercion.

    Returns False for list fields that define their own ``mode='before'``
    field validator (such as ``ArtifactSelectionParams.artifact_include_globs``).

    >>> uses_default_list_coercion("mock", "allowed_domains")
    True
    >>> uses_default_list_coercion("openscientist", "artifact_include_globs")
    False
    """
    params_class = PROVIDER_PARAMS_REGISTRY.get(provider_name)
    if params_class is None:
        return False
    return field_name in params_class._coercible_list_fields


def normalize_list_params(provider_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``params`` with string-valued list fields coerced to lists.

    Used by cache-key generation so equivalent spellings (``"a,b"``, ``"a, b"``,
    ``["a", "b"]``, and ``'["a","b"]'``) hash to the same cache key.

    >>> normalize_list_params("mock", {"allowed_domains": "a.org, b.org"})
    {'allowed_domains': ['a.org', 'b.org']}
    >>> normalize_list_params("toxindex", {"bricks": ""})
    {'bricks': None}
    >>> normalize_list_params("openscientist", {"artifact_include_globs": " a , , a "})
    {'artifact_include_globs': ['a']}
    """
    params_class = PROVIDER_PARAMS_REGISTRY.get(provider_name)
    if params_class is None or not params:
        return dict(params)
    normalized = dict(params)
    for field_name, value in params.items():
        if not isinstance(value, str):
            continue
        if field_name in params_class._coercible_list_fields:
            parsed = parse_list_param(value)
            field_info = params_class.model_fields[field_name]
            normalized[field_name] = None if not parsed and field_info.default is None else parsed
        elif is_list_param_field(provider_name, field_name):
            normalized[field_name] = list(split_name_list(value))
    return normalized


def create_provider_params(
    provider_name: str,
    model: Optional[str] = None,
    provider_params: Optional[Dict[str, Any]] = None
) -> BaseProviderParams:
    """Create and validate provider parameters.

    String values for list-typed fields (such as ``allowed_domains``) are
    coerced on :class:`BaseProviderParams` via :func:`parse_list_param`: JSON
    lists (starting with ``[``) are parsed with ``json.loads`` and plain
    strings are split on commas (issue #136).

    Args:
        provider_name: Name of the provider
        model: Model to use (overrides provider default)
        provider_params: Provider-specific parameters

    Returns:
        Validated provider parameters instance

    Raises:
        ValueError: If validation fails or provider not found
    """
    params_class = get_provider_params_class(provider_name)

    # Prepare parameter data
    param_data: Dict[str, Any] = {}
    if model:
        param_data["model"] = model
    if provider_params:
        param_data.update(provider_params)

    # Validate and create parameters
    try:
        return params_class(**param_data)
    except Exception as e:
        raise ValueError(f"Invalid parameters for {provider_name}: {e}")
