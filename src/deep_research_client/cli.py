"""CLI interface for deep-research-client."""

import base64
import binascii
from collections.abc import Sequence
from dataclasses import dataclass
import asyncio
import logging
import os
import shutil
import typer
from pathlib import Path
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, NoReturn, Optional, List, Union
from typing_extensions import Annotated

if TYPE_CHECKING:  # pragma: no cover - imports only for type checking
    from .claims import ClaimAlignment, ClaimSet
    from .evaluation.datamodel import ArmSpec, EvalSet
    from .ontologies import OntologyConfig
    from .transcript_stats import TranscriptStats
    from .validation import (
        ReferenceValidationReport,
        ReferenceValidator,
        TermValidationReport,
        TermValidator,
        ValidationFailure,
    )
    from .validation.failure import ValidationKind

from .exceptions import ProviderError
from .client import PROVIDER_CLASS_PATHS, DeepResearchClient, load_provider_class
from .processing import ResearchProcessor
from .model_cards import (
    PROVIDER_MODEL_CARDS,
    ModelCard,
    get_provider_model_cards,
    find_models_by_cost,
    find_models_by_capability,
    find_models_by_resource,
    find_models_by_archetype,
    CostLevel,
    TimeEstimate,
    ProviderArchetype,
    ResearchCapability,
    ResearchResource,
)
from .models import ProviderAttempt, ProviderHealth, ResearchResult, sanitize_artifact_filename

def _registered_providers() -> str:
    """Render every provider name the client can construct, comma-separated.

    Derived from PROVIDER_CLASS_PATHS so a provider added to the registry
    appears in CLI help without anyone editing a second list -- the omission
    that left biomni and cyberian unadvertised.

    Returns:
        Comma-separated provider names
    """
    return ", ".join(PROVIDER_CLASS_PATHS)


def _carded_providers() -> str:
    """Render the providers that ship model cards, comma-separated.

    A narrower set than :func:`_registered_providers`: `mock` is constructible
    but carries no card, so `models --provider mock` has nothing to show even
    though `research --provider mock` is valid. The two commands ask different
    questions, so they advertise different lists rather than one wrong one.

    Returns:
        Comma-separated provider names that have model cards
    """
    return ", ".join(PROVIDER_MODEL_CARDS)


# Configure logging
logger = logging.getLogger("deep_research_client")

app = typer.Typer(
    help="deep-research-client: Wrapper for multiple deep research tools")

def _stub_hints() -> dict[str, str]:
    """Providers registered as stubs, with the reason each one is.

    The upstream system has no public API yet, so these are not merely
    missing credentials and cannot be enabled by the user. Read from each
    class's ``stub_reason`` rather than kept as a table here (issue #70).

    Returns:
        Provider name -> short reason shown in `providers` output
    """
    return {
        name: provider_class.stub_reason
        for name in PROVIDER_CLASS_PATHS
        if (provider_class := load_provider_class(name)).stub_reason
    }


def setup_logging(verbosity: int) -> None:
    """Set up logging based on verbosity level.

    Args:
        verbosity: Number of -v flags (0=WARNING, 1=INFO, 2=DEBUG, 3+=DEBUG with more detail)
    """
    if verbosity == 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = logging.INFO
    else:  # >= 2
        level = logging.DEBUG

    # Configure format based on verbosity
    if verbosity >= 3:
        # Very verbose: include timestamp, module, and line number
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
    elif verbosity >= 2:
        # Debug: include module name
        log_format = '%(levelname)s - %(name)s - %(message)s'
    else:
        # Info/Warning: simple format
        log_format = '%(levelname)s - %(message)s'

    logging.basicConfig(
        level=level,
        format=log_format,
        force=True  # Override any existing configuration
    )

    # Set level for our logger
    logger.setLevel(level)

    if verbosity >= 2:
        logger.debug(
            f"Logging configured at {logging.getLevelName(level)} level")


# Output channels -- one rule for every command (issue #68):
#
# - stdout carries what the command produces: whatever a user would redirect
#   to a file. Research markdown, listings, health reports, JSON. A report
#   stays whole on stdout, including the lines inside it about failures.
# - stderr carries messages about this run: an error that ends it, a warning
#   about an option it ignored, the providers a fallback tried. These go
#   through `_error` and `_warn`, never the logger, so they show at the default
#   verbosity, and a test can tell them apart from the product through
#   `CliRunner`'s separate `result.stderr`.
# - The logger is for `-v` tracing only: progress, what was chosen, where a
#   file was written.
#
# Before this, the stream a message landed on depended on the code path: the
# same `Unknown provider` went to stdout from `providers --check` and to stderr
# from `providers`, and anything logged was invisible to `caplog` once the
# callback's `basicConfig(force=True)` had replaced its handler.


def _stderr(line: str) -> None:
    """Write one line about this run to stderr, whatever the log level.

    For a continuation of an ``_error`` or ``_warn`` -- a hint, a list of valid
    names -- which would read wrongly with a second prefix.

    Args:
        line: The text to write.
    """
    typer.echo(line, err=True)


def _error(message: str) -> None:
    """Tell the user why this run is about to stop.

    Args:
        message: What went wrong, without an ``Error:`` prefix.
    """
    _stderr(f"Error: {message}")


def _warn(message: str) -> None:
    """Tell the user something about this run that does not stop it.

    Args:
        message: What to know, without a ``Warning:`` prefix.
    """
    _stderr(f"Warning: {message}")


def _collect_noop_research_option_warnings(
    provider: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    use_cborg: bool = False,
    api_key_env: Optional[str] = None,
) -> list[str]:
    """Collect warnings for CLI options that are accepted but ineffective.

    Args:
        provider: The resolved provider name for the research request
        model: Optional model override from CLI
        base_url: Optional custom endpoint override
        use_cborg: Whether the CBORG shortcut was requested
        api_key_env: Optional environment variable override for proxy API keys

    Returns:
        List of warning strings to emit to the user
    """
    warnings: list[str] = []

    if provider == "asta":
        if model:
            warnings.append(
                "Provider 'asta' ignores --model; Asta always uses its fixed retrieval mode."
            )
        if base_url:
            warnings.append(
                "Provider 'asta' ignores --base-url; custom OpenAI-compatible endpoints do not apply to Asta."
            )
        if use_cborg:
            warnings.append(
                "Provider 'asta' ignores --use-cborg; CBORG only applies to the OpenAI provider."
            )
        if api_key_env:
            warnings.append(
                "Provider 'asta' ignores --api-key-env; Asta reads its credential from ASTA_API_KEY."
            )

    return warnings


@dataclass
class _EffectiveResearchOptions:
    """CLI research options after provider-specific no-op pruning."""

    provider_hint: Optional[str]
    model: Optional[str]
    base_url: Optional[str]
    use_cborg: bool
    api_key_env: Optional[str]
    warnings: list[str]


def _parse_cli_params(
    param_strs: Sequence[str],
    provider_name: Optional[str] = None,
) -> dict[str, Any]:
    """Parse ``--param key=value`` strings into a provider parameter dict.

    Single occurrences are kept as raw strings so they flow through
    :class:`BaseProviderParams` (and any subclass ``before`` validators)
    identically to the Python API. Repeated keys accumulate when
    ``provider_name`` names a provider whose field is list-typed (e.g.
    ``--param allowed_domains=a.org --param allowed_domains=b.org``); scalar
    fields warn and keep last-wins semantics.
    """
    from .provider_params import (
        is_list_param_field,
        parse_list_param,
        uses_default_list_coercion,
    )

    parsed: dict[str, Any] = {}
    for param_str in param_strs:
        if "=" not in param_str:
            raise ValueError(
                f"Invalid parameter format: '{param_str}'. Use 'key=value'"
            )
        raw_key, raw_value = param_str.split("=", 1)
        key = raw_key.strip()
        value = raw_value.strip()
        if key not in parsed:
            parsed[key] = value
        elif provider_name and is_list_param_field(provider_name, key):
            if uses_default_list_coercion(provider_name, key):
                prev = parsed[key]
                prev_list = parse_list_param(prev) if isinstance(prev, str) else prev
                combined = [*prev_list, *parse_list_param(value)]
                parsed[key] = "" if not combined else combined
            else:
                parsed[key] = f"{parsed[key]},{value}"
        else:
            if provider_name:
                logger.warning("--param %s given more than once; using last value", key)
            parsed[key] = value
    return parsed


def _resolve_provider_hint(
    provider: Optional[str],
    cache_config,
    fallback_provider: Optional[List[str]] = None,
) -> Optional[str]:
    """Resolve the provider that would be used before proxy overrides are applied."""
    if provider:
        return provider
    if fallback_provider:
        return fallback_provider[0]

    preliminary_client = DeepResearchClient(cache_config=cache_config)
    return preliminary_client.get_default_provider()


def _effective_research_options(
    provider: Optional[str],
    model: Optional[str],
    base_url: Optional[str],
    use_cborg: bool,
    api_key_env: Optional[str],
    cache_config,
    fallback_provider: Optional[List[str]] = None,
) -> _EffectiveResearchOptions:
    """Discard provider-specific no-op options before request setup."""
    provider_hint = _resolve_provider_hint(
        provider, cache_config, fallback_provider=fallback_provider
    )
    warnings = _collect_noop_research_option_warnings(
        provider_hint or "",
        model=model,
        base_url=base_url,
        use_cborg=use_cborg,
        api_key_env=api_key_env,
    )

    if provider_hint == "asta":
        return _EffectiveResearchOptions(
            provider_hint=provider_hint,
            model=None,
            base_url=None,
            use_cborg=False,
            api_key_env=None,
            warnings=warnings,
        )

    return _EffectiveResearchOptions(
        provider_hint=provider_hint,
        model=model,
        base_url=base_url,
        use_cborg=use_cborg,
        api_key_env=api_key_env,
        warnings=warnings,
    )


def _unique_artifact_filename(filename: str, used_filenames: set[str], index: int) -> str:
    """Return a filesystem-safe artifact filename unique within one result."""
    safe_name = sanitize_artifact_filename(filename, fallback=f"artifact-{index}")
    if safe_name in {".", ".."}:
        safe_name = f"artifact-{index}"

    candidate = safe_name
    suffix = Path(safe_name).suffix
    stem = Path(safe_name).stem or f"artifact-{index}"
    counter = 2
    while candidate in used_filenames:
        candidate = f"{stem}-{counter}{suffix}"
        counter += 1

    used_filenames.add(candidate)
    return candidate


def _write_result_artifacts(result: ResearchResult, output: Path) -> None:
    """Write research artifacts beside a report and set their relative paths."""
    if not result.artifacts:
        return

    artifact_dir = output.parent / f"{output.stem}_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    used_filenames: set[str] = set()
    for index, artifact in enumerate(result.artifacts, 1):
        filename = _unique_artifact_filename(artifact.filename, used_filenames, index)
        artifact_path = artifact_dir / filename
        try:
            content = base64.b64decode(artifact.content_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 content for artifact {artifact.filename}") from exc
        artifact_path.write_bytes(content)
        artifact.path = artifact_path.relative_to(output.parent).as_posix()


def _exit_provider_unavailable(client: DeepResearchClient, provider: str) -> NoReturn:
    """Stop the run, saying what the named provider is missing.

    Args:
        client: Client that knows why the provider cannot run.
        provider: Canonical name of a known provider.

    Raises:
        typer.Exit: Always, with exit code 1.
    """
    _error(f"Provider '{provider}' not available: {client.unregistered_reason(provider)}")
    raise typer.Exit(1)


def _echo_no_providers_message(client: DeepResearchClient, err: bool = False) -> None:
    """Tell the user nothing is configured, and what to set.

    The heading and its list always share a stream: split, a redirect keeps
    the list and loses the sentence saying what it is for. Which stream
    depends on the caller. For `providers` the list is the answer, so stdout;
    for `research` it is why the run stopped, so stderr.

    Args:
        client: Client whose providers decide which keys are worth offering.
        err: Write to stderr rather than stdout.
    """
    typer.echo("No research providers available. Please set API keys:", err=err)
    _echo_credential_hints(_credential_hints_to_offer(client), err=err)


def _echo_other_unavailable_hints(client: DeepResearchClient) -> None:
    """List every unavailable provider the other two sections do not cover.

    Derived from PROVIDER_CLASS_PATHS rather than a fourth table, and by the
    same predicate the sections above use, so each provider lands in exactly
    one of them. Before this, anything whose requirement is neither a settable
    variable nor a stub was in no section at all: biomni and cyberian always,
    and claude_code and mock whenever nothing else was configured.

    Membership and explanation both come from the client. Taking the first from
    a caller-supplied list was one source too many: `unregistered_reason` now
    answers "'x' is available" for a usable provider, so a caller whose list
    disagreed produced not a wrong reason but a line contradicting the heading
    directly above it.

    The heading is deliberately neutral. "needing an optional install" was
    wrong for cyberian, which ships as a base dependency and fails on a missing
    `agentapi` binary, and would be wrong again for a provider held back only
    by an opt-out variable.

    Args:
        client: Client to ask what is available and why the rest is not.
    """
    available = set(client.get_available_providers())
    settable = set(_credential_hints_to_offer(client))
    stubs = _stub_hints()
    other = [
        name
        for name in PROVIDER_CLASS_PATHS
        if name not in available
        and name not in settable
        and name not in stubs
    ]
    if not other:
        return

    typer.echo("\nOther unavailable providers:")
    for name in other:
        typer.echo(f"  - {name}: {client.unregistered_reason(name)}")


def _settable_credential_hints() -> list[str]:
    """Providers a user can enable by exporting an API key.

    Read from each class's ``credential_env_var`` rather than kept as a table
    here (issue #70). That is also what keeps the list honest: a provider that
    needs a binary on PATH, an optional install or an opt-in flag declares no
    credential variable, so it can never appear under "set API keys". Those
    providers are described under "Other unavailable providers" instead.

    Returns:
        Provider names, in registry order, whose credential is a variable
    """
    return [
        name
        for name in PROVIDER_CLASS_PATHS
        if load_provider_class(name).credential_env_var
    ]


def _credential_hints_to_offer(client: DeepResearchClient) -> list[str]:
    """Keyed providers that setting their key would enable.

    Leaves out those whose key is set: the available ones, and those that
    still cannot run -- falcon without the ``edison`` extra, for one
    (issue #92). Telling a reader to set a key they have set hides the real
    fix, so those are described under "Other unavailable providers" instead,
    with their own reason.

    Args:
        client: Client holding the providers registered from the environment.

    Returns:
        Provider names, in registry order, whose missing key is the fix
    """
    # Providers register only once their key is set, so an unregistered one
    # is exactly one whose key would help; a registered one is either
    # available or missing something other than its key.
    return [
        name
        for name in _settable_credential_hints()
        if client.registry.get_provider(name) is None
    ]


def _echo_credential_hints(provider_names: list[str], err: bool = False) -> None:
    """Print credential hints for providers by canonical provider name.

    Args:
        provider_names: Providers to print a hint for.
        err: Write to stderr rather than stdout, to stay with a heading there.
    """
    for provider_name in provider_names:
        provider_class = load_provider_class(provider_name)
        label = provider_class.credential_label or provider_name
        typer.echo(f"  - {provider_class.credential_env_var} for {label}", err=err)


def _echo_stub_hints() -> None:
    """Print the stub providers, which no credential can enable."""
    stubs = _stub_hints()
    if not stubs:
        return
    typer.echo("\nStub providers (not yet callable):")
    for provider_name, reason in stubs.items():
        typer.echo(f"  - {provider_name}: {reason}")


#: Exit code for a run that wrote its output, but whose provider says it could
#: not answer. Distinct from 1 (nothing was produced) and from 2 and 3
#: (validation), so a script can tell "no report" from "a bad report".
EXIT_UNSUCCESSFUL_ANSWER = 4


def _exit_if_unsuccessful(result: ResearchResult) -> None:
    """End a run whose provider could not answer, after its output is written.

    The output is still written, since a long paid run's drafts and artifacts
    are worth keeping, but the exit code is not 0: a pipeline that checks only
    the exit status must not file this as a report (issue #52).

    Args:
        result: The result just written or printed.

    Raises:
        typer.Exit: With EXIT_UNSUCCESSFUL_ANSWER, when the provider says it
            could not answer.
    """
    if result.answer_successful is not False:
        return
    # A provider that has to infer the failure (claude_code, issue #101) says
    # what it saw; one that is told (falcon) has nothing more to add.
    reason = (result.run_metadata or {}).get("unsuccessful_reason")
    _warn(
        f"{result.provider} could not answer this question. The output is its "
        f"response, not a finished report (answer_status: unsuccessful)."
        + (f" Reason: {reason}." if reason else "")
    )
    raise typer.Exit(EXIT_UNSUCCESSFUL_ANSWER)


def _report_unknown_provider(provider: str) -> None:
    """Tell the user a provider name is not one, and list the names that are.

    Shared by both branches of `providers`, which used to send the same
    sentence to two different streams depending on whether --check was given.

    The callers reject a name by checking `PROVIDER_PARAMS_REGISTRY`, while
    this lists `PROVIDER_CLASS_PATHS` -- the list the CLI help already shows.
    The two only agree because `test_capabilities` asserts their key sets are
    equal; drift there would reject a name this then lists as known.

    Args:
        provider: The name the user gave.
    """
    _error(f"Unknown provider: {provider}")
    _stderr(f"Known providers: {_registered_providers()}")


def _check_provider_health(client: DeepResearchClient, provider: Optional[str]) -> None:
    """Probe providers for live reachability and print the results.

    Args:
        client: Client whose registry holds the providers to probe.
        provider: Probe only this provider, or all configured ones when None.

    Raises:
        typer.Exit: If a named provider is unknown or unconfigured, or any
            provider turned out to be unable to take work.
    """
    from .provider_params import PROVIDER_PARAMS_REGISTRY

    if provider:
        target = client.registry.get_provider(provider)
        if target is None:
            # A provider is only registered once its credential is set, so an
            # absent one is usually an unset key rather than a typo. Saying
            # "unknown" here would send the reader hunting for a spelling
            # mistake instead of exporting a variable.
            if provider in PROVIDER_PARAMS_REGISTRY:
                typer.echo("Provider health:")
                unconfigured = ProviderHealth(
                    provider=provider,
                    configured=False,
                    reachable=False,
                    detail=client.unregistered_reason(provider),
                )
                typer.echo(f"  {unconfigured.summary()}")
            else:
                _report_unknown_provider(provider)
            raise typer.Exit(1)
        targets = [target]
    else:
        # Probing an unconfigured provider only re-reports the missing key.
        targets = client.registry.get_available_providers()
        if not targets:
            # Echoed rather than logged, so the sentence and the hints it
            # introduces land on the same stream. Logging put them on stderr
            # and stdout respectively, so redirecting kept the list and lost
            # the line explaining what it was for.
            typer.echo("No providers are configured, so there is nothing to probe.")
            # A heading of its own: the sentence above is about probing, and the
            # two sections below have headings, so an unlabelled list between
            # them reads as part of that sentence rather than as the answer.
            typer.echo("\nSet one of these to get started:")
            # The same three sections `providers` uses, for the same reason:
            # iterating the raw credential table here advertised mock as an
            # answer, rendered claude_code's binary through a formatter built
            # for variables, and left biomni and cyberian in no section at all
            # -- in the command a reader runs precisely because nothing works.
            _echo_credential_hints(_credential_hints_to_offer(client))
            _echo_other_unavailable_hints(client)
            _echo_stub_hints()
            raise typer.Exit(1)

    async def _probe() -> list[ProviderHealth | BaseException]:
        return await asyncio.gather(
            *(t.check_health() for t in targets), return_exceptions=True
        )

    outcomes = asyncio.run(_probe())

    # A probe that raises is still a report. This is the command people run
    # *because* something is already broken, so one provider blowing up must
    # not cost them the lines for all the others.
    reports = [
        outcome
        if isinstance(outcome, ProviderHealth)
        else ProviderHealth(
            provider=target.name,
            configured=True,
            reachable=False,
            detail=f"the probe itself failed: {outcome}",
        )
        for target, outcome in zip(targets, outcomes)
    ]

    typer.echo("Provider health:")
    for report in reports:
        typer.echo(f"  {report.summary()}")

    if any(report.reachable is False for report in reports):
        raise typer.Exit(1)


def _build_reference_validator(
    cache_dir: Optional[Path],
    email: Optional[str],
    full_text: bool,
    max_references: Optional[int],
    skip_prefix: Optional[List[str]] = None,
    rate_limit_delay: Optional[float] = None,
    check_relevance: bool = True,
    trust_cache: bool = False,
) -> "ReferenceValidator":
    """Build a ReferenceValidator, exiting with a hint if the extra is missing."""
    from .validation import INSTALL_HINT, ReferenceValidator, validator_is_available

    if not validator_is_available():
        _error(INSTALL_HINT)
        raise typer.Exit(1)

    email = email or os.getenv("NCBI_EMAIL")
    if not email:
        # NCBI answers without one, so this is a request rather than a requirement;
        # said once per run because validation now runs by default.
        logger.warning(
            "NCBI asks for a contact email on Entrez requests: set NCBI_EMAIL or pass "
            "--validation-email"
        )
    kwargs: dict = {
        "cache_dir": cache_dir,
        "email": email,
        "fetch_full_text": full_text,
        "max_references": max_references,
        "skip_prefixes": list(skip_prefix or []),
        "check_relevance": check_relevance,
        "trust_cached_entries": trust_cache,
    }
    if rate_limit_delay is not None:
        kwargs["rate_limit_delay"] = rate_limit_delay
    return ReferenceValidator(**kwargs)


def _build_term_validator(
    adapter: Optional[str],
    cache_dir: Optional[Path],
    oak_config: Optional[Path],
    offline: bool,
    max_terms: Optional[int],
    skip_prefix: Optional[List[str]] = None,
    check_labels: bool = True,
    ontologies: Optional["OntologyConfig"] = None,
) -> "TermValidator":
    """Build a TermValidator, exiting with a hint if the extra is missing."""
    from .validation import DEFAULT_ADAPTER, TERM_INSTALL_HINT, TermValidator, term_validator_is_available

    if not term_validator_is_available():
        _error(TERM_INSTALL_HINT)
        raise typer.Exit(1)

    return TermValidator(
        adapter=adapter or DEFAULT_ADAPTER,
        cache_dir=cache_dir,
        oak_config=oak_config,
        offline=offline,
        max_terms=max_terms,
        skip_prefixes=list(skip_prefix or []),
        check_labels=check_labels,
        ontologies=ontologies,
    )


def _echo_term_validation_summary(report: "TermValidationReport") -> None:
    """Summarise a term validation report, one line per outcome.

    Counts are `-v` tracing; each finding is a warning on stderr, since it is
    about this run's input and must stay out of a report printed to stdout.
    """
    if not report.checked_terms:
        logger.info("No ontology term identifiers found to validate")
        return

    logger.info(
        "Validated %d terms: %d resolved, %d unresolved, %d obsolete, %d unverifiable",
        report.total_terms,
        report.verified_count,
        report.not_found_count,
        report.obsolete_count,
        report.unverifiable_count,
    )
    if report.all_terms_failed:
        _warn(
            "Every term failed to resolve, which usually means the ontology service "
            "could not be reached rather than a report full of invented identifiers"
        )
    for check in report.confabulated_terms:
        _warn(f"Unresolved term: {check.term_id} ({check.message})")
    for check in report.obsolete_terms:
        replacement = f", replaced by {check.replaced_by}" if check.replaced_by else ""
        _warn(f"Obsolete term: {check.term_id}{replacement}")
    if report.labels_checked:
        logger.info(
            "Checked %d labels: %d match the term, %d name a different one",
            report.labels_checked,
            report.labels_matching,
            len(report.mislabelled_terms),
        )
    for check in report.mislabelled_terms:
        reported = ", ".join(repr(label) for label in check.reported_labels or [])
        _warn(f"{check.term_id} is {check.ontology_label!r}, but the report calls it {reported}")
    if report.unresolvable_prefixes:
        logger.info(
            "No resolver covers these prefixes, so their terms were not checked: %s",
            ", ".join(report.unresolvable_prefixes),
        )


def _refresh_validation_frontmatter(
    content: str,
    frontmatter: dict,
    summary: dict,
    key: str = "reference_validation",
) -> str:
    """Bring a stale validation summary in a report's frontmatter up to date.

    A report produced by ``research --validate-references`` or
    ``research --validate-terms`` carries a summary in its frontmatter.
    Re-validating it would otherwise leave that summary contradicting the
    section written below it.

    The frontmatter is only rewritten when such a summary is already present, so
    a hand-written file is never reformatted by a tool that was asked to check
    citations.

    Args:
        content: The report text, with any previous validation section removed.
        frontmatter: Frontmatter already parsed from that text.
        summary: The fresh summary to write under ``key``.
        key: Frontmatter key the summary belongs under.

    Returns:
        The report text, with the summary refreshed if there was one.
    """
    if key not in frontmatter:
        return content

    import yaml

    from .markdown_parser import parse_frontmatter

    updated = dict(frontmatter)
    updated[key] = summary
    _, body = parse_frontmatter(content)
    rendered = yaml.dump(updated, default_flow_style=False, sort_keys=False).rstrip()
    return f"---\n{rendered}\n---\n{body}"


def _validation_failure(
    kind: "ValidationKind",
    exc: BaseException,
    output: Optional[Path],
) -> "ValidationFailure":
    """Report a validator that raised, and record it for the saved report.

    The same line goes to stderr and into the file, so what the run said and
    what the report records cannot disagree.

    Args:
        kind: Which validator raised.
        exc: What it raised.
        output: Where the report was saved, if it was, for the retry command.

    Returns:
        The failure, for the formatter to write in place of the results.
    """
    from .validation import ValidationFailure

    failure = ValidationFailure.from_exception(
        kind, exc, report_path=str(output) if output is not None else None
    )
    _error(failure.error)
    logger.debug("Exception details:", exc_info=True)
    return failure


def _echo_validation_summary(report: "ReferenceValidationReport") -> None:
    """Summarise a reference validation report, one line per outcome.

    Counts are `-v` tracing; each finding is a warning on stderr, since it is
    about this run's input and must stay out of a report printed to stdout.
    """
    if not report.checked_references:
        logger.info("No PMID or DOI references found to validate")
        return

    logger.info(
        "Validated %d references: %d resolved, %d unresolved, %d unverifiable",
        report.total_references,
        report.verified_count,
        report.not_found_count,
        report.unverifiable_count,
    )
    if report.all_references_failed:
        _warn(
            "Every reference failed to resolve, which usually means a network or "
            "rate-limit problem rather than a report full of fabrications"
        )
    for check in report.confabulated_references:
        _warn(f"Unresolved reference: {check.reference_id} ({check.message})")
    if report.quote_checks:
        logger.info(
            "Checked %d quoted claims: %d found in the cited source, %d not",
            report.quotes_checked,
            report.quotes_valid_count,
            len(report.unsupported_quotes),
        )
    for quote_check in report.unsupported_quotes:
        _warn(f"Quote not found in {quote_check.reference_id}: {quote_check.quote[:120]!r}")
    if report.unchecked_quotes:
        logger.info(
            "%d quoted claims had nothing to check against", len(report.unchecked_quotes)
        )
    if report.relevance_assessed_count:
        logger.info(
            "Weighed %d references against the report's own vocabulary: %d on topic",
            report.relevance_assessed_count,
            report.on_topic_count,
        )
    for check in report.off_topic_references:
        _warn(
            f"Reference {check.reference_id} resolves but looks off topic: "
            f"{check.title or '(no title)'}"
        )


@app.callback()
def main_callback(
    verbose: Annotated[int, typer.Option(
        "--verbose", "-v", count=True, help="Increase verbosity (-v, -vv, -vvv)")] = 0,
):
    """Global options for all commands."""
    setup_logging(verbose)


@app.command()
def research(
    query: Annotated[Optional[str], typer.Argument(
        help="Research query or question (not needed if using --template)")] = None,
    provider: Annotated[Optional[str], typer.Option(
        help=(
            f"Specific provider to use ({_registered_providers()}). "
            "Defaults to claude_code inside an active Claude Code session; "
            "required otherwise"
        ))] = None,
    model: Annotated[Optional[str], typer.Option(
        help="Model to use for the provider (overrides provider default)")] = None,
    fallback: Annotated[bool, typer.Option(
        "--fallback", help="If the chosen provider cannot do the work (no credits, spent quota, rejected or missing credentials), try the other configured providers instead, in registration order. Off by default and does not pick a starting provider on its own outside a Claude Code session. Use --fallback-provider when the order matters")] = False,
    fallback_provider: Annotated[Optional[List[str]], typer.Option(
        "--fallback-provider", help="Provider to fall back to, in preference order (repeatable). Implies --fallback and replaces its automatic ordering")] = None,
    output: Annotated[Optional[Path], typer.Option(
        help="Output file path (prints to stdout if not provided)")] = None,
    no_cache: Annotated[bool, typer.Option(
        "--no-cache", help="Disable caching")] = False,
    separate_citations: Annotated[Optional[Path], typer.Option(
        "--separate-citations", help="Save citations to separate file (optional path, defaults to output.citations.md)")] = None,
    cache_dir: Annotated[Optional[Path], typer.Option(
        "--cache-dir", help="Override cache directory (default: ~/.deep_research_cache)")] = None,
    template: Annotated[Optional[Path], typer.Option(
        help="Template file with {variable} placeholders")] = None,
    input_file: Annotated[Optional[Path], typer.Option(
        "--input-file", "-f", help="Read the research query from a text/markdown file")] = None,
    var: Annotated[Optional[List[str]], typer.Option(
        help="Template variable as 'key=value' (can be used multiple times)")] = None,
    param: Annotated[Optional[List[str]], typer.Option(
        help="Provider-specific parameter as 'key=value' (repeatable; list-typed params accept 'a,b', a JSON list, or repeated flags; artifact_* fields are comma-separated only)")] = None,
    timeout: Annotated[Optional[int], typer.Option(
        "--timeout", min=1, help="Timeout in seconds for the chosen provider, replacing its default. What it limits differs per provider (a gap between streamed chunks, a whole-run deadline, a limit per code execution); the run logs which, and docs/reference/providers.md lists them. Not applied to a fallback provider")] = None,
    base_url: Annotated[Optional[str], typer.Option(
        "--base-url", help="Custom base URL for API endpoint (for proxies or OpenAI-compatible services)")] = None,
    use_cborg: Annotated[bool, typer.Option(
        "--use-cborg", help="Use CBORG proxy (Berkeley Lab's AI Portal at api.cborg.lbl.gov)")] = False,
    api_key_env: Annotated[Optional[str], typer.Option(
        "--api-key-env", help="Environment variable name to use for API key (e.g., 'CBORG_API_KEY')")] = None,
    # Publication-style metadata options
    title: Annotated[Optional[str], typer.Option(
        "--title", help="Title for the research report")] = None,
    abstract: Annotated[Optional[str], typer.Option(
        "--abstract", help="Abstract or summary for the research")] = None,
    keyword: Annotated[Optional[List[str]], typer.Option(
        "--keyword", help="Keyword/tag for the research (can be used multiple times)")] = None,
    author: Annotated[Optional[str], typer.Option(
        "--author", help="Primary author of the research")] = None,
    contributor: Annotated[Optional[List[str]], typer.Option(
        "--contributor", help="Contributor to the research (can be used multiple times)")] = None,
    # Reference validation options
    validate_references: Annotated[bool, typer.Option(
        "--validate-references/--no-validate-references", help="Resolve every cited identifier, check quotes attributed to it, and append a validation section (on by default)")] = True,
    validation_cache_dir: Annotated[Optional[Path], typer.Option(
        "--validation-cache-dir", help="Directory for cached reference lookups (default: ~/.deep_research_cache/references)")] = None,
    validation_email: Annotated[Optional[str], typer.Option(
        "--validation-email", help="Contact email for the NCBI Entrez API (defaults to $NCBI_EMAIL)")] = None,
    validation_full_text: Annotated[bool, typer.Option(
        "--validation-full-text", help="Fetch full text as well as abstracts when validating (~23x slower, better quote checks)")] = False,
    validation_max_references: Annotated[Optional[int], typer.Option(
        "--validation-max-references", min=1, help="Stop after validating this many references")] = None,
    validation_skip_prefix: Annotated[Optional[List[str]], typer.Option(
        "--validation-skip-prefix", help="Identifier prefix to report as unverifiable instead of resolving (repeatable); skipping DOI is the largest saving after caching")] = None,
    validation_rate_limit_delay: Annotated[Optional[float], typer.Option(
        "--validation-rate-limit-delay", min=0.0, help="Seconds to wait between lookups (default: 0.5); lowering it risks rate-limit errors being reported as unresolved references")] = None,
    validation_relevance: Annotated[bool, typer.Option(
        "--validation-relevance/--validation-no-relevance", help="Also weigh each resolved reference against the report's own vocabulary, to flag citations that exist but look off topic (free: no extra lookups)")] = True,
    validation_trust_cache: Annotated[bool, typer.Option(
        "--validation-trust-cache", help="Use references already in --validation-cache-dir (default: ~/.deep_research_cache/references) exactly as they are on disk, never re-fetching or rewriting them; new references are still fetched and cached. For a cache committed to version control")] = False,
    # Ontology term options
    ontology_config: Annotated[Optional[Path], typer.Option(
        "--ontology-config", exists=True, dir_okay=False, help="OAK-style YAML whose 'ontology_adapters' keys are the ontologies the report should cite terms from, and whose values say how each is looked up (an empty value uses --term-adapter). Asks the provider for CURIEs from those ontologies only, and validates them, reporting terms from any other ontology as not configured. Implies --validate-terms (requires the 'terms' extra)")] = None,
    validate_terms: Annotated[bool, typer.Option(
        "--validate-terms", help="Resolve every cited ontology CURIE, check it against the label the report gave it, and append a validation section (requires the 'terms' extra)")] = False,
    term_adapter: Annotated[Optional[str], typer.Option(
        "--term-adapter", help="OAK adapter to resolve terms through (default: ols:; use sqlite:obo: to download each ontology once and answer locally)")] = None,
    term_oak_config: Annotated[Optional[Path], typer.Option(
        "--term-oak-config", help="oak_config.yaml mapping prefixes to adapters, for ontologies the default adapter does not serve")] = None,
    term_cache_dir: Annotated[Optional[Path], typer.Option(
        "--term-cache-dir", help="Directory for cached term labels (default: ./terms_cache)")] = None,
    term_offline: Annotated[bool, typer.Option(
        "--term-offline", help="Resolve terms only from the label cache, never reaching the network")] = False,
    term_max_terms: Annotated[Optional[int], typer.Option(
        "--term-max-terms", min=1, help="Stop after validating this many ontology terms")] = None,
    term_skip_prefix: Annotated[Optional[List[str]], typer.Option(
        "--term-skip-prefix", help="CURIE prefix to report as unverifiable instead of resolving (repeatable)")] = None,
    term_labels: Annotated[bool, typer.Option(
        "--term-labels/--no-term-labels", help="Compare the label written beside each CURIE with the term's own label (free: no extra lookups)")] = True,
    fail_on_unresolved: Annotated[bool, typer.Option(
        "--fail-on-unresolved", help="Exit non-zero if any reference or ontology term fails to resolve, any quote is unsupported, or any term is named as a different term")] = False,
):
    """Perform deep research on a query.

    \b
    Examples:
      # Basic research (omit --provider only inside an active Claude Code session)
      deep-research-client research "What is CRISPR gene editing?" --provider perplexity

      # Use specific provider with custom model
      deep-research-client research "Latest AI developments" --provider perplexity --model llama-3.1-sonar-large-128k-online

      # Save to file with separate citations
      deep-research-client research "Climate change impacts" --provider openai --output report.md --separate-citations

      # Use provider-specific parameters
      deep-research-client research "Medical research" --provider perplexity --param reasoning_effort=high --param search_recency_filter=week

      # Allow a long sonar-deep-research run to go quiet for up to 20 minutes
      deep-research-client research "Statin myopathy mechanisms" --provider perplexity --model sonar-deep-research --timeout 1200

      # Let another provider take over if this one is out of credits
      deep-research-client research "Statins and myopathy" --provider falcon --fallback

      # Name the fallback order explicitly
      deep-research-client research "CRISPR delivery" --provider falcon --fallback-provider openai --fallback-provider perplexity

      # Use template with variables
      deep-research-client research --provider openai --template research_template.md --var topic="machine learning" --var focus="healthcare applications"

      # Read query directly from Markdown/text file
      deep-research-client research --input-file topic.md --provider mock

      # Disable cache and specify custom cache directory
      deep-research-client research "Real-time data" --provider openai --no-cache --cache-dir ./custom_cache

      # Use CBORG proxy (requires CBORG_API_KEY environment variable)
      deep-research-client research "Quantum computing advances" --provider openai --use-cborg

      # Use custom OpenAI-compatible endpoint
      deep-research-client research "AI ethics" --provider openai --base-url https://api.example.com --api-key-env CUSTOM_API_KEY

      # Use CBORG with explicit API key environment variable
      deep-research-client research "Climate models" --provider openai --use-cborg --api-key-env MY_CBORG_KEY

      # Check every cited PMID/DOI before trusting the report
      deep-research-client research "Statins and myopathy" --provider openai --validate-references --output report.md
    """
    from .models import CacheConfig

    # Initialize processor
    processor = ResearchProcessor()

    # Load query from file when requested
    if input_file:
        if template:
            _error("Cannot combine --input-file with --template")
            raise typer.Exit(1)
        if query:
            _error("Provide the query either as an argument or via --input-file, not both")
            raise typer.Exit(1)

        try:
            file_content = input_file.read_text(encoding='utf-8').strip()
        except FileNotFoundError:
            _error(f"Input file not found: {input_file}")
            raise typer.Exit(1)
        except OSError as exc:
            _error(f"Unable to read input file {input_file}: {exc}")
            raise typer.Exit(1)

        if not file_content:
            _error(f"Input file {input_file} is empty")
            raise typer.Exit(1)

        # Assign stripped content to query so the rest of the pipeline works unchanged
        query = file_content
        logger.info(f"Loaded query from file: {input_file}")

    # Process template if provided
    template_info = None
    if template:
        try:
            # Validate template variables first
            is_valid, error_msg = processor.validate_template_variables(
                template, var)
            if not is_valid:
                _error(f"Template error: {error_msg}")
                if error_msg and "requires variables" in error_msg:
                    _stderr("Use --var key=value for each variable")
                raise typer.Exit(1)

            # Process the template
            query, template_info = processor.process_template_file(
                template, var)

            logger.info(f"Using template: {template.name}")
            if template_info['template_variables']:
                var_str = ', '.join(
                    f"{k}={v}" for k, v in template_info['template_variables'].items())
                logger.info(f"Variables: {var_str}")

        except (FileNotFoundError, ValueError) as e:
            _error(f"Template error: {e}")
            raise typer.Exit(1)

    elif not query:
        _error("Either provide a query or use --template")
        raise typer.Exit(1)

    # Setup cache configuration
    cache_config = CacheConfig(enabled=not no_cache)
    if cache_dir:
        cache_config.directory = str(cache_dir)
        logger.debug(f"Using custom cache directory: {cache_dir}")

    # Validate basic --param syntax before resolving provider options so syntax
    # errors fail immediately without initializing a preliminary client.
    if param:
        for param_str in param:
            if "=" not in param_str:
                _error(f"Invalid parameter format: '{param_str}'. Use 'key=value'")
                raise typer.Exit(1)

    effective_options = _effective_research_options(
        provider=provider,
        model=model,
        base_url=base_url,
        use_cborg=use_cborg,
        api_key_env=api_key_env,
        cache_config=cache_config,
        fallback_provider=fallback_provider,
    )

    # Parse provider parameters if provided
    provider_params: dict[str, Any] = {}
    if param:
        try:
            provider_params = _parse_cli_params(param, effective_options.provider_hint)
            logger.debug(f"Parsed provider parameters: {provider_params}")
        except ValueError as e:
            _error(f"Could not parse --param: {e}")
            raise typer.Exit(1)

    # Handle proxy/endpoint configuration
    proxy_base_url = None
    proxy_api_key_env = effective_options.api_key_env

    # --use-cborg is a shortcut for CBORG configuration
    if effective_options.use_cborg:
        if effective_options.base_url:
            _warn("--use-cborg overrides --base-url")
        proxy_base_url = "https://api.cborg.lbl.gov"
        # Default to CBORG_API_KEY if no specific env var is provided
        if not proxy_api_key_env:
            proxy_api_key_env = "CBORG_API_KEY"
        logger.info(f"Using CBORG proxy at {proxy_base_url}")
    elif effective_options.base_url:
        proxy_base_url = effective_options.base_url
        logger.info(f"Using custom endpoint at {proxy_base_url}")

    # Build provider configs if proxy settings are specified
    provider_configs = None
    if proxy_base_url or proxy_api_key_env:
        from .models import ProviderConfig
        provider_configs = {}

        # Determine API key based on env var
        api_key = None
        if proxy_api_key_env:
            api_key = os.getenv(proxy_api_key_env)
            if not api_key:
                _error(f"Environment variable {proxy_api_key_env} not set")
                raise typer.Exit(1)
            logger.debug(f"Using API key from {proxy_api_key_env}")
        else:
            # Use default provider env vars
            if provider == "openai" or not provider:
                api_key = os.getenv("OPENAI_API_KEY")

        # Only configure the selected provider (or openai as default)
        target_provider = provider or "openai"
        if target_provider == "openai":
            provider_configs["openai"] = ProviderConfig(
                name="openai",
                api_key=api_key,
                base_url=proxy_base_url,
                enabled=True
            )

    # Initialize client
    logger.debug("Initializing DeepResearchClient")
    client = DeepResearchClient(
        cache_config=cache_config, provider_configs=provider_configs)

    # An explicit list is an ordering instruction, so it replaces the
    # automatic one rather than adding to it.
    fallback_request: Union[bool, List[str]] = (
        list(fallback_provider) if fallback_provider else fallback
    )

    # Check if any providers are available
    available_providers = client.get_available_providers()
    if not available_providers:
        # A provider named on its own has a fix of its own, which the list of
        # keys to set would bury -- or leave out, for an install.
        if provider and not fallback_request and client.knows_provider(provider):
            _exit_provider_unavailable(client, provider)
        _echo_no_providers_message(client, err=True)
        raise typer.Exit(1)

    # Show available providers
    if provider:
        if provider not in available_providers:
            # A name that is not a provider at all is a typo, and the remedy
            # for a typo is the list of names that exist. Standing down for one
            # would replace that list with a bare "not found" from inside the
            # loop, and assert on the way past that the provider was merely
            # unconfigured -- which is the error 89e5840 rejected in the other
            # direction. The client answers the distinction; asking it here is
            # what keeps the two surfaces from drifting.
            if not client.knows_provider(provider):
                _error(
                    f"Provider '{provider}' not available. Available: {', '.join(available_providers)}")
                raise typer.Exit(1)
            if not fallback_request:
                # A known name needs the fix, not the list of other names.
                _exit_provider_unavailable(client, provider)
            # "Not configured" is one of the failures a fallback exists to
            # handle, and the client treats it as one. Ending the run here
            # would make the CLI refuse what the library allows, and would
            # drop the provider from the trail the report is supposed to
            # carry. If nothing else can take the work either, the client
            # raises and the run still fails -- with every attempt recorded.
            _warn(
                f"Provider '{provider}' is not configured; continuing because a fallback was requested"
            )
        else:
            logger.info(f"Using provider: {provider}")
    else:
        logger.info(f"Available providers: {', '.join(available_providers)}")
        if effective_options.provider_hint:
            logger.info(f"Using: {effective_options.provider_hint}")

    for warning in effective_options.warnings:
        _warn(warning)

    # The same number means different things to different providers, so say
    # which one this run gets. A provider that honours no timeout is refused
    # by the client, whose message the ValueError handler below prints.
    if timeout is not None and effective_options.provider_hint:
        meaning = load_provider_class(effective_options.provider_hint).timeout_meaning
        if meaning:
            logger.info(
                f"Timeout {timeout}s for {effective_options.provider_hint}: {meaning}"
            )

    # Build publication metadata if any provided
    metadata: Optional[dict] = None
    if title or abstract or keyword or author or contributor:
        metadata = {}
        if title:
            metadata['title'] = title
        if abstract:
            metadata['abstract'] = abstract
        if keyword:
            metadata['keywords'] = keyword
        if author:
            metadata['author'] = author
        if contributor:
            metadata['contributors'] = contributor

    if not validate_references:
        # Compared against the option default rather than truthiness, so that a
        # falsy-but-explicit value such as --validation-email "" still warns.
        unused_validation_flags: tuple[tuple[str, object, object], ...] = (
            ("--validation-cache-dir", validation_cache_dir, None),
            ("--validation-email", validation_email, None),
            ("--validation-full-text", validation_full_text, False),
            ("--validation-max-references", validation_max_references, None),
            ("--validation-skip-prefix", validation_skip_prefix, None),
            ("--validation-rate-limit-delay", validation_rate_limit_delay, None),
            ("--validation-no-relevance", validation_relevance, True),
            ("--validation-trust-cache", validation_trust_cache, False),
        )
        for flag_name, flag_value, default in unused_validation_flags:
            if flag_value != default:
                _warn(f"{flag_name} has no effect with --no-validate-references")

    ontologies = None
    if ontology_config is not None:
        from .ontologies import OntologyConfig

        try:
            ontologies = OntologyConfig.from_file(ontology_config)
        except ValueError as exc:
            _error(str(exc))
            raise typer.Exit(1)
        if term_oak_config is not None:
            _warn("--term-oak-config is ignored with --ontology-config, which says how each ontology is looked up")
        validate_terms = True

    if not validate_terms:
        unused_term_flags: tuple[tuple[str, object, object], ...] = (
            ("--term-adapter", term_adapter, None),
            ("--term-oak-config", term_oak_config, None),
            ("--term-cache-dir", term_cache_dir, None),
            ("--term-offline", term_offline, False),
            ("--term-max-terms", term_max_terms, None),
            ("--term-skip-prefix", term_skip_prefix, None),
            ("--no-term-labels", term_labels, True),
        )
        for flag_name, flag_value, default in unused_term_flags:
            if flag_value != default:
                _warn(f"{flag_name} has no effect without --validate-terms or --ontology-config")

    if not validate_references and not validate_terms and fail_on_unresolved:
        _warn(
            "--fail-on-unresolved has no effect with --no-validate-references "
            "and no term validation"
        )

    # Checked before the provider call: discovering a missing extra after a run
    # that took minutes and real money would be a poor trade.
    if validate_references:
        from .validation import INSTALL_HINT, validator_is_available

        if not validator_is_available():
            _error(INSTALL_HINT)
            raise typer.Exit(1)

    if validate_terms:
        from .validation import TERM_INSTALL_HINT, term_validator_is_available

        if not term_validator_is_available():
            _error(TERM_INSTALL_HINT)
            raise typer.Exit(1)

    logger.info("Researching...")

    try:
        # Perform research
        logger.debug(f"Starting research with query: {query[:100]}...")
        result = client.research(
            query,
            provider,
            template_info,
            effective_options.model,
            provider_params,
            metadata,
            fallback_request,
            timeout,
            ontologies,
        )

        # Show cache status
        if result.cached:
            logger.info("Result retrieved from cache")
        else:
            logger.info(f"Research completed using {result.provider}")

        # The client already warned that someone else produced this. Restating
        # it here made one fallback emit the same sentence twice; what the CLI
        # adds is the trail, so that is all it prints. render_trail owns the
        # console-versus-report split that used to be argued here.
        if result.fell_back:
            # One warning, so only its first line carries the prefix; the
            # trail beneath reads as its body, as the failure path's does
            # under its error. Prefixing each line would split it into many.
            _warn(
                "Providers tried:\n"
                + ProviderAttempt.render_trail(result.provider_attempts)
            )

        # Determine if we're separating citations
        should_separate_citations = separate_citations is not None

        if output:
            _write_result_artifacts(result, output)

        # Format output using processor
        logger.debug("Formatting research result")
        output_content = processor.format_research_result(
            result,
            separate_citations=should_separate_citations,
        )

        # Output result
        if output:
            output.write_text(output_content, encoding='utf-8')
            logger.info(f"Result saved to: {output}")

            # Save separate citations file if requested
            if should_separate_citations and result.citations:
                # Use provided path or default to output.citations.md
                if isinstance(separate_citations, Path):
                    citations_output = separate_citations
                else:
                    citations_output = output.with_suffix('.citations.md')

                citations_content = processor.format_citations_only(result)
                citations_output.write_text(
                    citations_content, encoding='utf-8')
                logger.info(f"Citations saved to: {citations_output}")

            # Show citation count
            if result.citations:
                logger.info(f"Found {len(result.citations)} citations")
        else:
            # For stdout output, handle separate citations differently
            if should_separate_citations and result.citations:
                typer.echo("\n" + "="*60)
                typer.echo(output_content)
                typer.echo("\n" + "="*60)
                typer.echo("CITATIONS:")
                typer.echo("="*60)
                typer.echo(processor.format_citations_only(result))
            else:
                typer.echo("\n" + "="*60)
                typer.echo(output_content)

    except TimeoutError as exc:
        # Before ValueError and OSError, both of which a provider timeout now
        # subclasses: ProviderTimeoutError is a ProviderError (hence ValueError)
        # so it carries the fallback trail, and a TimeoutError (hence OSError)
        # so a run that ran out of time is reported as a timeout -- not, as
        # OSError once did, a bare "Filesystem error: " with no detail. Edison's
        # EdisonTaskTimeoutError and a plain asyncio wait_for land here too.
        exc_text = str(exc)
        detail = f": {exc_text}" if exc_text else ""
        # A ProviderTimeoutError already names --timeout in its own remedy, so
        # appending the generic hint would print --timeout twice. Add the hint
        # only for a bare TimeoutError (Edison's EdisonTaskTimeoutError or an
        # asyncio wait_for), whose text carries no such pointer. Either way
        # --timeout ends up in the line exactly once.
        hint = "" if "--timeout" in exc_text else (
            " Use --timeout to allow longer; what it limits depends on the "
            "provider (see docs/reference/providers.md)"
        )
        _error(f"Research timed out{detail}.{hint}")
        # A timeout is not fallback-worthy, so the trail is usually empty; shown
        # when present for the same reason the ValueError handler shows it.
        attempts = getattr(exc, "provider_attempts", ())
        if attempts:
            _stderr("Providers tried:\n" + ProviderAttempt.render_trail(attempts))
        logger.debug("Exception details:", exc_info=True)
        raise typer.Exit(1)
    except ValueError as exc:
        _error(str(exc))
        # The trail is on the error whenever the run ended on a failure it
        # could not follow -- which is not only the last candidate, since a
        # 429 or an unclassified error ends the run wherever it lands. Without
        # this the CLI would say more about who was tried when a fallback
        # *worked* than when it did not, which is backwards: the failed run is
        # where an operator needs it. getattr, because an unclassified failure
        # carries no such attribute -- the client logs the trail in that case.
        #
        # The guard matters: an ordinary single-provider failure carries an
        # empty trail, and a bare "Providers tried:" header under it would be
        # noise. Deleting it is a visible regression, so a test pins it.
        attempts = getattr(exc, "provider_attempts", ())
        if attempts:
            # The last entry restates the error line above, minus its `Try:`
            # suffix. Dropping it would make the list stop short of the
            # failure that ended the run, so the repetition is the lesser
            # cost -- unlike the success path, where the duplicated sentence
            # carried nothing the trail did not.
            _stderr("Providers tried:\n" + ProviderAttempt.render_trail(attempts))
        raise typer.Exit(1)
    except OSError as exc:
        _error(f"Filesystem error: {exc}")
        logger.debug("Exception details:", exc_info=True)
        raise typer.Exit(1)

    # Before validation, not after it: the provider's explanation of why it
    # could not answer has nothing worth validating, the lookups would cost
    # network calls, and a validation failure (exit 3) would otherwise mask
    # the more fundamental one.
    _exit_if_unsuccessful(result)

    if not validate_references and not validate_terms:
        return

    # Validation runs only after the report has been written or printed. It is
    # network-bound and can fail long after the expensive part of the run has
    # succeeded; losing a report that cost minutes and real money to an NCBI
    # outage would be a poor trade for a citation check.
    validation_report = None
    reference_failure: Optional["ValidationFailure"] = None
    if validate_references:
        reference_validator = _build_reference_validator(
            cache_dir=validation_cache_dir,
            email=validation_email,
            full_text=validation_full_text,
            max_references=validation_max_references,
            skip_prefix=validation_skip_prefix,
            rate_limit_delay=validation_rate_limit_delay,
            check_relevance=validation_relevance,
            trust_cache=validation_trust_cache,
        )
        logger.info("Validating references...")
        try:
            validation_report = reference_validator.validate_result(result)
        except (OSError, ValueError) as exc:
            # urllib raises OSError subclasses for network failures. The report is
            # already saved, so report the real cause rather than letting it surface
            # as a filesystem error.
            reference_failure = _validation_failure("reference", exc, output)
        else:
            _echo_validation_summary(validation_report)

    term_report = None
    term_failure: Optional["ValidationFailure"] = None
    if validate_terms:
        term_validator = _build_term_validator(
            adapter=term_adapter,
            cache_dir=term_cache_dir,
            oak_config=term_oak_config,
            offline=term_offline,
            max_terms=term_max_terms,
            skip_prefix=term_skip_prefix,
            check_labels=term_labels,
            ontologies=ontologies,
        )
        logger.info("Validating ontology terms...")
        from .validation import lookup_error_types

        try:
            term_report = term_validator.validate_result(result)
        except (OSError, ValueError) + lookup_error_types() as exc:
            # The report is already saved, so an unreachable ontology service
            # costs the term results, not the research.
            term_failure = _validation_failure("term", exc, output)
        else:
            _echo_term_validation_summary(term_report)

    # A validator that failed is still written, as a record of the failure in
    # place of its results (#124): stderr and the exit code are gone once the
    # file is committed, and without it the report would read as if validation
    # had never been asked for. Each validator that succeeded is written as
    # usual, and the run exits 3 afterwards.
    reference_section = validation_report if validation_report is not None else reference_failure
    term_section = term_report if term_report is not None else term_failure
    validated_content = processor.format_research_result(
        result,
        separate_citations=should_separate_citations,
        reference_validation=reference_section,
        term_validation=term_section,
    )
    if output:
        try:
            output.write_text(validated_content, encoding='utf-8')
        except OSError as exc:
            # The report without its validation sections is already on disk, so
            # this loses the sections, not the research.
            _error(f"Could not add the validation section to {output}: {exc}")
            logger.debug("Exception details:", exc_info=True)
            raise typer.Exit(1)
        logger.info(f"Validation results added to: {output}")
    else:
        for section in (reference_section, term_section):
            if section is not None:
                typer.echo("\n" + "=" * 60)
                typer.echo(section.to_markdown())

    if reference_failure is not None or term_failure is not None:
        raise typer.Exit(3)
    if not fail_on_unresolved:
        return
    if validation_report is not None and validation_report.has_confabulations:
        _error("Reference validation found unresolved references or unsupported quotes")
        raise typer.Exit(2)
    if term_report is not None and term_report.has_problems:
        _error("Term validation found unresolved or mislabelled terms")
        raise typer.Exit(2)


@app.command(name="validate-references")
def validate_references_command(
    files: Annotated[List[Path], typer.Argument(
        help="Markdown report file(s) to validate")],
    check_quotes: Annotated[bool, typer.Option(
        "--check-quotes/--no-check-quotes",
        help="Also check quoted claims against the text of the reference they cite")] = True,
    check_relevance: Annotated[bool, typer.Option(
        "--check-relevance/--no-check-relevance",
        help="Also weigh each resolved reference against the report's own vocabulary, to flag citations that exist but look off topic (free: no extra lookups)")] = True,
    cache_dir: Annotated[Optional[Path], typer.Option(
        "--cache-dir", help="Directory for cached reference lookups (default: ~/.deep_research_cache/references)")] = None,
    email: Annotated[Optional[str], typer.Option(
        "--email", help="Contact email for the NCBI Entrez API (defaults to $NCBI_EMAIL)")] = None,
    full_text: Annotated[bool, typer.Option(
        "--full-text", help="Fetch full text as well as abstracts (~23x slower, better quote checks)")] = False,
    max_references: Annotated[Optional[int], typer.Option(
        "--max-references", min=1, help="Stop after validating this many references per file")] = None,
    skip_prefix: Annotated[Optional[List[str]], typer.Option(
        "--skip-prefix", help="Identifier prefix to report as unverifiable instead of resolving (repeatable)")] = None,
    rate_limit_delay: Annotated[Optional[float], typer.Option(
        "--rate-limit-delay", min=0.0, help="Seconds to wait between lookups (default: 0.5)")] = None,
    trust_cache: Annotated[bool, typer.Option(
        "--trust-cache", help="Use references already in --cache-dir (default: ~/.deep_research_cache/references) exactly as they are on disk, never re-fetching or rewriting them; new references are still fetched and cached. For a cache committed to version control")] = False,
    in_place: Annotated[bool, typer.Option(
        "--in-place", help="Replace or append the validation section in each input file")] = False,
    output: Annotated[Optional[Path], typer.Option(
        "--output", help="Write the markdown validation report to this file (single input file only)")] = None,
    json_output: Annotated[Optional[Path], typer.Option(
        "--json", help="Write the validation report as JSON to this file (single input file only)")] = None,
    fail_on_unresolved: Annotated[bool, typer.Option(
        "--fail-on-unresolved", help="Exit non-zero if any reference fails to resolve or any quote is unsupported")] = False,
):
    """Check that the references cited in a report actually exist.

    Every PMID and DOI in the report is resolved against PubMed, Crossref and
    DataCite; identifiers that do not resolve are flagged as likely
    confabulations. Quotes attributed to a reference are additionally checked
    against the text of that reference, and every resolved record is weighed
    against the report's own vocabulary so that a citation which exists but is
    about an unrelated subject is flagged too.

    Requires the optional 'validation' extra:
    pip install "deep_research_client[validation]"

    \b
    Examples:
      # Validate a saved report
      deep-research-client validate-references report.md

      # Validate several reports and append the results to each
      deep-research-client validate-references reports/*.md --in-place

      # Fail a pipeline when any citation is fabricated
      deep-research-client validate-references report.md --fail-on-unresolved

      # Existence checks only, no quote checking, capped at 20 references
      deep-research-client validate-references report.md --no-check-quotes --max-references 20
    """
    from .markdown_parser import parse_frontmatter
    from .validation import VALIDATION_SECTION_HEADING, render_with_sections, split_validation_sections

    if not files:
        _error("Provide at least one markdown file to validate")
        raise typer.Exit(1)

    if len(files) > 1 and (output or json_output):
        _error("--output and --json require exactly one input file")
        raise typer.Exit(1)

    missing = [f for f in files if not f.is_file()]
    if missing:
        for path in missing:
            _error(f"File not found: {path}")
        raise typer.Exit(1)

    validator = _build_reference_validator(
        cache_dir=cache_dir,
        email=email,
        full_text=full_text,
        max_references=max_references,
        skip_prefix=skip_prefix,
        rate_limit_delay=rate_limit_delay,
        check_relevance=check_relevance,
        trust_cache=trust_cache,
    )

    any_problems = False

    for path in files:
        # Both kinds of section come off before extraction, so a previous run's
        # output is never re-read as report content; the term section is kept
        # aside so that writing this one back does not delete it.
        content, existing_sections = split_validation_sections(
            path.read_text(encoding="utf-8")
        )
        # Scan the whole body rather than the Output section alone: identifiers
        # routinely appear in the Citations section and in provider-specific
        # sections that sit alongside it.
        frontmatter, body = parse_frontmatter(content)

        logger.info(f"Validating references in {path}")
        try:
            report = validator.validate_markdown(body, check_quotes=check_quotes)
        except (OSError, ValueError) as exc:
            # urllib raises OSError subclasses for network failures. Reported as
            # what it is, rather than as a filesystem problem or a traceback.
            # OSError covers network failures (urllib raises subclasses of it);
            # ValueError covers a malformed cached record. Neither should reach
            # the user as a traceback when every neighbouring path exits cleanly.
            _error(f"Reference validation failed: {exc}")
            logger.debug("Exception details:", exc_info=True)
            raise typer.Exit(3)
        _echo_validation_summary(report)
        any_problems = any_problems or report.has_confabulations

        markdown_report = report.to_markdown()

        try:
            if in_place:
                updated = _refresh_validation_frontmatter(
                    content, frontmatter, report.summary()
                )
                path.write_text(
                    render_with_sections(
                        updated,
                        existing_sections,
                        VALIDATION_SECTION_HEADING,
                        markdown_report,
                    ),
                    encoding="utf-8",
                )
                logger.info(f"Wrote validation section to {path}")

            if output:
                output.write_text(markdown_report, encoding="utf-8")
                logger.info(f"Validation report written to {output}")

            if json_output:
                json_output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
                logger.info(f"Validation report written to {json_output}")
        except OSError as exc:
            _error(f"Filesystem error: {exc}")
            logger.debug("Exception details:", exc_info=True)
            raise typer.Exit(1)

        if not in_place and not output and not json_output:
            typer.echo(markdown_report)

    if fail_on_unresolved and any_problems:
        _error("Reference validation found unresolved references or unsupported quotes")
        raise typer.Exit(2)


@app.command(name="validate-terms")
def validate_terms_command(
    files: Annotated[List[Path], typer.Argument(
        help="Markdown report file(s) to validate")],
    check_labels: Annotated[bool, typer.Option(
        "--check-labels/--no-check-labels",
        help="Also compare the label written beside each CURIE with the term's own label (free: no extra lookups)")] = True,
    adapter: Annotated[Optional[str], typer.Option(
        "--adapter", help="OAK adapter to resolve terms through (default: ols:; use sqlite:obo: to download each ontology once and answer locally)")] = None,
    oak_config: Annotated[Optional[Path], typer.Option(
        "--oak-config", help="oak_config.yaml mapping prefixes to adapters, for ontologies the default adapter does not serve")] = None,
    ontology_config: Annotated[Optional[Path], typer.Option(
        "--ontology-config", exists=True, dir_okay=False, help="Ontology config the report was researched with (see research --ontology-config): check only its ontologies, through its adapters, and report terms from any other ontology as not configured. Replaces --oak-config")] = None,
    cache_dir: Annotated[Optional[Path], typer.Option(
        "--cache-dir", help="Directory for cached term labels (default: ./terms_cache)")] = None,
    offline: Annotated[bool, typer.Option(
        "--offline", help="Resolve only from the label cache, never reaching the network; uncached terms are reported as unverifiable")] = False,
    max_terms: Annotated[Optional[int], typer.Option(
        "--max-terms", min=1, help="Stop after validating this many terms per file")] = None,
    skip_prefix: Annotated[Optional[List[str]], typer.Option(
        "--skip-prefix", help="CURIE prefix to report as unverifiable instead of resolving (repeatable)")] = None,
    in_place: Annotated[bool, typer.Option(
        "--in-place", help="Replace or append the term validation section in each input file")] = False,
    output: Annotated[Optional[Path], typer.Option(
        "--output", help="Write the markdown validation report to this file (single input file only)")] = None,
    json_output: Annotated[Optional[Path], typer.Option(
        "--json", help="Write the validation report as JSON to this file (single input file only)")] = None,
    fail_on_unresolved: Annotated[bool, typer.Option(
        "--fail-on-unresolved", help="Exit non-zero if any term fails to resolve or is named as a different term")] = False,
):
    """Check that the ontology terms cited in a report are the terms it names.

    Every CURIE in the report is resolved through OAK, and the label the report
    wrote beside it is compared with the term's own label. Identifiers that do
    not resolve are flagged as likely confabulations; identifiers that resolve to
    a term the report calls something else are flagged too, which existence
    checking alone cannot see - NCIT:C16814 is a real term, and it means
    Malaysia.

    Requires the optional 'terms' extra:
    pip install "deep_research_client[terms]"

    \b
    Examples:
      # Validate a saved report
      deep-research-client validate-terms report.md

      # Validate several reports and append the results to each
      deep-research-client validate-terms reports/*.md --in-place

      # Fail a pipeline when a term is invented or mislabelled
      deep-research-client validate-terms report.md --fail-on-unresolved

      # Bulk work: download each ontology once, then answer locally
      deep-research-client validate-terms reports/*.md --adapter sqlite:obo:
    """
    from .markdown_parser import parse_frontmatter
    from .validation import (
        TERM_VALIDATION_SECTION_HEADING,
        lookup_error_types,
        render_with_sections,
        split_validation_sections,
    )

    if not files:
        _error("Provide at least one markdown file to validate")
        raise typer.Exit(1)

    if len(files) > 1 and (output or json_output):
        _error("--output and --json require exactly one input file")
        raise typer.Exit(1)

    missing = [f for f in files if not f.is_file()]
    if missing:
        for path in missing:
            _error(f"File not found: {path}")
        raise typer.Exit(1)

    ontologies = None
    if ontology_config is not None:
        from .ontologies import OntologyConfig

        try:
            ontologies = OntologyConfig.from_file(ontology_config)
        except ValueError as exc:
            _error(str(exc))
            raise typer.Exit(1)
        if oak_config is not None:
            _warn("--oak-config is ignored with --ontology-config, which says how each ontology is looked up")

    validator = _build_term_validator(
        adapter=adapter,
        cache_dir=cache_dir,
        oak_config=oak_config,
        offline=offline,
        max_terms=max_terms,
        skip_prefix=skip_prefix,
        check_labels=check_labels,
        ontologies=ontologies,
    )
    lookup_errors = (OSError, ValueError) + lookup_error_types()

    any_problems = False

    for path in files:
        # As above: strip both for extraction, keep the reference section aside
        # so writing this one back leaves it, and its frontmatter summary,
        # describing something still in the file.
        content, existing_sections = split_validation_sections(
            path.read_text(encoding="utf-8")
        )
        frontmatter, body = parse_frontmatter(content)

        logger.info(f"Validating terms in {path}")
        try:
            report = validator.validate_markdown(body)
        except lookup_errors as exc:
            # OSError covers network failures (urllib raises subclasses of it);
            # ValueError covers a malformed cached record; the resolver's own
            # outage error covers a rate-limited or erroring ontology service,
            # which it raises rather than reporting the term as absent. None of
            # them should reach the user as a traceback when every neighbouring
            # path exits cleanly.
            _error(f"Term validation failed: {exc}")
            logger.debug("Exception details:", exc_info=True)
            raise typer.Exit(3)
        _echo_term_validation_summary(report)
        any_problems = any_problems or report.has_problems

        markdown_report = report.to_markdown()

        try:
            if in_place and report.service_unreachable_terms and report.resolvable_count == 0:
                # A total outage learned nothing; do not overwrite a good existing
                # section with an all-unverifiable one (#111). Leave the file as it
                # is and tell the user to re-run when the service is reachable.
                _warn(
                    f"Skipped the --in-place update of {path}: the ontology service was "
                    "unreachable for every term, so any existing validation section was "
                    "left untouched. Re-run when the service is reachable."
                )
            elif in_place:
                updated = _refresh_validation_frontmatter(
                    content, frontmatter, report.summary(), key="term_validation"
                )
                path.write_text(
                    render_with_sections(
                        updated,
                        existing_sections,
                        TERM_VALIDATION_SECTION_HEADING,
                        markdown_report,
                    ),
                    encoding="utf-8",
                )
                logger.info(f"Wrote term validation section to {path}")

            if output:
                output.write_text(markdown_report, encoding="utf-8")
                logger.info(f"Validation report written to {output}")

            if json_output:
                json_output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
                logger.info(f"Validation report written to {json_output}")
        except OSError as exc:
            _error(f"Filesystem error: {exc}")
            logger.debug("Exception details:", exc_info=True)
            raise typer.Exit(1)

        if not in_place and not output and not json_output:
            typer.echo(markdown_report)

    if fail_on_unresolved and any_problems:
        _error("Term validation found unresolved or mislabelled terms")
        raise typer.Exit(2)


def _emit_retrieved_result(
    result: ResearchResult,
    output: Optional[Path],
    separate_citations: Optional[Path],
) -> None:
    """Write or print a report fetched from a provider by id.

    Shared by the commands that retrieve an existing run rather than start one.

    Args:
        result: The retrieved report.
        output: File to write it to, or None to print it.
        separate_citations: Where to put the citations on their own, if anywhere.
    """
    processor = ResearchProcessor()
    should_separate_citations = separate_citations is not None

    if output:
        _write_result_artifacts(result, output)

    output_content = processor.format_research_result(
        result,
        separate_citations=should_separate_citations,
    )

    if output:
        output.write_text(output_content, encoding="utf-8")
        logger.info(f"Result saved to: {output}")

        if should_separate_citations and result.citations:
            if isinstance(separate_citations, Path):
                citations_output = separate_citations
            else:
                citations_output = output.with_suffix('.citations.md')

            citations_content = processor.format_citations_only(result)
            citations_output.write_text(citations_content, encoding="utf-8")
            logger.info(f"Citations saved to: {citations_output}")

        if result.citations:
            logger.info(f"Found {len(result.citations)} citations")
        if result.artifacts:
            logger.info(f"Recovered {len(result.artifacts)} artifacts")
    else:
        typer.echo("\n" + "=" * 60)
        typer.echo(output_content)
        if should_separate_citations and result.citations:
            typer.echo("\n" + "=" * 60)
            typer.echo("CITATIONS:")
            typer.echo("=" * 60)
            typer.echo(processor.format_citations_only(result))


@app.command()
def edison_trajectory(
    trajectory_id: Annotated[str, typer.Argument(help="Existing Edison trajectory/task ID")],
    output: Annotated[Optional[Path], typer.Option(
        help="Output file path (prints to stdout if not provided)")] = None,
    separate_citations: Annotated[Optional[Path], typer.Option(
        "--separate-citations", help="Save citations to separate file (optional path, defaults to output.citations.md)")] = None,
):
    """Retrieve an existing Edison trajectory report and artifacts by ID."""
    from .models import ProviderConfig
    from .providers.falcon import FalconProvider

    api_key = os.getenv("EDISON_API_KEY") or os.getenv("FUTUREHOUSE_API_KEY")
    if not api_key:
        _error("EDISON_API_KEY is required to retrieve an Edison trajectory")
        raise typer.Exit(1)

    provider = FalconProvider(ProviderConfig(name="falcon", api_key=api_key, enabled=True))

    try:
        result = provider.retrieve_trajectory(trajectory_id)
        _emit_retrieved_result(result, output, separate_citations)
    except Exception as e:
        _error(str(e))
        logger.debug("Exception details:", exc_info=True)
        raise typer.Exit(1)

    # Outside the try: typer.Exit is a RuntimeError, which the handler above
    # would report as an error and turn into exit 1.
    _exit_if_unsuccessful(result)


@app.command()
def toxindex_conversation(
    conversation_id: Annotated[str, typer.Argument(help="Existing ToxIndex Sage conversation ID")],
    output: Annotated[Optional[Path], typer.Option(
        help="Output file path (prints to stdout if not provided)")] = None,
    separate_citations: Annotated[Optional[Path], typer.Option(
        "--separate-citations", help="Save citations to separate file (optional path, defaults to output.citations.md)")] = None,
):
    """Retrieve a finished ToxIndex Sage conversation as a report, by ID.

    ToxIndex has no API route that submits a question yet, so ask Sage in the
    ToxIndex app and fetch the answer here.
    """
    from .models import ProviderConfig
    from .providers.toxindex import TOXINDEX_API_KEY_VAR, ToxIndexProvider

    api_key = os.getenv(TOXINDEX_API_KEY_VAR)
    if not api_key:
        _error(f"{TOXINDEX_API_KEY_VAR} is required to retrieve a ToxIndex conversation")
        raise typer.Exit(1)

    provider = ToxIndexProvider(ProviderConfig(
        name="toxindex", api_key=api_key, base_url=os.getenv("TOXINDEX_BASE_URL"),
    ))

    try:
        result = asyncio.run(provider.retrieve_conversation(conversation_id))
        _emit_retrieved_result(result, output, separate_citations)
    except Exception as e:
        _error(str(e))
        logger.debug("Exception details:", exc_info=True)
        raise typer.Exit(1)

    # Outside the try, as in edison_trajectory: typer.Exit is a RuntimeError.
    _exit_if_unsuccessful(result)


class TranscriptStatsFormat(str, Enum):
    """Output formats for the transcript-stats command."""

    MARKDOWN = "markdown"
    JSON = "json"
    TEXT = "text"


@app.command(name="transcript-stats")
def transcript_stats_command(
    paths: Annotated[List[Path], typer.Argument(
        help="Transcript JSON files, or directories searched for *transcript*.json")],
    output_format: Annotated[TranscriptStatsFormat, typer.Option(
        "--format", help="Output format")] = TranscriptStatsFormat.MARKDOWN,
    output: Annotated[Optional[Path], typer.Option(
        help="Write to this file instead of stdout")] = None,
):
    """Summarize what an agent did, from its saved transcripts.

    Mines agent transcripts for the shape of a run: which tools were called
    and how often, which skills fired, what failed, which shell programs and
    web searches were used, and which declared tools were never touched.

    Transcripts are preserved by providers that support artifact selection;
    for OpenScientist they need `--param artifact_keep_runtime=true`, since
    they are dropped by default.
    """
    from .transcript_stats import summarize_paths

    try:
        stats = summarize_paths(paths)
    except (OSError, ValueError) as e:
        # OSError covers an unreadable file as well as a missing one, matching
        # the --output path below; FileNotFoundError is one of its subclasses,
        # as json.JSONDecodeError is of ValueError.
        _error(f"Could not read transcripts: {e}")
        raise typer.Exit(1)

    if not stats.entries:
        _warn("No transcript entries found in the given paths")

    if output_format is TranscriptStatsFormat.JSON:
        content = stats.model_dump_json(indent=2)
    elif output_format is TranscriptStatsFormat.TEXT:
        content = _format_transcript_stats_text(stats)
    else:
        content = stats.render_markdown()

    if output:
        try:
            output.write_text(content, encoding="utf-8")
        except OSError as e:
            # Match the command's other failure paths: a missing directory
            # exits 1 rather than raising a traceback at the user.
            _error(f"Could not write {output}: {e}")
            raise typer.Exit(1)
        logger.info(f"Transcript summary saved to: {output}")
    else:
        typer.echo(content)


def _format_transcript_stats_text(stats: "TranscriptStats") -> str:
    """Render a transcript summary as compact terminal text."""
    lines = [
        f"transcripts   {len(stats.sources)}",
        f"entries       {stats.entries}",
        f"tool calls    {stats.tool_calls} ({len(stats.tools)} distinct, "
        f"{stats.failed_tool_calls} failed)",
    ]
    if stats.tools:
        width = max(len(tool.name) for tool in stats.tools)
        lines.append("")
        lines.append("tools:")
        lines.extend(
            f"  {tool.name:<{width}}  {tool.calls:>4}"
            + (f"  ({tool.failures} failed)" if tool.failures else "")
            for tool in stats.tools
        )
    if stats.skill_counts:
        lines.append("")
        lines.append("skills:")
        lines.extend(f"  {skill}  {count}" for skill, count in stats.skill_counts.items())
    if stats.shell_commands:
        lines.append("")
        lines.append(
            "shell:  "
            + ", ".join(f"{p} ({c})" for p, c in stats.shell_commands.items())
        )
    if stats.web_searches:
        # Same guard as the markdown renderer: "1 (1 distinct)" reads as though
        # something had been deduplicated.
        total = sum(stats.web_search_counts.values())
        distinct = len(stats.web_searches)
        suffix = f" ({distinct} distinct)" if total != distinct else ""
        lines.append("")
        lines.append(f"web searches:  {total}{suffix}")
    unused = stats.unused_available_tools
    if unused:
        lines.append("")
        lines.append(f"declared but unused ({len(unused)}):  " + ", ".join(unused))
    return "\n".join(lines)


@app.command()
def providers(
    show_params: Annotated[bool, typer.Option(
        "--show-params", help="Show available parameters for each provider")] = False,
    provider: Annotated[Optional[str], typer.Option(
        help="Show details for specific provider only")] = None,
    check: Annotated[bool, typer.Option(
        "--check",
        help="Probe each configured provider with a cheap live call to see if it is reachable (credit balance is not yet checked)")] = False,
):
    """List available research providers and their parameters."""
    from .provider_params import PROVIDER_PARAMS_REGISTRY

    logger.debug("Initializing client to check providers")
    client = DeepResearchClient()

    if check:
        if show_params:
            # About this run, not part of the health report, so it stays out
            # of a redirected report.
            _warn("--show-params has no effect with --check; ignoring it.")
        _check_provider_health(client, provider)
        return

    available = client.get_available_providers()

    if provider:
        # Show details for specific provider
        if provider not in PROVIDER_PARAMS_REGISTRY:
            _report_unknown_provider(provider)
            raise typer.Exit(1)

        # One provider, so ask its class directly rather than building the
        # stub and credential lists for all of them.
        provider_class = load_provider_class(provider)
        is_stub = provider_class.stub_reason is not None
        is_available = provider in available
        if is_available:
            status = "Available"
        elif is_stub:
            # A stub is not credential-blocked; no key would make it work.
            status = "Not available (stub - no upstream API yet)"
        elif provider_class.credential_env_var:
            status = "Not available (missing API key)"
        else:
            # Not every hint is a credential: claude_code needs a binary and
            # mock an opt-in variable, so keying on table membership made the
            # header contradict the line printed directly beneath it.
            status = "Not available"
        typer.echo(f"Provider: {provider} - {status}")

        if not is_available:
            # One helper for both paths, so the two cannot drift into two
            # answers for the same provider again. The label still varies:
            # nothing is "required" of a reader whose provider has no upstream.
            label = "Status" if is_stub else "Required"
            typer.echo(f"{label}: {client.unregistered_reason(provider)}")

        # Show parameters
        params_class = PROVIDER_PARAMS_REGISTRY[provider]
        typer.echo(f"\nAvailable parameters for {provider}:")
        for field_name, field_info in params_class.model_fields.items():
            if field_name == "model":
                continue  # Skip the base model field

            default_val = field_info.default
            if hasattr(default_val, '__name__'):  # It's a function/factory
                default_str = "(default factory)"
            elif default_val is None:
                default_str = "(optional)"
            else:
                default_str = f"(default: {default_val})"

            typer.echo(
                f"  --param {field_name}=VALUE  {field_info.description} {default_str}")

        return

    if available:
        logger.info(f"Found {len(available)} available providers")
        typer.echo("Available providers:")
        for prov in available:
            typer.echo(f"  {prov}")

        if show_params:
            typer.echo("\nProvider parameters (use --param key=value):")
            for prov in available:
                if prov in PROVIDER_PARAMS_REGISTRY:
                    params_class = PROVIDER_PARAMS_REGISTRY[prov]
                    typer.echo(f"\n  {prov}:")
                    for field_name, field_info in params_class.model_fields.items():
                        if field_name == "model":
                            continue
                        typer.echo(
                            f"    {field_name}: {field_info.description}")

        missing_credential_providers = _credential_hints_to_offer(client)
        if missing_credential_providers:
            typer.echo("\nUnavailable providers requiring credentials:")
            _echo_credential_hints(missing_credential_providers)

    else:
        # One stream, so the heading and its lists stay together -- the failure
        # _echo_no_providers_message exists to prevent.
        _echo_no_providers_message(client)

    # Common to both arms: what differs above is only what is said about
    # credentials.
    _echo_other_unavailable_hints(client)
    _echo_stub_hints()

    if not show_params and not provider:
        typer.echo(
            "\nUse --show-params to see available parameters for each provider")
        typer.echo(
            "Use --provider <name> to see detailed info for a specific provider")


@app.command()
def clear_cache():
    """Clear all cached research results."""
    logger.debug("Clearing cache")
    client = DeepResearchClient()
    count = client.clear_cache()
    logger.info(f"Cleared {count} cached files")


def _format_size(size_bytes: int) -> str:
    """Format byte size as human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes}B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f}KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f}MB"


def _format_cache_entry(info: dict, detailed: bool = False, show_query: bool = True) -> str:
    """Format a cache entry for display."""
    from datetime import datetime

    lines = []

    # Basic line: filename with provider tag
    provider = info.get("provider", "?")
    name = info["name"]

    # Format modified time
    modified_ts = info.get("modified", 0)
    modified_dt = datetime.fromtimestamp(modified_ts)
    modified_str = modified_dt.strftime("%Y-%m-%d %H:%M")

    size_str = _format_size(info.get("size_bytes", 0))

    if detailed:
        lines.append(f"  [{provider}] {name}")
        lines.append(f"    Modified: {modified_str}  Size: {size_str}")

        if show_query:
            query = info.get("query", "")
            if query:
                # Truncate long queries
                if len(query) > 100:
                    query = query[:100] + "..."
                lines.append(f"    Query: {query}")

        model = info.get("model")
        if model:
            lines.append(f"    Model: {model}")

        duration = info.get("duration_seconds")
        if duration:
            lines.append(f"    Duration: {duration:.1f}s")

        citation_count = info.get("citation_count", 0)
        if citation_count:
            lines.append(f"    Citations: {citation_count}")
    else:
        # Compact format: [provider] filename (size, date)
        lines.append(f"  [{provider}] {name} ({size_str}, {modified_str})")

    return "\n".join(lines)


@app.command()
def list_cache(
    detailed: Annotated[bool, typer.Option(
        "--detailed", "-d", help="Show detailed metadata for each entry")] = False,
    provider_filter: Annotated[Optional[str], typer.Option(
        "--provider", "-p", help="Filter by provider name")] = None,
    limit: Annotated[int, typer.Option(
        "--limit", "-n", help="Limit number of results")] = 0,
):
    """List cached research files with metadata.

    \b
    Examples:
      deep-research-client list-cache                    # List all cached files
      deep-research-client list-cache --detailed         # Show detailed metadata
      deep-research-client list-cache --provider openai  # Filter by provider
      deep-research-client list-cache -n 10              # Show only last 10 entries
    """
    logger.debug("Listing cached files")
    client = DeepResearchClient()
    cache_info = client.get_cache_info()

    if not cache_info:
        logger.info("No cached files found")
        return

    # Apply provider filter
    if provider_filter:
        cache_info = [c for c in cache_info if c.get(
            "provider", "").lower() == provider_filter.lower()]
        if not cache_info:
            logger.info(
                f"No cached files found for provider: {provider_filter}")
            return

    # Apply limit
    if limit > 0:
        cache_info = cache_info[:limit]

    # Calculate total size
    total_size = sum(c.get("size_bytes", 0) for c in cache_info)

    typer.echo(
        f"Found {len(cache_info)} cached files ({_format_size(total_size)}) in ~/.deep_research_cache/:")
    typer.echo()

    for info in cache_info:
        typer.echo(_format_cache_entry(info, detailed=detailed))

    if not detailed:
        typer.echo()
        typer.echo("Use --detailed for more metadata")


@app.command()
def search_cache(
    keyword: Annotated[str, typer.Argument(help="Keyword to search for in queries and content")],
    detailed: Annotated[bool, typer.Option(
        "--detailed", "-d", help="Show detailed metadata for each match")] = False,
    query_only: Annotated[bool, typer.Option(
        "--query-only", "-q", help="Only search in queries, not content")] = False,
    context: Annotated[int, typer.Option(
        "--context", "-c", help="Characters of context around matches")] = 60,
    max_snippets: Annotated[int, typer.Option(
        "--max-snippets", "-m", help="Maximum snippets to show per match")] = 3,
    no_snippets: Annotated[bool, typer.Option(
        "--no-snippets", help="Hide match snippets")] = False,
):
    """Search cached research files by keyword.

    Searches in both queries and content (markdown) by default.
    Shows context snippets around each match.

    \b
    Examples:
      deep-research-client search-cache "BRCA1"              # Find entries with snippets
      deep-research-client search-cache "gene" --detailed    # Show detailed matches
      deep-research-client search-cache "AI" --query-only    # Only search query text
      deep-research-client search-cache "CRISPR" -c 100      # More context around matches
      deep-research-client search-cache "mutation" -m 5      # Show up to 5 snippets
    """
    logger.debug(f"Searching cache for: {keyword}")
    client = DeepResearchClient()
    matches = client.search_cache(
        keyword, context_chars=context, max_snippets=max_snippets)

    if not matches:
        logger.info(f"No cached files found matching: {keyword}")
        return

    # Filter to query-only matches if requested
    if query_only:
        matches = [m for m in matches if m.get("match_in_query", False)]
        if not matches:
            logger.info(f"No queries found matching: {keyword}")
            return

    typer.echo(f"Found {len(matches)} cached files matching '{keyword}':")
    typer.echo()

    for info in matches:
        # Show where the match was found
        match_locations = []
        if info.get("match_in_query"):
            match_locations.append("query")
        if info.get("match_in_content"):
            match_locations.append("content")
        match_str = f" [match in: {', '.join(match_locations)}]"

        typer.echo(_format_cache_entry(info, detailed=detailed) + match_str)

        # Show snippets unless disabled
        if not no_snippets:
            query_snippets = info.get("query_snippets", [])
            content_snippets = info.get("content_snippets", [])

            if query_snippets:
                for snippet in query_snippets:
                    typer.echo(f"      [query] {snippet}")

            if content_snippets:
                for snippet in content_snippets:
                    typer.echo(f"      [content] {snippet}")

            if query_snippets or content_snippets:
                typer.echo()  # Blank line between entries with snippets


# Default schema for browse-cache command
BROWSER_SCHEMA = {
    "title": "Deep Research Cache Browser",
    "description": "Browse and filter cached research results",
    "searchPlaceholder": "Search queries...",
    "searchableFields": ["title", "query_preview", "keywords"],
    "facets": [
        {
            "field": "provider",
            "label": "Provider",
            "type": "string",
            "sortBy": "count"
        },
        {
            "field": "model",
            "label": "Model",
            "type": "string",
            "sortBy": "count"
        },
        {
            "field": "title",
            "label": "Title",
            "type": "string",
            "sortBy": "count"
        },
        {
            "field": "citation_count",
            "label": "Citations",
            "type": "integer",
            "sortBy": "count"
        },
        {
            "field": "word_count",
            "label": "Word Count",
            "type": "integer",
            "sortBy": "count"
        },
        {
            "field": "keywords",
            "label": "Keywords",
            "type": "array",
            "sortBy": "count"
        },
        {
            "field": "template_file",
            "label": "Template",
            "type": "string",
            "sortBy": "count"
        },
        {
            "field": "date",
            "label": "Date",
            "type": "string",
            "sortBy": "alphabetical"
        },
    ],
    "displayFields": [
        {"field": "title", "label": "Title", "type": "string"},
        {"field": "query_preview", "label": "Query", "type": "string"},
        {"field": "provider", "label": "Provider", "type": "string"},
        {"field": "model", "label": "Model", "type": "string"},
        {"field": "template_file", "label": "Template", "type": "string"},
        {"field": "date", "label": "Date", "type": "string"},
        {"field": "size_kb", "label": "Size (KB)", "type": "number"},
        {"field": "citation_count", "label": "Citations", "type": "integer"},
        {"field": "word_count", "label": "Words", "type": "integer"},
        {"field": "keywords", "label": "Keywords", "type": "array"},
    ]
}


def _inject_url_handling(index_html_path: Path) -> None:
    """Inject URL type handling into the generated linkml-browser index.html.

    linkml-browser handles 'curie' type but not 'url' type for links.
    This post-processes the HTML to add URL handling after the curie handling.
    """
    content = index_html_path.read_text(encoding='utf-8')

    # Find the curie handling code and add URL handling after it
    curie_handling = """if (fieldConfig.type === 'curie' && value.includes(':')) {
                                // Create hyperlink for any CURIE (Compact URI)
                                const curieUrl = `https://bioregistry.io/${value}`;
                                displayValue = `<a href="${curieUrl}" target="_blank" style="color: #667eea; text-decoration: none; border-bottom: 1px dashed #667eea;">${displayValue}</a>`;
                            }"""

    url_handling = """if (fieldConfig.type === 'curie' && value.includes(':')) {
                                // Create hyperlink for any CURIE (Compact URI)
                                const curieUrl = `https://bioregistry.io/${value}`;
                                displayValue = `<a href="${curieUrl}" target="_blank" style="color: #667eea; text-decoration: none; border-bottom: 1px dashed #667eea;">${displayValue}</a>`;
                            }

                            // Handle URL type fields as clickable links
                            if (fieldConfig.type === 'url' && value) {
                                displayValue = `<a href="${value}" target="_self" style="color: #667eea; text-decoration: none; border-bottom: 1px dashed #667eea;">${fieldConfig.label}</a>`;
                            }"""

    if curie_handling in content:
        content = content.replace(curie_handling, url_handling)
        index_html_path.write_text(content, encoding='utf-8')


def _generate_individual_pages(
    data: list[dict],
    output_dir: Path,
    template_path: Optional[Path] = None
) -> int:
    """Generate individual HTML pages for each cache entry.

    Returns number of pages generated.
    """
    import markdown as md_lib
    from jinja2 import Environment, FileSystemLoader, PackageLoader

    # Setup Jinja2 environment
    if template_path and template_path.exists():
        env = Environment(loader=FileSystemLoader(template_path.parent))
        template = env.get_template(template_path.name)
    else:
        # Use built-in template
        env = Environment(loader=PackageLoader(
            'deep_research_client', 'templates'))
        template = env.get_template('research_result.html.j2')

    # Setup markdown converter
    md_converter = md_lib.Markdown(extensions=[
        'extra',        # Tables, footnotes, etc.
        'codehilite',   # Syntax highlighting
        'toc',          # Table of contents
        'sane_lists',   # Better list handling
    ])

    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for entry in data:
        if "markdown" not in entry:
            continue

        # Convert markdown to HTML
        md_converter.reset()
        content_html = md_converter.convert(entry["markdown"])

        # Render template
        html_content = template.render(
            id=entry.get("id", ""),
            title=entry.get("title", ""),
            query_preview=entry.get("query_preview", ""),
            provider=entry.get("provider", "unknown"),
            model=entry.get("model", "default"),
            date=entry.get("date", ""),
            duration_seconds=entry.get("duration_seconds"),
            citation_count=entry.get("citation_count", 0),
            keywords=entry.get("keywords", []),
            author=entry.get("author", ""),
            filename=entry.get("filename", ""),
            content_html=content_html,
            citations=entry.get("citations", []),
            template_variables=entry.get("template_variables", {}),
            template_file=entry.get("template_file", ""),
            provider_config=entry.get("provider_config", {}),
        )

        # Write HTML file
        page_file = pages_dir / f"{entry['id']}.html"
        page_file.write_text(html_content, encoding='utf-8')
        count += 1

    return count


def _report_missing_browser_extra(missing: str) -> None:
    """Tell the user the browser extra is missing, and how to install it.

    Args:
        missing: The module that failed to import.
    """
    _error(f"{missing} not installed. Install with:")
    _stderr("  pip install deep-research-client[browser]")
    _stderr("  # or: uv add deep-research-client[browser]")


@app.command()
def browse_cache(
    output_dir: Annotated[Path, typer.Argument(help="Output directory for browser files")],
    title: Annotated[Optional[str], typer.Option(
        "--title", "-t", help="Browser title")] = None,
    description: Annotated[Optional[str], typer.Option(
        "--description", "-d", help="Browser description")] = None,
    force: Annotated[bool, typer.Option(
        "--force", "-f", help="Overwrite existing directory")] = False,
    export_only: Annotated[bool, typer.Option(
        "--export-only", help="Only export JSON data, don't generate browser")] = False,
    no_pages: Annotated[bool, typer.Option(
        "--no-pages", help="Skip generating individual HTML pages")] = False,
    template: Annotated[Optional[Path], typer.Option(
        "--template", help="Custom Jinja2 template for individual pages")] = None,
):
    """Generate a faceted browser from cached research results.

    Requires the 'browser' optional dependency: pip install deep-research-client[browser]

    Creates a standalone HTML browser with facets for provider, model, keywords, etc.
    Also generates individual HTML pages for each research result (unless --no-pages).

    \b
    Examples:
      deep-research-client browse-cache ./browser           # Generate browser + pages
      deep-research-client browse-cache ./browser -f        # Overwrite existing
      deep-research-client browse-cache ./browser -t "My Research"  # Custom title
      deep-research-client browse-cache ./browser --no-pages  # Skip individual pages
      deep-research-client browse-cache ./data --export-only  # Just export JSON
    """
    import json as json_module

    logger.debug("Exporting cache for browser")
    client = DeepResearchClient()

    # Include content if we're generating pages
    include_content = not no_pages
    data = client.export_cache_for_browser(include_content=include_content)

    if not data:
        _error("No cached files found to browse")
        raise typer.Exit(1)

    logger.info(f"Found {len(data)} cached research entries")

    # Handle export-only mode
    if export_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        data_file = output_dir / "cache_data.json"
        schema_file = output_dir / "schema.json"

        # Add href links to data (pages will be in pages/ subdirectory)
        for entry in data:
            entry["href"] = f"pages/{entry['id']}.html"
            # Remove full content from export (too large)
            entry.pop("markdown", None)
            entry.pop("citations", None)

        # Write data
        with open(data_file, 'w', encoding='utf-8') as f:
            json_module.dump(data, f, indent=2)
        logger.info(f"Data exported to: {data_file}")

        # Write schema with href in display fields
        schema = BROWSER_SCHEMA.copy()
        if title:
            schema["title"] = title
        if description:
            schema["description"] = description

        with open(schema_file, 'w', encoding='utf-8') as f:
            json_module.dump(schema, f, indent=2)
        logger.info(f"Schema exported to: {schema_file}")

        typer.echo(f"Exported {len(data)} entries to {output_dir}/")
        typer.echo(
            "Use 'linkml-browser deploy' to generate browser from these files")
        return

    # Check for dependencies
    try:
        from linkml_browser import BrowserGenerator  # type: ignore[import-untyped,import-not-found]
        import markdown as md_lib  # noqa: F401
    except ImportError as e:
        missing = str(e).split("'")[1] if "'" in str(
            e) else "linkml-browser or markdown"
        _report_missing_browser_extra(missing)
        raise typer.Exit(1)

    # Check if output directory exists
    if output_dir.exists() and not force:
        _error(f"Output directory exists: {output_dir}")
        _stderr("Use --force to overwrite")
        raise typer.Exit(1)

    # Add href links to data for browser
    for entry in data:
        entry["href"] = f"pages/{entry['id']}.html"

    # Prepare schema with href link
    schema = BROWSER_SCHEMA.copy()
    if title:
        schema["title"] = title
    if description:
        schema["description"] = description

    # Add href to display fields (as first field for clickable link)
    href_field = {"field": "href", "label": "View", "type": "url"}
    schema["displayFields"] = [href_field] + list(schema["displayFields"])

    # Generate browser first (it clears the directory with force=True)
    # We need to generate pages after this, so save the content first
    logger.info("Generating browser...")

    # Create browser data without full content (too large for JS)
    browser_data = []
    for entry in data:
        browser_entry = {k: v for k, v in entry.items(
        ) if k not in ("markdown", "citations")}
        browser_data.append(browser_entry)

    generator = BrowserGenerator(browser_data, schema)
    generator.generate(output_dir=output_dir, force=force)

    # Post-process index.html to add URL handling for clickable links
    _inject_url_handling(output_dir / "index.html")

    # Now generate individual HTML pages (after browser, so pages/ survives)
    pages_count = 0
    if not no_pages:
        logger.info("Generating individual pages...")
        pages_count = _generate_individual_pages(data, output_dir, template)
        logger.info(f"Generated {pages_count} individual pages")

    typer.echo(f"Browser generated at: {output_dir}/")
    if pages_count > 0:
        typer.echo(
            f"Generated {pages_count} individual pages in {output_dir}/pages/")
    typer.echo(f"Open {output_dir}/index.html in a browser to view")


def _vocabulary(enum_class: type[Enum]) -> str:
    """Render a controlled vocabulary as a comma-separated list of its values.

    Derived from the enum so help text and error messages cannot drift from the
    LinkML schema the way a hand-written list does.

    Args:
        enum_class: One of the generated vocabulary enums.

    Returns:
        Comma-separated permissible values

    >>> _vocabulary(CostLevel)
    'low, medium, high, very_high'
    """
    return ", ".join(member.value for member in enum_class)


def _intersect_matches(
    selections: List[Dict[str, List[ModelCard]]],
) -> Dict[str, List[ModelCard]]:
    """Intersect several provider -> cards mappings by card name.

    Every finder returns the same shape, so combining filters is set
    intersection over the cards each one matched.

    Args:
        selections: One mapping per filter the caller supplied.

    Returns:
        Provider -> cards present in every selection
    """
    combined = selections[0]
    for selection in selections[1:]:
        narrowed: Dict[str, List[ModelCard]] = {}
        for provider_name, cards in combined.items():
            keep = {card.name for card in selection.get(provider_name, [])}
            matching = [card for card in cards if card.name in keep]
            if matching:
                narrowed[provider_name] = matching
        combined = narrowed
    return combined


def _show_filtered_models(
    heading: str, matches: Dict[str, List[ModelCard]], detailed: bool
) -> None:
    """Print provider -> cards groups under a heading, or say nothing matched.

    The `models` filters differ only in which finder they call, so the
    rendering lives here rather than being copied per axis.

    Args:
        heading: Title to print above the groups.
        matches: Provider name -> list of matching model cards.
        detailed: Whether to print the detailed form of each card.
    """
    if not matches:
        # Echoed, not logged: default verbosity is WARNING, so a logged line
        # here meant a filter naming a real-but-unused vocabulary term printed
        # nothing at all and exited 0.
        typer.echo(f"No models match: {heading}")
        return

    typer.echo(f"**{heading}**")
    typer.echo()
    for provider_name, cards in matches.items():
        typer.echo(f"**{provider_name.upper()}:**")
        for card in cards:
            _display_model_card(card, detailed, indent="  ")
        typer.echo()


@app.command()
def models(
    provider: Annotated[Optional[str], typer.Option(
        help=f"Filter by provider ({_carded_providers()})")] = None,
    cost: Annotated[Optional[str], typer.Option(
        help=f"Filter by cost level ({_vocabulary(CostLevel)})")] = None,
    capability: Annotated[Optional[str], typer.Option(
        help=f"Filter by capability ({_vocabulary(ResearchCapability)})")] = None,
    resource: Annotated[Optional[str], typer.Option(
        help=f"Filter by wrapped data resource ({_vocabulary(ResearchResource)})")] = None,
    archetype: Annotated[Optional[str], typer.Option(
        help=f"Filter by provider archetype ({_vocabulary(ProviderArchetype)})")] = None,
    detailed: Annotated[bool, typer.Option(
        "--detailed", help="Show detailed model information")] = False
):
    """Show available models and their characteristics.

    \b
    Examples:
      deep-research-client models                    # List all models
      deep-research-client models --provider openai # Show OpenAI models
      deep-research-client models --cost low         # Show low-cost models
      deep-research-client models --capability code_interpretation  # Runs code
      deep-research-client models --resource pubmed  # Reaches PubMed
      deep-research-client models --archetype co_scientist          # Co-scientists
      deep-research-client models --detailed         # Show detailed information

    Filters combine, so several flags ask for their intersection:

    \b
      # Co-scientists that reach PubMed, not every co-scientist
      deep-research-client models --archetype co_scientist --resource pubmed
      # One provider's low-cost models only
      deep-research-client models --provider perplexity --cost low
    """
    # Each axis contributes a provider -> cards mapping; the result is their
    # intersection, so `--archetype co_scientist --resource pubmed` answers the
    # conjunction a reader expects rather than silently honouring one flag.
    selections: List[Dict[str, List[ModelCard]]] = []
    described: List[str] = []

    # Each finder takes its own enum, so the loop is typed at the widest shape
    # they share: a term in, provider -> cards out. The heading is a format
    # string per axis rather than a bare word, so each reads as English alone
    # ("LOW Cost") and joined ("LOW Cost + PUBMED Reaching" would not, hence
    # the phrasing chosen below).
    axes: List[
        tuple[Optional[str], str, type[Enum], Callable[[Any], Dict[str, List[ModelCard]]], str]
    ] = [
        (cost, "--cost", CostLevel, find_models_by_cost, "{} Cost"),
        (capability, "--capability", ResearchCapability, find_models_by_capability, "{} Capable"),
        (resource, "--resource", ResearchResource, find_models_by_resource, "Reaching {}"),
        (archetype, "--archetype", ProviderArchetype, find_models_by_archetype, "{} Archetype"),
    ]
    for raw_value, flag, enum_class, finder, heading in axes:
        if not raw_value:
            continue
        try:
            parsed = enum_class(raw_value.lower())
        except ValueError:
            # Names the flag the user typed, not the generated class behind it.
            _error(
                f"Invalid {flag} value '{raw_value}'. Use one of: "
                f"{_vocabulary(enum_class)}")
            raise typer.Exit(1)
        logger.debug("Filtering models by %s: %s", flag, parsed)
        selections.append(finder(parsed))
        described.append(heading.format(raw_value.upper().replace("_", " ")))

    if provider:
        cards = get_provider_model_cards(provider)
        if not cards:
            _error(
                f"Unknown provider, or no model cards for '{provider}'. "
                f"Use one of: {_carded_providers()}")
            raise typer.Exit(1)

        if not selections:
            # Named alone, a provider is a listing rather than a filter, and
            # gets the fuller form including which model is its default.
            logger.debug(f"Fetching models for provider: {provider}")
            typer.echo(f"**{cards.provider_name.upper()}** Models")
            typer.echo(f"Default: {cards.default_model}")
            typer.echo()

            # Deduplicated like the filter branch, so a card aliased under two
            # keys is not listed twice by one form and once by the other.
            for card in cards.unique_models():
                _display_model_card(card, detailed)
            return

        # Combined with a filter it narrows like any other axis, rather than
        # silently winning and answering a different question.
        selections.append({provider: cards.unique_models()})
        described.append(f"{provider.upper()} Provider")

    if selections:
        _show_filtered_models(
            " + ".join(described) + " Models",
            _intersect_matches(selections),
            detailed,
        )
        return

    # Show all models by provider
    logger.debug("Listing all models")
    typer.echo("**Available Research Models**")
    typer.echo()

    # Straight from the registry: list_all_models() built a name mapping whose
    # values this loop discarded, then looked each provider up again behind a
    # guard that could not fire, since the names came from here to begin with.
    for provider_name, cards in PROVIDER_MODEL_CARDS.items():
        typer.echo(
            f"**{provider_name.upper()}** (Default: {cards.default_model}):")

        # Deduplicated like every other branch: a card aliased under two keys
        # would otherwise be listed twice here and once everywhere else.
        for card in cards.unique_models():
            _display_model_card(card, detailed, indent="  ")
        typer.echo()


def _display_model_card(
    card: ModelCard, detailed: bool = False, indent: str = ""
) -> None:
    """Helper function to display a model card."""
    cost_emoji = {
        CostLevel.LOW: "💚",
        CostLevel.MEDIUM: "💛",
        CostLevel.HIGH: "🧡",
        CostLevel.VERY_HIGH: "❤️"
    }

    time_emoji = {
        TimeEstimate.FAST: "⚡",
        TimeEstimate.MEDIUM: "⏳",
        TimeEstimate.SLOW: "🐌",
        TimeEstimate.VERY_SLOW: "🐢"
    }

    cost_icon = cost_emoji.get(card.cost_level, "❓")
    time_icon = time_emoji.get(card.time_estimate, "❓")

    if detailed:
        typer.echo(f"{indent}**{card.display_name}** ({card.name})")
        if card.aliases:
            typer.echo(f"{indent}  Aliases: {', '.join(card.aliases)}")
        typer.echo(f"{indent}  {card.description}")
        typer.echo(f"{indent}  Cost: {cost_icon} {card.cost_level}")
        typer.echo(f"{indent}  Speed: {time_icon} {card.time_estimate}")

        if card.archetype:
            typer.echo(f"{indent}  Archetype: {card.archetype.replace('_', ' ').title()}")

        if card.capabilities:
            caps = ", ".join([cap.replace("_", " ").title()
                             for cap in card.capabilities])
            typer.echo(f"{indent}  Capabilities: {caps}")

        if card.resources:
            resources = ", ".join([res.replace("_", " ").title()
                                   for res in card.resources])
            typer.echo(f"{indent}  Resources: {resources}")

        if card.context_window:
            typer.echo(f"{indent}  Context: {card.context_window:,} tokens")

        if card.pricing_notes:
            typer.echo(f"{indent}  Pricing: {card.pricing_notes}")

        if card.use_cases:
            typer.echo(f"{indent}  Use Cases: {', '.join(card.use_cases[:3])}")

        typer.echo()
    else:
        aliases_str = f" ({', '.join(card.aliases)})" if card.aliases else ""
        typer.echo(
            f"{indent}**{card.display_name}**{aliases_str} {cost_icon} {time_icon}")
        typer.echo(
            f"{indent}  {card.description[:100]}{'...' if len(card.description) > 100 else ''}")


@app.command()
def browse_files(
    sources: Annotated[List[Path], typer.Argument(help="Directories or files to include")],
    output_dir: Annotated[Path, typer.Option("--output", "-o", help="Output directory for browser files")],
    pattern: Annotated[str, typer.Option(
        "--pattern", "-p", help="Glob pattern for finding files in directories")] = "**/*.md",
    title: Annotated[Optional[str], typer.Option(
        "--title", "-t", help="Browser title")] = None,
    description: Annotated[Optional[str], typer.Option(
        "--description", help="Browser description")] = None,
    force: Annotated[bool, typer.Option(
        "--force", "-f", help="Overwrite existing directory")] = False,
    export_only: Annotated[bool, typer.Option(
        "--export-only", help="Only export JSON data, don't generate browser")] = False,
    no_pages: Annotated[bool, typer.Option(
        "--no-pages", help="Skip generating individual HTML pages")] = False,
    template: Annotated[Optional[Path], typer.Option(
        "--template", help="Custom Jinja2 template for individual pages")] = None,
    verbose: Annotated[int, typer.Option(
        "-v", "--verbose", count=True, help="Increase verbosity (-v, -vv, -vvv)")] = 0,
):
    """Generate a faceted browser from markdown research files.

    Unlike browse-cache (which uses cached JSON files), this command parses
    markdown files with YAML frontmatter - the output format from 'research' command.

    Requires the 'browser' optional dependency: pip install deep-research-client[browser]

    \b
    Examples:
      # Browse all markdown files in a directory
      deep-research-client browse-files ./research-outputs -o ./browser

      # Use a specific glob pattern
      deep-research-client browse-files ./docs -o ./browser -p "*.md"

      # Browse a single file
      deep-research-client browse-files ./my-research.md -o ./browser

      # Multiple sources (directories and files)
      deep-research-client browse-files ./dir1 ./dir2 ./extra.md -o ./browser

      # Recursively find files matching pattern
      deep-research-client browse-files ./notes -o ./browser -p "research/**/*.md"
    """
    import json as json_module
    from .markdown_parser import parse_markdown_files

    setup_logging(verbose)

    # Collect files from all sources
    all_files: List[Path] = []
    for source in sources:
        if source.is_file():
            if source.suffix.lower() == '.md':
                all_files.append(source)
                logger.info(f"Added file: {source}")
            else:
                _warn(f"Skipping non-markdown file: {source}")
        elif source.is_dir():
            found = list(source.glob(pattern))
            logger.info(
                f"Found {len(found)} files in {source} with pattern '{pattern}'")
            all_files.extend(found)
        else:
            _warn(f"Source not found, skipping: {source}")

    if not all_files:
        _error("No markdown files found")
        raise typer.Exit(1)

    logger.info(f"Processing {len(all_files)} markdown files")
    data = parse_markdown_files(files=all_files, include_content=not no_pages)

    # Handle export-only mode
    if export_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        data_file = output_dir / "files_data.json"
        schema_file = output_dir / "schema.json"

        # Add href links to data (pages will be in pages/ subdirectory)
        for entry in data:
            entry["href"] = f"pages/{entry['id']}.html"
            # Remove full content from export (too large)
            entry.pop("markdown", None)
            entry.pop("citations", None)
            entry.pop("source_path", None)

        # Write data
        with open(data_file, 'w', encoding='utf-8') as f:
            json_module.dump(data, f, indent=2)
        logger.info(f"Data exported to: {data_file}")

        # Write schema
        schema = BROWSER_SCHEMA.copy()
        if title:
            schema["title"] = title
        if description:
            schema["description"] = description

        with open(schema_file, 'w', encoding='utf-8') as f:
            json_module.dump(schema, f, indent=2)
        logger.info(f"Schema exported to: {schema_file}")

        typer.echo(f"Exported {len(data)} entries to {output_dir}/")
        typer.echo(
            "Use 'linkml-browser deploy' to generate browser from these files")
        return

    # Check for dependencies
    try:
        # type: ignore[import-untyped,import-not-found]
        from linkml_browser import BrowserGenerator
        import markdown as md_lib  # noqa: F401
    except ImportError as e:
        missing = str(e).split("'")[1] if "'" in str(
            e) else "linkml-browser or markdown"
        _report_missing_browser_extra(missing)
        raise typer.Exit(1)

    # Check if output directory exists
    if output_dir.exists() and not force:
        _error(f"Output directory exists: {output_dir}")
        _stderr("Use --force to overwrite")
        raise typer.Exit(1)

    # Add href links to data for browser
    for entry in data:
        entry["href"] = f"pages/{entry['id']}.html"

    # Prepare schema with href link
    schema = BROWSER_SCHEMA.copy()
    if title:
        schema["title"] = title
    if description:
        schema["description"] = description

    # Add href to display fields (as first field for clickable link)
    href_field = {"field": "href", "label": "View", "type": "url"}
    schema["displayFields"] = [href_field] + list(schema["displayFields"])

    # Generate browser first (it clears the directory with force=True)
    logger.info("Generating browser...")

    # Create browser data without full content (too large for JS)
    browser_data = []
    for entry in data:
        browser_entry = {k: v for k, v in entry.items() if k not in (
            "markdown", "citations", "source_path")}
        browser_data.append(browser_entry)

    generator = BrowserGenerator(browser_data, schema)
    generator.generate(output_dir=output_dir, force=force)

    # Post-process index.html to add URL handling for clickable links
    _inject_url_handling(output_dir / "index.html")

    # Now generate individual HTML pages (after browser, so pages/ survives)
    pages_count = 0
    if not no_pages:
        logger.info("Generating individual pages...")
        pages_count = _generate_individual_pages(data, output_dir, template)
        logger.info(f"Generated {pages_count} individual pages")

    typer.echo(f"Browser generated at: {output_dir}/")
    if pages_count > 0:
        typer.echo(
            f"Generated {pages_count} individual pages in {output_dir}/pages/")
    typer.echo(f"Open {output_dir}/index.html in a browser to view")


# ---------------------------------------------------------------------------
# Evaluation commands
# ---------------------------------------------------------------------------

#: Column width for the three rate columns of the `--grade` table. One
#: place, so the header and both precision branches cannot drift apart.
_RATE_WIDTH = 7

def _openai_compatible_client(api_key_env: str, base_url: Optional[str]) -> Any:
    """Build the OpenAI-compatible async client the LLM-backed commands use.

    Shared by `eval score` and `claims extract`, which both call a model
    through any OpenAI-compatible endpoint (OpenAI, CBORG, a local server).

    A key is the default endpoint's requirement, not the caller's. A local
    OpenAI-compatible server -- vLLM, Ollama, LM Studio -- accepts any string,
    so with a custom base URL and no key a placeholder is sent that names
    itself if it ever reaches a server that does check. Said aloud, because
    the condition is "a custom base URL" while the thing it stands for is "an
    endpoint that needs no key": the commonest custom base URL after localhost
    is a corporate or cloud proxy, which does check, and silently sending a
    placeholder there trades one warning for a 401 inside every call.

    Args:
        api_key_env: Environment variable holding the API key.
        base_url: Custom endpoint, or None for the SDK's default.

    Returns:
        An ``openai.AsyncOpenAI`` client, or None when there is no key and no
        custom endpoint -- the caller says what that costs it.
    """
    from openai import AsyncOpenAI

    api_key = os.environ.get(api_key_env, "")
    if not api_key and base_url:
        api_key = "not-required-by-this-endpoint"
        _warn(
            f"{api_key_env} is not set; sending a placeholder key "
            f"because --llm-base-url was given. A local endpoint will "
            f"accept it; an endpoint that checks keys will answer 401."
        )
    if not api_key:
        return None
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


eval_app = typer.Typer(help="Evaluate deep research tools against benchmark eval sets")
app.add_typer(eval_app, name="eval")


def _adapter_help() -> str:
    """Render the registered adapter names for CLI help text."""
    from .evaluation.adapters import available_adapters
    return ", ".join(available_adapters())


@eval_app.command("adapters")
def eval_adapters():
    """List the benchmark formats this client can read.

    \b
    Examples:
        deep-research-client eval adapters
    """
    from .evaluation.adapters import available_adapters, get_adapter

    typer.echo("Available eval-set adapters:\n")
    for name in available_adapters():
        adapter = get_adapter(name)
        network = " (downloads data)" if adapter.requires_network else ""
        typer.echo(f"  {name:<16} {adapter.description}{network}")
    typer.echo()


@eval_app.command("fetch")
def eval_fetch(
    subset: Annotated[str, typer.Argument(
        help="LAB-Bench subset(s), comma-separated, or 'all' for every text-only subset")] = "LitQA2",
    cache_dir: Annotated[Optional[Path], typer.Option(
        "--cache-dir", help="Cache directory (default: ~/.deep_research_cache)")] = None,
    revision: Annotated[Optional[str], typer.Option(
        "--revision", help="Fail unless the dataset's current revision is this one. The dataset API only serves the current revision, so this asserts rather than selects")] = None,
    refresh: Annotated[bool, typer.Option(
        "--refresh", help="Re-download even if a cached copy exists")] = False,
):
    """Download a benchmark dataset into the local cache.

    The data is cached rather than committed to this repository: LAB-Bench ships
    a contamination canary, is CC-BY-SA-4.0 where this project is BSD-3-Clause,
    and is large. The revision downloaded is recorded so a score can name the
    exact data behind it.

    \b
    Examples:
        deep-research-client eval fetch LitQA2
        deep-research-client eval fetch LitQA2,SuppQA --refresh
        deep-research-client eval fetch all
    """
    import httpx

    from .evaluation.adapters.lab_bench import (
        SUBSETS,
        fetch_subset,
        resolve_for,
        text_only_subsets,
    )

    names = text_only_subsets() if subset.lower() == "all" else [
        s.strip() for s in subset.split(",") if s.strip()
    ]

    # An empty argument used to exit 0 having printed nothing: no download, no
    # error, no sign the argument was blank. Refused here for the same reason
    # `LabBenchAdapter.load` refuses it.
    if not names:
        _error("No subset named.")
        _stderr(f"Available: {', '.join(SUBSETS)}, or 'all' for every text-only subset.")
        raise typer.Exit(1)

    unknown = [n for n in names if n not in SUBSETS]
    if unknown:
        _error(f"Unknown subset(s): {', '.join(unknown)}")
        _stderr(f"Available: {', '.join(SUBSETS)}, or 'all' for every text-only subset.")
        raise typer.Exit(1)

    multimodal = [n for n in names if not SUBSETS[n][1]]
    if multimodal:
        _warn(
            f"{', '.join(multimodal)} ask about figures or tables supplied as "
            f"images. They will be cached, but `eval load` refuses them, so there is "
            f"no path from this download to a run."
        )

    # Resolved once and threaded down, as `LabBenchAdapter.load` does. Resolving
    # per subset is not just five extra round trips for `all`: a revision that
    # changes mid-fetch caches subsets under two different revision directories,
    # and `newest_cached_revision` requires one revision covering every subset
    # requested. That is a cache holding every byte that the offline fallback
    # then refuses whole -- assembled by the command meant to prevent it.
    try:
        pinned = resolve_for(names, cache_dir)

        for name in names:
            rows, resolved = fetch_subset(
                name, cache_dir=cache_dir, revision=revision,
                refresh=refresh, resolved_revision=pinned,
            )
            typer.echo(f"{name}: {len(rows)} rows at revision {resolved[:12]}")
    except ValueError as exc:
        # Upstream drift trips the row-count guard, which exists precisely so a
        # user finds out. Its siblings report that; this used to traceback.
        _error(f"Could not fetch the dataset: {exc}")
        raise typer.Exit(1) from exc
    except httpx.HTTPError as exc:
        _error(f"Could not reach the dataset: {exc}")
        raise typer.Exit(1) from exc


def _load_eval_set_or_exit(adapter: str, source: str) -> "EvalSet":
    """Load an eval set, reporting bad input rather than raising through typer.

    A malformed eval set, an unknown adapter and an unreachable dataset are all
    expected outcomes of pointing these commands at something - `eval load`
    exists to find the first before providers are paid for - and every other
    kind of bad input in this command group prints and exits. Without this the
    same eval set produces a clean message from one command and a stack trace
    from the next.
    """
    import httpx

    from .evaluation.runner import load_eval_set

    # The source is named because the errors underneath carry a row number and
    # not a file: `row 3: 'mcq' is not a valid answer_type` reaches someone who
    # ran a script over a directory with no way to tell which file it was.
    try:
        return load_eval_set(adapter, source)
    except (ValueError, FileNotFoundError) as exc:
        _error(f"Could not load the eval set {source}: {exc}")
        raise typer.Exit(1) from exc
    except httpx.HTTPError as exc:
        _error(f"Could not reach the dataset to load {source}: {exc}")
        raise typer.Exit(1) from exc


@eval_app.command("load")
def eval_load(
    source: Annotated[str, typer.Argument(
        help="Source for the adapter: a file, a directory, or a dataset subset name")],
    adapter: Annotated[str, typer.Option(
        "--adapter", "-a", help=f"Eval set format ({_adapter_help()})")] = "yaml",
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o", help="Write the eval set as JSON instead of summarising it")] = None,
    limit: Annotated[Optional[int], typer.Option(
        "--limit", help="Show only the first N tasks in the summary")] = 10,
):
    """Load an eval set and show what it contains.

    Use this to check that a benchmark parses, and that its tasks carry the
    answer shape and reference material you expect, before spending money
    running providers against it.

    \b
    Examples:
        deep-research-client eval load questions.yaml
        deep-research-client eval load questions.tsv --adapter tsv
        deep-research-client eval load LitQA2 --adapter lab-bench
        deep-research-client eval load /path/to/dismech/kb/disorders --adapter dismech
        deep-research-client eval load LitQA2 --adapter lab-bench -o litqa2.json
    """
    import json as json_mod

    from .evaluation.datamodel import AnswerType
    from .evaluation.mcq import present_choices

    eval_set = _load_eval_set_or_exit(adapter, source)
    tasks = eval_set.tasks or []

    if output:
        output.write_text(
            json_mod.dumps(eval_set.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        typer.echo(f"Wrote {len(tasks)} tasks to {output}")
        return

    typer.echo(f"\nEval set: {eval_set.name}")
    if eval_set.description:
        typer.echo(f"  {eval_set.description}")
    typer.echo(f"  Tasks:    {len(tasks)}")
    if eval_set.source_revision:
        typer.echo(f"  Revision: {eval_set.source_revision}")
    if eval_set.license:
        typer.echo(f"  License:  {eval_set.license}")

    by_type: dict[str, int] = {}
    for task in tasks:
        by_type[task.answer_type] = by_type.get(task.answer_type, 0) + 1
    typer.echo(f"  Shapes:   {', '.join(f'{k}={v}' for k, v in sorted(by_type.items()))}")

    # The shape line reports the fact; this says what follows from it. This is
    # the command whose job is to catch problems before spending, so it is the
    # earliest place the consequence can be stated.
    n_short = by_type.get(AnswerType.SHORT_ANSWER, 0)
    if n_short:
        typer.echo(
            f"\n  NOTE: {n_short} of these are SHORT_ANSWER, which nothing in this "
            f"client scores yet. Running them materialises responses; no score "
            f"will come back for them."
        )

    if eval_set.is_partial:
        typer.echo(f"\n  NOTE: {eval_set.partial_reason}")

    typer.echo()
    for task in tasks[:limit]:
        typer.echo(f"  [{task.answer_type}] {task.id}")
        typer.echo(f"      {task.prompt[:100]}...")
        if task.answer_type == AnswerType.MULTIPLE_CHOICE:
            # Rendered rather than counted from the spec: distractors alone omit
            # the abstention and include blanks that are never presented, so the
            # inspection command would report a number no provider ever sees.
            typer.echo(f"      {len(present_choices(task))} options")
        if task.rubric and task.rubric.reference_claims:
            typer.echo(f"      {len(task.rubric.reference_claims)} reference claims")
    if limit is not None and len(tasks) > limit:
        typer.echo(f"  ... and {len(tasks) - limit} more")
    typer.echo()


@eval_app.command("run")
def eval_run(
    source: Annotated[str, typer.Argument(
        help="Eval set source: a file, a directory, or a dataset subset name")],
    adapter: Annotated[str, typer.Option(
        "--adapter", "-a", help=f"Eval set format ({_adapter_help()})")] = "yaml",
    arm: Annotated[Optional[List[str]], typer.Option(
        "--arm", help="Arm to run, as 'provider', 'provider:model', or 'id=provider:model' (repeatable)")] = None,
    arms_file: Annotated[Optional[Path], typer.Option(
        "--arms", help="YAML file defining arms, for arms that need provider params")] = None,
    output_dir: Annotated[Optional[Path], typer.Option(
        "--output-dir", "-o", help="Run directory (default: runs/<timestamp>)")] = None,
    limit: Annotated[Optional[int], typer.Option(
        "--limit", help="Run only the first N tasks; use this to price a run before committing")] = None,
    task_id: Annotated[Optional[List[str]], typer.Option(
        "--task-id", help="Run only these task ids (repeatable)")] = None,
    concurrency: Annotated[int, typer.Option(
        "--concurrency", "-j", min=1, help="Cells to run at a time")] = 4,
    no_resume: Annotated[bool, typer.Option(
        "--no-resume",
        help="Re-run cells that an earlier run already completed (use with --no-cache to force fresh provider calls)")] = False,
    no_cache: Annotated[bool, typer.Option(
        "--no-cache",
        help="Never replay a response from the client cache; call the provider for every cell")] = False,
    cache_dir: Annotated[Optional[str], typer.Option(
        "--cache-dir", help="Override the response cache directory (default: ~/.deep_research_cache)")] = None,
    grade: Annotated[bool, typer.Option(
        "--grade", help="Also grade multiple-choice answers with the provisional regex extractor (off by default; see the note it prints)")] = False,
    dry_run: Annotated[bool, typer.Option(
        "--dry-run", help="Show the matrix and the prompt for one cell, without calling any provider")] = False,
):
    """Run every task in an eval set against every arm.

    Results go into a predictable directory tree: one directory per task, one
    per arm beneath it, holding exactly what was sent and what came back. Cells
    are written as they finish, so a run can be inspected while it is going and
    resumed if it is interrupted.

    A run materialises results: for every cell, exactly what the provider was
    sent and exactly what it returned. Scoring is a separate concern, so that a
    run stays useful when the grading method changes and never has to be paid
    for twice.

    `--grade` additionally scores multiple-choice answers with a provisional
    regex extractor. It is off by default and should not be the basis of a
    published number; see the note it prints.

    \b
    Examples:
        # Price it first: two tasks, one arm, no provider calls
        deep-research-client eval run questions.yaml --arm falcon --limit 2 --dry-run

        # A single arm over your own questions
        deep-research-client eval run questions.yaml --arm falcon

        # Compare a deep research tool against a plain-agent baseline
        deep-research-client eval run LitQA2 --adapter lab-bench \\
            --arm edison=falcon --arm baseline=claude_code --limit 20

        # Arms that need provider parameters
        deep-research-client eval run LitQA2 --adapter lab-bench --arms arms.yaml

        # Resume an interrupted run
        deep-research-client eval run LitQA2 --adapter lab-bench --arms arms.yaml \\
            --output-dir runs/2026-09-10T14-22Z
    """
    import asyncio
    from collections import Counter
    from datetime import datetime, timezone
    from .evaluation.datamodel import AnswerType, CellStatus
    from .evaluation.matrix import (
        MatrixConfig, load_arms, parse_arm_flag, run_matrix,
    )
    from .evaluation.models import MCQScore
    if not arm and not arms_file:
        _error("Nothing to run: pass --arm (repeatable) or --arms with a YAML file.")
        raise typer.Exit(1)

    arms: list = []
    if arms_file:
        arms.extend(load_arms(arms_file))
    for flag in arm or []:
        arms.append(parse_arm_flag(flag))

    duplicate_ids = {arm_id for arm_id, n in Counter(a.id for a in arms).items() if n > 1}
    if duplicate_ids:
        _error(f"Arm ids must be unique; repeated: {', '.join(sorted(duplicate_ids))}")
        raise typer.Exit(1)

    eval_set = _load_eval_set_or_exit(adapter, source)
    tasks = eval_set.tasks or []
    if task_id:
        wanted = set(task_id)
        tasks = [t for t in tasks if t.id in wanted]
        missing = wanted - {t.id for t in tasks}
        if missing:
            _error(f"No task with id(s): {', '.join(sorted(missing))}")
            raise typer.Exit(1)
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        _error("No tasks selected.")
        raise typer.Exit(1)
    eval_set.tasks = tasks

    typer.echo(f"\nEval set: {eval_set.name}")
    typer.echo(f"  Tasks: {len(tasks)}  x  Arms: {len(arms)}  =  {len(tasks) * len(arms)} cells")
    for a in arms:
        model = f":{a.model}" if a.model else ""
        note = f"  ({a.description})" if a.description else ""
        typer.echo(f"    {a.id:<20} {a.provider}{model}{note}")
    if eval_set.is_partial:
        typer.echo(f"\n  NOTE: {eval_set.partial_reason}")

    # Printed after the run is described, so the advice follows the thing it
    # is about; after the eval set loads, so it cannot advise on a run that
    # then refuses to start; and before the dry-run return, so it still
    # arrives before any provider call. It must be up front at all because
    # afterwards the answer is not even stable: two arms with the same
    # provider, model and params share a response-cache key, so whether the
    # second replays the first depends on scheduling: at -j 1 it does, and at
    # the default concurrency both usually reach the provider before either
    # writes the cache. The number of independent samples behind a reported
    # spread therefore varies between identical invocations -- which is the
    # very thing a duplicate-arm run exists to measure. Duplicate arm *ids* are
    # refused above; this is the duplicate that matters to the number.
    def _config_of(a: "ArmSpec") -> tuple:
        return (a.provider, a.model,
                tuple(sorted((p.key, p.value) for p in (a.params or []))))

    if not no_cache:
        for config_key, n in Counter(_config_of(a) for a in arms).items():
            if n > 1:
                same = [a.id for a in arms if _config_of(a) == config_key]
                typer.echo(
                    f"\nNOTE: arms {', '.join(same)} are identically configured. "
                    f"They share a response-cache key, so depending on scheduling "
                    f"some may replay another instead of calling the provider - "
                    f"one sample reported as several. Pass --no-cache to measure "
                    f"each of them - or --no-resume --no-cache if this output "
                    f"directory already holds results."
                )

    # Printed before the dry-run return and before any provider is called: this
    # note exists to stop someone paying for tasks nothing can grade, so saying
    # it only after `run_matrix` would be telling them once the money is gone.
    # It is repeated at the end because a long run scrolls it off the screen.
    unscoreable = sum(1 for t in tasks if t.answer_type == AnswerType.SHORT_ANSWER)
    unscoreable_note = (
        f"\nNOTE: {unscoreable} task(s) are SHORT_ANSWER, which nothing in this "
        f"client scores yet - not by running them and not with `eval score`. "
        f"Their responses are saved like any other. A task with an ideal answer "
        f"and no distractors infers this shape; add distractors to make it "
        f"multiple choice, or drop the ideal answer to make it a report task."
    ) if unscoreable else ""
    if unscoreable_note:
        typer.echo(unscoreable_note)

    if dry_run:
        from .evaluation.matrix import _prompt_for
        prompt, _ = _prompt_for(tasks[0])
        typer.echo(f"\n--- prompt that would be sent for {tasks[0].id} ---")
        typer.echo(prompt)
        typer.echo("--- end ---\n")
        typer.echo("Dry run: no providers were called.")
        return

    run_dir = output_dir or Path("runs") / datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    completed = {"n": 0}
    total = len(tasks) * len(arms)

    def on_cell(cell) -> None:
        completed["n"] += 1
        mark = "ok " if cell.status == CellStatus.COMPLETED else "FAIL"
        extra = ""
        if cell.correct is True:
            extra = " correct"
        elif cell.disposition:
            extra = f" {cell.disposition}"
        typer.echo(f"  [{completed['n']}/{total}] {mark} {cell.task_id} / {cell.arm_id}{extra}")

    typer.echo(f"\nWriting to {run_dir}\n")
    # Filled by `run_matrix` through `on_scores`, not derived here. Grading the
    # same cells twice recomputes the same numbers AND re-emits `score_mcq`'s
    # per-arm warning, so a five-arm resume logged ten lines where two for each
    # arm were byte-identical -- which is what naming the arm in that warning
    # was meant to stop. `run_matrix` already has them; this takes them.
    scores: dict[str, MCQScore] = {}
    manifest = asyncio.run(run_matrix(
        eval_set, arms,
        MatrixConfig(
            output_dir=run_dir,
            concurrency=concurrency,
            resume=not no_resume,
            grade=grade,
            use_cache=not no_cache,
            cache_dir=cache_dir,
            on_cell=on_cell,
            on_scores=scores.update,
        ),
    ))

    cells = manifest.cells or []
    # Both counts read off the statuses. `completed` was `len(cells) - len(failed)`,
    # which is the subtraction rejected below for the same reason: CellStatus
    # has a SKIPPED member, and the day something emits it that arithmetic
    # would report a skipped cell as completed.
    failed = [c for c in cells if c.status == CellStatus.FAILED]
    completed_cells = [c for c in cells if c.status == CellStatus.COMPLETED]
    typer.echo(f"\n{len(completed_cells)}/{len(cells)} cells completed")
    if failed:
        # The count belongs here rather than only in the accounting paragraph
        # below, which is gated on a resume or a replay and so never prints on
        # a fresh run -- the run where every cell failing is most likely.
        typer.echo(f"{len(failed)} failed:")
        for cell in failed[:10]:
            typer.echo(f"  {cell.task_id} / {cell.arm_id}: {cell.error}")
        if len(failed) > 10:
            typer.echo(f"  ... and {len(failed) - 10} more; see results.tsv")

    # Anything neither completed nor failed has no other line to appear on:
    # the accounting paragraph below is gated on a resume or a replay. Nothing
    # emits CellStatus.SKIPPED today, so this is how it would surface rather
    # than vanish if something starts to -- and so it is deliberately untested:
    # reaching it needs a hand-built manifest, not a run. `use_enum_values=True`
    # on ConfiguredBaseModel makes `c.status` a plain str, so this renders the
    # same spelling results.tsv carries.
    other = [c for c in cells
             if c.status not in (CellStatus.COMPLETED, CellStatus.FAILED)]
    if other:
        by_status = Counter(str(c.status) for c in other)
        typer.echo(
            "Neither completed nor failed: "
            + ", ".join(f"{n} {status}" for status, n in sorted(by_status.items()))
        )

    # Three categories, because they are three different things and the remedy
    # differs. A resumed cell was read off disk and carries the *earlier* run's
    # `cached` flag, so counting it as a cache replay describes neither -- and
    # --no-cache alone cannot re-run it, since resume skips it before the client
    # is consulted.
    # `failed` is excluded from `measured` rather than falling into it: a FAILED
    # cell has cached=None, and the sentence below claims the measured cells
    # describe the provider as it is now. A cell that raised describes nothing.
    resumed = [c for c in cells if c.resumed]
    replayed = [c for c in cells if not c.resumed and c.cached]
    measured = [c for c in cells
                if not c.resumed and not c.cached and c.status == CellStatus.COMPLETED]

    if resumed or replayed:
        counts = (
            f"\nOf {len(cells)} cells: {len(measured)} measured in this run, "
            f"{len(replayed)} replayed from the response cache, "
            f"{len(resumed)} resumed from a previous run in this directory"
        )
        # `failed` is read off the statuses rather than derived by subtraction:
        # the categories happen to be disjoint today, but CellStatus.SKIPPED
        # exists, and the day something emits it subtraction would call it a
        # failure.
        typer.echo(f"{counts}, {len(failed)} failed." if failed else f"{counts}.")
        remedy = (
            "--no-resume --no-cache" if resumed else "--no-cache"
        )
        typer.echo(
            f"  Only the measured cells describe the provider as it is now. "
            f"Re-run with {remedy} to call the provider for every cell; the "
            f"`resumed` and `cached` columns in results.tsv mark which rows "
            f"were which."
        )

    if grade and not scores:
        typer.echo(
            "\nNothing to grade: --grade scores multiple-choice answers, and this "
            "selection has none. The responses are materialised either way."
        )
    if scores:
        typer.echo("\nMultiple-choice scores:\n")
        # One width for the seven places that format a rate column: the
        # three headers, both precision branches, and `accuracy` and
        # `coverage` on the row line. It was written out at each of them,
        # which is how a six-space literal came to sit beside a `:>7`. The
        # how-to's hand-aligned table is an eighth, pinned by a test.
        # (Counted from the `{w}` occurrences below, not from memory: this
        # said three, then five, and both were short.)
        w = _RATE_WIDTH
        typer.echo(f"  {'arm':<20} {'acc':>{w}} {'cov':>{w}} {'prec':>{w}}   {'n':>5}")
        for arm_id, score in sorted(scores.items()):
            # An em dash where no attempted answer had its correctness
            # established. `prec 0.000` in a column beside arms that answered
            # reads as "got them all wrong", and an arm with nothing to be
            # precise about is exactly the one a comparison must not read
            # that way. Which case it is comes from `scores.tsv`, and from
            # nothing on this surface: one column per disposition -- SCORED's
            # is `attempted`, and the four failure ones are `abstained`,
            # `provider_errors`, `extraction_failures` and `skipped` -- plus
            # `unusable`, which is not a disposition but a subset of
            # `attempted`. The five account for `total` exactly.
            #
            # History: this was stated as a list of causes, three times with
            # three different counts. The causes COMPOSE -- every question
            # declined, the endpoint down all run, every response unreadable,
            # the pair skipped, every attempted answer carrying no recorded
            # correctness, and any mixture -- so no count was a partition and
            # two cases fell through all three. Hence the condition above.
            # Two surfaces were then read as saying which case it is, and
            # neither does. `cov` does not: it is 0.000 when nothing was
            # attempted, 1.000 when everything was and none of it usable, and
            # anything between for a mixture -- and reading it that way is
            # the disambiguator-beside-a-rate trade the citation lines
            # rejected one command over, where it was at least in the same
            # sentence rather than an adjacent column. The notes below the
            # table do not either: one prints for `unusable` and one for
            # `extraction_failures`, the two HARNESS defects, so an arm that
            # declined everything gets the dash and no note at all.
            prec = (f"{'—':>{w}}" if score.precision is None
                    else f"{score.precision:>{w}.3f}")
            typer.echo(
                f"  {arm_id:<20} {score.accuracy:>{w}.3f} {score.coverage:>{w}.3f} "
                f"{prec}   {score.correct:>2}/{score.total}"
            )
        if any(s.unusable for s in scores.values()):
            # The same disclosure `EXTRACTION_FAILED` gets, for the same
            # reason: a harness record gap that moves a published rate has to
            # say so on the surface that printed the rate. This one had only a
            # `logger.warning`, which goes to stderr while the table goes to
            # stdout.
            typer.echo(
                "\n  Some answers were recorded with no correctness. They "
                "count toward coverage and are left out of precision, and "
                "they lower accuracy exactly as a wrong answer would, since "
                "accuracy is over every question asked; see the unusable "
                "column in scores.tsv. Only a hand-edited or older-format run "
                "produces them."
            )
        if any(s.extraction_failures for s in scores.values()):
            typer.echo(
                "\n  Some responses had no recoverable answer. Those count "
                "against coverage and against accuracy, which is over every "
                "question asked -- but they are a harness limitation, not a "
                "provider result; see the extraction_failures column in "
                "scores.tsv."
            )
        if eval_set.is_partial:
            typer.echo(f"\n  {eval_set.partial_reason}")

    if grade and scores:
        typer.echo(
            "\n  These come from a provisional regex extractor, not an LLM judge. "
            "It has produced plausible-looking but wrong numbers before; treat them "
            "as a quick look, not as a result."
        )

    if not grade:
        typer.echo(
            "\nResults materialised, not scored. Every response is on disk with the "
            "prompt that produced it, so scoring can be decided and redone later "
            "without re-running any provider."
        )

    if unscoreable_note:
        typer.echo(unscoreable_note)

    # Named with a real task and arm rather than <placeholders>: cells live
    # under safe_segment(id), which appends a digest to anything it rewrites, so
    # `HP:0001156` writes to `HP_0001156-<digest>/`. The placeholder form told
    # the user to type a path that does not exist and cannot be guessed.
    report_ids = {t.id for t in tasks if t.answer_type == AnswerType.REPORT}
    # A COMPLETED cell, not simply the first arm: if that arm's cell FAILED no
    # output.md was written, and the hint would name a path that is not there --
    # the very thing naming a real task and arm was meant to fix.
    done = next(
        (c for c in cells
         if c.task_id in report_ids and c.status == CellStatus.COMPLETED),
        None,
    )
    if done is not None:
        from .evaluation.matrix import safe_segment
        report_task = next(t for t in tasks if t.id == done.task_id)
        cell_path = f"{safe_segment(done.task_id)}/{safe_segment(done.arm_id)}"
        typer.echo(
            "\nTo score a report against its rubric with an LLM judge:\n"
            f"  deep-research-client eval score {run_dir}/{cell_path}/output.md \\\n"
            f"    --source {source} --adapter {adapter} --task-id {report_task.id}"
        )

    typer.echo(f"\nManifest: {run_dir}/manifest.json")
    typer.echo(f"Results:  {run_dir}/results.tsv")


def _truncation_note(judged_chars: int | None, report_chars: int | None) -> str:
    """Describe how much of a report a judge actually saw, or nothing.

    Both scorers cut a long report to ``MAX_REPORT_CHARS`` before sending it,
    and both record what they cut. Neither printed it, so comprehensiveness
    scored on a report's opening third was indistinguishable from
    comprehensiveness scored on the whole thing.

    The fields are Optional -- a score built before they existed, or by hand,
    has neither -- so the comparison is guarded rather than assumed. Formatting
    an Optional without checking is the defect this command already had once,
    in the line that renders a dimension's score.

    >>> _truncation_note(12000, 40000)
    ' (judged on 12,000 of 40,000 characters)'
    >>> _truncation_note(9000, 9000)
    ''
    >>> _truncation_note(None, 40000)
    ''

    Nothing judged is not a truncated judgement: claim recall with no reference
    claims asks the judge nothing, and "judged on 0 of 29,000 characters" reads
    as a judge that gave up rather than one that was never called.

    >>> _truncation_note(0, 29000)
    ''
    """
    if judged_chars is None or report_chars is None:
        return ""
    if judged_chars <= 0 or judged_chars >= report_chars:
        return ""
    return f" (judged on {judged_chars:,} of {report_chars:,} characters)"


@eval_app.command("score")
def eval_score(
    report: Annotated[Path, typer.Argument(help="Markdown file with the report to score")],
    source: Annotated[str, typer.Option(
        "--source", help="Eval set source (file, directory, or dataset subset)")],
    adapter: Annotated[str, typer.Option(
        "--adapter", "-a", help=f"Eval set format ({_adapter_help()})")] = "yaml",
    task_id: Annotated[Optional[str], typer.Option(
        "--task-id", help="Score against this task; required when the set has more than one")] = None,
    provider_name: Annotated[str, typer.Option(
        "--provider", help="Name of the provider that generated the report")] = "unknown",
    no_fact: Annotated[bool, typer.Option("--no-fact", help="Skip FACT scoring")] = False,
    no_recall: Annotated[bool, typer.Option("--no-recall", help="Skip claim recall scoring")] = False,
    no_race: Annotated[bool, typer.Option("--no-race", help="Skip RACE scoring")] = False,
    no_intrinsic: Annotated[bool, typer.Option("--no-intrinsic", help="Skip intrinsic scoring")] = False,
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o", help="Output file for results (JSON)")] = None,
    llm_base_url: Annotated[Optional[str], typer.Option(
        "--llm-base-url", help="Base URL for LLM judge API")] = None,
    llm_api_key_env: Annotated[str, typer.Option(
        "--llm-api-key-env", help="Env var for LLM judge API key")] = "OPENAI_API_KEY",
    llm_model: Annotated[str, typer.Option(
        "--llm-model", help="Model for LLM judge")] = "gpt-4o-mini",
):
    """Score a saved report against one task from an eval set.

    \b
    Examples:
        deep-research-client eval score report.md --source questions.yaml --task-id fgfr3_mech
        deep-research-client eval score report.md --source Achondroplasia.yaml --adapter dismech --provider falcon
        deep-research-client eval score report.md --source questions.yaml --no-fact --no-race
    """
    import asyncio
    import json as json_mod
    from .evaluation.datamodel import AnswerType
    from .evaluation.runner import EvalConfig, parse_dr_output, score_output

    eval_set = _load_eval_set_or_exit(adapter, source)
    tasks = [t for t in (eval_set.tasks or []) if t.answer_type == AnswerType.REPORT]
    if not tasks:
        present = sorted({t.answer_type for t in (eval_set.tasks or [])})
        _error(
            f"No report-shaped tasks in {eval_set.name}; it holds "
            f"{', '.join(present) or 'nothing'}."
        )
        if AnswerType.MULTIPLE_CHOICE in present:
            _stderr("  Multiple-choice sets are graded by `eval run --grade`, not here.")
        if AnswerType.SHORT_ANSWER in present:
            _stderr("  Short-answer sets are not scored by this client at all yet.")
        raise typer.Exit(1)

    if task_id:
        tasks = [t for t in tasks if t.id == task_id]
        if not tasks:
            _error(f"No task with id {task_id!r} in {eval_set.name}.")
            raise typer.Exit(1)
    elif len(tasks) > 1:
        _error(f"{eval_set.name} has {len(tasks)} report tasks; pass --task-id to choose one:")
        for t in tasks[:20]:
            _stderr(f"  {t.id}")
        raise typer.Exit(1)

    task = tasks[0]
    markdown_text = report.read_text(encoding="utf-8")

    wants_judge = not (no_fact and no_recall and no_race)

    # Built only when a judge-backed scorer will actually run. AsyncOpenAI
    # raises OpenAIError on an empty key at *construction*, so building it
    # unconditionally made `--no-fact --no-recall --no-race` -- the remedy this
    # command's own error offers -- traceback before any scoring, leaving no
    # way to get the intrinsic scores without a key at all.
    llm_client = None
    if wants_judge:
        llm_client = _openai_compatible_client(llm_api_key_env, llm_base_url)
        if llm_client is None:
            _error(
                f"{llm_api_key_env} is not set, so the judge-backed scorers "
                f"cannot run. Either set it (or point --llm-api-key-env at a "
                f"variable that is set), pass --llm-base-url for a local "
                f"endpoint that needs no key, or re-run with --no-fact "
                f"--no-recall --no-race for the intrinsic scores, which need "
                f"no API key."
            )
            raise typer.Exit(1)

    config = EvalConfig(
        run_fact=not no_fact,
        run_claim_recall=not no_recall,
        run_race=not no_race,
        run_intrinsic=not no_intrinsic,
        llm_model=llm_model,
    )

    dr_output = parse_dr_output(task, markdown_text, provider_name)
    result = asyncio.run(score_output(dr_output, task, llm_client, config))

    typer.echo(f"\n{'='*60}")
    typer.echo(f"Task: {result.task_id} | Provider: {result.provider}")
    if result.fact_score:
        fact = result.fact_score
        # Over the pairs the judge ruled on, which is the rate's own
        # denominator; the rest are named separately so a reader who divides
        # gets the number printed.
        judged_pairs = fact.total_citations - fact.unjudged_citations
        if not fact.total_citations:
            line = "  FACT: no citations to verify"
        elif not judged_pairs:
            # "none checkable" was a property of the citations, and the set it
            # describes is wider than that: `score_fact` records `supported=
            # None` for a judge call that raised and for a reply it could not
            # read, so a judge that was simply down reported three entirely
            # checkable PMIDs as uncheckable. Worded with the suffix's own
            # count and words -- `not judged` -- which is the true thing and
            # is already on this line in the measured case.
            line = (f"  FACT: not measured, "
                    f"{fact.unjudged_citations} not judged")
        else:
            line = (f"  FACT: accuracy={fact.citation_accuracy:.2f}, "
                    f"effective_citations={fact.effective_citations}/"
                    f"{judged_pairs}")
        if fact.unjudged_citations and judged_pairs:
            # The fourth score line to say what it could not measure. A report
            # citing only DOIs printed 0.00 over 0/0 and looked like a report
            # whose citations support nothing.
            line += f", {fact.unjudged_citations} not judged"
        typer.echo(line)
    if result.claim_recall_score:
        # The fraction is the rate's own numerator and denominator: recall is
        # over the claims the judge ruled on, so printing it against the full
        # ground-truth count let a reader divide and get a different number.
        cr = result.claim_recall_score
        judged = cr.total_ground_truth_claims - cr.unjudged_claims
        if not cr.total_ground_truth_claims:
            # The rate is absent, not zero -- the same distinction every other
            # line in this block now draws, with the same trigger: a task whose
            # rubric carries no reference claims, which is every task loaded
            # from a benchmark that ships without one.
            line = "  Claim Recall: no reference claims to match against"
        elif not judged:
            # Claims to match, and a judge that ruled on none of them. The
            # `not judged` suffix made this tolerable; it is still a rate over
            # a zero denominator, which is what the branch above refuses. In
            # the suffix's words, not a second phrasing: `(5 to match)` said
            # the same count in different words from the line it replaced.
            line = (f"  Claim Recall: not measured, "
                    f"{cr.unjudged_claims} not judged")
        else:
            line = f"  Claim Recall: {cr.claim_recall:.2f} ({cr.matched_claims}/{judged})"
        if cr.unjudged_claims and judged:
            line += f", {cr.unjudged_claims} not judged"
        # Claim recall truncates the report the same way RACE does, and records
        # the same pair. Recall measured over a report's opening is an
        # understatement, and nothing else on this line says the report was cut.
        #
        # Only where something was judged. `judged_chars` is the length that
        # was *sent*, set on the main path whether or not a judge answered, so
        # appending it unconditionally printed "no claim was judged" and
        # "judged on 12,000 of 51,044 characters" in one line. That is
        # `_truncation_note`'s own argument about "judged on 0 of 29,000",
        # reached with a non-zero count, which its guard cannot see.
        if judged:
            line += _truncation_note(cr.judged_chars, cr.report_chars)
        typer.echo(line)
    if result.race_score:
        race = result.race_score
        if not race.scored_dimensions:
            # The sixth line of this shape, and the one found by enumerating
            # scorers rather than lines: RACE has no citation count to reach
            # it from. `overall_score` WAS 0.0 over an empty list (it is None
            # now) and the four dimensions are always emitted, so a judge that
            # could not be reached -- an endpoint that is down, a rate limit,
            # the 401 this command warns a custom `--llm-base-url` will
            # answer -- printed `overall=0.00 over 0/4 dimensions`: a rate
            # over a zero denominator with a suffix to disambiguate it, which
            # is exactly what the citation lines stopped doing. All four fail
            # together, so this is the commonest RACE failure, not the
            # rarest.
            overall = (f"  RACE: not measured, 0/{len(race.dimensions)} "
                       f"dimensions scored")
        else:
            # Safe to format: `overall_score` is None exactly when
            # `scored_dimensions` is empty, which is the branch above.
            overall = f"  RACE: overall={race.overall_score:.2f}"
            if race.unscored_count:
                # Without this, "every dimension failed" and "a genuinely
                # terrible report" both render as 0.00 -- the distinction
                # unscored_count was added to make.
                overall += (f" over {len(race.scored_dimensions)}"
                            f"/{len(race.dimensions)} dimensions")
            # As on claim recall: what was sent is not what was judged, so the
            # note goes only on a line that reports a judgement.
            overall += _truncation_note(race.judged_chars, race.report_chars)
        typer.echo(overall)
        for d in race.dimensions:
            # `score` is Optional since a judge that cannot be reached records
            # no score. Formatting None with :.1f raises, and this loop is
            # outside runner._run's except -- so a missing API key, which this
            # command warns about and offers --no-race for, tracebacked here
            # after every scorer had run.
            # `normalized_score`, not `score` -- the same predicate
            # `scored_dimensions` uses, so the header and the lines under it
            # answer one question. Asking `d.score is None` made this a THIRD
            # accessor: a dimension scored against a non-positive scale printed
            # a number beneath a header saying nothing was measured. And the
            # denominator is the dimension's own, where `/5` was a literal.
            shown = (
                "unscored" if d.normalized_score is None
                else f"{d.score:.1f}/{d.max_score:g}"
            )
            typer.echo(f"    {d.dimension}: {shown}")
    if result.intrinsic_score:
        isc = result.intrinsic_score
        if isc.citation_verifiability:
            cv = isc.citation_verifiability
            checked = cv.total_citations - cv.unresolvable
            if not cv.total_citations:
                line = "  Citation Verifiability: no citations to check"
            elif not checked:
                # Citations present and not one of them checked. The rate is
                # absent, so this says so -- and says it with the same count
                # and the same words the suffix below uses, rather than a
                # second phrasing for the same fact that no test pins.
                line = (f"  Citation Verifiability: not measured, "
                        f"{cv.unresolvable} not checked")
            else:
                line = (f"  Citation Verifiability: {cv.verified_exist}/{checked} "
                        f"({cv.verifiability:.2f})")
            if cv.unresolvable and checked:
                # "not checked" rather than "could not be looked up": the
                # count now also holds identifiers this scorer never attempts,
                # and its alignment sibling was reworded for exactly this in
                # the commit that gave it the second cause.
                line += f", {cv.unresolvable} not checked"
            typer.echo(line)
            if cv.median_year:
                typer.echo(f"    Median citation year: {cv.median_year}")
        if isc.citation_alignment:
            ca = isc.citation_alignment
            if not ca.total_pairs:
                line = "  Citation-Claim Alignment: no citation-claim pairs"
            elif not ca.total_checked:
                # As above: nothing left to take a rate over, said in the
                # words of the suffix below so the two cannot drift apart.
                line = (f"  Citation-Claim Alignment: not measured, "
                        f"{ca.unresolvable} with nothing to align against")
            else:
                line = (f"  Citation-Claim Alignment: {ca.aligned_count}/"
                        f"{ca.total_checked} ({ca.alignment_rate:.2f})")
            if ca.unresolvable and ca.total_checked:
                # Its sibling above prints this; without it here, a run where
                # PubMed was down reads as an alignment rate over everything.
                # Worded for all three things this counts: a lookup that
                # failed, a real record carrying no title to align a claim
                # against, and a citation never looked up at all.
                line += f", {ca.unresolvable} with nothing to align against"
            typer.echo(line)
        if isc.factual_spot_checks:
            sc = isc.factual_spot_checks
            # `correct_count` includes presence-only checks, which are correct
            # whenever they match -- agreement that was never tested. The
            # accuracy rate is over the checks that compared something, and
            # that is the number worth showing.
            if sc.compared_count:
                typer.echo(
                    f"  Factual Spot Checks: {sc.present_count}/{sc.total_checks} "
                    f"present, accuracy {sc.accuracy_rate:.2f} over "
                    f"{sc.compared_count} check(s) that compared a value"
                )
            else:
                # `accuracy 0.00 over 0 checks` led with a number that reads as
                # "every fact wrong" for the commonest case there is: a task
                # with no rubric, or a rubric of presence-only checks. The rate
                # is not small here, it is absent.
                typer.echo(
                    f"  Factual Spot Checks: {sc.present_count}/{sc.total_checks} "
                    f"present, no accuracy (no check compared a value)"
                )
        if isc.topic_coverage:
            tc = isc.topic_coverage
            if not tc.total_topics:
                typer.echo("  Topic Coverage: no expected topics to cover")
            else:
                typer.echo(f"  Topic Coverage: {tc.covered_count}/{tc.total_topics} "
                           f"({tc.coverage_rate:.2f})")
    if result.error:
        typer.echo(f"  Errors: {result.error}")

    if output:
        output.write_text(
            json_mod.dumps(result.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        typer.echo(f"\nResults written to {output}")


def _claims_backend_failure(error: ProviderError) -> str:
    """What to tell the reader when the Claude Code backend fails, and what to try.

    ``ProviderError.actionable_message`` suggests another ``--provider``,
    which ``claims extract`` has no option for, so the advice here is its own.

    Args:
        error: A classified failure of the ``claude`` CLI.

    Returns:
        The diagnosis and the next steps that apply to ``claims extract``.

    >>> from deep_research_client.exceptions import ProviderAuthError
    >>> print(_claims_backend_failure(ProviderAuthError("claude_code", "Invalid API key. Please run /login")))
    claude_code: Invalid API key. Please run /login -- the API key is missing, invalid, or lacks access to this endpoint. Try: `deep-research-client providers --check --provider claude_code`, or --llm-backend openai
    """
    return (
        f"{error.provider}: {error.diagnosis}. Try: `deep-research-client providers "
        f"--check --provider {error.provider}`, or --llm-backend openai"
    )


def _validate_llm_backend_flags(backend: str, base_url: Optional[str]) -> None:
    """Reject an unknown backend or an impossible flag combination, fail-fast.

    Called before any source is read, and whether or not a model is actually
    needed, so ``claims extract foo.yaml --llm-backend bogus`` is rejected even
    though a curated source would not call a model.

    Args:
        backend: The ``--llm-backend`` value.
        base_url: The ``--llm-base-url`` value, or None.

    Raises:
        typer.Exit: With a message on an unknown backend, or ``--llm-base-url``
            given for the ``claude-code`` backend.
    """
    backends = ("openai", "claude-code")
    if backend not in backends:
        _error(f"Unknown --llm-backend {backend!r}. Use one of: {', '.join(backends)}")
        raise typer.Exit(1)
    if backend == "claude-code" and base_url:
        _error("--llm-base-url is for the openai backend; claude-code calls the local CLI.")
        raise typer.Exit(1)


def _claims_llm_client(
    backend: str,
    llm_model: Optional[str],
    base_url: Optional[str],
    api_key_env: str,
    *,
    purpose: str,
) -> tuple[Any, str]:
    """Build the LLM client and resolve the model for a claims subcommand.

    Shared by ``claims extract`` and ``claims align``, which call a model the same
    way. Exits the program with a usable message on any misconfiguration, so the
    caller gets a ready client and model or nothing.

    Args:
        backend: ``openai`` or ``claude-code``.
        llm_model: The model the user named, or None for the backend's default.
        base_url: An OpenAI-compatible base URL, or None.
        api_key_env: Env var holding the API key, for the openai backend.
        purpose: What needs the model, completing "... is not set, and <purpose>".

    Returns:
        An async client and the model id to use with it.
    """
    from .claims.llm import DEFAULT_MODEL

    _validate_llm_backend_flags(backend, base_url)

    if backend == "claude-code":
        from .claude_code_chat import DEFAULT_CLAUDE_CODE_MODEL, ClaudeCodeChatClient

        if shutil.which("claude") is None:
            _error("--llm-backend claude-code needs the `claude` CLI on PATH, and it is not there.")
            raise typer.Exit(1)
        return ClaudeCodeChatClient(), (llm_model or DEFAULT_CLAUDE_CODE_MODEL)

    client = _openai_compatible_client(api_key_env, base_url)
    if client is None:
        _error(
            f"{api_key_env} is not set, and {purpose}. Set it (or point "
            f"--llm-api-key-env at a variable that is set), or pass "
            f"--llm-base-url for a local endpoint that needs no key, or "
            f"--llm-backend claude-code to use a logged-in Claude Code."
        )
        raise typer.Exit(1)
    return client, (llm_model or DEFAULT_MODEL)


claims_app = typer.Typer(help="Extract the claims a source makes, align them across sources, and verify what needs review")
app.add_typer(claims_app, name="claims")


@claims_app.command("extract")
def claims_extract(
    source: Annotated[Path, typer.Argument(
        help="A markdown report, or a YAML/JSON document")],
    source_format: Annotated[str, typer.Option(
        "--format",
        help="How to read the source: auto, markdown, dismech, gene-review, structured")] = "auto",
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o",
        help="Write the claim set here (.json, .yaml or .yml) instead of JSON to stdout")] = None,
    llm_backend: Annotated[str, typer.Option(
        "--llm-backend",
        help="How the model is called: openai (any OpenAI-compatible API) or "
             "claude-code (the local Claude Code CLI, no API key)")] = "openai",
    llm_model: Annotated[Optional[str], typer.Option(
        "--llm-model",
        help="Model that decomposes prose into claims (default gpt-4o-mini, "
             "or sonnet with --llm-backend claude-code)")] = None,
    llm_base_url: Annotated[Optional[str], typer.Option(
        "--llm-base-url", help="Base URL of an OpenAI-compatible API (e.g. CBORG)")] = None,
    llm_api_key_env: Annotated[str, typer.Option(
        "--llm-api-key-env", help="Env var holding the API key")] = "OPENAI_API_KEY",
    concurrency: Annotated[int, typer.Option(
        "--concurrency", min=1, help="Model requests in flight at once")] = 4,
    llm_max_tokens: Annotated[int, typer.Option(
        "--llm-max-tokens", min=1,
        help="Reply budget per section; a reply cut off at it is an error")] = 4096,
    citations: Annotated[Optional[Path], typer.Option(
        "--citations",
        help="A report's separate citations file (research --separate-citations). "
             "By default <report>.citations.md or <report>.md.citations.md, if present")] = None,
):
    """Extract the claims a source makes, without judging whether they are true.

    A markdown report, or the prose fields of a generic YAML/JSON document, is
    decomposed into atomic claims by a model; each claim keeps the passage that
    states it, located in the source. Curated dismech and ai-gene-review files
    map record by record with no model.

    Examples:

      deep-research-client claims extract report.md -o report.claims.json

      deep-research-client claims extract report.md --llm-backend claude-code --llm-model opus

      deep-research-client claims extract Marfan_Syndrome.yaml -o marfan.claims.yaml
    """
    import json

    import yaml

    from .claims import SourceFormat, aextract_claims, needs_llm, resolve_format
    from .claims.extract import find_citations_file
    from .claims.models import ids_by_section
    from .claims.llm import DEFAULT_MODEL

    if not source.is_file():
        _error(f"File not found: {source}")
        raise typer.Exit(1)
    try:
        requested = SourceFormat(source_format)
    except ValueError:
        choices = ", ".join(f.value for f in SourceFormat)
        _error(f"Cannot read {source} as {source_format!r}. Use one of: {choices}")
        raise typer.Exit(1)
    try:
        fmt = resolve_format(source, requested)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        _error(f"Could not parse {source}: {exc}")
        raise typer.Exit(1)

    if citations is not None and not citations.is_file():
        _error(f"Citations file not found: {citations}")
        raise typer.Exit(1)
    if citations is None and fmt == SourceFormat.MARKDOWN:
        citations = find_citations_file(source)
        if citations is not None:
            logger.info(f"Resolving [n] markers through {citations}")

    # Check the backend flags even for curated sources that need no model, so a
    # wrong backend is named up front rather than silently ignored.
    _validate_llm_backend_flags(llm_backend, llm_base_url)
    llm_client: Any = None
    model = llm_model or DEFAULT_MODEL
    if needs_llm(fmt):
        llm_client, model = _claims_llm_client(
            llm_backend, llm_model, llm_base_url, llm_api_key_env,
            purpose=f"claims are extracted from {fmt.value} sources by a model",
        )

    import openai

    try:
        claims = asyncio.run(aextract_claims(
            source, source_format=fmt, llm_client=llm_client,
            model=model, concurrency=concurrency, max_tokens=llm_max_tokens,
            citations_file=citations,
        ))
    except ProviderError as exc:
        _error(f"Could not extract claims from {source}: {_claims_backend_failure(exc)}")
        raise typer.Exit(1)
    except (ValueError, openai.APIError) as exc:
        _error(f"Could not extract claims from {source}: {exc}")
        raise typer.Exit(1)

    unanchored = claims.unanchored_claims
    if unanchored:
        near = sum(1 for c in unanchored if c.nearest_passage is not None)
        _warn(
            f"{len(unanchored)} of {len(claims.claim_list)} claims could not be "
            f"found in the source; they are kept with anchor_status UNANCHORED "
            f"and no span, and should not be taken as coming from it. "
            f"{near} have a nearest_passage showing the closest text found."
        )
    conflicting = claims.cited_background_claims
    if conflicting:
        _warn(
            f"{len(conflicting)} claims are marked as background knowledge but carry "
            f"a citation ({ids_by_section(conflicting)}); either the basis or the "
            f"citation the model attached to them is wrong."
        )
    logger.info(f"Extracted {len(claims.claim_list)} claims from {source}")

    payload = claims.model_dump(mode="json", exclude_none=True)
    if output is None:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if output.suffix.lower() in (".yaml", ".yml"):
        rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    else:
        rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        output.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        _error(f"Could not write {output}: {exc}")
        raise typer.Exit(1)
    logger.info(f"Claims written to {output}")


def _load_claim_set(path: Path) -> "ClaimSet":
    """Load a ClaimSet written by `claims extract`, as JSON or YAML by suffix."""
    import json

    import yaml

    from .claims import ClaimSet

    if not path.is_file():
        _error(f"File not found: {path}")
        raise typer.Exit(1)
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text) if path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        _error(f"Could not parse {path} as a claim set: {exc}")
        raise typer.Exit(1)
    try:
        return ClaimSet.model_validate(data)
    except ValueError as exc:
        _error(f"{path} is not a valid claim set (from `claims extract`): {exc}")
        raise typer.Exit(1)


def _load_alignment(path: Path) -> "ClaimAlignment":
    """Load a ClaimAlignment written by `claims align`, as JSON or YAML by suffix."""
    import json

    import yaml

    from .claims import ClaimAlignment

    if not path.is_file():
        _error(f"Alignment file not found: {path}")
        raise typer.Exit(1)
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text) if path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        _error(f"Could not parse {path} as an alignment: {exc}")
        raise typer.Exit(1)
    try:
        return ClaimAlignment.model_validate(data)
    except ValueError as exc:
        _error(f"{path} is not a valid alignment (from `claims align`): {exc}")
        raise typer.Exit(1)


def _render_payload(payload: dict, output: Optional[Path]) -> None:
    """Write a model's JSON payload to a file by suffix, or echo it to stdout."""
    import json

    import yaml

    if output is None:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if output.suffix.lower() in (".yaml", ".yml"):
        rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    else:
        rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        output.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        _error(f"Could not write {output}: {exc}")
        raise typer.Exit(1)


@claims_app.command("align")
def claims_align(
    claims_a: Annotated[Path, typer.Argument(
        help="A claim set from `claims extract` (the A side)")],
    claims_b: Annotated[Optional[Path], typer.Argument(
        help="A second claim set (the B side). Omit to align the first set with "
             "itself, finding where it repeats, refines or contradicts itself")] = None,
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o",
        help="Write the alignment here (.json, .yaml or .yml) instead of JSON to stdout")] = None,
    rubric: Annotated[bool, typer.Option(
        "--rubric/--no-rubric",
        help="Also compute report-level rubric metrics and print a summary to stderr")] = False,
    rubric_output: Annotated[Optional[Path], typer.Option(
        "--rubric-output",
        help="Write the rubric summary here (.json/.yaml); implies --rubric")] = None,
    reference: Annotated[Optional[str], typer.Option(
        "--reference",
        help="Which side the rubric judges the other against: a or b (default b). "
             "Only applies with two inputs")] = None,
    llm_backend: Annotated[str, typer.Option(
        "--llm-backend",
        help="How the model is called: openai (any OpenAI-compatible API) or "
             "claude-code (the local Claude Code CLI, no API key)")] = "openai",
    llm_model: Annotated[Optional[str], typer.Option(
        "--llm-model",
        help="Model that classifies the semantic relation (default gpt-4o-mini, "
             "or sonnet with --llm-backend claude-code)")] = None,
    llm_base_url: Annotated[Optional[str], typer.Option(
        "--llm-base-url", help="Base URL of an OpenAI-compatible API (e.g. CBORG)")] = None,
    llm_api_key_env: Annotated[str, typer.Option(
        "--llm-api-key-env", help="Env var holding the API key")] = "OPENAI_API_KEY",
    concurrency: Annotated[int, typer.Option(
        "--concurrency", min=1, help="Model requests in flight at once")] = 4,
    llm_max_tokens: Annotated[Optional[int], typer.Option(
        "--llm-max-tokens", min=1,
        help="Reply budget per pair; a reply cut off at it is an error")] = None,
    min_overlap: Annotated[Optional[float], typer.Option(
        "--min-overlap", min=0.0, max=1.0,
        help="Lexical overlap (Jaccard) at or above which a pair is a candidate")] = None,
):
    """Align the claims of one source against another, or a source with itself.

    Inputs are claim sets from `claims extract`. With two, A is aligned against B.
    With one, the set is aligned against itself (the within-report case: where a
    report repeats, refines or contradicts its own claims). Candidate pairs are
    proposed without a model (shared entities, shared citations, lexical overlap);
    a model then classifies each pair's semantic relation (identical, subsumes,
    close, consistent, complementary, contradictory, unrelated). The evidential
    relation (observation vs attribution vs background knowledge) and the
    shared-citation flag are derived from the claims, not judged.

    The rubric (--rubric) is only meaningful for two different sources, so it is
    refused for a within-source alignment.

    Examples:

      deep-research-client claims align a.claims.json b.claims.json -o align.json

      deep-research-client claims align report.claims.json gold.claims.yaml \\
        --llm-backend claude-code --rubric --reference b

      deep-research-client claims align report.claims.json \\
        --llm-backend claude-code -o self.align.json
    """
    from .claims import aalign_claim_sets, aalign_within, summarize_alignment
    from .claims.align_llm import DEFAULT_ALIGN_MAX_TOKENS
    from .claims.candidates import DEFAULT_MIN_OVERLAP

    within = claims_b is None
    if reference is not None and reference not in ("a", "b"):
        _error(f"--reference must be a or b, not {reference!r}")
        raise typer.Exit(1)
    if within and reference is not None:
        _error("--reference applies to the rubric, which compares two sources; it has "
               "no meaning when aligning a set with itself.")
        raise typer.Exit(1)
    if within and (rubric or rubric_output is not None):
        _error("--rubric compares two sources; it does not apply to aligning a set with itself.")
        raise typer.Exit(1)
    ref_side = reference or "b"

    set_a = _load_claim_set(claims_a)
    set_b = _load_claim_set(claims_b) if claims_b is not None else None

    llm_client, model = _claims_llm_client(
        llm_backend, llm_model, llm_base_url, llm_api_key_env,
        purpose="claims are aligned by a model",
    )

    import openai

    max_tokens = llm_max_tokens if llm_max_tokens is not None else DEFAULT_ALIGN_MAX_TOKENS
    overlap = min_overlap if min_overlap is not None else DEFAULT_MIN_OVERLAP
    try:
        if within:
            alignment = asyncio.run(aalign_within(
                set_a, llm_client=llm_client, model=model,
                concurrency=concurrency, max_tokens=max_tokens, min_overlap=overlap,
            ))
        else:
            assert set_b is not None
            alignment = asyncio.run(aalign_claim_sets(
                set_a, set_b, llm_client=llm_client, model=model,
                concurrency=concurrency, max_tokens=max_tokens, min_overlap=overlap,
            ))
    except ProviderError as exc:
        _error(f"Could not align the claim sets: {_claims_backend_failure(exc)}")
        raise typer.Exit(1)
    except (ValueError, openai.APIError) as exc:
        _error(f"Could not align the claim sets: {exc}")
        raise typer.Exit(1)

    if within:
        alone = len(alignment.unpaired_ids([c.id for c in set_a.claim_list]))
        logger.info(
            "Aligned %d pairs among %d claims; %d claims relate to no other",
            len(alignment.aligned_pairs), len(set_a.claim_list), alone,
        )
    else:
        assert set_b is not None
        unaligned_a = alignment.unaligned_a_ids([c.id for c in set_a.claim_list])
        unaligned_b = alignment.unaligned_b_ids([c.id for c in set_b.claim_list])
        logger.info(
            "Aligned %d pairs across %d A claims and %d B claims; %d A and %d B align to nothing",
            len(alignment.aligned_pairs), len(set_a.claim_list), len(set_b.claim_list),
            len(unaligned_a), len(unaligned_b),
        )
    if alignment.contradictions:
        _warn(
            f"{len(alignment.contradictions)} aligned pairs are contradictory "
            f"({', '.join(p.id for p in alignment.contradictions[:10])}"
            f"{', ...' if len(alignment.contradictions) > 10 else ''})"
        )

    _render_payload(alignment.model_dump(mode="json", exclude_none=True), output)
    if output is not None:
        logger.info(f"Alignment written to {output}")

    if rubric or rubric_output is not None:
        assert set_b is not None  # within was refused above
        summary = summarize_alignment(alignment, set_a, set_b, reference=ref_side)
        _warn(f"Rubric (reference = source {ref_side}):")
        for metric in summary.metrics or []:
            value = "n/a" if metric.value is None else f"{metric.value:.2f}"
            _warn(f"  {metric.name}: {value} ({metric.numerator}/{metric.denominator}) -- {metric.note}")
        if rubric_output is not None:
            _render_payload(summary.model_dump(mode="json", exclude_none=True), rubric_output)
            logger.info(f"Rubric written to {rubric_output}")


@claims_app.command("ground")
def claims_ground(
    claims_file: Annotated[Path, typer.Argument(
        help="A claim set from `claims extract`")],
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o",
        help="Write the grounded claim set here (.json/.yaml) instead of JSON to stdout")] = None,
    ontology_config: Annotated[Optional[Path], typer.Option(
        "--ontology-config",
        help="An oak_config.yaml naming the ontologies to ground against and how each is reached")] = None,
    ontologies: Annotated[Optional[str], typer.Option(
        "--ontologies",
        help="A built-in ontology set instead of a config file. One of: biomedical")] = None,
    max_terms: Annotated[Optional[int], typer.Option(
        "--max-terms", min=1,
        help="Ground only the this-many most frequent distinct labels (ontology search is slow)")] = None,
    adapter: Annotated[str, typer.Option(
        "--adapter",
        help="Default OAK adapter for a config entry with no value (e.g. ols:, sqlite:obo:)")] = "ols:",
    terms_cache: Annotated[Optional[Path], typer.Option(
        "--terms-cache", help="Directory where OAK caches labels between runs")] = None,
    offline: Annotated[bool, typer.Option(
        "--offline", help="Resolve only from the cache; never reach the network")] = False,
    include_definitions: Annotated[bool, typer.Option(
        "--include-definitions",
        help="Show candidate definitions to the model. Extra lookups over a networked "
             "adapter; worth it with a local sqlite:obo: adapter")] = False,
    llm_backend: Annotated[str, typer.Option(
        "--llm-backend",
        help="How the model is called: openai or claude-code")] = "openai",
    llm_model: Annotated[Optional[str], typer.Option(
        "--llm-model", help="Model that chooses among ontology candidates")] = None,
    llm_base_url: Annotated[Optional[str], typer.Option(
        "--llm-base-url", help="Base URL of an OpenAI-compatible API (e.g. CBORG)")] = None,
    llm_api_key_env: Annotated[str, typer.Option(
        "--llm-api-key-env", help="Env var holding the API key")] = "OPENAI_API_KEY",
    concurrency: Annotated[int, typer.Option(
        "--concurrency", min=1, help="Terms grounded in flight at once")] = 4,
    llm_max_tokens: Annotated[Optional[int], typer.Option(
        "--llm-max-tokens", min=1, help="Reply budget per term")] = None,
):
    """Ground a claim set's entities to ontology CURIEs, so they align on shared terms.

    Each distinct entity label is searched against the configured ontologies with
    OAK, and a model chooses the term that denotes it, or none. The most frequent
    labels are grounded first (ontology search is the slow step); `--max-terms`
    bounds the work. Grounding fills `EntityMention.id`; it does not change labels.

    This is an opt-in step: the claims from `extract` are usable without it. It
    needs the `terms` extra (`pip install "deep_research_client[terms]"`) for OAK.

    Examples:

      deep-research-client claims ground report.claims.json --ontologies biomedical \\
        --llm-backend claude-code -o report.grounded.json

      deep-research-client claims ground report.claims.json \\
        --ontology-config oak_config.yaml --max-terms 200 --adapter sqlite:obo:
    """
    import asyncio
    import importlib.util

    from .claims import OakGrounder, aground_claims, biomedical_ontology_config
    from .claims.grounding_llm import DEFAULT_GROUNDING_MAX_TOKENS
    from .claims.grounding_oak import TERM_INSTALL_HINT, GroundingError
    from .ontologies import OntologyConfig

    if (ontology_config is None) == (ontologies is None):
        _error("Give exactly one of --ontology-config or --ontologies.")
        raise typer.Exit(1)
    if ontologies is not None and ontologies != "biomedical":
        _error(f"Unknown --ontologies {ontologies!r}. Available built-in sets: biomedical")
        raise typer.Exit(1)
    if ontology_config is not None and not ontology_config.is_file():
        _error(f"Ontology config not found: {ontology_config}")
        raise typer.Exit(1)

    if ontologies is not None:
        config = biomedical_ontology_config()
    else:
        assert ontology_config is not None  # exactly one of the two is set (checked above)
        config = OntologyConfig.from_file(ontology_config)
    claim_set = _load_claim_set(claims_file)
    llm_client, model = _claims_llm_client(
        llm_backend, llm_model, llm_base_url, llm_api_key_env,
        purpose="ontology candidates are chosen by a model",
    )

    import openai

    # Fail fast and specifically when the OAK extra is absent, before any search,
    # rather than letting an ImportError surface from inside a worker thread mid-run.
    if importlib.util.find_spec("linkml_term_validator") is None:
        _error(TERM_INSTALL_HINT)
        raise typer.Exit(1)

    grounder = OakGrounder(
        config, llm_client=llm_client, model=model, adapter=adapter,
        cache_dir=terms_cache, offline=offline, include_definitions=include_definitions,
        max_tokens=llm_max_tokens if llm_max_tokens is not None else DEFAULT_GROUNDING_MAX_TOKENS,
    )
    try:
        grounded = asyncio.run(aground_claims(
            claim_set, grounder, max_terms=max_terms, concurrency=concurrency,
        ))
    except GroundingError as exc:
        _error(str(exc))
        raise typer.Exit(1)
    except ProviderError as exc:
        _error(f"Could not ground the claims: {_claims_backend_failure(exc)}")
        raise typer.Exit(1)
    except (ValueError, openai.APIError) as exc:
        _error(f"Could not ground the claims: {exc}")
        raise typer.Exit(1)

    if grounder.searches_failed:
        attempted = grounder.searches_failed + grounder.searches_ok
        _warn(
            f"{grounder.searches_failed} of {attempted} ontology searches failed; some labels "
            f"may be ungrounded. Check the warnings above (connectivity, adapters, config)."
        )
    info = grounded.grounder
    if info is not None:
        _warn(
            f"Grounded {info.grounded} of {info.considered} distinct entity labels "
            f"against {', '.join(info.ontologies or [])}."
        )
    _render_payload(grounded.model_dump(mode="json", exclude_none=True), output)
    if output is not None:
        logger.info(f"Grounded claims written to {output}")


@claims_app.command("verify")
def claims_verify(
    claims_file: Annotated[Path, typer.Argument(
        help="A claim set from `claims extract`")],
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o",
        help="Write the verification report here (.json/.yaml) instead of JSON to stdout")] = None,
    alignment: Annotated[Optional[Path], typer.Option(
        "--alignment",
        help="An alignment of this set from `claims align`, for contradiction flags")] = None,
    check_citations: Annotated[bool, typer.Option(
        "--check-citations",
        help="Resolve each cited identifier against its source (needs the `validation` "
             "extra and network); off by default, so verification is pure triage")] = False,
    email: Annotated[Optional[str], typer.Option(
        "--email",
        help="Contact address for the NCBI API when checking citations (raises the rate limit)")] = None,
    cache: Annotated[Optional[Path], typer.Option(
        "--cache", help="Directory where resolved references are cached between runs")] = None,
    trust_cache: Annotated[bool, typer.Option(
        "--trust-cache",
        help="Use references already in --cache (default: ~/.deep_research_cache/references) "
             "exactly as they are on disk, never "
             "re-fetching or rewriting them; for a cache committed to version control")] = False,
    max_claims: Annotated[Optional[int], typer.Option(
        "--max-claims", min=1,
        help="Check citations for at most this-many claims (triage still sees every claim)")] = None,
    concurrency: Annotated[int, typer.Option(
        "--concurrency", min=1,
        help="Verifier calls in flight at once (citation checks run one at a time)")] = 4,
):
    """Flag the claims and pairs that need review, and optionally check their citations.

    Triage always runs: it reads the claim set (and, with `--alignment`, the
    contradictions found between its claims) and raises a flag wherever something
    needs a look -- a domain finding that cites nothing, a citation resolving to no
    identifier, a point framed as settled consensus, a contradiction. Each flag is
    tagged with who can settle it: a machine, an agent, or only a person.

    Triage needs nothing installed and reaches no network. `--check-citations`
    additionally resolves each cited identifier against its source to catch
    fabricated citations; it needs the `validation` extra
    (`pip install "deep_research_client[validation]"`) and the network.

    Examples:

      deep-research-client claims verify report.claims.json \\
        --alignment report.self-align.json -o report.verified.json

      deep-research-client claims verify report.claims.json --check-citations
    """
    import asyncio
    import importlib.util

    from .claims import CitationVerifier, Verifier, averify_claims
    from .claims.verification_citation import report_topic_text
    from .claims.verification_models import Decidability

    claim_set = _load_claim_set(claims_file)
    loaded_alignment = _load_alignment(alignment) if alignment is not None else None

    if not check_citations:
        # As `research` does for its --validation-* options: compared against the
        # default, so an explicit-but-falsy value such as --email "" still warns.
        unused_citation_flags: tuple[tuple[str, object, object], ...] = (
            ("--email", email, None),
            ("--cache", cache, None),
            ("--trust-cache", trust_cache, False),
        )
        for flag_name, flag_value, default in unused_citation_flags:
            if flag_value != default:
                _warn(f"{flag_name} has no effect without --check-citations")

    verifiers: list[Verifier] = []
    if check_citations:
        # Fail fast and specifically when the validation extra is absent, before any
        # resolution, rather than letting an ImportError surface from a worker thread.
        if importlib.util.find_spec("linkml_reference_validator") is None:
            from .validation.validator import INSTALL_HINT

            _error(INSTALL_HINT)
            raise typer.Exit(1)
        # Relevance is weighed against the report's vocabulary (a single claim is too
        # little text for the keyword heuristic), so pass the whole set's claim text.
        verifiers.append(CitationVerifier(
            topic_text=report_topic_text(claim_set), email=email, cache_dir=cache,
            trust_cached_entries=trust_cache))

    report = asyncio.run(averify_claims(
        claim_set, verifiers, alignment=loaded_alignment,
        max_claims=max_claims, concurrency=concurrency,
    ))

    human = len(report.needs_human)
    agent = len(report.needs_agent)
    machine = sum(1 for f in report.flag_list if f.decidability == Decidability.MACHINE)
    _warn(
        f"{report.flag_count} review flags ({human} need a human, {agent} an agent, "
        f"{machine} a machine) across {report.verifier.considered} claims."
    )
    if check_citations:
        _warn(f"Checked citations for {report.verifier.verified} claims.")
    _render_payload(report.model_dump(mode="json", exclude_none=True), output)
    if output is not None:
        logger.info(f"Verification report written to {output}")


def main():
    """Main entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
