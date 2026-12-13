"""Main client for deep research tools."""

import asyncio
import importlib
import json
import logging
import os
import time
from datetime import datetime
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

from .cache import CacheManager
from .exceptions import (
    NoProvidersConfiguredError,
    ProviderError,
    ProviderNotConfiguredError,
    is_fallback_worthy,
)
from .models import (
    ResearchResult,
    ProviderAttempt,
    ProviderConfig,
    CacheConfig,
    QueryMetadata,
)
from .model_cards import PROVIDER_MODEL_CARDS
from .ontologies import OntologyConfig
from .providers import ProviderRegistry, ResearchProvider
from .provider_params import (
    PROVIDER_PARAMS_REGISTRY,
    BaseProviderParams,
    create_provider_params,
    normalize_list_params,
)

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes"})


def in_claude_code_session(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when running inside an active Claude Code session (local or cloud).

    Claude Code sets ``CLAUDECODE=1`` in spawned subprocesses,
    ``CLAUDE_CODE_REMOTE=true`` in cloud/remote sessions, and
    ``CLAUDE_CODE_ENTRYPOINT`` (e.g. ``cli``, ``vscode``, ``sdk-py``) for the
    host entry point.

    >>> in_claude_code_session({})
    False
    >>> in_claude_code_session({"CLAUDECODE": "1"})
    True
    >>> in_claude_code_session({"CLAUDE_CODE_REMOTE": "true"})
    True
    >>> in_claude_code_session({"CLAUDE_CODE_ENTRYPOINT": "cli"})
    True
    >>> in_claude_code_session({"CLAUDECODE": "0", "CLAUDE_CODE_REMOTE": "false"})
    False
    """
    source = os.environ if env is None else env
    if source.get("CLAUDECODE", "").strip().lower() in _TRUTHY_ENV_VALUES:
        return True
    if source.get("CLAUDE_CODE_REMOTE", "").strip().lower() in _TRUTHY_ENV_VALUES:
        return True
    if source.get("CLAUDE_CODE_ENTRYPOINT", "").strip():
        return True
    return False


logger = logging.getLogger(__name__)

PROVIDER_CLASS_PATHS: dict[str, tuple[str, str]] = {
    "openai": ("deep_research_client.providers.openai", "OpenAIProvider"),
    "falcon": ("deep_research_client.providers.falcon", "FalconProvider"),
    "asta": ("deep_research_client.providers.asta", "AstaProvider"),
    "perplexity": ("deep_research_client.providers.perplexity", "PerplexityProvider"),
    "consensus": ("deep_research_client.providers.consensus", "ConsensusProvider"),
    "elicit": ("deep_research_client.providers.elicit", "ElicitProvider"),
    "cyberian": ("deep_research_client.providers.cyberian", "CyberianProvider"),
    "openscientist": ("deep_research_client.providers.openscientist", "OpenScientistProvider"),
    "claude_code": ("deep_research_client.providers.claude_code", "ClaudeCodeProvider"),
    "antigravity": ("deep_research_client.providers.antigravity", "AntigravityProvider"),
    "claude_managed": ("deep_research_client.providers.claude_managed", "ClaudeManagedProvider"),
    "biomni": ("deep_research_client.providers.biomni", "BiomniProvider"),
    "tooluniverse": ("deep_research_client.providers.tooluniverse", "ToolUniverseProvider"),
    "unsloth": ("deep_research_client.providers.unsloth", "UnslothProvider"),
    "openrouter": ("deep_research_client.providers.openrouter", "OpenRouterProvider"),
    "deeper_med": ("deep_research_client.providers.deeper_med", "DeeperMedProvider"),
    "toxindex": ("deep_research_client.providers.toxindex", "ToxIndexProvider"),
    "rss_agent": ("deep_research_client.providers.rss_agent", "RssAgentProvider"),
    "mock": ("deep_research_client.providers.mock", "MockProvider"),
}


def load_provider_class(provider_name: str) -> type[ResearchProvider]:
    """Import a provider's class by name, without constructing it.

    The class is where a provider declares what it needs -- its credential,
    its registration requirement, whether it is a stub -- so this is how the
    CLI reads those facts instead of keeping its own copy (issue #70).
    Provider modules import their optional dependencies lazily, so this is
    safe without any extra installed.

    Args:
        provider_name: Canonical name of a provider in PROVIDER_CLASS_PATHS.

    Returns:
        The provider class.

    Raises:
        ValueError: If the name is not a provider.

    >>> load_provider_class("falcon").credential_env_var
    'EDISON_API_KEY'
    """
    class_path = PROVIDER_CLASS_PATHS.get(provider_name)
    if class_path is None:
        raise ValueError(f"Unknown provider: {provider_name}")

    module_name, class_name = class_path
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


class DeepResearchClient:
    """Main client for accessing deep research tools."""

    def __init__(
        self,
        cache_config: Optional[CacheConfig] = None,
        provider_configs: Optional[dict[str, ProviderConfig]] = None
    ):
        """Initialize the client with optional configurations.

        Args:
            cache_config: Cache configuration (uses defaults if None)
            provider_configs: Provider configurations (auto-detects from env if None)
        """
        # Initialize cache
        self.cache_config = cache_config or CacheConfig()
        self.cache = CacheManager(self.cache_config)

        # Initialize provider registry
        self.registry = ProviderRegistry()

        # Setup providers
        if provider_configs:
            self._setup_providers_from_config(provider_configs)
        else:
            self._setup_providers_from_env()

    def _setup_providers_from_env(self) -> None:
        """Setup providers by auto-detecting from environment variables."""
        # OpenAI provider
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            config = ProviderConfig(
                name="openai",
                api_key=openai_key,
                enabled=True
            )
            self.registry.register(self._create_provider("openai", config))

        # Edison provider (formerly Falcon/FutureHouse)
        edison_key = os.getenv("EDISON_API_KEY") or os.getenv("FUTUREHOUSE_API_KEY")
        if edison_key:
            # Show deprecation warning if using old env var
            if not os.getenv("EDISON_API_KEY") and os.getenv("FUTUREHOUSE_API_KEY"):
                import warnings
                warnings.warn(
                    "FUTUREHOUSE_API_KEY is deprecated. Please use EDISON_API_KEY instead.",
                    DeprecationWarning,
                    stacklevel=2
                )
            config = ProviderConfig(
                name="falcon",
                api_key=edison_key,
                enabled=True
            )
            self.registry.register(self._create_provider("falcon", config))

        # Asta provider
        asta_key = os.getenv("ASTA_API_KEY")
        if asta_key:
            config = ProviderConfig(
                name="asta",
                api_key=asta_key,
                enabled=True,
            )
            self.registry.register(self._create_provider("asta", config))

        # Perplexity provider
        perplexity_key = os.getenv("PERPLEXITY_API_KEY")
        if perplexity_key:
            config = ProviderConfig(
                name="perplexity",
                api_key=perplexity_key,
                enabled=True
            )
            self.registry.register(self._create_provider("perplexity", config))

        # OpenRouter provider - any model OpenRouter serves, through one key.
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        if openrouter_key:
            openrouter_config = ProviderConfig(
                name="openrouter",
                api_key=openrouter_key,
                base_url=os.getenv("OPENROUTER_BASE_URL"),
                enabled=True,
            )
            self.registry.register(self._create_provider("openrouter", openrouter_config))

        # Consensus provider
        consensus_key = os.getenv("CONSENSUS_API_KEY")
        if consensus_key:
            config = ProviderConfig(
                name="consensus",
                api_key=consensus_key,
                enabled=True
            )
            self.registry.register(self._create_provider("consensus", config))

        # Elicit provider - research reports and paper search (Pro plan or above)
        elicit_key = os.getenv("ELICIT_API_KEY")
        if elicit_key:
            config = ProviderConfig(name="elicit", api_key=elicit_key, enabled=True)
            self.registry.register(self._create_provider("elicit", config))

        # OpenScientist provider
        openscientist_key = os.getenv("OPENSCIENTIST_API_KEY")
        if openscientist_key:
            openscientist_url = os.getenv("OPENSCIENTIST_URL", "https://www.openscientist.io")
            config = ProviderConfig(
                name="openscientist",
                api_key=openscientist_key,
                base_url=openscientist_url,
                enabled=True,
                timeout=3600,  # 1 hour default for long-running jobs
            )
            self.registry.register(self._create_provider("openscientist", config))

        # Cyberian provider - check if cyberian is installed
        try:
            import cyberian  # type: ignore[import-not-found, import-untyped]  # noqa: F401
            cyberian_config = ProviderConfig(
                name="cyberian",
                api_key=None,  # Not required for cyberian
                enabled=True,
                timeout=1800  # 30 minutes for long-running workflows
            )
            self.registry.register(self._create_provider("cyberian", cyberian_config))
        except ImportError:
            pass  # Cyberian not installed, skip

        # Biomni provider - require the complete core Python runtime, rather
        # than only the biomni package spec: biomni 0.0.8 under-declares A1's
        # eager imports. Biomni configures its own underlying LLM (via
        # ANTHROPIC_API_KEY etc.), so no provider API key is required here.
        # Set DISABLE_BIOMNI_PROVIDER=true to opt out of auto-detection.
        from .providers.biomni import (
            BIOMNI_DEFAULT_TIMEOUT,
            missing_biomni_runtime_modules,
        )

        if (
            os.getenv("DISABLE_BIOMNI_PROVIDER", "").lower() not in ("true", "1", "yes")
            and not missing_biomni_runtime_modules()
        ):
            biomni_config = ProviderConfig(
                name="biomni",
                api_key=None,  # Not required; biomni authenticates its own LLM
                enabled=True,
                # Agentic runs with local code execution are slow.
                timeout=BIOMNI_DEFAULT_TIMEOUT,
            )
            self.registry.register(self._create_provider("biomni", biomni_config))

        from .providers.tooluniverse import ToolUniverseProvider

        if os.getenv("DISABLE_TOOLUNIVERSE_PROVIDER", "").lower() not in ("true", "1", "yes"):
            tooluniverse_config = ProviderConfig(
                name="tooluniverse",
                api_key=os.getenv("TOOLUNIVERSE_API_KEY") or os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("TOOLUNIVERSE_BASE_URL"),
            )
            tooluniverse_provider = ToolUniverseProvider(tooluniverse_config)
            if tooluniverse_provider.is_available():
                self.registry.register(tooluniverse_provider)

        # Claude Code provider - available whenever the `claude` CLI is on PATH.
        # No API key required; auth/billing is handled by the local installation.
        # Set DISABLE_CLAUDE_CODE_PROVIDER=true to opt out of auto-detection.
        #
        # NOTE: auto-detection deliberately probes the default "claude" executable
        # rather than constructing the provider and calling is_available(), to keep
        # env setup import-light. A custom claude_executable (a ClaudeCodeParams
        # field, not env-derived) is therefore not honored here; pass an explicit
        # provider_config to register the provider against a non-default binary.
        import shutil
        if (
            os.getenv("DISABLE_CLAUDE_CODE_PROVIDER", "").lower() not in ("true", "1", "yes")
            and shutil.which("claude") is not None
        ):
            claude_code_config = ProviderConfig(
                name="claude_code",
                api_key=None,  # Not required for Claude Code
                enabled=True,
                timeout=1800,  # 30 minutes for long-running agentic research
            )
            self.registry.register(self._create_provider("claude_code", claude_code_config))

        # Antigravity provider - available whenever the `agy` CLI is on PATH.
        # No API key required; auth/billing is handled by the local install.
        # Set DISABLE_ANTIGRAVITY_PROVIDER=true to opt out of auto-detection.
        #
        # As with claude_code, auto-detection probes the default "agy" executable
        # rather than constructing the provider, to keep env setup import-light;
        # a custom agy_executable is honored only via an explicit provider_config.
        if (
            os.getenv("DISABLE_ANTIGRAVITY_PROVIDER", "").lower() not in ("true", "1", "yes")
            and shutil.which("agy") is not None
        ):
            antigravity_config = ProviderConfig(
                name="antigravity",
                api_key=None,  # Not required for Antigravity
                enabled=True,
                timeout=1800,  # 30 minutes for long-running agentic research
            )
            self.registry.register(self._create_provider("antigravity", antigravity_config))
        # Claude Managed Agents - runs the deep-research workflow in an
        # Anthropic-hosted sandbox, billed to the Anthropic API key.
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if anthropic_key:
            config = ProviderConfig(
                name="claude_managed",
                api_key=anthropic_key,
                enabled=True,
            )
            self.registry.register(self._create_provider("claude_managed", config))

        # RSS Agent provider - opt-in: registered only when RSS_AGENT_DIR names
        # a local rss_agent_claude checkout. Its scoring LLM authenticates via
        # ANTHROPIC_API_KEY (or the checkout's .env), so no key is needed here.
        from .providers.rss_agent import RSS_AGENT_DEFAULT_TIMEOUT, RSS_AGENT_DIR_ENV

        if os.getenv(RSS_AGENT_DIR_ENV):
            rss_agent_config = ProviderConfig(
                name="rss_agent",
                api_key=None,
                enabled=True,
                timeout=RSS_AGENT_DEFAULT_TIMEOUT,
            )
            self.registry.register(self._create_provider("rss_agent", rss_agent_config))

        # Unsloth Studio provider - local models through Studio's Deep Research.
        # The key is one made in Studio's settings; the URL defaults to the
        # desktop app's local port.
        unsloth_key = os.getenv("UNSLOTH_API_KEY")
        if unsloth_key:
            unsloth_config = ProviderConfig(
                name="unsloth",
                api_key=unsloth_key,
                base_url=os.getenv("UNSLOTH_BASE_URL"),
                enabled=True,
            )
            self.registry.register(self._create_provider("unsloth", unsloth_config))

        # DeepER-Med is a stub with no upstream endpoint. It is registered
        # unconditionally and needs no credentials: is_available() is always False.
        # Registering it means an explicit request for it reports why it cannot
        # run (with the arXiv pointer) instead of a bare "Provider not found".
        deeper_med_config = ProviderConfig(
            name="deeper_med",
            api_key=None,  # No upstream service exists to authenticate against
            enabled=True,
        )
        self.registry.register(self._create_provider("deeper_med", deeper_med_config))

        # ToxIndex provider - Kiln full-text document search (and Sage
        # conversation retrieval). Registered whenever TOXINDEX_API_KEY is set.
        toxindex_key = os.getenv("TOXINDEX_API_KEY")
        if toxindex_key:
            toxindex_config = ProviderConfig(
                name="toxindex",
                api_key=toxindex_key,
                base_url=os.getenv("TOXINDEX_BASE_URL"),
                enabled=True,
            )
            self.registry.register(self._create_provider("toxindex", toxindex_config))

        # Mock provider only if explicitly requested via environment
        if os.getenv("ENABLE_MOCK_PROVIDER", "").lower() in ("true", "1", "yes"):
            mock_config = ProviderConfig(
                name="mock",
                api_key="mock-key",  # Not required but needed for config
                enabled=True
            )
            self.registry.register(self._create_provider("mock", mock_config))

    def _setup_providers_from_config(self, configs: dict[str, ProviderConfig]) -> None:
        """Setup providers from provided configurations."""
        for name, config in configs.items():
            self.registry.register(self._create_provider(name, config))

    def unregistered_reason(self, provider_name: str) -> str:
        """Explain why a known provider cannot do work for this client.

        Public because the CLI is now a first-class caller: it renders this in
        `providers` and `providers --check` rather than keeping a second
        opinion of its own.

        A provider that *can* work is answered here rather than below, because
        the explanation below is built from a throwaway instance carrying no
        credentials -- so for a registered, key-bearing provider it would
        confidently report the key as missing. Callers in this package guard
        the call already; a public method must not depend on their doing so.

        The gate is availability rather than registration: deeper_med is
        registered unconditionally and still needs its own explanation.

        Args:
            provider_name: Canonical name of a provider in PROVIDER_CLASS_PATHS.

        Returns:
            Human-readable explanation of what is missing, or a statement that
            the provider is in fact usable
        """
        if provider_name in self.get_available_providers():
            return f"'{provider_name}' is available"
        # Registered but unavailable -- a key set for a provider whose optional
        # package is missing, say. The registered instance has the key, so it
        # can tell what is missing; a throwaway one would blame the key.
        registered = self.registry.get_provider(provider_name)
        if registered is not None:
            return registered.unavailable_reason()
        return self._unregistered_reason(provider_name)

    def _unregistered_reason(self, provider_name: str) -> str:
        """Explain why a known provider never made it into the registry.

        Asks the provider class itself where it can answer, so the wording
        matches every other surface. But registration and availability are not
        the same gate: a provider declaring ``registration_requirement`` can be
        held back by an environment variable while considering itself
        perfectly available, and asking it why it is unavailable produces a
        confident wrong answer -- telling a reader to install a CLI they
        already have, for instance.

        Args:
            provider_name: Canonical name of a provider in PROVIDER_CLASS_PATHS.

        Returns:
            Human-readable explanation of what is missing
        """
        try:
            provider_class = load_provider_class(provider_name)
            provider = provider_class(ProviderConfig(name=provider_name))
        except Exception:
            # A diagnostic path must not fail with a second, unrelated error.
            # The class attributes are readable even when the instance is not,
            # so fall back to those before giving up on saying anything useful.
            logger.debug("Could not build %s to explain itself:", provider_name, exc_info=True)
            return self._reason_from_class_attributes(provider_name)

        if provider.is_available():
            # The instance has nothing to explain: the gate is outside it.
            return (
                provider_class.registration_requirement
                or f"'{provider_name}' is not registered in this environment"
            )
        return provider.unavailable_reason()

    def _reason_from_class_attributes(self, provider_name: str) -> str:
        """Explain a provider without instantiating it.

        Args:
            provider_name: Canonical name of a provider in PROVIDER_CLASS_PATHS.

        Returns:
            Human-readable explanation of what is missing
        """
        # Narrow on purpose: an unknown name (ValueError) or a module that
        # cannot import (ImportError) still gets a sentence, but a renamed
        # class or a broken module body fails loudly, as it does when the CLI
        # reads the same attributes through load_provider_class.
        try:
            provider_class = load_provider_class(provider_name)
        except (ValueError, ImportError):
            return f"'{provider_name}' is not configured"
        if provider_class.registration_requirement:
            return provider_class.registration_requirement
        return (
            provider_class.missing_credential_reason(provider_name)
            or f"'{provider_name}' is not configured"
        )

    def _create_provider(
        self,
        provider_name: str,
        config: ProviderConfig,
        params: str | BaseProviderParams | None = None,
    ) -> ResearchProvider:
        """Instantiate a provider via the lazy class loader."""
        provider_class = load_provider_class(provider_name)
        return provider_class(config, params)

    def _create_provider_with_params(
        self,
        provider_name: str,
        model: Optional[str] = None,
        provider_params: Optional[dict] = None,
        timeout: Optional[int] = None,
    ) -> 'ResearchProvider':
        """Create a provider instance with custom parameters.

        Args:
            provider_name: Name of the provider to create
            model: Model to use (overrides default)
            provider_params: Provider-specific parameters
            timeout: Replaces ``ProviderConfig.timeout`` on a copy of the
                registered config, so the registered provider keeps its own.

        Returns:
            Provider instance with custom parameters

        Raises:
            ValueError: If provider not found or parameters are invalid
        """
        # Get the base provider config
        base_provider = self.registry.get_provider(provider_name)
        if not base_provider:
            raise ValueError(f"Provider '{provider_name}' not found")

        config = base_provider.config
        if timeout is not None:
            config = config.model_copy(update={"timeout": timeout})

        # Create validated parameters using Pydantic models
        params = create_provider_params(provider_name, model, provider_params)

        # Get provider class and create instance
        return self._create_provider(provider_name, config, params)

    @staticmethod
    def _get_cache_provider_params(
        provider_name: str,
        provider_params: Optional[dict] = None,
    ) -> Optional[dict]:
        """Build effective cache parameters, including provider-specific cache busting.

        Takes a name rather than a provider, because a cache key needs nothing
        an instance has: that is what lets a cached report be served for a
        provider this run cannot construct.

        Args:
            provider_name: Name of the provider whose cache entry is wanted.
            provider_params: Provider-specific parameters for this run.

        Returns:
            Parameters to key the cache entry by, or None when there are none.
        """
        effective_params = normalize_list_params(provider_name, provider_params or {})
        # Canonicalize the mixin shorthand so true and an explicit default
        # selection represent the same composition, independently of host LLM.
        if provider_name != "tooluniverse" and "tooluniverse" in effective_params:
            from .toolsets.tooluniverse import ToolUniverseMixin

            selection = ToolUniverseMixin(tooluniverse=effective_params.pop("tooluniverse")).tooluniverse
            if selection is not None:
                # Workspaces load profiles/.env files; credential selection can
                # affect accessible data. These remain part of cache identity.
                effective_params["tooluniverse"] = selection.model_dump()
                effective_params["_tooluniverse_bridge_version"] = "mcp-v2"

        # Asta response parsing and paper metadata changed after initial release;
        # keep stale cache entries from shadowing current live results.
        if provider_name == "asta":
            effective_params["_cache_version"] = "snippet-v5"
        elif provider_name == "falcon":
            effective_params["_cache_version"] = "artifacts-v1"
        # OpenScientist result content changed: the report body is now picked
        # deterministically and scaffolding-aware (a nested
        # ``.claude/skills/**/report.md`` could previously be returned as the
        # whole report), and the default artifact set moved with it. Split from
        # falcon, whose behaviour is unchanged, so the invalidation is
        # proportional.
        elif provider_name == "openscientist":
            effective_params["_cache_version"] = "artifacts-v2"
        # The Claude Code prompt scaffolding (inline-report directive) and run
        # provenance capture changed how results are produced; bump to keep
        # stale cache entries from shadowing current live results.
        elif provider_name == "claude_code":
            effective_params["_cache_version"] = "inline-report-v1"
        elif provider_name == "antigravity":
            effective_params["_cache_version"] = "agy-v1"
        # The team's prompts and rubric decide what a claude_managed run
        # produces, and they change without any parameter changing, so their
        # content is part of the key.
        elif provider_name == "claude_managed":
            from .providers.claude_managed import prompt_fingerprint

            effective_params["_prompt_fingerprint"] = prompt_fingerprint(
                effective_params.get("task_file"), effective_params.get("rubric_file")
            )
        elif provider_name == "tooluniverse":
            effective_params = create_provider_params(
                provider_name, provider_params=provider_params,
            ).model_dump(exclude_none=True)
            effective_params["_cache_version"] = "smolagents-tooluniverse-v2"

        return effective_params or None

    @staticmethod
    def _cache_key(
        provider_name: str,
        model: Optional[str] = None,
        provider_params: Optional[dict] = None,
    ) -> tuple[Optional[str], Optional[dict]]:
        """The model and parameters a cache entry is keyed by.

        Keyed by what the run will actually use, not only by what the caller
        typed: the model is resolved through the provider's model cards (an
        alias and its full name are one key, and no model means the default
        model), and the parameters include every provider default. So changing
        a provider's defaults, or its default model, is a cache miss rather
        than an old report served as if it were current.

        Args:
            provider_name: Name of the provider whose cache entry is wanted.
            model: Model or alias the caller asked for, if any.
            provider_params: Provider-specific parameters for this run.

        Returns:
            The model and parameters to pass to the cache.

        Examples:
            >>> model, params = DeepResearchClient._cache_key("elicit", "search")
            >>> model
            'Elicit Paper Search'
            >>> '"max_extract_papers": 40' in params["_resolved_params"]
            True
        """
        cards = PROVIDER_MODEL_CARDS.get(provider_name)
        if cards is not None:
            model = (cards.resolve_model_name(model) or model) if model else cards.default_model
        key_params = dict(
            DeepResearchClient._get_cache_provider_params(provider_name, provider_params) or {}
        )
        # A provider registered from outside has no params model, so what the
        # caller passed is all there is to key by.
        if provider_name in PROVIDER_PARAMS_REGISTRY:
            resolved = create_provider_params(provider_name, provider_params=provider_params)
            # The resolved model holds every field, explicit or defaulted, so the
            # raw spellings are dropped: a default written out and one left
            # implicit are the same run. What is not a field (a cache version,
            # a prompt fingerprint) stays.
            key_params = {k: v for k, v in key_params.items() if k not in type(resolved).model_fields}
            key_params["_resolved_params"] = json.dumps(
                resolved.model_dump(mode="json", exclude={"model"}), sort_keys=True, default=str
            )
        return model, key_params or None

    def get_default_provider(self, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Return the implicit default provider name, or None when one must be named.

        Defaults to ``claude_code`` only when running inside an active Claude
        Code session (local or cloud) *and* ``claude_code`` is registered and
        available. Otherwise returns ``None`` so the caller must specify
        ``--provider`` / ``provider=`` explicitly (issue #139).

        Args:
            env: Optional environment mapping to inspect instead of ``os.environ``.

        >>> client = DeepResearchClient(cache_config=CacheConfig(enabled=False), provider_configs={})
        >>> client.get_default_provider(env={}) is None
        True
        """
        if not in_claude_code_session(env):
            return None
        claude_code = self.registry.get_provider("claude_code")
        if claude_code is not None and claude_code.is_available():
            return claude_code.name
        return None

    def _fallback_candidates(
        self,
        provider: Optional[str],
        fallback: Optional[Union[bool, str, Sequence[str]]],
    ) -> list[str]:
        """Work out which providers to try, in order.

        Args:
            provider: Provider the caller named, if any.
            fallback: False or None for no fallback, True to fall back to
                whatever else is available, or an ordered list of provider
                names. A single name may be given as a bare string.

        Logs at INFO when a fallback was requested but only one candidate
        survives, since the run is then about to behave as though no fallback
        had been asked for. Planning and saying so live together because the
        reason -- which filter or which absent name -- is known only here.

        Returns:
            Provider names to try, most-preferred first, without duplicates.
            With True, the automatic ones follow registration order.

        Raises:
            ValueError: If a named fallback provider does not exist, or there
                is nothing at all to try.
        """
        if isinstance(fallback, str):
            # A Sequence[str] accepts a str, and list("openai") would quietly
            # become six one-letter providers. The singular form is the obvious
            # thing to reach for next to a list, so honour it.
            extra = [fallback]
            explicit_fallback = True
        elif fallback is None or isinstance(fallback, bool):
            # None arrives the same way the bare string does -- a wrapper
            # passing config.get("fallback") for an absent key -- and means
            # the same thing as False. Falling through would reach list(None).
            extra = (
                [
                    candidate.name
                    for candidate in self.registry.get_available_providers()
                    # A provider that invents its reports is not a stand-in for
                    # one that does the work, and a costly one is not a stand-in
                    # for a cheap one. Name either and it is honoured.
                    if candidate.produces_real_reports and candidate.automatic_fallback
                ]
                if fallback
                else []
            )
            explicit_fallback = False
        else:
            # An explicit list is an instruction, so names are kept even when
            # unavailable: each one then reports why it could not be used,
            # rather than vanishing from the trail without explanation.
            extra = list(fallback)
            # An empty list [] deliberately behaves like no fallback.
            explicit_fallback = bool(extra)

        # Names are checked before any provider is called. A typo found
        # mid-run would abort after the first provider had already been paid
        # for, never reach the good candidate behind it, and replace the
        # failure that started the fallback with a bare "not found".
        unknown = [name for name in extra if not self.knows_provider(name)]
        if unknown:
            raise ValueError(
                f"Provider '{unknown[0]}' not found"
                if len(unknown) == 1
                else f"Providers not found: {', '.join(unknown)}"
            )

        if provider:
            ordered = [provider]
        elif explicit_fallback:
            # An explicit fallback list with no primary always starts from that
            # list rather than changing its starting provider inside vs outside
            # a Claude Code session.
            ordered = []
        else:
            # Implicit default is claude_code only inside an active Claude Code
            # session (local or cloud) when claude_code is available (issue #139).
            # Outside that context, callers must name a provider explicitly.
            default_provider = self.get_default_provider()
            if default_provider is not None:
                ordered = [default_provider]
            else:
                available = [c.name for c in self.registry.get_available_providers()]
                if available:
                    if in_claude_code_session():
                        reason = "No default provider is available (claude_code is not available)"
                    else:
                        reason = "No default provider outside a Claude Code session"
                    remedy = (
                        f"re-run with --provider {available[0]}"
                        if len(available) == 1
                        else "re-run with --provider <name>"
                    )
                    raise NoProvidersConfiguredError(
                        f"{reason}; specify one explicitly with --provider "
                        f"(available: {', '.join(available)})",
                        remedy=remedy,
                    )
                ordered = []

        for name in extra:
            if name not in ordered:
                ordered.append(name)

        if not ordered:
            raise NoProvidersConfiguredError()

        # A fallback was asked for and there is nobody to fall back to. The
        # run is about to behave exactly as it would with no flag at all, and
        # without this nothing distinguishes that from "the fallback ran and
        # also failed" -- the trail is empty either way at position 0.
        #
        # Both routes are easy to hit: the automatic ordering drops providers
        # that do not produce real reports, and a named fallback that repeats
        # the primary deduplicates away. The reason is the invisible part, so
        # say which one it was.
        if fallback and len(ordered) == 1:
            # `is True`, not truthiness: a list is truthy too, and the
            # produces_real_reports filter above runs only on the automatic
            # route. An explicitly named provider that invents its reports is
            # honoured, so on the list route a mock sitting in the registry
            # was not excluded for fabricating -- it simply was not named.
            # Blaming the filter there would tell an operator their own
            # --fallback-provider mock would be dropped, which is the reverse
            # of what happens.
            others = (
                [
                    candidate
                    for candidate in self.registry.get_available_providers()
                    if candidate.name != ordered[0]
                ]
                if fallback is True
                else []
            )
            fabricating = [c.name for c in others if not c.produces_real_reports]
            named_only = [
                c.name for c in others if c.produces_real_reports and not c.automatic_fallback
            ]
            excluded = [
                f"{clause} ({', '.join(names)})"
                for clause, names in (
                    ("do not produce real reports", fabricating),
                    ("are used only when named", named_only),
                )
                if names
            ]
            # Three reasons, not two. "named or available" as one string
            # asserts on the list route that nobody else is here, when the
            # truth is usually that nobody else was listed -- and listing one
            # is the fix the operator needs pointing at.
            if excluded:
                reason = f"the other available provider(s) {' or '.join(excluded)}"
            elif fallback is True:
                reason = "no other provider is available"
            else:
                reason = "no other provider was named"
            logger.info(
                "Fallback was requested, but %s is the only candidate: %s. "
                "The run will behave as though no fallback was asked for",
                ordered[0],
                reason,
            )
        return ordered

    def _prepare_provider(
        self,
        provider_name: str,
        model: Optional[str],
        provider_params: Optional[dict],
        timeout: Optional[int] = None,
    ) -> ResearchProvider:
        """Resolve one candidate into a provider instance ready to be called.

        Args:
            provider_name: Name of the provider to prepare.
            model: Model override, if the caller gave one.
            provider_params: Provider-specific parameters, if any.
            timeout: ``ProviderConfig.timeout`` override, if the caller gave one.

        Returns:
            A provider instance configured for this run.

        Raises:
            ProviderNotConfiguredError: If the provider is known but not set up;
                ProviderNotInstalledError where a package or binary is missing.
            ValueError: If the name is not a provider at all, or a timeout was
                given to a provider that does not honour one.
        """
        base_provider = self.registry.get_provider(provider_name)
        if not base_provider:
            # Providers register only once their credential is present, so
            # a known name that is absent means "not set up", not "no such
            # thing". Saying "not found" sends the caller hunting a typo.
            if self.knows_provider(provider_name):
                raise ProviderNotConfiguredError(
                    provider_name, self._unregistered_reason(provider_name)
                )
            raise ValueError(f"Provider '{provider_name}' not found")
        # The provider picks the class: a missing package is not a missing key.
        base_provider.require_available()

        if timeout is not None and base_provider.timeout_meaning is None:
            # Recording the number in the report metadata would claim a limit
            # nothing enforced, so the run is refused instead (issue #95).
            raise ValueError(
                f"Provider '{provider_name}' does not support a caller-set timeout"
            )

        override_param = base_provider.timeout_param
        if (
            timeout is not None
            and override_param is not None
            and provider_params
            and override_param in provider_params
        ):
            # For this provider the parameter wins over ProviderConfig.timeout,
            # so recording the --timeout value while the param is what applied
            # would be the misleading metadata the timeout handling avoids
            # elsewhere. Refuse the ambiguous combination rather than pick one
            # silently (issue surfaced in the #95 review).
            raise ValueError(
                f"Provider '{provider_name}' takes its timeout from the "
                f"'{override_param}' parameter, which overrides --timeout. Passing "
                f"both --timeout and --param {override_param}= is ambiguous; use one."
            )

        # Create new instance with custom parameters if needed
        if provider_params or model or timeout is not None:
            return self._create_provider_with_params(
                provider_name, model, provider_params or {}, timeout
            )
        return base_provider

    @staticmethod
    def _warn_falling_back(
        failed_provider: str,
        next_provider: str,
        exc: BaseException,
        model: Optional[str],
        provider_params: Optional[dict],
        overridden_provider: str,
        timeout: Optional[int] = None,
    ) -> None:
        """Say which provider is taking over, and what is being dropped to do it.

        Args:
            failed_provider: The provider that could not do the work.
            next_provider: The provider about to be tried.
            exc: The failure that ended the previous attempt.
            model: Model override the caller asked for, if any.
            provider_params: Provider-specific parameters the caller asked for.
            overridden_provider: The one candidate the overrides were applied
                to. Not the same as ``failed_provider`` past the first hop,
                where the provider that just failed had no overrides either --
                and a message about provenance must not assert otherwise.
            timeout: Timeout override the caller asked for, if any.
        """
        logger.warning(
            "Provider %s cannot do this run: %s. Falling back to %s",
            failed_provider, exc, next_provider,
        )
        dropped = [
            label
            for label, value in (
                ("--model", model),
                ("--param", provider_params),
                ("--timeout", timeout),
            )
            if value
        ]
        if dropped:
            logger.warning(
                "%s runs on its own defaults: %s applied to %s, not to it",
                next_provider, " and ".join(dropped), overridden_provider,
            )

    @staticmethod
    def _attach_trail(
        exc: BaseException, failed: list[ProviderAttempt], candidate: str
    ) -> None:
        """Record every provider tried on the failure that ends the run.

        With no result there is no ``provider_attempts`` to read, which is
        exactly the case a caller most wants it. This puts the trail on the
        exception instead -- including the candidate whose failure is being
        raised, so the list is the whole run and not everything before it.

        A failure we did not classify has nowhere to carry it -- a provider
        that cannot recognise its own SDK error re-raises it bare, and a plain
        exception has no field for this. That is the run where the fallback
        machinery worked hardest, so the trail is logged rather than lost.

        The log names the candidate that ended the run rather than claiming
        every one failed: an unclassified failure is not fallback-worthy, so
        it ends the run wherever it happens, and candidates behind it are
        left untried.

        Args:
            exc: The failure about to be re-raised.
            failed: Attempts that failed earlier, in order.
            candidate: The provider whose failure ends the run.
        """
        if not failed:
            return
        trail = (*failed, ProviderAttempt.from_exception(candidate, exc))
        if isinstance(exc, ProviderError):
            exc.provider_attempts = trail
            return
        logger.warning(
            "Provider %s failed with %s, which cannot carry the trail. "
            "The run ends here; any candidate after it was not tried. "
            "Providers tried:\n%s",
            candidate,
            type(exc).__name__,
            ProviderAttempt.render_trail(trail),
        )

    @staticmethod
    def _record_provenance(
        result: ResearchResult,
        requested: Optional[str],
        failed: list[ProviderAttempt],
        used: str,
    ) -> None:
        """Stamp a result with who was asked, who was tried, and who answered.

        Called after the result has been cached, never before: these fields
        describe *this* run, and replaying them out of a cache file would
        credit a later run with a fallback that never happened.

        Announcing the fallback is part of stamping it rather than a separate
        step at each return, so a path that returns a result cannot forget to
        mention that someone else produced it -- which the cache-hit path did.

        Args:
            result: The result to stamp.
            requested: Provider the caller named, if any.
            failed: Attempts that failed, in the order they were tried.
            used: Provider that produced the result.
        """
        result.requested_provider = requested
        result.provider_attempts = [
            *failed,
            ProviderAttempt(provider=used, succeeded=True),
        ]
        if result.fell_back:
            logger.warning(
                "Report produced by %s, not the provider first tried (%s)",
                used, failed[0].provider,
            )

    def research(
        self,
        query: str,
        provider: Optional[str] = None,
        template_info: Optional[dict] = None,
        model: Optional[str] = None,
        provider_params: Optional[dict] = None,
        metadata: Optional[dict] = None,
        fallback: Optional[Union[bool, str, Sequence[str]]] = False,
        timeout: Optional[int] = None,
        ontologies: Optional[OntologyConfig] = None,
    ) -> ResearchResult:
        """Perform research on the given query.

        Args:
            query: The research question or topic
            provider: Specific provider to use (defaults to ``claude_code`` only
                inside an active Claude Code session; required otherwise)
            template_info: Template information if query was generated from template
            model: Model to use for the provider (overrides provider default)
            provider_params: Provider-specific parameters
            metadata: Publication-style metadata (title, abstract, keywords, author, contributors)
            fallback: Opt in to trying another provider when this one cannot do
                the work. False (the default) or None never switches. True
                falls back to whatever else is available, in registration
                order, excluding providers that do not do real research. A
                list -- or a bare string, for one -- names them explicitly, in
                preference order, and replaces the automatic ordering.
            timeout: Seconds, replacing the provider's ``ProviderConfig.timeout``
                for this run. What it limits differs per provider -- see each
                provider's ``timeout_meaning``. Like ``model`` and
                ``provider_params`` it applies to the named provider only; a
                fallback runs on its own default.
            ontologies: Ontologies the report should cite terms from. Their
                prefixes are named in a section appended to the query, which
                asks for CURIEs from those ontologies only. None (the default)
                asks for no ontology terms.

        Returns:
            ResearchResult with markdown content and citations

        Raises:
            ProviderNotConfiguredError: If a known provider is not set up, or
                the requested provider has no credential configured. When no
                provider was named and none is available, the subclass
                NoProvidersConfiguredError.
            ValueError: If the name is not a provider at all, the timeout is not
                positive, or the provider does not honour a timeout
        """
        return asyncio.run(
            self.aresearch(
                query,
                provider,
                template_info,
                model,
                provider_params,
                metadata,
                fallback,
                timeout,
                ontologies,
            )
        )

    async def aresearch(
        self,
        query: str,
        provider: Optional[str] = None,
        template_info: Optional[dict] = None,
        model: Optional[str] = None,
        provider_params: Optional[dict] = None,
        metadata: Optional[dict] = None,
        fallback: Optional[Union[bool, str, Sequence[str]]] = False,
        timeout: Optional[int] = None,
        ontologies: Optional[OntologyConfig] = None,
    ) -> ResearchResult:
        """Async version of research method.

        Falling back is opt-in and never silent: whoever produced the report is
        recorded on it, along with everyone who was tried first and why they
        could not. Only failures that mean "this provider cannot do the work"
        are followed -- a throttle or a 5xx says to wait, not to switch, so
        those propagate as they always did.

        Nothing is cached or returned until a provider actually succeeds, so a
        run that ends without one raises rather than producing a partial
        result -- whether it exhausted the candidates or stopped at a failure
        that did not justify trying the next.
        """
        if timeout is not None and timeout <= 0:
            raise ValueError(f"timeout must be a positive number of seconds, got {timeout}")

        start_time = datetime.now()
        start_timestamp = time.time()

        if ontologies is not None:
            # Part of the query, so it is part of the cache key and of the
            # recorded question: a report is cached and shown with what it was
            # actually asked.
            query = f"{query}\n\n{ontologies.prompt_section()}"

        candidates = self._fallback_candidates(provider, fallback)
        failed: list[ProviderAttempt] = []

        async def serve_cached(
            candidate: str,
            cached_model: Optional[str],
            cache_params: Optional[dict],
            unreachable: Optional[BaseException] = None,
        ) -> Optional[ResearchResult]:
            """Return this candidate's cached report, stamped for this run.

            Closes over what does not vary across candidates, so the two places
            that may serve a cached result cannot drift on how they stamp one --
            the same reason the fallback warning lives inside _record_provenance
            rather than at each return.

            Args:
                candidate: Provider whose cache entry is wanted.
                cached_model: Model to key the entry by, if any.
                cache_params: Provider parameters to key the entry by.
                unreachable: The failure that stopped this provider running, when
                    the entry is being served in place of a live call. Announced
                    before the result is stamped, so the reason reaches the log
                    ahead of the outcome it caused.

            Returns:
                The stamped result, or None when nothing is cached.
            """
            cached = await self.cache.get(query, candidate, cached_model, cache_params)
            if cached is None:
                return None
            if unreachable is not None:
                # Say it even though the run succeeds: the next uncached query
                # will not, and nothing else records why. No attempt is
                # appended, because the cached report really was produced by
                # this provider -- so this line is the only thing standing
                # between a revoked credential and silence.
                logger.warning(
                    "Provider %s cannot do this run: %s. "
                    "Serving the report it produced for this query earlier",
                    candidate, unreachable,
                )
            cached.start_time = start_time
            cached.end_time = datetime.now()
            cached.duration_seconds = time.time() - start_timestamp
            self._record_provenance(cached, provider, failed, candidate)
            return cached

        for position, candidate in enumerate(candidates):
            # The last candidate has nowhere to fall back to, so its failure is
            # the run's failure and propagates untouched -- same type, same
            # traceback a caller would have seen with no fallback at all.
            last = position == len(candidates) - 1

            # A model name and provider parameters were chosen for the provider
            # the caller named; they mean nothing to a different one, and an
            # unknown parameter is a hard schema error. So they apply to the
            # first candidate only, and a fallback runs on its own defaults --
            # said out loud below, because it is a change to what was asked.
            first = position == 0
            effective_model = model if first else None
            effective_params = provider_params if first else None
            effective_timeout = timeout if first else None

            try:
                research_provider = self._prepare_provider(
                    candidate, effective_model, effective_params, effective_timeout
                )
            except Exception as exc:
                if last or not is_fallback_worthy(exc):
                    # Carry the trail out on the exception, then re-raise bare:
                    # same object, same type, same traceback, and __cause__
                    # left to whoever set it.
                    self._attach_trail(exc, failed, candidate)
                    raise
                # Reading a report off disk needs no credential, so a
                # provider we can no longer reach can still serve one it
                # produced earlier, rather than the next candidate being
                # called for a report we already hold.
                #
                # The predicate is "another candidate remains", not "someone
                # would otherwise be billed" -- the two come apart, since a
                # remaining candidate may be a permanently unavailable stub.
                # It is deliberately the narrower one: on the last candidate
                # the run fails exactly as it did before any of this, which is
                # what keeps the default, no-fallback path byte-identical.
                served = await serve_cached(
                    candidate, *self._cache_key(candidate, effective_model, effective_params), exc,
                )
                if served is not None:
                    return served
                failed.append(ProviderAttempt.from_exception(candidate, exc))
                self._warn_falling_back(
                    candidate, candidates[position + 1], exc, model,
                    provider_params, candidates[0], timeout,
                )
                continue

            # The ordinary read, for a provider we were able to prepare.
            # Parameter validation runs first, so a caller error comes from
            # the provider's validation path rather than cache computation.
            cache_model, cache_provider_params = self._cache_key(
                candidate, effective_model, effective_params
            )
            served = await serve_cached(candidate, cache_model, cache_provider_params)
            if served is not None:
                return served

            # Perform research
            try:
                result = await research_provider.research(query)
            except Exception as exc:
                if last or not is_fallback_worthy(exc):
                    # Carry the trail out on the exception, then re-raise bare:
                    # same object, same type, same traceback, and __cause__
                    # left to whoever set it.
                    self._attach_trail(exc, failed, candidate)
                    raise
                failed.append(ProviderAttempt.from_exception(candidate, exc))
                self._warn_falling_back(
                    candidate, candidates[position + 1], exc, model,
                    provider_params, candidates[0], timeout,
                )
                continue

            # Add timing and metadata
            end_time = datetime.now()
            result.start_time = start_time
            result.end_time = end_time
            result.duration_seconds = time.time() - start_timestamp

            # Add template information if provided
            if template_info:
                result.template_file = template_info.get('template_file')
                result.template_variables = template_info.get('template_variables')

            # Add publication-style metadata if provided
            if metadata:
                if 'title' in metadata:
                    result.title = metadata['title']
                if 'abstract' in metadata:
                    result.abstract = metadata['abstract']
                if 'keywords' in metadata:
                    result.keywords = metadata['keywords']
                if 'author' in metadata or 'contributors' in metadata:
                    result.query_metadata = QueryMetadata(
                        author=metadata.get('author'),
                        contributors=metadata.get('contributors', [])
                    )

            # Add provider configuration. Prefer a model the provider already recorded
            # on the result (e.g. the actual model id reported by the run) over the
            # provider's configured/default model.
            if result.model is None:
                result.model = getattr(research_provider, 'model', None)
            # Merge, don't replace: a provider may already have recorded a
            # durable run handle here (Falcon's trajectory_id, ToxIndex's
            # conversation_id). The config keys below are authoritative and so
            # win on collision, but overwriting wholesale dropped the provider's
            # own keys before they reached the frontmatter (issue #50).
            result.provider_config = {
                **(result.provider_config or {}),
                'timeout': research_provider.config.timeout,
                'max_retries': research_provider.config.max_retries,
            }

            # Add provider-specific parameters if they exist
            params = getattr(research_provider, "params", None)
            if isinstance(params, BaseProviderParams):
                # Convert Pydantic model to dict, excluding None values and model field
                params_dict = params.model_dump(exclude_none=True, exclude={'model'})
                if params_dict:
                    result.provider_config['parameters'] = params_dict

            # Cache the result -- unless the provider says it could not answer.
            # A cached non-answer would be served to every rerun of the same
            # query, turning one failed retrieval into a permanent one (#52).
            if result.answer_successful is not False:
                await self.cache.set(
                    query, candidate, result, cache_model, cache_provider_params
                )
            else:
                logger.warning(
                    "%s could not answer this query; the result is not cached, "
                    "so a rerun will try again",
                    candidate,
                )

            # After caching, so that which providers this run tried never
            # becomes part of what a later run reads back.
            self._record_provenance(result, provider, failed, candidate)
            return result

        # Unreachable: _fallback_candidates never returns an empty list, and the
        # last candidate re-raises rather than falling out of the loop. Same
        # type as the empty-list case it guards, so the one message in this
        # client always arrives as the one class.
        raise NoProvidersConfiguredError()

    def knows_provider(self, name: str) -> bool:
        """Report whether a name is a provider at all, configured or not.

        The distinction this draws is the one that decides which error a caller
        gets: a known provider with no credential is *not configured* and can
        be fallen back from, while an unrecognised name is a typo and the
        remedy is a list of the names that exist.

        Every site that has to tell those apart asks this -- the fallback list,
        the CLI's pre-check, and the resolver that picks between the two error
        types. Spelling it out instead is how it came to be missing from one of
        them.

        Configuration is a different question, and deliberately not this one:
        ``falcon`` is a provider whether or not a key is set for it, while a
        transposed letter is not.

        >>> client = DeepResearchClient(
        ...     cache_config=CacheConfig(enabled=False),
        ...     provider_configs={"mock": ProviderConfig(name="mock")},
        ... )
        >>> client.knows_provider("falcon"), client.knows_provider("falcn")
        (True, False)

        The registry is consulted as well as the known names, so a provider put
        there directly under a name no environment variable produces still
        counts:

        >>> from deep_research_client.providers.mock import MockProvider
        >>> client.registry.register(MockProvider(ProviderConfig(name="spare")))
        >>> client.knows_provider("spare")
        True

        Args:
            name: Provider name to check.

        Returns:
            True when the name is one this client could resolve.
        """
        return name in PROVIDER_CLASS_PATHS or self.registry.get_provider(name) is not None

    def get_available_providers(self) -> list[str]:
        """Get list of available provider names."""
        return [p.name for p in self.registry.get_available_providers()]

    def clear_cache(self) -> int:
        """Clear all cached results and return count of files removed."""
        return self.cache.clear_cache()

    def list_cached_files(self) -> list:
        """List all cached files with human-readable names."""
        cache_files = self.cache.list_cache_files()
        return [{"path": str(f), "name": f.name} for f in cache_files]

    def get_cache_info(self) -> list[dict[str, Any]]:
        """Get detailed info for all cached files.

        Returns list of dicts with metadata including query, provider,
        model, timing info, and file stats.
        """
        return self.cache.get_cache_info()

    def search_cache(self, keyword: str, context_chars: int = 60, max_snippets: int = 3) -> list[dict[str, Any]]:
        """Search cached files for keyword in query or content.

        Args:
            keyword: Case-insensitive keyword to search for
            context_chars: Characters of context around matches
            max_snippets: Maximum snippets per field

        Returns:
            List of cache info dicts that match the keyword
        """
        return self.cache.search_cache(keyword, context_chars, max_snippets)

    def export_cache_for_browser(self, include_content: bool = False) -> list[dict[str, Any]]:
        """Export cache data in format suitable for linkml-browser.

        Args:
            include_content: If True, include full markdown and citations

        Returns:
            List of dicts with standardized fields for faceted browsing
        """
        return self.cache.export_for_browser(include_content=include_content)
