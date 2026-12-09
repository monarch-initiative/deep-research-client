"""Research provider interfaces and base classes."""

from abc import ABC, abstractmethod
from typing import ClassVar, Optional, Union, TYPE_CHECKING

from ..exceptions import ProviderNotConfiguredError
from ..models import ResearchResult, ProviderConfig, ProviderHealth
from ..model_cards import ProviderModelCards

if TYPE_CHECKING:
    from ..provider_params import BaseProviderParams


class ResearchProvider(ABC):
    """Abstract base class for deep research providers."""

    #: Environment variable that supplies this provider's credential, if it
    #: needs one. Set by subclasses so the base can name it in error messages.
    credential_env_var: ClassVar[Optional[str]] = None

    #: Human-facing name for what this credential unlocks, as the CLI lists
    #: it: ``- OPENAI_API_KEY for OpenAI Deep Research``.
    credential_label: ClassVar[Optional[str]] = None

    #: Name of the account the key belongs to, for the sentence saying it is
    #: missing: ``no OpenAI API key configured``. Needed only where the key
    #: outlives the product -- an OpenAI key is not Deep-Research-specific --
    #: so it defaults to :attr:`credential_label`.
    credential_noun: ClassVar[Optional[str]] = None

    #: What the client needs before it will *register* this provider, when
    #: that is more than the provider's own :meth:`is_available` -- an opt-out
    #: variable, an opt-in flag, a binary probed during auto-detection. Such a
    #: provider can be absent from the registry while an instance of it would
    #: report itself available, so it cannot explain the absence itself; this
    #: sentence does. Phrased as a requirement, not a finding: absence has more
    #: than one cause (explicit ``provider_configs`` skip auto-detection), so a
    #: sentence asserting *why* would sometimes be false.
    registration_requirement: ClassVar[Optional[str]] = None

    #: Set on a provider that is registered only so it can be discovered: the
    #: upstream system has no public API yet, so no credential, install or
    #: flag would make it work. Names the system and where to read about it.
    stub_reason: ClassVar[Optional[str]] = None

    #: Whether this provider's output is real research. False for a provider
    #: that fabricates its reports, which keeps it out of the *automatic*
    #: fallback ordering: a run that ran out of credits should fail rather
    #: than quietly hand a curation record a made-up report. Naming such a
    #: provider explicitly still honours it -- that is a deliberate choice,
    #: not a stand-in nobody asked for.
    produces_real_reports: ClassVar[bool] = True

    #: Whether the *automatic* fallback ordering (``fallback=True``) may pick
    #: this provider. False for one whose run is costly enough or whose quality
    #: is unpredictable enough that it should not silently replace a failed
    #: primary run. Naming it as a fallback still works.
    automatic_fallback: ClassVar[bool] = True

    #: Whether this provider may be picked automatically when the caller names
    #: no ``--provider``. False for costly providers (such as ``claude_managed``)
    #: that should never start without being explicitly named, even when no
    #: other provider is configured. Separate from :attr:`automatic_fallback`
    #: so free local providers like ``unsloth`` can stay out of fallback while
    #: still running when they are the only configured provider.
    auto_select: ClassVar[bool] = True

    #: What ``ProviderConfig.timeout`` limits for this provider, as a phrase
    #: that completes "the timeout is ...". The same number means different
    #: things to different providers -- a gap between streamed chunks, a
    #: whole-run deadline, a limit per generated code execution -- so each
    #: provider says which, and the CLI repeats it back when ``--timeout`` is
    #: given (issue #95). None means the provider does not honour a timeout
    #: set by the caller, and the client refuses one rather than recording a
    #: number in the report metadata that limited nothing.
    timeout_meaning: ClassVar[Optional[str]] = None

    #: Name of the provider parameter that, when set, takes precedence over
    #: ``ProviderConfig.timeout`` -- so a caller who passes both ``--timeout``
    #: and ``--param <name>=`` would have the ``--timeout`` recorded in the
    #: report metadata while the param is what actually applied. The client
    #: rejects that combination rather than record a limit that did not apply.
    #: None where no param overrides the config timeout (the common case).
    timeout_param: ClassVar[Optional[str]] = None

    def __init__(self, config: ProviderConfig, params_or_model: Optional[Union[str, "BaseProviderParams"]] = None):
        """Initialize provider with configuration.

        Args:
            config: Provider configuration
            params_or_model: Optional model name string or provider parameters object
        """
        self.config = config
        # Extract model name if params_or_model is a string
        if isinstance(params_or_model, str):
            model = params_or_model
        elif params_or_model is not None and hasattr(params_or_model, 'model'):
            model = params_or_model.model  # type: ignore
        else:
            model = None
        self.model = self._resolve_model(model) if model else self.get_default_model()

    def _resolve_model(self, model_or_alias: str) -> str:
        """Resolve model alias to full model name.

        Args:
            model_or_alias: Model name or alias

        Returns:
            Full model name, or original input if not found
        """
        # Get model cards for this provider
        cards = self.model_cards()
        if cards:
            resolved = cards.resolve_model_name(model_or_alias)
            if resolved:
                return resolved

        # Return original if not found (might be a valid model name we don't know about)
        return model_or_alias

    def get_default_model(self) -> str:
        """Get the default model for this provider. Should be overridden."""
        return "default"

    @abstractmethod
    async def research(self, query: str) -> ResearchResult:
        """Perform research for the given query.

        Args:
            query: The research question or topic

        Returns:
            ResearchResult with markdown content and citations
        """
        pass

    def is_available(self) -> bool:
        """Check if provider is available (has API key, etc.)."""
        return self.config.enabled and self.config.api_key is not None

    #: What :meth:`require_available` raises. A provider whose missing piece
    #: is a local binary or package sets ``ProviderNotInstalledError``, so a
    #: caller can offer an install rather than ask for a key.
    unavailable_error: ClassVar[type[ProviderNotConfiguredError]] = ProviderNotConfiguredError

    def require_available(self) -> None:
        """Raise the error that says what this provider is missing, if anything.

        The client calls this as well as :meth:`research`, so one cause raises
        one class whichever way the provider is reached. Override it where the
        class depends on what is missing, as falcon and tooluniverse do.

        Raises:
            ProviderNotConfiguredError: Or the subclass in
                :attr:`unavailable_error`, if the provider cannot run.
        """
        if not self.is_available():
            raise self.unavailable_error(self.name, self.unavailable_reason())

    def unavailable_reason(self) -> str:
        """Explain why this provider is unavailable.

        Called when a caller explicitly requests a provider that fails
        :meth:`is_available`. Subclasses should override this when they can say
        something more useful than "no API key" -- for example a stub provider
        whose upstream service does not exist yet.

        Returns:
            Human-readable explanation suitable for an error message
        """
        if not self.config.enabled:
            return f"Provider '{self.name}' is disabled"
        missing = self.missing_credential_reason(self.name)
        if missing:
            return missing
        return f"Provider '{self.name}' is not available"

    @classmethod
    def missing_credential_reason(cls, name: str) -> Optional[str]:
        """Say which key is missing, for a provider that declares one.

        A classmethod so the client can say it without an instance, when
        constructing one is what failed.

        Args:
            name: The provider's name, used when it declares no noun or label.

        Returns:
            The sentence, or None for a provider that needs no key
        """
        if not cls.credential_env_var:
            return None
        noun = cls.credential_noun or cls.credential_label or name
        return f"no {noun} API key configured (set {cls.credential_env_var})"

    async def check_health(self) -> ProviderHealth:
        """Probe whether this provider can actually take work right now.

        :meth:`is_available` only answers "is a key configured". This answers
        the more useful question, at the cost of a network round trip.
        Subclasses should override with the cheapest authenticated call their
        API offers -- never a full research run.

        The default implementation performs no probe, so ``reachable`` is None:
        configuration is all we know.

        Returns:
            Health record for this provider
        """
        if not self.is_available():
            return ProviderHealth(
                provider=self.name,
                configured=False,
                reachable=False,
                detail=self.unavailable_reason(),
            )
        return ProviderHealth(provider=self.name, configured=True)

    @property
    def name(self) -> str:
        """Get provider name."""
        return self.config.name

    @classmethod
    def model_cards(cls) -> Optional[ProviderModelCards]:
        """Get model cards for this provider.

        Should be overridden by subclasses to provide model information.

        Returns:
            ProviderModelCards with model descriptions, costs, and capabilities
        """
        return None


class ProviderRegistry:
    """Registry for managing research providers."""

    def __init__(self):
        self._providers: dict[str, ResearchProvider] = {}

    def register(self, provider: ResearchProvider) -> None:
        """Register a provider."""
        self._providers[provider.name] = provider

    def get_provider(self, name: str) -> Optional[ResearchProvider]:
        """Get a provider by name."""
        return self._providers.get(name)

    def get_available_providers(self) -> list[ResearchProvider]:
        """Get all available providers."""
        return [p for p in self._providers.values() if p.is_available()]

    def get_first_available(self) -> Optional[ResearchProvider]:
        """Get the first available provider.

        Note: unnamed research runs use :meth:`get_first_auto_selectable` so
        providers with ``auto_select = False`` are never started implicitly.
        """
        available = self.get_available_providers()
        return available[0] if available else None

    def get_first_auto_selectable(self) -> Optional[ResearchProvider]:
        """Get the first available provider allowed on the unnamed route."""
        for provider in self.get_available_providers():
            if provider.auto_select:
                return provider
        return None
