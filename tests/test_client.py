"""Tests for the deep research client."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from deep_research_client import (
    CacheConfig,
    DeepResearchClient,
    ProviderConfig,
    ProviderNotConfiguredError,
    ResearchResult,
)
from deep_research_client.providers import ResearchProvider


class MockProvider(ResearchProvider):
    """Mock provider for testing."""

    def __init__(self, config: ProviderConfig, should_fail: bool = False):
        super().__init__(config)
        self.should_fail = should_fail

    async def research(self, query: str) -> ResearchResult:
        """Mock research method."""
        if self.should_fail:
            raise ValueError("Mock provider failure")

        return ResearchResult(
            markdown=f"# Research Result\n\nThis is a mock result for: {query}",
            citations=["Mock Citation 1", "Mock Citation 2"],
            provider=self.name,
            query=query
        )


def test_client_initialization():
    """Test client initialization."""
    # Mock environment to avoid auto-registering providers
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient()
        assert client is not None
        assert client.cache is not None
        assert client.registry is not None


def test_client_with_custom_config():
    """Test client with custom cache configuration."""
    cache_config = CacheConfig(enabled=False, directory="/tmp/test_cache")
    # Mock environment to avoid auto-registering providers
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)
        assert client.cache_config.enabled is False
        assert client.cache_config.directory == "/tmp/test_cache"


def test_provider_setup_from_config():
    """Test setting up providers from configuration."""
    provider_configs = {
        "mock": ProviderConfig(name="mock", api_key="test-key", enabled=True)
    }

    # Mock the provider creation to avoid import issues
    original_init = DeepResearchClient._setup_providers_from_config

    def mock_setup(self, configs):
        mock_provider = MockProvider(configs["mock"])
        self.registry.register(mock_provider)

    DeepResearchClient._setup_providers_from_config = mock_setup

    client = DeepResearchClient(provider_configs=provider_configs)
    assert len(client.get_available_providers()) == 1
    assert "mock" in client.get_available_providers()

    # Restore original method
    DeepResearchClient._setup_providers_from_config = original_init


def test_asta_provider_setup_from_env():
    """Asta should auto-register when its API key is present."""
    cache_config = CacheConfig(enabled=False)
    with patch.dict(
        os.environ,
        {"ASTA_API_KEY": "asta-key"},
        clear=True,
    ):
        client = DeepResearchClient(cache_config=cache_config)
        assert "asta" in client.get_available_providers()


def test_openscientist_provider_setup_from_env():
    """OpenScientist should auto-register when its API key is present."""
    cache_config = CacheConfig(enabled=False)
    with patch.dict(
        os.environ,
        {
            "OPENSCIENTIST_API_KEY": "openscientist-key",
            "OPENSCIENTIST_URL": "https://openscientist.internal",
        },
        clear=True,
    ):
        client = DeepResearchClient(cache_config=cache_config)
        assert "openscientist" in client.get_available_providers()

        provider = client.registry.get_provider("openscientist")
        assert provider is not None
        assert provider.config.api_key == "openscientist-key"
        assert provider.config.base_url == "https://openscientist.internal"
        assert provider.config.timeout == 3600


def test_client_import_does_not_eagerly_import_falcon_for_asta(tmp_path: Path):
    """Importing the client for Asta should not require Falcon/Edison dependencies."""
    fake_edison_module = tmp_path / "edison_client.py"
    fake_edison_module.write_text(
        "raise ImportError('simulated broken edison_client dependency')\n",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(tmp_path),
            str(repo_root / "src"),
            env.get("PYTHONPATH", ""),
        ]
    )
    env["ASTA_API_KEY"] = "asta-key"
    env.pop("EDISON_API_KEY", None)
    env.pop("FUTUREHOUSE_API_KEY", None)

    script = textwrap.dedent(
        """
        from deep_research_client import CacheConfig, DeepResearchClient

        client = DeepResearchClient(cache_config=CacheConfig(enabled=False))
        assert "asta" in client.get_available_providers()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo_root,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_asta_cache_params_include_version_tag():
    """Asta cache keys should include a version tag to invalidate stale entries."""
    cache_config = CacheConfig(enabled=False)
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

    cache_params = client._get_cache_provider_params("asta", {"paper_limit": 20})

    assert cache_params == {
        "paper_limit": 20,
        "_cache_version": "snippet-v5",
    }


def test_falcon_cache_params_include_artifact_version_tag():
    """Falcon cache keys should invalidate stale no-artifact Edison entries."""
    cache_config = CacheConfig(enabled=False)
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

    cache_params = client._get_cache_provider_params("falcon")

    assert cache_params == {"_cache_version": "artifacts-v1"}


def test_openscientist_cache_params_include_artifact_version_tag():
    """OpenScientist cache keys should invalidate entries from older results.

    Bumped past ``artifacts-v1``: the report body is now picked
    deterministically and scaffolding-aware, and the default artifact set
    moved with it, so an entry written before that still serves the old body —
    possibly skill boilerplate from a nested ``.claude/**/report.md``.
    """
    cache_config = CacheConfig(enabled=False)
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

    cache_params = client._get_cache_provider_params("openscientist")

    assert cache_params == {"_cache_version": "artifacts-v2"}


def test_falcon_and_openscientist_no_longer_share_a_cache_version():
    """Falcon behaviour is untouched here, so its entries must survive.

    They shared one string, so bumping OpenScientist naively would have
    discarded every cached Falcon run too.
    """
    cache_config = CacheConfig(enabled=False)
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

    falcon = client._get_cache_provider_params("falcon")
    openscientist = client._get_cache_provider_params("openscientist")

    assert falcon["_cache_version"] != openscientist["_cache_version"]


def test_claude_code_cache_params_include_version_tag():
    """Claude Code cache keys should invalidate entries from older prompt scaffolding."""
    cache_config = CacheConfig(enabled=False)
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

    cache_params = client._get_cache_provider_params("claude_code")

    assert cache_params == {"_cache_version": "inline-report-v1"}


async def test_research_with_mock_provider():
    """Test research functionality with mock provider."""
    # Create client with disabled cache to avoid file system interactions
    cache_config = CacheConfig(enabled=False)
    # Mock environment to avoid auto-registering providers with delays
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

        # Add mock provider
        provider_config = ProviderConfig(
            name="mock", api_key="test-key", enabled=True)
        mock_provider = MockProvider(provider_config)
        client.registry.register(mock_provider)

        # Test research
        result = await client.aresearch("What is CRISPR?", provider="mock")

        assert result is not None
        assert result.markdown.startswith("# Research Result")
        assert "CRISPR" in result.markdown
        assert len(result.citations) == 2
        assert result.provider == "mock"
        assert result.query == "What is CRISPR?"
        assert result.cached is False


def test_research_sync():
    """Test synchronous research method."""
    cache_config = CacheConfig(enabled=False)
    # Mock environment to avoid auto-registering providers with delays
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

        # Add mock provider
        provider_config = ProviderConfig(
            name="mock", api_key="test-key", enabled=True)
        mock_provider = MockProvider(provider_config)
        client.registry.register(mock_provider)

        # Test research
        result = client.research("What is machine learning?", provider="mock")

        assert result is not None
        assert "machine learning" in result.markdown
        assert result.provider == "mock"


def test_research_no_providers():
    """Test research when no providers are available."""
    cache_config = CacheConfig(enabled=False)
    # Mock environment to avoid auto-registering providers
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

        # The documented catch-all for an unusable provider must cover
        # "nothing is configured at all" too, not only a named provider.
        with pytest.raises(ProviderNotConfiguredError, match="No research providers available"):
            client.research("test query")


def test_research_specific_provider():
    """Test research with specific provider."""
    cache_config = CacheConfig(enabled=False)
    # Mock environment to avoid auto-registering providers
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

        # Add mock providers
        provider1_config = ProviderConfig(
            name="provider1", api_key="key1", enabled=True)
        provider2_config = ProviderConfig(
            name="provider2", api_key="key2", enabled=True)

        mock_provider1 = MockProvider(provider1_config)
        mock_provider2 = MockProvider(provider2_config)

        client.registry.register(mock_provider1)
        client.registry.register(mock_provider2)

        # Test with specific provider
        result = client.research("test query", provider="provider2")
        assert result.provider == "provider2"


def test_research_invalid_provider():
    """Test research with invalid provider name."""
    cache_config = CacheConfig(enabled=False)
    # Mock environment to avoid auto-registering providers
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

        # Add one mock provider
        provider_config = ProviderConfig(
            name="mock", api_key="test-key", enabled=True)
        mock_provider = MockProvider(provider_config)
        client.registry.register(mock_provider)

        with pytest.raises(ValueError, match="Provider 'invalid' not found"):
            client.research("test query", provider="invalid")


def test_get_available_providers():
    """Test getting available providers."""
    cache_config = CacheConfig(enabled=False)
    # Mock environment to avoid auto-registering providers
    with patch.dict(os.environ, {}, clear=True):
        client = DeepResearchClient(cache_config=cache_config)

        # Initially no providers
        assert len(client.get_available_providers()) == 0

        # Add providers
        provider1_config = ProviderConfig(
            name="provider1", api_key="key1", enabled=True)
        provider2_config = ProviderConfig(
            name="provider2", api_key=None, enabled=True)  # No API key

        mock_provider1 = MockProvider(provider1_config)
        mock_provider2 = MockProvider(provider2_config)

        client.registry.register(mock_provider1)
        client.registry.register(mock_provider2)

        # Should only return provider1 (has API key)
        available = client.get_available_providers()
        assert len(available) == 1
        assert "provider1" in available


# Integration tests that may use actual API calls
@pytest.mark.integration
def test_client_with_real_providers():
    """Test client with real provider setup from environment."""
    # This test allows auto-registration from environment and may make API calls
    client = DeepResearchClient()
    # Just test basic initialization works with real environment
    assert client is not None
    assert client.cache is not None
    assert client.registry is not None


@pytest.mark.integration
async def test_research_with_environment_providers():
    """Test research with providers from environment (may make real API calls)."""
    client = DeepResearchClient()
    providers = client.get_available_providers()

    if providers:
        # Only run if we have available providers
        # This may make real API calls depending on environment
        result = await client.aresearch("What is 2+2?")
        assert result is not None
        assert result.markdown
        assert result.provider in providers


def test_a_usable_provider_is_not_told_what_it_is_missing(monkeypatch):
    """`unregistered_reason` is public, so it must not need a caller-side guard.

    It answers by building a throwaway instance carrying no credentials, which
    for a registered, key-bearing provider reported the key as missing --
    confidently and wrongly. Every caller in this package happens to check
    availability first; the second caller would not have known to.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    client = DeepResearchClient(cache_config=CacheConfig(enabled=False))

    assert "openai" in client.get_available_providers()
    assert client.unregistered_reason("openai") == "'openai' is available"


def test_a_registered_stub_still_says_why_it_cannot_run():
    """The guard is availability, not registration, and the difference matters.

    deeper_med is registered unconditionally and is never available, so a guard
    keyed on the registry would have replaced its arXiv pointer -- the whole
    reason it is registered at all -- with "is registered".
    """
    client = DeepResearchClient(cache_config=CacheConfig(enabled=False))

    assert client.registry.get_provider("deeper_med") is not None
    assert "deeper_med" not in client.get_available_providers()
    assert "arxiv.org" in client.unregistered_reason("deeper_med").lower()


def _cache_filename(provider: str, model=None, params=None, tmp_path=None) -> str:
    """The cache file a run with this provider, model and params would use."""
    from deep_research_client.cache import CacheManager

    cache = CacheManager(CacheConfig(enabled=True, directory=str(tmp_path)))
    key_model, key_params = DeepResearchClient._cache_key(provider, model, params)
    return cache._get_cache_filename("q", provider, key_model, key_params)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        # A default written out is the same run as the default left implicit.
        ((None, None), (None, {"max_extract_papers": 40})),
        ((None, {"max_search_papers": "500"}), (None, {"max_search_papers": 500})),
        # An alias, the full model name, and no model (the default) are one model.
        (("search", None), ("Elicit Paper Search", None)),
        ((None, None), ("report", None)),
    ],
)
def test_identical_effective_params_share_a_cache_key(first, second, tmp_path):
    """Runs that would do the same thing read the same cache entry."""
    assert _cache_filename("elicit", *first, tmp_path=tmp_path) == _cache_filename(
        "elicit", *second, tmp_path=tmp_path
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ((None, None), (None, {"max_extract_papers": 10})),
        ((None, None), (None, {"max_search_papers": 50})),
        ((None, None), ("search", None)),
        (("search", None), ("search", {"corpus": "pubmed"})),
    ],
)
def test_different_effective_params_get_different_cache_keys(first, second, tmp_path):
    """A run that would do something different never reads another's entry."""
    assert _cache_filename("elicit", *first, tmp_path=tmp_path) != _cache_filename(
        "elicit", *second, tmp_path=tmp_path
    )


@pytest.fixture
def elicit_extract_default(monkeypatch):
    """Set ElicitParams' max_extract_papers default; restore it on teardown."""
    from deep_research_client.provider_params import ElicitParams

    def set_default(value: int) -> None:
        monkeypatch.setattr(ElicitParams.model_fields["max_extract_papers"], "default", value)
        ElicitParams.model_rebuild(force=True)

    yield set_default
    monkeypatch.undo()
    ElicitParams.model_rebuild(force=True)


def test_changing_a_provider_default_changes_the_cache_key(elicit_extract_default, tmp_path):
    """Raising a default is a cache miss, not an old report served as current.

    Elicit's defaults were raised from 50/10 to 500/40; a report cached under
    the old defaults must not answer a run made under the new ones.
    """
    from deep_research_client.provider_params import ElicitParams

    before = _cache_filename("elicit", tmp_path=tmp_path)
    elicit_extract_default(10)
    assert ElicitParams().max_extract_papers == 10
    assert _cache_filename("elicit", tmp_path=tmp_path) != before


def test_a_provider_without_a_params_model_keys_by_the_params_passed(tmp_path):
    """A provider registered from outside has only the caller's params to key by."""
    model, params = DeepResearchClient._cache_key("custom", "m", {"depth": 2})
    assert (model, params) == ("m", {"depth": 2})
    assert DeepResearchClient._cache_key("custom") == (None, None)
    assert _cache_filename("custom", "m", {"depth": 2}, tmp_path=tmp_path) != _cache_filename(
        "custom", "m", {"depth": 3}, tmp_path=tmp_path
    )
