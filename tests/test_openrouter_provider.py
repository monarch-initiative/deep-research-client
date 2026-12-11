"""Tests for the OpenRouter provider.

The stream tests run on ``tests/input/openrouter_stream.sse``: the event
stream OpenRouter sent for one short question to ``perplexity/sonar``
(2026-12-11), with its generation ID replaced. It has 66 text chunks, then 18 chunks carrying one
``url_citation`` annotation each, then the final chunk, then a chunk carrying
the usage, then ``[DONE]``.

Nothing is mocked. The end-to-end tests point the provider's ``base_url`` at a
small HTTP server on localhost that replays that recording, so the request is
really sent and the stream really read. The live tests are marked
``integration`` and need ``OPENROUTER_API_KEY``.
"""

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import pytest

from deep_research_client.client import DeepResearchClient
from deep_research_client.exceptions import (
    MAX_DETAIL_CHARS,
    ProviderAuthError,
    ProviderBillingError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
    is_fallback_worthy,
)
from deep_research_client.models import CacheConfig, ProviderConfig
from deep_research_client.provider_params import OpenRouterParams, create_provider_params
from deep_research_client.providers._chat_stream import read_chat_stream
from deep_research_client.providers.openrouter import (
    OpenRouterProvider,
    _StreamState,
    annotation_citations,
    build_payload,
    openrouter_error,
)

STREAM_FILE = Path(__file__).parent / "input" / "openrouter_stream.sse"
QUESTION = "What does the CFTR gene encode?"
GENERAL_MODEL = "google/gemini-2.5-flash-lite"


def _recorded_lines() -> list[str]:
    """The recorded stream, one line per element, as ``aiter_lines`` gives them."""
    return STREAM_FILE.read_text(encoding="utf-8").splitlines()


async def _aiter(lines: list[str]):
    """Yield lines as a response body would."""
    for line in lines:
        yield line


def _read(lines: list[str]) -> _StreamState:
    """Read lines through the same path the provider uses."""
    return asyncio.run(read_chat_stream(_aiter(lines), _StreamState(), "openrouter"))


def _event(chunk: dict) -> str:
    """Render one chunk as a server-sent-event data line."""
    return f"data: {json.dumps(chunk)}"


# --- reading the stream -----------------------------------------------------


def test_the_recorded_stream_yields_the_answer_and_its_provenance():
    """Text, sources, the response ID, the model and the cost all arrive."""
    state = _read(_recorded_lines())

    assert state.content.startswith("The **CFTR** gene encodes")
    assert state.content.endswith("[1][3]")
    assert state.finish_reason == "stop"
    assert len(state.annotations) == 18
    assert state.response_id == "gen-0000000000-recordedOpenRouterRun"
    assert state.model == "perplexity/sonar"
    assert state.upstream == "Perplexity"
    assert state.usage["cost"] == pytest.approx(0.00509)


def test_citations_keep_the_order_the_markers_number_into():
    """The report's [1] is the first annotation, [2] the second, and so on."""
    citations = annotation_citations(_read(_recorded_lines()).annotations)

    assert len(citations) == 18
    assert citations[0] == (
        "CFTR CF transmembrane conductance regulator [Homo sapiens (human)] - Gene"
        " - https://www.ncbi.nlm.nih.gov/gene/1080"
    )
    assert citations[1] == "CFTR gene: MedlinePlus Genetics - https://medlineplus.gov/genetics/gene/cftr/"


def test_a_delta_repeating_the_opening_text_is_appended_not_taken_as_the_whole():
    """OpenRouter sends true deltas; Perplexity's cumulative reading would lose text."""
    delta = {"choices": [{"delta": {"content": "Ha"}}]}
    final = {"choices": [{"delta": {"content": "Ha!"}, "finish_reason": "stop"}]}

    assert _read([_event(delta), _event(final)]).content == "HaHa!"


def test_keep_alive_comments_are_ignored():
    lines = [": OPENROUTER PROCESSING", "", *_recorded_lines()]

    assert _read(lines).content == _read(_recorded_lines()).content


@pytest.mark.parametrize(
    "code, error_class, fallback_worthy",
    [
        (401, ProviderAuthError, True),
        (402, ProviderBillingError, True),
        (403, ProviderAuthError, True),
        (408, ProviderTransientError, False),
        (429, ProviderRateLimitError, False),
        (502, ProviderTransientError, False),
        (503, ProviderTransientError, False),
        (400, ProviderError, False),
    ],
)
def test_an_error_sent_mid_stream_is_typed_by_its_code(code, error_class, fallback_worthy):
    """A stream that began with 200 can still end in a spent balance."""
    text = _event({"choices": [{"delta": {"content": "# Rep"}}]})
    error = _event({
        "error": {"code": code, "message": "upstream said no"},
        "choices": [{"delta": {"content": ""}, "finish_reason": "error"}],
    })

    with pytest.raises(ProviderError, match="upstream said no") as raised:
        _read([text, error])

    assert type(raised.value) is error_class
    assert raised.value.status_code == code
    assert is_fallback_worthy(raised.value) is fallback_worthy


def test_a_long_error_page_from_the_model_host_is_cut_short():
    """The host's text is a hint; ProviderError caps it, so no page floods the console."""
    error = openrouter_error("openrouter", 502, {
        "code": 502, "message": "Provider returned error",
        "metadata": {"raw": "<html>" + "x" * 5000},
    })

    assert error.detail.startswith("Provider returned error: <html>")
    assert len(error.detail) <= MAX_DETAIL_CHARS


def test_a_stream_cut_short_is_an_error_not_a_short_report():
    """Everything but the final chunks: the answer is all there, and still refused."""
    lines = [line for line in _recorded_lines() if '"finish_reason":"stop"' not in line]

    with pytest.raises(ProviderTransientError, match="without its final chunk"):
        _read(lines)


# --- building the request ---------------------------------------------------


@pytest.mark.parametrize(
    "model, params, plugins, domain_filter",
    [
        ("perplexity/sonar", {}, None, None),
        (GENERAL_MODEL, {}, [{"id": "web"}], None),
        (GENERAL_MODEL, {"web_search": False}, None, None),
        (
            GENERAL_MODEL,
            {"allowed_domains": ["nih.gov"], "blocked_domains": ["reddit.com"],
             "search_engine": "exa", "max_results": 3},
            [{"id": "web", "engine": "exa", "max_results": 3,
              "include_domains": ["nih.gov"], "exclude_domains": ["reddit.com"]}],
            None,
        ),
        (f"{GENERAL_MODEL}:online", {"max_results": 2}, [{"id": "web", "max_results": 2}], None),
        ("perplexity/sonar", {"allowed_domains": ["nih.gov"]}, None, ["nih.gov"]),
        ("perplexity/sonar", {"web_search": False, "blocked_domains": ["reddit.com"]}, None, ["-reddit.com"]),
        (
            "perplexity/sonar", {"web_search": True, "allowed_domains": ["nih.gov"]},
            [{"id": "web", "include_domains": ["nih.gov"]}], ["nih.gov"],
        ),
    ],
    ids=[
        "sonar-searches-itself", "general-model-gets-plugin", "plugin-off",
        "plugin-carries-settings", "online-suffix-one-plugin-entry", "sonar-own-filter", "sonar-filter-survives-plugin-off",
        "sonar-with-plugin-forced",
    ],
)
def test_search_reaches_the_model_the_way_that_model_takes_it(model, params, plugins, domain_filter):
    payload = build_payload(model, QUESTION, OpenRouterParams(**params))

    assert payload.get("plugins") == plugins
    assert payload.get("search_domain_filter") == domain_filter
    assert payload["messages"][-1] == {"role": "user", "content": QUESTION}


@pytest.mark.parametrize(
    "model, params, named",
    [
        (GENERAL_MODEL, {"web_search": False, "allowed_domains": ["nih.gov"]}, "allowed_domains"),
        (GENERAL_MODEL, {"web_search": False, "blocked_domains": ["reddit.com"]}, "blocked_domains"),
        (GENERAL_MODEL, {"web_search": False, "max_results": 3}, "max_results"),
        ("perplexity/sonar", {"max_results": 3}, "max_results"),
        ("perplexity/sonar", {"search_engine": "exa"}, "search_engine"),
    ],
)
def test_a_search_setting_with_no_search_to_apply_to_is_refused(model, params, named):
    """Dropping it silently would record a filter in the report that filtered nothing."""
    with pytest.raises(ValueError, match=f"{named} needs web search"):
        build_payload(model, QUESTION, OpenRouterParams(**params))


def test_search_cannot_be_turned_off_for_an_online_model():
    """The suffix searches whatever the plugin list says, so the two disagree."""
    with pytest.raises(ValueError, match="web_search=false cannot apply"):
        build_payload(f"{GENERAL_MODEL}:online", QUESTION, OpenRouterParams(web_search=False))


def test_an_online_suffix_on_a_model_that_searches_itself_must_be_asked_for():
    """Two searches would share one source list; that takes web_search=true, not a suffix."""
    with pytest.raises(ValueError, match="searches by itself"):
        build_payload("perplexity/sonar:online", QUESTION, OpenRouterParams())

    payload = build_payload("perplexity/sonar:online", QUESTION, OpenRouterParams(web_search=True))

    assert payload["plugins"] == [{"id": "web"}]


def test_cli_style_params_are_coerced():
    """``--param`` values arrive as strings."""
    params = create_provider_params(
        "openrouter",
        provider_params={"allowed_domains": "nih.gov, orpha.net", "max_results": "8", "web_search": "true"},
    )

    assert isinstance(params, OpenRouterParams)
    assert params.allowed_domains == ["nih.gov", "orpha.net"]
    assert params.max_results == 8
    assert params.web_search is True


# --- registration -----------------------------------------------------------


def test_the_key_in_the_environment_registers_the_provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-not-a-real-key")

    client = DeepResearchClient(cache_config=CacheConfig(enabled=False))

    assert "openrouter" in client.get_available_providers()


def test_without_the_key_the_client_says_which_variable_to_set(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    client = DeepResearchClient(cache_config=CacheConfig(enabled=False))

    assert "openrouter" not in client.get_available_providers()
    assert "OPENROUTER_API_KEY" in client.unregistered_reason("openrouter")


def test_aliases_and_unlisted_models_both_resolve():
    def model(name: str | None) -> str:
        config = ProviderConfig(name="openrouter", api_key="unused")
        return OpenRouterProvider(config, OpenRouterParams(model=name)).model

    assert model(None) == "perplexity/sonar-deep-research"
    assert model("or-fast") == "perplexity/sonar"
    assert model("anthropic/claude-sonnet-5.5") == "anthropic/claude-sonnet-5.5"


# --- end to end against a local server replaying the recording --------------


class _Replay(BaseHTTPRequestHandler):
    """Answer as OpenRouter did: the recorded stream, or a refusal."""

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, body: dict) -> None:
        self._send(status, "application/json", json.dumps(body).encode())

    def do_POST(self) -> None:  # noqa: N802 - http.server's naming
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, dict(self.headers), request))  # type: ignore[attr-defined]
        if request["model"] == "nope/not-a-model":
            # Verbatim from the live API.
            self._json(400, {"error": {"message": "nope/not-a-model is not a valid model ID", "code": 400}})
        elif request["model"] == "broke/model":
            self._json(402, {"error": {"message": "Insufficient credits", "code": 402}})
        elif request["model"] == "slow/model":
            threading.Event().wait(3)
            self._send(200, "text/event-stream", b"")
        else:
            self._send(200, "text/event-stream", STREAM_FILE.read_bytes())

    def do_GET(self) -> None:  # noqa: N802 - http.server's naming
        key = self.headers["Authorization"].removeprefix("Bearer ")
        if key == "bad-key":
            # Verbatim from the live API.
            self._json(401, {"error": {"message": "User not found.", "code": 401}})
        elif key == "garbled-account-key":
            self._send(200, "text/html", b"<html>maintenance</html>")
        elif self.path == "/key":
            self._json(200, {"data": {"limit": 20, "limit_remaining": self.server.key_left}})  # type: ignore[attr-defined]
        elif key == "no-balance-key":
            self._json(403, {"error": {"message": "Only management keys can read credits", "code": 403}})
        elif key == "garbled-balance-key":
            self._send(200, "text/html", b"<html>maintenance</html>")
        elif key == "empty-balance-key":
            self._json(200, {"data": {}})
        elif key == "dropped-balance-key":
            # Hang up without answering.
            self.close_connection = True
        elif self.path == "/credits":
            self._json(200, {"data": {"total_credits": 50, "total_usage": 12.5}})

    def log_message(self, *args) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def replay() -> Iterator[ThreadingHTTPServer]:
    """A local server standing where OpenRouter's API root would be."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Replay)
    server.requests = []  # type: ignore[attr-defined]
    server.key_left = 20  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _provider(server: ThreadingHTTPServer, key: str = "good-key", timeout: int | None = None, **params) -> OpenRouterProvider:
    """Build a provider aimed at the replay server."""
    config = ProviderConfig(
        name="openrouter", api_key=key,
        base_url=f"http://127.0.0.1:{server.server_address[1]}", timeout=timeout,
    )
    return OpenRouterProvider(config, OpenRouterParams(**params))


def test_research_returns_the_report_its_sources_and_what_it_cost(replay):
    result = asyncio.run(_provider(replay, model="perplexity/sonar").research(QUESTION))

    assert result.markdown.startswith("The **CFTR** gene encodes")
    assert len(result.citations) == 18
    assert result.provider == "openrouter"
    assert result.model == "perplexity/sonar"
    assert result.provider_job_id == "gen-0000000000-recordedOpenRouterRun"
    assert result.run_metadata["web_search"] is True
    assert result.run_metadata["upstream_provider"] == "Perplexity"
    assert result.run_metadata["usage"]["cost"] == pytest.approx(0.00509)

    path, headers, request = replay.requests[0]
    assert path == "/chat/completions"
    assert headers["Authorization"] == "Bearer good-key"
    assert request["stream"] is True


def test_research_through_the_client_records_the_model(replay):
    """The ordinary route in: the client builds the provider from its config."""
    client = DeepResearchClient(
        cache_config=CacheConfig(enabled=False),
        provider_configs={"openrouter": _provider(replay).config},
    )

    result = client.research(QUESTION, provider="openrouter", model="or-fast")

    assert replay.requests[0][2]["model"] == "perplexity/sonar"
    assert result.model == "perplexity/sonar"
    assert result.citations


@pytest.mark.parametrize(
    "model, error_class, message",
    [
        ("nope/not-a-model", ProviderError, "not a valid model ID"),
        ("broke/model", ProviderBillingError, "Insufficient credits"),
    ],
)
def test_a_refused_request_raises_what_openrouter_said(replay, model, error_class, message):
    with pytest.raises(ProviderError, match=message) as raised:
        asyncio.run(_provider(replay, model=model).research(QUESTION))

    assert type(raised.value) is error_class


def test_a_run_past_its_deadline_is_a_timeout(replay):
    with pytest.raises(ProviderTimeoutError, match="within 1s"):
        asyncio.run(_provider(replay, timeout=1, model="slow/model").research(QUESTION))


def test_health_reads_the_balance(replay):
    health = asyncio.run(_provider(replay).check_health())

    assert health.summary() == "openrouter: OK - account balance $37.50; key limit has $20.00 left"


def test_a_key_that_cannot_read_the_balance_is_reachable_with_capacity_unverified(replay):
    """The key was accepted; only the balance is unknown."""
    health = asyncio.run(_provider(replay, key="no-balance-key").check_health())

    assert health.summary() == (
        "openrouter: OK (capacity unverified) - account balance not readable "
        "(403 Only management keys can read credits); key limit has $20.00 left"
    )


@pytest.mark.parametrize("key", ["garbled-balance-key", "empty-balance-key", "dropped-balance-key"])
def test_a_balance_that_cannot_be_read_leaves_an_accepted_key_reachable(replay, key):
    """Not JSON, no figures in it, or a dropped connection: the key still works."""
    health = asyncio.run(_provider(replay, key=key).check_health())

    assert health.reachable is True
    assert health.capacity_verified is None
    assert health.detail.startswith("account balance not readable")
    assert "None" not in health.detail
    assert health.detail.endswith("key limit has $20.00 left")


def test_an_unreadable_answer_to_the_key_check_is_reported_not_raised(replay):
    health = asyncio.run(_provider(replay, key="garbled-account-key").check_health())

    assert health.reachable is False
    assert "unreadable answer from /key" in health.detail


def test_health_reports_a_spent_key_limit_as_no_capacity(replay):
    replay.key_left = 0

    health = asyncio.run(_provider(replay).check_health())

    assert health.summary().startswith("openrouter: NO CAPACITY")


def test_health_reports_a_rejected_key(replay):
    health = asyncio.run(_provider(replay, key="bad-key").check_health())

    assert health.reachable is False
    assert "401 User not found." in health.detail


# --- live -------------------------------------------------------------------

needs_key = pytest.mark.skipif(not os.getenv("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set")


def _live(**params) -> OpenRouterProvider:
    """Build a provider aimed at OpenRouter itself."""
    config = ProviderConfig(name="openrouter", api_key=os.environ["OPENROUTER_API_KEY"])
    return OpenRouterProvider(config, OpenRouterParams(**params))


@pytest.mark.integration
@needs_key
@pytest.mark.parametrize(
    "params",
    [{"model": "perplexity/sonar"}, {"model": GENERAL_MODEL, "max_results": 2}],
    ids=["own-search", "web-plugin"],
)
def test_live_research_returns_a_cited_answer(params):
    result = asyncio.run(_live(**params).research(f"{QUESTION} One paragraph."))

    assert result.markdown
    assert result.citations
    assert result.run_metadata["usage"]["cost"] > 0


@pytest.mark.integration
@needs_key
def test_live_domain_filter_is_honoured_by_a_model_that_searches_itself():
    provider = _live(model="perplexity/sonar", allowed_domains=["ncbi.nlm.nih.gov"])

    result = asyncio.run(provider.research(f"{QUESTION} One paragraph."))

    assert result.citations
    assert all("ncbi.nlm.nih.gov" in citation for citation in result.citations)


@pytest.mark.integration
@needs_key
def test_live_health_probe_reads_the_balance():
    health = asyncio.run(_live().check_health())

    assert health.capacity_verified is not None
    assert "account balance" in health.detail


@pytest.mark.integration
@needs_key
def test_live_unknown_model_is_refused_with_openrouters_reason():
    with pytest.raises(ProviderError, match="not a valid model ID"):
        asyncio.run(_live(model="nope/not-a-model").research(QUESTION))
