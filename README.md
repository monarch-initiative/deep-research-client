<p align="center">
  <img src="docs/assets/drc-logo.png" alt="deep-research-client logo" width="200">
</p>

# deep-research-client

A simple Python wrapper for multiple deep research tools including OpenAI Deep Research, Edison Scientific (formerly FutureHouse Falcon), Asta scientific corpus retrieval, Perplexity AI, OpenRouter (any model it serves), Consensus Academic Search, Elicit (research reports and paper search), Cyberian agent-based research, OpenScientist autonomous research, Claude Code, Claude Managed Agents, Google Antigravity, Biomni (biomedical co-scientist), and ToxIndex (toxicology document search and Sage conversation retrieval).

## Features

- 🔍 **Multiple Providers**: Support for OpenAI Deep Research, Edison Scientific, Asta, Perplexity AI, Consensus, Elicit, Cyberian (agent-based), OpenScientist (autonomous), Claude Code (local CLI), Claude Managed Agents (hosted sandbox), Google Antigravity (local CLI), Unsloth Studio (local open models), OpenRouter (any model it serves), and Biomni (biomedical co-scientist)
- 📚 **Rich Output**: Returns comprehensive markdown reports with citations
- 💾 **Smart Caching**: File-based caching to avoid expensive re-queries
- 🔧 **Simple Configuration**: Auto-detects providers from environment variables
- 📝 **Library + CLI**: Use as a Python library or command-line tool
- 📋 **Advanced Templates**: Support for both simple f-string and powerful Jinja2 templates
- ✅ **Reference Validation**: Resolve every cited PMID, DOI, PMC and GEO identifier, check quoted claims against the source, and flag references that resolve but look off topic
- 🏷️ **Ontology Term Validation**: Resolve every cited CURIE and check it against the label the report gave it, catching the real term that means something else entirely
- 🧩 **Claim Extraction, Grounding, Alignment & Verification**: Decompose a report or curated file into atomic, source-anchored claims (`claims extract`); ground their entities to ontology CURIEs via OAK plus a model (`claims ground`, needs the `terms` extra); align one source's claims against another's and classify each pair on two axes — how the propositions relate (identical, subsumes, close, contradictory, …) and how their evidence relates (observation vs attribution vs background knowledge) — with report-level rubric metrics (`claims align`); then verify a set — flagging what needs human review (unsupported claims, contradictions framed as consensus, logical conflicts) and optionally resolving citations to catch fabricated ones (`claims verify`). See [docs/how-to/align-claims.md](docs/how-to/align-claims.md), [docs/how-to/ground-claims.md](docs/how-to/ground-claims.md) and [docs/how-to/verify-claims.md](docs/how-to/verify-claims.md)
- 🔁 **Opt-in Provider Fallback**: Let another provider take over when one is out of credits or unconfigured, with the provider that actually produced the report recorded on it
- 🏗️ **Extensible**: Easy to add new research providers

## Installation

```bash
# Install with pip
pip install deep-research-client

# Or use uvx to run directly without installation
uvx deep-research-client research "What is CRISPR?" --provider perplexity

# Or add to a uv project
uv add deep-research-client

# Reference validation (checks cited identifiers exist and quotes are real) is
# part of the base install and runs on every research call.

# With ontology terms: asked for and checked only when you pass --ontology-config
pip install "deep-research-client[terms]"

# With the Edison Scientific (Falcon) provider; its SDK brings LiteLLM, so it is
# not part of the base install. `[falcon]` is an alias for the same extra.
pip install "deep-research-client[edison]"

# For development (the edison extra is needed for mypy and the Edison tests)
git clone <repo-url>
cd deep-research-client
just install  # uv sync --group dev --extra edison
```

## Quick Start

### Set up API Keys

```bash
# For OpenAI Deep Research
export OPENAI_API_KEY="your-openai-key"

# For Edison Scientific (formerly FutureHouse Falcon) - requires the edison extra
pip install "deep-research-client[edison]"
export EDISON_API_KEY="your-edison-key"

# For Asta retrieval
export ASTA_API_KEY="your-asta-key"

# For Perplexity AI
export PERPLEXITY_API_KEY="your-perplexity-key"

# For OpenRouter (any model it serves, through one key)
export OPENROUTER_API_KEY="sk-or-v1-..."

# For Consensus AI (requires application approval)
export CONSENSUS_API_KEY="your-consensus-key"

# For Elicit (Pro plan or above; key from https://elicit.com/settings)
export ELICIT_API_KEY="elk_live_..."

# For OpenScientist (autonomous research agent) - see setup guide below
export OPENSCIENTIST_API_KEY="name:secret"
# Optional: custom instance URL (defaults to https://www.openscientist.io)
export OPENSCIENTIST_URL="https://www.openscientist.io"

# For Cyberian (agent-based research) - requires cyberian installation
pip install deep-research-client[cyberian]
# Cyberian uses your local AI agents (Claude, etc.) - no separate API key needed

# For Claude Code - just install the `claude` CLI and have it authenticated.
# Auto-detected when `claude` is on PATH; no separate API key needed.
# Set DISABLE_CLAUDE_CODE_PROVIDER=true to opt out of auto-detection.

# For Claude Managed Agents (a coordinator, retriever and writer team in an Anthropic-hosted sandbox)
export ANTHROPIC_API_KEY="sk-ant-..."

# For Google Antigravity - install the `agy` CLI and authenticate it once.
# Auto-detected when `agy` is on PATH; no separate API key needed.
# Set DISABLE_ANTIGRAVITY_PROVIDER=true to opt out of auto-detection.

# For Biomni (biomedical co-scientist), first provision an upstream Biomni
# conda environment: https://github.com/snap-stanford/Biomni/tree/main/biomni_env
# Then, inside that environment, install the client and its core Python runtime:
pip install deep-research-client[biomni]
# Biomni runs a local agent that executes code against a ~11GB data lake and
# drives its own LLM (set e.g. ANTHROPIC_API_KEY). The extra does not provision
# Biomni's external R, CLI, or bioinformatics toolchain.
# Run only in a trusted/sandboxed environment; set DISABLE_BIOMNI_PROVIDER=true to opt out.

# For RSS Agent (digest of recent papers via https://github.com/jcthrash/rss_agent_claude):
# clone it, install its requirements in its own venv, and build its library index.
export RSS_AGENT_DIR="/path/to/rss_agent_claude"
export RSS_AGENT_PYTHON="/path/to/rss_agent_claude/venv/bin/python"
# Claude scoring uses ANTHROPIC_API_KEY (or the checkout's .env).

# For Unsloth Studio (deep research on a local, open model): start Studio, load a
# chat model, and create an API key in its settings.
# Tested with one model so far (Gemma 4 E4B, Q4 GGUF); others should work.
export UNSLOTH_API_KEY="sk-unsloth-..."
# Optional: where Studio listens (default http://127.0.0.1:8888)
# export UNSLOTH_BASE_URL="http://127.0.0.1:8888"

# For ToolUniverse (local co-scientist with scientific tools and Python execution):
uv add 'deep-research-client[tooluniverse]'
export TOOLUNIVERSE_API_KEY="your-llm-key"  # falls back to OPENAI_API_KEY
# Optional OpenAI-compatible endpoint:
# export TOOLUNIVERSE_BASE_URL="https://your-server.example/v1"
# Set DISABLE_TOOLUNIVERSE_PROVIDER=true to opt out of auto-detection.

# For ToxIndex (toxicology & regulatory document search, plus Sage retrieval)
export TOXINDEX_API_KEY="your-toxindex-key"
```

Note: the Asta provider is retrieval-only and does not consume prompts verbatim. Markdown-heavy or template-style inputs are pre-processed into plain text before submission, and long inputs are truncated to the configured `query_char_limit` (500 characters by default).

### Command Line Usage

> **Default provider:** When `--provider` is omitted, `deep-research-client` defaults to `claude_code` only inside an active Claude Code session (local or cloud). Outside a Claude Code session — or if `claude_code` is unavailable — pass `--provider <name>` explicitly.

```bash
# Basic research query
deep-research-client research "What is CRISPR gene editing?" --provider perplexity

# Run without installation using uvx
uvx deep-research-client research "What is CRISPR gene editing?" --provider perplexity

# Use specific provider and model
deep-research-client research "Explain quantum computing" --provider perplexity --model sonar-pro

# Save to file (citations included by default)
deep-research-client research "Machine learning trends 2024" --provider openai --output report.md

# Retrieve an existing Edison trajectory by ID
deep-research-client edison-trajectory 784d73d5-da42-402e-9701-6c5b44beab14 --output edison-report.md

# Retrieve a finished ToxIndex Sage conversation by ID
deep-research-client toxindex-conversation 6c906ccf-a1e9-4dc7-820f-5d4626155e9f --output tox-report.md

# Summarize what an agent did, from its saved transcripts
deep-research-client transcript-stats run_artifacts/provenance/

# Save citations to separate file
deep-research-client research "AI trends 2024" --provider openai --output report.md --separate-citations

# Use simple template with variables (f-string style)
deep-research-client research --provider openai --template gene_research.md --var "gene=TP53" --var "organism=human"

# Load the query text directly from a Markdown/text file
deep-research-client research --provider openai --input-file prompts/topic.md

# Allow a long-running provider more time. What the timeout limits differs per
# provider (Perplexity: gap between streamed chunks; Edison: the whole task);
# see "Timeouts" in docs/reference/providers.md
deep-research-client research "Statin myopathy mechanisms" --provider perplexity \
  --model sonar-deep-research --timeout 1200

# Use advanced Jinja2 template with conditionals
deep-research-client research --provider openai --template gene_advanced.md.j2 \
  --var "gene=BRCA1" \
  --var "organism=human" \
  --var "detail_level=high"

# List available providers
deep-research-client providers

# Ask each configured provider whether it can actually take work.
# "Configured" only means a key is set; this probes reachability and
# exits non-zero if any provider cannot run. "OK (capacity unverified)"
# means the key works but the probe cannot see whether credits are left.
deep-research-client providers --check
deep-research-client providers --check --provider falcon

# List available models (with costs, speeds, and capabilities)
deep-research-client models
deep-research-client models --provider perplexity --detailed

# Cache management
deep-research-client list-cache   # Show cached files
deep-research-client clear-cache  # Remove all cache

# Cited identifiers and quotes are checked by default (--no-validate-references to skip)
deep-research-client research "Statins and myopathy" --provider openai --output report.md
deep-research-client validate-references report.md --fail-on-unresolved

# Ask for ontology terms from your chosen ontologies, and check them (needs the `terms` extra)
deep-research-client research "Marfan syndrome surveillance" --provider openai --output report.md --ontology-config ontologies.yaml
deep-research-client validate-terms report.md --ontology-config ontologies.yaml --fail-on-unresolved
```

You can provide the research question directly as a positional argument, read it from a file with `--input-file`, or generate it from a template (`--template`). These modes are mutually exclusive to keep intent clear.

### Reference Validation

Deep research tools confabulate citations. By default, every PMID, DOI, PMC accession and GEO accession in a report is resolved against PubMed, Crossref, DataCite and Entrez, and any quote written as `"quoted text" (PMID:12345678)` is checked against the title, abstract and full text of that reference.

Resolving is not the same as being relevant, so each resolved record is also weighed against the report's own vocabulary - which catches the citation that is real, quotable and about an entirely different subject:

```python
from deep_research_client import DeepResearchClient, ReferenceValidator

result = DeepResearchClient().research("Statins and myopathy risk", provider="openai")
report = ReferenceValidator(email="you@example.org").validate_result(result)

print(report.confabulation_rate)          # fraction of citations that do not resolve
print(report.confabulated_references)     # the identifiers that failed
print(report.unsupported_quotes)          # quotes not found in their cited source
print(report.off_topic_references)        # references that resolve but look off topic
print(report.to_markdown())               # renderable summary section
```

On a cold cache this adds roughly 10-25% to the wall time of a research run, and next to nothing once the reference cache is warm. If you commit the reference cache to version control, pass `--validation-trust-cache` (or `--trust-cache` to `validate-references`) so runs add new entries without rewriting the committed ones. See the [Validate References guide](docs/how-to/validate-references.md) for details and [timings](docs/how-to/validate-references.md#how-long-it-takes).

### Ontology Term Validation

An ontology identifier that does not exist is the easy case. The hard case is the one that does: `NCIT:C16814` is a real NCIT term, so every check that asks whether a term exists passes it, and it means **Malaysia**. A report that writes it beside "Echocardiography Test" is wrong in a way only a label lookup will show.

With the `terms` extra installed, every CURIE in a report is resolved through OAK, compared with the label the report wrote beside it, and checked for obsolescence:

```python
from deep_research_client import DeepResearchClient, TermValidator

result = DeepResearchClient().research("Marfan syndrome surveillance", provider="openai")
report = TermValidator().validate_result(result)

print(report.confabulation_rate)     # fraction of CURIEs that do not resolve
print(report.confabulated_terms)     # identifiers no ontology contains
print(report.mislabelled_terms)      # identifiers the report names as a different term
print(report.obsolete_terms)         # real terms the ontology has since retired
print(report.to_markdown())          # renderable summary section
```

Labels are only read from positions where a label is the only thing the text can be - a table cell, an emphasised run, a bracket or separator right after the CURIE - so a term mentioned in prose is checked for existence but not for naming. That undercounts rather than invents. Comparison runs against every name a term carries, synonyms included, so a report calling `HP:0001166` "Long fingers" rather than "Arachnodactyly" is not accused of anything. See the [Validate Ontology Terms guide](docs/how-to/validate-terms.md) for the full rules, outcomes and [timings](docs/how-to/validate-terms.md#how-long-it-takes).

### Provider Fallback

A run can fail for reasons no retry fixes - an account out of credits, a spent plan allowance, a rejected key. `--fallback` lets another configured provider take the work instead:

```bash
deep-research-client research "Statins and myopathy" --provider falcon --fallback --output report.md

# Or name the order yourself
deep-research-client research "CRISPR delivery" \
  --provider falcon --fallback-provider openai --fallback-provider perplexity
```

It is off by default on purpose. A report records the provider that produced it, and downstream curation reads that field, so a silent switch would make those records wrong. When a fallback does happen, the report says so:

```yaml
provider: openai
fell_back: true
requested_provider: falcon
provider_attempts:
- provider: falcon
  succeeded: false
  error_type: ProviderBillingError
  status_code: 402
  remedy: the account is out of credits
  retryable: false
- provider: openai
  succeeded: true
```

`remedy` is our reading of the failure, not the provider's own error text: that text can quote whatever a provider puts in a response body — including, for a rejected key, the key — and these reports get committed, so the raw version stays on the result object and in the logs. A report produced without a fallback gains none of these keys. Cache entries carry them empty, and are written before the provenance is stamped, so a cached answer can never be replayed as a fallback that never happened. Only failures meaning *this provider cannot do the work* are followed. A 429 or a 5xx says to wait and retry the same provider, not to switch, and an unrecognised failure is not evidence that anyone else would do better. From Python:

```python
result = client.research("Statins and myopathy", provider="falcon", fallback=True)
result.provider            # who actually produced it
result.requested_provider  # who was asked
result.fell_back           # whether a switch happened
result.provider_attempts   # each provider tried, and why it failed
```

See the [Choose a Provider guide](docs/how-to/choose-provider.md#fall-back-to-another-provider) for the full rules.

### Python Library Usage

```python
from deep_research_client import DeepResearchClient

# Initialize client (auto-detects providers from env vars)
client = DeepResearchClient()

# Perform research with model selection
result = client.research("What are the latest developments in AI?", provider="perplexity", model="sonar-pro")

print(result.markdown)  # Full markdown report
print(f"Provider: {result.provider}")
print(f"Model: {result.model}")
print(f"Duration: {result.duration_seconds:.2f}s")
print(f"Citations: {len(result.citations)}")
print(f"Cached: {result.cached}")
```

### Advanced Configuration

```python
from deep_research_client import DeepResearchClient, ProviderConfig, CacheConfig

# Custom cache settings
cache_config = CacheConfig(
    enabled=True,
    directory="./my_cache"  # Custom cache location
)

# Custom provider settings
provider_configs = {
    "openai": ProviderConfig(
        name="openai",
        api_key="your-key",
        timeout=900,  # 15 minutes
        max_retries=5
    )
}

client = DeepResearchClient(
    cache_config=cache_config,
    provider_configs=provider_configs
)
```

### Provider-Specific Parameters

Each provider supports specific parameters for fine-tuning behavior. The library provides both **harmonized parameters** (work across all providers) and **provider-specific parameters** (native API options).

#### Harmonized Parameters

These parameters work consistently across all providers:

- `allowed_domains`: Filter web search to specific domains (max 20)
  ```python
  client.research(
      "What is CRISPR?",
      provider="openai",
      provider_params={"allowed_domains": ["wikipedia.org", "nih.gov"]}
  )
  ```

#### OpenAI-Specific Parameters

```python
from deep_research_client.provider_params import OpenAIParams

params = OpenAIParams(
    allowed_domains=["pubmed.ncbi.nlm.nih.gov", "clinicaltrials.gov"],
    temperature=0.2,
    max_tokens=4000,
    top_p=0.95
)

result = client.research("Cancer immunotherapy research", provider="openai", provider_params=params)
```

#### Perplexity-Specific Parameters

Perplexity supports both the harmonized `allowed_domains` and its native `search_domain_filter` (which supports deny-lists):

```python
from deep_research_client.provider_params import PerplexityParams

# Using harmonized parameter
params = PerplexityParams(
    allowed_domains=["wikipedia.org", "github.com"],  # Allowlist only
    reasoning_effort="high",
    search_recency_filter="month"
)

# Or using Perplexity's native parameter for more control
params = PerplexityParams(
    search_domain_filter=[
        "github.com",           # Allow
        "stackoverflow.com",    # Allow
        "-reddit.com",          # Deny (prefix with -)
        "-quora.com"            # Deny
    ],
    reasoning_effort="high"
)

result = client.research("Python best practices", provider="perplexity", provider_params=params)
```

#### Falcon-Specific Parameters

```python
from deep_research_client.provider_params import FalconParams

params = FalconParams(
    temperature=0.1,
    max_tokens=8000
)

result = client.research("Protein folding mechanisms", provider="falcon", provider_params=params)
```

#### Asta-Specific Parameters

The Asta provider sanitizes inputs before sending them to the Asta endpoint. In practice, that means Markdown formatting, frontmatter, bullets, and similar prompt scaffolding are stripped out, and the resulting plain-text query is truncated near a word boundary to `query_char_limit`. This is intentional: Asta works best with compact retrieval queries, not full deep-research prompt templates.

```python
from deep_research_client.provider_params import AstaParams

params = AstaParams(
    query_char_limit=500,
    paper_limit=50,
    snippet_limit=20,
    publication_date_range="2020:",
)

result = client.research("CRISPR off-target effects", provider="asta", provider_params=params)
```

#### Cyberian-Specific Parameters (Agent-Based Research)

Cyberian is unique among the providers - it uses local AI agents (Claude, Aider, etc.) running through the cyberian workflow system to perform iterative, multi-step research.

```python
from deep_research_client.provider_params import CyberianParams

# Install cyberian provider support first
# pip install deep-research-client[cyberian]

params = CyberianParams(
    agent_type="claude",           # Agent to use: claude, aider, cursor, goose
    workflow_file=None,            # Custom workflow (defaults to deep-research.yaml)
    port=3284,                     # agentapi server port
    skip_permissions=True,         # Skip permission checks for agent
    sources="academic papers"      # Source guidance for research
)

# Note: Cyberian research is slow but thorough
# - Typically takes 10-30 minutes per query
# - Performs iterative research with citation management
# - Creates structured reports with REPORT.md and citations/
result = client.research(
    "What are the mechanisms of autophagy in cancer?",
    provider="cyberian",
    provider_params=params
)

# The result includes:
# - Comprehensive markdown report (from REPORT.md)
# - Citations extracted from citations/ directory
# - Timing information for the full workflow
print(result.markdown)
print(f"Citations found: {len(result.citations)}")
print(f"Research took: {result.duration_seconds / 60:.1f} minutes")
```

**When to use Cyberian:**
- 📚 Comprehensive literature reviews
- 🔬 Deep technical research requiring synthesis
- 📊 Multi-source citation management
- 🔄 Iterative hypothesis exploration

**Trade-offs:**
- ⏱️ **Slow**: 10-30+ minutes per query (vs seconds for API providers)
- 💰 **Variable cost**: Depends on agent and research depth
- 🖥️ **Local compute**: Requires agentapi and agent setup
- 🎯 **Thorough**: More comprehensive than API-based providers

#### Claude Code-Specific Parameters (Local CLI)

Claude Code is a local command-line tool rather than an HTTP API. This provider runs the `claude` binary in non-interactive ("print") mode, pipes the prompt to it via stdin, and lets Claude Code's own agentic tools (web search, web fetch, file reading) carry out the research.

```python
from deep_research_client.provider_params import ClaudeCodeParams

params = ClaudeCodeParams(
    model="opus",                  # optional; forwarded to `claude --model`
    allowed_tools=["WebSearch", "WebFetch"],  # tool allowlist (default: read-only research set)
    skip_permissions=False,        # default; True bypasses ALL checks (see below)
    add_dirs=["/data/papers"],     # optional --add-dir entries
    working_dir=None,              # optional cwd for the run
    min_report_chars=200,          # fail loudly on an implausibly short report (0 disables)
    extra_args=["--max-turns", "30"],  # escape hatch for unmodeled flags
)

result = client.research(
    "What are the mechanisms of autophagy in cancer?",
    provider="claude_code",
    provider_params=params
)
```

**Notes:**
- No API key required — auth/billing is handled by your local Claude Code installation.
- Auto-detected whenever `claude` is on PATH; set `DISABLE_CLAUDE_CODE_PROVIDER=true` to opt out.
- **Security:** by default the agent is restricted to a read-only research toolset (`allowed_tools` = `["WebSearch", "WebFetch"]`), so even an untrusted query cannot edit files or run shell commands. Setting `skip_permissions=True` adds `--dangerously-skip-permissions`, which bypasses all permission checks and **makes `allowed_tools` a no-op** (all tools become available) — use it only in trusted, sandboxed environments.
- **Reading local documents:** the default toolset is web-only and omits the `Read` tool. To research over files you supply (e.g. via `add_dirs`), add `Read` to `allowed_tools` explicitly: `allowed_tools=["WebSearch", "WebFetch", "Read"]`. It is left out by default because filesystem read access is unnecessary for web research and is a mild information-disclosure surface for untrusted queries.
- **Empty-report guard (behavior change):** a report shorter than `min_report_chars` (default 200) now raises instead of writing a well-formed file containing no research. Runs that previously returned a short answer successfully will now fail — set `min_report_chars=0` if you expect short answers. This is an emptiness check, not a quality check.
- **Refusals and from-memory answers are not reports:** a run that retrieved nothing (no web search, and no tool call that was allowed and not bookkeeping), whatever it cites, or that the model marked `**Incomplete report:**`, or that cites no source (URL, PMID or DOI) and reads as a refusal of the report (e.g. after a safety-classifier halt) is still written, but marked `answer_status: unsuccessful` with `run_metadata.unsuccessful_reason`, not cached, and the CLI exits 4.
- **Retrieve first:** every run's system prompt (default or custom) gets a directive to retrieve sources before writing, cite each claim inline, state nothing it did not retrieve in the session, and, if it cannot finish, return a partial report opening with `**Incomplete report:**` instead of nothing. See docs/reference/providers.md, "What every run is told".
- **Full-response capture:** every assistant message forms the report, so narration between tool calls appears alongside the research, and `citation_count` includes URLs mentioned in that narration.

#### Claude Managed Agents-Specific Parameters (Hosted Sandbox)

This provider runs a research team in an Anthropic-hosted sandbox through [Claude Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview). A coordinator (Opus) plans the review and fans sub-questions out to retriever agents (Haiku), which save each source's text verbatim as an evidence file plus a findings card of quoted findings. Section writers (Sonnet) write the report from the cards, citing by identifier (`PMID:5568449`) and quoting word for word, and the coordinator assembles it. A separate grader checks that citations support their sentences and sends the team back until a rubric is met.

```python
from deep_research_client.provider_params import ClaudeManagedParams

params = ClaudeManagedParams(
    model="opus",                        # coordinator; or "sonnet", or any Claude model ID
    retriever_model="claude-haiku-5-5",  # retrievers, which do most of the reading
    writer_model="claude-sonnet-5-5",    # section writers
    max_iterations=5,                    # grader revision cycles, 1-20
    max_cost_usd=20.0,                   # hard per-session cap; None removes it
)

result = client.research(
    "What are the mechanisms of autophagy in cancer?",
    provider="claude_managed",
    provider_params=params
)
```

**Notes:**
- Billed to `ANTHROPIC_API_KEY`: tokens, web searches, and $0.08 per running session-hour.
- The report is checked locally against its evidence files, for cited identifiers with no evidence file and quotations not found in their source's text. Failures are sent back into the session for the coordinator to fix (`max_repair_rounds`, default 2); a report still failing is marked unsuccessful. Because citations are identifiers, `--validate-references` works on the report too.
- `run_metadata` also records the session ID, the grader's verdict and explanation, and usage. Sessions are kept by default (`delete_session=False`) so their event history can be inspected.
- A run stopped by the cost cap, a refusal or the timeout is still written, but marked `answer_status: unsuccessful`.
- See docs/reference/providers.md, "Claude Managed Agents", for the evidence file format and the networking trade-off.

#### Google Antigravity-Specific Parameters (Local CLI)

Google Antigravity is a local command-line tool (the `agy` binary), like Claude Code rather than an HTTP API. This provider runs `agy` in headless ("print") mode and lets its own agentic tools (`search_web`, `read_url_content`, a browser family) carry out the research on a Gemini model. See `docs/reference/providers.md` for the full writeup.

```python
from deep_research_client.provider_params import AntigravityParams

params = AntigravityParams(
    model="gemini-3.8-flash-medium",  # optional; defaults to gemini-4-carbon-medium (see `agy models`)
    effort="high",                    # optional --effort (low|medium|high|xhigh|max)
    skip_permissions=False,           # default; True bypasses the read-only default (see below)
    disable_slash_commands=True,      # default; keep a query from triggering slash/skill expansion
    print_timeout=None,               # default: agy's own no-limit; the outer `timeout` governs
    settings_override=None,           # escape hatch: raw JSON for `agy --settings`
    add_dirs=["/data/papers"],        # optional --add-dir entries
    working_dir=None,                 # optional cwd for the run
    min_report_chars=200,             # fail loudly on an implausibly short report (0 disables)
    extra_args=["--sandbox"],         # escape hatch for unmodeled flags
)

result = client.research(
    "What are the mechanisms of autophagy in cancer?",
    provider="antigravity",
    provider_params=params
)
```

**Notes:**
- No API key required — auth/billing is handled by your local Antigravity installation (authenticate once with an interactive `agy` session).
- Auto-detected whenever `agy` is on PATH; set `DISABLE_ANTIGRAVITY_PROVIDER=true` to opt out.
- **Model is always explicit:** `agy`'s own default model is opaque (it is not reported in the run output, its settings file, or `agy models`), so the provider never relies on it — it always forwards `--model`, defaulting to `gemini-4-carbon-medium`. The report's provenance therefore always names the model that actually ran. Pass any other slug from `agy models` via `model=`.
- **Security:** `agy` has no tool-allowlist flag, but its default headless permission mode runs read-only retrieval freely while soft-denying file/shell mutation, so even an untrusted query cannot edit files or run shell commands out of the box. Setting `skip_permissions=True` adds `--dangerously-skip-permissions` (all tools allowed) — use it only in trusted, sandboxed environments. The `settings_override` and `extra_args` escape hatches can likewise undo the read-only stance (e.g. a permissive `--settings` policy); they are for trusted, caller-controlled use, not untrusted queries.
- **Prompt size:** the prompt is passed as one command-line argument (agy has no stdin prompt mode for text input), so a `system_prompt` + query over 128 KiB is rejected with a clear error rather than failing opaquely at exec.
- **No system-prompt flag:** the system prompt plus the retrieve-first / inline-report directive are prepended to the prompt text (same directive as Claude Code), ahead of the research task.
- **Empty-report guard:** a soft-denied final tool can leave a successful run with an empty response; a report shorter than `min_report_chars` (default 200) raises rather than caching an empty file.
- **Refusals and from-memory answers are not reports:** a run that called no retrieval tool (`search_web`, `read_url_content`, browser reads, …), or marked `**Incomplete report:**`, or that cites no source and reads as a refusal, is written but marked `answer_status: unsuccessful`, not cached, and the CLI exits 4.

#### OpenScientist-Specific Parameters (Autonomous Research)

OpenScientist is an autonomous AI research agent from Berkeley Lab that runs iterative hypothesis-driven research using PubMed search and code execution. Jobs are submitted to a hosted instance and take 10-60+ minutes to complete.

##### Setup Guide

1. **Create an account**: Go to [openscientist.io](https://openscientist.io) and sign up
2. **Wait for approval**: Your account must be approved by an administrator before you can create jobs. Until approved, the API returns `403 Forbidden: "Your account is pending administrator approval"`
3. **Generate an API key**: Once approved, create an API key via the web UI or API. The key is shown only once in `name:secret` format — copy it immediately
4. **Set environment variables**:
   ```bash
   export OPENSCIENTIST_API_KEY="yourname:yoursecret"
   # Optional: custom instance URL (defaults to https://www.openscientist.io)
   export OPENSCIENTIST_URL="https://www.openscientist.io"
   ```
5. **Verify**: `deep-research-client providers` should list `openscientist`

##### Parameters

```python
from deep_research_client.provider_params import OpenScientistParams

params = OpenScientistParams(
    max_iterations=5,              # Research iterations (1-20, default 5)
    use_hypotheses=False,          # Enable hypothesis tracking
    investigation_mode="autonomous",  # "autonomous" or "coinvestigate"
    poll_interval=30,              # Seconds between status checks
    timeout=3600,                  # Max wait time in seconds (default 1 hour)
    save_artifacts=True,           # Preserve useful ZIP artifacts
    artifact_max_bytes=5 * 1024 * 1024,  # Per-artifact extraction limit
)

result = client.research(
    "What are the pathophysiology mechanisms of Phelan-McDermid syndrome?",
    provider="openscientist",
    provider_params=params
)

# OpenScientist returns PMID citations
print(f"Citations: {result.citations}")  # ['PMID:12345678', 'PMID:87654321', ...]
print(f"Artifacts: {len(result.artifacts)}")
print(f"Research took: {result.duration_seconds / 60:.1f} minutes")
```

**When to use OpenScientist:**
- 🔬 Disease pathophysiology research with PubMed citations
- 📚 Hypothesis-driven scientific literature reviews
- 🧬 Biomedical mechanism discovery
- 📖 Evidence synthesis with structured PMID references

**Trade-offs:**
- ⏱️ **Very slow**: 10-60+ minutes per job (iterative multi-step research)
- 💰 **Variable cost**: Uses Claude under the hood; cost scales with iterations
- 🔑 **Requires approval**: Account must be admin-approved on openscientist.io
- 🎯 **PubMed-focused**: Deep scientific literature coverage with real PMID citations

#### CLI Usage with Provider Parameters

Currently, provider-specific parameters are primarily accessible via the Python API. For CLI usage, use default parameters or create custom wrapper scripts.

## Using Proxies and OpenAI-Compatible Endpoints

The client supports using proxy services and OpenAI-compatible endpoints, enabling you to route requests through institutional proxies like CBORG, or use alternative services like Azure OpenAI, LiteLLM, or OpenRouter.

### CBORG (Berkeley Lab's AI Portal)

CBORG provides an OpenAI-compatible proxy for institutional access with cost management and tracking.

```bash
# Set up CBORG API key
export CBORG_API_KEY="your-cborg-key"

# Use CBORG proxy with convenient shortcut
deep-research-client research "Quantum computing advances" --provider openai --use-cborg

# Run without installation using uvx
uvx deep-research-client research "AI ethics" --provider openai --use-cborg
```

The `--use-cborg` flag automatically:
- Sets the base URL to `https://api.cborg.lbl.gov`
- Uses the `CBORG_API_KEY` environment variable
- Maintains compatibility with all OpenAI models

### Custom OpenAI-Compatible Endpoints

Use any OpenAI-compatible service with `--base-url`:

```bash
# Azure OpenAI
deep-research-client research "AI trends" --provider openai \
  --base-url https://your-resource.openai.azure.com \
  --api-key-env AZURE_OPENAI_KEY

# LiteLLM proxy (local or hosted)
deep-research-client research "ML developments" --provider openai \
  --base-url http://localhost:4000 \
  --api-key-env LITELLM_API_KEY

# Custom proxy with default OPENAI_API_KEY
deep-research-client research "Research query" --provider openai \
  --base-url https://api.example.com
```

OpenRouter is not reached this way: it has a provider of its own
(`--provider openrouter`, see
[the provider reference](docs/reference/providers.md#openrouter)). The
`openai` provider's default model, `o3-deep-research-2025-06-26`, is no longer
served by OpenRouter.

### Proxy Configuration Options

| Option | Description | Example |
|--------|-------------|---------|
| `--use-cborg` | Use CBORG proxy (shortcut) | `--use-cborg` |
| `--base-url <url>` | Custom API endpoint URL | `--base-url https://api.example.com` |
| `--api-key-env <name>` | Environment variable for API key | `--api-key-env CBORG_API_KEY` |

### Python API with Proxies

```python
import os
from deep_research_client import DeepResearchClient, ProviderConfig

# CBORG configuration
cborg_config = {
    "openai": ProviderConfig(
        name="openai",
        api_key=os.getenv("CBORG_API_KEY"),
        base_url="https://api.cborg.lbl.gov",
        enabled=True
    )
}

client = DeepResearchClient(provider_configs=cborg_config)
result = client.research("Latest AI developments", provider="openai")

# Custom endpoint (e.g., Azure OpenAI)
azure_config = {
    "openai": ProviderConfig(
        name="openai",
        api_key=os.getenv("AZURE_OPENAI_KEY"),
        base_url="https://your-resource.openai.azure.com",
        enabled=True
    )
}

client = DeepResearchClient(provider_configs=azure_config)
result = client.research("AI ethics research", provider="openai")
```

### Common Proxy Use Cases

**Institutional Access (CBORG)**
```bash
# Keep personal OpenAI key for direct access
export OPENAI_API_KEY="sk-personal-key"

# Use CBORG for institutional billing
export CBORG_API_KEY="cborg-institutional-key"
deep-research-client research "Scientific topic" --provider openai --use-cborg
```

**LiteLLM Multi-Provider Gateway**
```bash
# Run LiteLLM proxy locally
litellm --port 4000

# Use it with deep-research-client
export LITELLM_API_KEY="your-key"
deep-research-client research "Research query" --provider openai \
  --base-url http://localhost:4000 \
  --api-key-env LITELLM_API_KEY
```

**Azure OpenAI Deployment**
```bash
export AZURE_OPENAI_KEY="your-azure-key"
deep-research-client research "Enterprise research" --provider openai \
  --base-url https://your-resource.openai.azure.com \
  --api-key-env AZURE_OPENAI_KEY
```

### Benefits of Proxy Usage

- **Institutional Billing**: Route through services like CBORG for cost management
- **Compliance**: Meet data residency and privacy requirements
- **Multi-Provider**: Use LiteLLM to access multiple LLM providers through one interface
- **Fallback**: Implement automatic provider fallback for reliability
- **Cost Control**: Add budget limits and rate limiting through gateway services

## Caching

The client uses intelligent file-based caching to avoid expensive re-queries:

- **Location**: Caches stored in `~/.deep_research_cache/` directory (user's home)
- **Persistence**: Cache files never expire (permanent until manually cleared)
- **Human-Readable Names**: Files named like `openai-what-is-crispr-gene-a1b2c3d4.json`
- **Uniqueness**: SHA256 hash suffix ensures no collisions
- **Management**:
  - `deep-research-client clear-cache` - Remove all cached files
  - `deep-research-client list-cache` - Show all cached files
  - `--no-cache` CLI flag to bypass cache for single query

### Cache File Structure
```
~/.deep_research_cache/
├── openai-what-is-crispr-gene-a1b2c3d4.json
├── falcon-machine-learning-trends-f6e5d4c3.json
├── openai-quantum-computing-basics-b8f7e2a9.json
└── ...
```

Each cache file contains:
```json
{
  "markdown": "# Research Report\n...",
  "citations": ["Citation 1", "Citation 2"],
  "provider": "openai",
  "query": "original query text"
}
```

## Templates

Use template files with variable substitution for reusable research queries. The client supports both **simple f-string templates** and **powerful Jinja2 templates** with conditionals, loops, and filters.

### Template Formats

#### F-String Templates (Simple)

Create a template file with `{variable}` placeholders:

```markdown
# Gene Research Template

Please research the gene {gene} in {organism}, focusing on:

1. Function and molecular mechanisms
2. Disease associations
3. Expression patterns in {tissue} tissue
4. Recent discoveries since {year}

Gene: {gene}
Organism: {organism}
Tissue: {tissue}
Year: {year}
```

#### Jinja2 Templates (Advanced)

For more complex templates with conditionals, loops, and logic, use Jinja2 syntax with `{{variable}}` and save with `.j2` extension:

```jinja
# Gene Research: {{gene}}

Research the {{gene}} gene in {{organism}}.

{% if detail_level == "high" %}
Provide comprehensive information including:
- Detailed molecular mechanisms
- All known disease associations
- Complete expression atlas
- Evolutionary conservation
{% else %}
Provide a concise overview covering:
- Primary function
- Major disease links
- Key expression patterns
{% endif %}

Focus areas:
{% for topic in topics %}
- {{topic|capitalize}}
{% endfor %}

{% if year %}
Emphasize discoveries from {{year}} onwards.
{% endif %}
```

### Format Detection

Templates are automatically detected as Jinja2 based on:

1. **File extension**: `.j2`, `.jinja`, `.jinja2` (e.g., `template.md.j2`)
2. **Frontmatter**: YAML frontmatter with `format: jinja` in `.md` files
3. **Default**: F-string format for backward compatibility

Example with frontmatter:
```markdown
---
format: jinja
description: Advanced gene research
---
Research {{gene}}{% if organism %} in {{organism}}{% endif %}.
```

### Using Templates

```bash
# Simple f-string template
deep-research-client research --provider openai \
  --template gene_research.md \
  --var "gene=TP53" \
  --var "organism=human" \
  --var "tissue=brain" \
  --var "year=2020"

# Jinja2 template with conditionals
deep-research-client research --provider openai \
  --template gene_advanced.md.j2 \
  --var "gene=BRCA1" \
  --var "organism=human" \
  --var "detail_level=high"

# With uvx (no installation)
uvx deep-research-client research --provider openai \
  --template gene_research.md \
  --var "gene=TP53" \
  --var "organism=human"

# Missing variables will show helpful error
deep-research-client research --provider openai --template gene_research.md
# Error: Template requires variables: gene, organism, tissue, year
# Use --var key=value for each variable
```

### Template Examples

The repository includes example templates:
- `templates/gene_family.md` - Simple f-string template for gene families
- `templates/gene_jinja.md.j2` - Jinja2 template with conditionals
- `templates/gene_frontmatter.md` - Markdown with frontmatter-based format detection

### Python API with Templates

```python
from deep_research_client import DeepResearchClient
from deep_research_client.processing import TemplateProcessor
from pathlib import Path

# Initialize processor (auto-detects format)
template_processor = TemplateProcessor()

# Simple f-string template
query = template_processor.render_template(
    Path("gene_research.md"),
    {"gene": "TP53", "organism": "human", "tissue": "brain", "year": "2020"}
)

# Jinja2 template with advanced features
query = template_processor.render_template(
    Path("gene_advanced.md.j2"),
    {
        "gene": "BRCA1",
        "organism": "human",
        "detail_level": "high",
        "topics": ["function", "mutations", "expression"],
        "year": "2020"
    }
)

# Process template with metadata (includes format info)
rendered_query, metadata = template_processor.process_template(
    Path("gene_research.md.j2"),
    {"gene": "TP53", "organism": "human"}
)
print(f"Format used: {metadata['template_format']}")  # 'jinja' or 'fstring'

# Use with client
client = DeepResearchClient()
result = client.research(query, provider="openai")
```

### Jinja2 Features

Jinja2 templates support powerful features:

- **Conditionals**: `{% if condition %}...{% endif %}`
- **Loops**: `{% for item in list %}...{% endfor %}`
- **Filters**: `{{gene|upper}}`, `{{organism|capitalize}}`
- **Default values**: `{{year|default('2024')}}`
- **Comments**: `{# This is a comment #}`

See [docs/templates.md](docs/templates.md) for comprehensive template documentation.

## Output Format

The client outputs structured markdown with YAML frontmatter containing metadata:

```yaml
---
provider: perplexity
model: sonar-pro
cached: false
start_time: '2025-10-18T17:43:49.437056'
end_time: '2025-10-18T17:44:08.922200'
duration_seconds: 19.49
template_file: examples/gene_research.md.j2  # If template used
template_format: jinja                        # Template format: 'jinja' or 'fstring'
template_variables:                           # If template used
  gene: TP53
  organism: human
  detail_level: high
provider_config:
  timeout: 600
  max_retries: 3
citation_count: 18
---

## Question

What is machine learning?

## Output

**Machine learning** is a branch of artificial intelligence...

## Citations

1. https://www.ibm.com/topics/machine-learning
2. https://www.coursera.org/articles/what-is-machine-learning
...
```

For hosted providers, the frontmatter also records a durable handle on the
upstream run — `provider_job_id`, and where the provider exposes them
`provider_job_url` and `provider_instance_url` — so a committed report can be
reconnected to its provider-side job later. Edison/Falcon keeps its existing
`trajectory_id` key alongside the neutral `provider_job_id`. See
[Provider run identifiers](docs/reference/providers.md#provider-run-identifiers).

### Citation Handling

- **Default**: Citations included at end of markdown output
- **Separate file**: Use `--separate-citations` to save citations to `.citations.md` file
- **Library usage**: Access citations via `result.citations` list

## Model Discovery & Introspection

The client includes comprehensive model discovery capabilities to help you find the right model for your needs.

### Listing Available Models

```bash
# List all available models across all providers
deep-research-client models

# Show models for a specific provider
deep-research-client models --provider openai
deep-research-client models --provider perplexity

# Filter by cost level
deep-research-client models --cost low      # Budget-friendly options
deep-research-client models --cost medium   # Balanced options
deep-research-client models --cost high     # Premium options
deep-research-client models --cost very_high  # Most expensive/comprehensive

# Filter by capability
deep-research-client models --capability web_search
deep-research-client models --capability academic_search
deep-research-client models --capability code_interpretation

# Filter by the data sources a provider wraps
deep-research-client models --resource pubmed

# Filter by where a provider sits on the retrieval -> co-scientist spectrum
deep-research-client models --archetype co_scientist

# Show detailed information including pricing, use cases, and limitations
deep-research-client models --detailed

# Combine filters: several flags ask for their intersection
deep-research-client models --provider perplexity --cost low --detailed
deep-research-client models --archetype co_scientist --resource pubmed
```

Passing an unrecognised term lists the whole vocabulary. See
[Capabilities, Resources & Archetypes](docs/reference/capabilities.md) for what
each value means.

### Model Aliases

Most models support convenient short aliases:

```bash
# These are equivalent
deep-research-client research "AI trends" --provider openai --model o3-deep-research-2025-06-26
deep-research-client research "AI trends" --provider openai --model o3
deep-research-client research "AI trends" --provider openai --model o3-deep

# Perplexity aliases
--model sonar-deep-research  # Can use: deep, deep-research, sdr
--model sonar-pro            # Can use: pro, sp
--model sonar                # Can use: basic, fast, s

# Using uvx with aliases
uvx deep-research-client research "AI" --provider openai --model o3
```

### Model Selection

Use `--model` to override the default:

```bash
# Use faster Perplexity model
deep-research-client research "AI trends" --provider perplexity --model sonar-pro

# Use default deep research model (comprehensive but slower)
deep-research-client research "AI trends" --provider perplexity  # Uses sonar-deep-research

# Override OpenAI model using alias
deep-research-client research "AI trends" --provider openai --model o4-mini
```

### Available Models by Provider

| Provider | Model | Aliases | Cost | Speed | Context | Key Features |
|----------|-------|---------|------|-------|---------|--------------|
| **OpenAI** | `o3-deep-research-2025-06-26` | o3, o3-deep, o3dr | 💰💰💰💰 | 🐢 | 128K | Most comprehensive, web search, code analysis |
| **OpenAI** | `o4-mini-deep-research-2025-06-26` | o4m, o4-mini, mini | 💰💰 | ⏳ | 128K | Balanced speed/quality |
| **Perplexity** | `sonar-deep-research` | deep, deep-research, sdr | 💰💰💰 | 🐌 | 200K | Comprehensive with real-time data |
| **Perplexity** | `sonar-pro` | pro, sp | 💰💰 | ⏳ | 200K | Fast with good quality |
| **Perplexity** | `sonar` | basic, fast, s | 💰 | ⚡ | 100K | Fastest, budget-friendly |
| **OpenRouter** | `perplexity/sonar-deep-research` | or-deep, or-sdr | 💰💰💰 | 🐌 | 128K | Sonar Deep Research on an OpenRouter account |
| **OpenRouter** | `perplexity/sonar-pro` | or-pro | 💰💰 | ⏳ | 200K | Faster, one round of searching |
| **OpenRouter** | `perplexity/sonar` | or-fast | 💰 | ⚡ | 127K | Short cited answer in seconds |
| **OpenRouter** | any other model ID | – | varies | varies | varies | Any model, with OpenRouter's web search added |
| **Edison** | `Edison Scientific Literature` | falcon, edison, eds, science | 💰💰💰 | 🐌 | - | Scientific literature focus |
| **Consensus** | `Consensus Academic Search` | consensus, academic, papers, c | 💰 | ⚡ | - | Peer-reviewed papers only |
| **Elicit** | `Elicit Research Report` | report, elicit, elicit-report | 💰💰 | 🐌 | - | Report with full-text extraction (40 papers by default); PMID-first citations |
| **Elicit** | `Elicit Paper Search` | search, papers, elicit-search | 💰 | ⚡ | - | Filterable paper list, no synthesis |

**Cost Legend:** 💰 = Low, 💰💰 = Medium, 💰💰💰 = High, 💰💰💰💰 = Very High
**Speed Legend:** ⚡ = Fast, ⏳ = Medium, 🐌 = Slow, 🐢 = Very Slow

### Model Capabilities

Each model has different capabilities:

| Capability | Models |
|------------|--------|
| **Web Search** | OpenAI (o3, o4-mini), Perplexity (all) |
| **Academic Search** | Edison, Consensus, Elicit |
| **Scientific Literature** | Edison |
| **Real-time Data** | OpenAI (all), Perplexity (all) |
| **Citation Tracking** | All providers |
| **Code Interpretation** | OpenAI (o3) |

### Python API for Model Discovery

```python
from deep_research_client.model_cards import (
    get_provider_model_cards,
    list_all_models,
    find_models_by_cost,
    find_models_by_capability,
    resolve_model_alias,
    CostLevel,
    ResearchCapability
)

# Get all models for a provider
openai_cards = get_provider_model_cards("openai")
models = openai_cards.list_models()
print(models)  # ['o3-deep-research-2025-06-26', 'o4-mini-deep-research-2025-06-26']

# Get detailed model information
card = openai_cards.get_model_card("o3-deep-research-2025-06-26")
print(f"Cost: {card.cost_level}")
print(f"Speed: {card.time_estimate}")
print(f"Capabilities: {card.capabilities}")
print(f"Context Window: {card.context_window}")
print(f"Use Cases: {card.use_cases}")
print(f"Limitations: {card.limitations}")

# Find models across all providers by criteria
cheap_models = find_models_by_cost(CostLevel.LOW)
# Returns: {'perplexity': ['sonar'], 'consensus': ['Consensus Academic Search']}

web_search_models = find_models_by_capability(ResearchCapability.web_search)
# Returns: {'openai': ['o3-deep-research-2025-06-26', ...], 'perplexity': [...]}

# Resolve aliases to full model names
full_name = resolve_model_alias("openai", "o3")
print(full_name)  # 'o3-deep-research-2025-06-26'

# List all models across all providers
all_models = list_all_models()
# Returns: {'openai': [...], 'perplexity': [...], 'falcon': [...], ...}

# Get models by speed
fast_models = openai_cards.get_models_by_time(TimeEstimate.FAST)
```

### Model Selection Guidelines

**For comprehensive research:**
- OpenAI o3 (most thorough, expensive, slow)
- Perplexity sonar-deep-research (thorough with real-time data)

**For balanced performance:**
- OpenAI o4-mini (good quality, reasonable cost)
- Perplexity sonar-pro (fast with good coverage)

**For quick lookups:**
- Perplexity sonar (fastest, cheapest)

**For academic/scientific research:**
- Edison (scientific literature focused, powered by PaperQA3)
- Consensus (peer-reviewed papers only)
- Elicit (report that extracts data from full texts; `--model search` for a paper list)

**Budget considerations:**
```bash
# Most expensive but most comprehensive
deep-research-client research "complex topic" --provider openai --model o3

# Good balance of cost and quality
deep-research-client research "complex topic" --provider perplexity --model pro

# Cheapest option for quick answers
deep-research-client research "simple question" --provider perplexity --model sonar
```

## Supported Providers

| Provider | Environment Variable | Model/Service | Strengths |
|----------|---------------------|---------------|-----------|
| OpenAI | `OPENAI_API_KEY` | o3-deep-research-2025-06-26 | Deep research, comprehensive reports |
| Edison | `EDISON_API_KEY` + `edison` extra | Edison Scientific Literature | Scientific literature focus, powered by PaperQA3; preserves output figures and files |
| Perplexity | `PERPLEXITY_API_KEY` | sonar-deep-research | Real-time web search, recent sources |
| Consensus | `CONSENSUS_API_KEY` | Consensus Academic Search | Peer-reviewed academic papers, evidence-based research |
| Elicit | `ELICIT_API_KEY` (Pro plan or above) | Elicit Research Report; Elicit Paper Search | Report with study tables from full-text extraction and DOI references; fast filterable paper search; see the [provider reference](docs/reference/providers.md#elicit) |
| OpenScientist | `OPENSCIENTIST_API_KEY` | openscientist-autonomous | Iterative hypothesis-driven research, PubMed PMID citations, preserves useful artifacts |
| ToolUniverse | `TOOLUNIVERSE_API_KEY` or `OPENAI_API_KEY` + optional extra | tooluniverse-coscientist | Local co-scientist, scientific database tools, hypothesis investigation and Python execution |
| OpenRouter | `OPENROUTER_API_KEY` | perplexity/sonar-deep-research by default; any OpenRouter model ID | One key for several hundred models; web search added to models that have none; see the [provider reference](docs/reference/providers.md#openrouter) |
| Unsloth Studio | `UNSLOTH_API_KEY` (key made in a local Studio) | unsloth-studio-research | Web research on a local, open model through Studio's Deep Research; see the [provider reference](docs/reference/providers.md#unsloth-studio-local-models) |
| RSS Agent | `RSS_AGENT_DIR` (local rss_agent_claude checkout) | rss-agent-digest | Ranked digest of recent papers from RSS feeds, Crossref and bioRxiv, scored by Claude against your interests |

ToolUniverse exposes its scientific Python tools to a `smolagents.CodeAgent`.
Like Biomni and OpenScientist, it has the
`co_scientist` archetype. The default tools cover PubMed, Europe PMC, and Open
Targets; configure `tools` to expose other ToolUniverse capabilities.

```bash
deep-research-client research "Investigate therapeutic targets for Parkinson disease" \
  --provider tooluniverse \
  --param llm=gpt-4.1-mini \
  --param max_steps=20
```

`model` identifies the research service (`tooluniverse-coscientist`, aliases
`tooluniverse` and `tu`); `llm` selects the underlying OpenAI-compatible model.
The agent executes Python locally, so run it in a trusted/sandboxed environment.
Selected tools may need additional packages or API keys. An exhausted step limit
raises an error; `request_timeout` limits each LLM request (default 120 seconds).
Whole-run `ProviderConfig.timeout` is unsupported and rejected.
See the [ToolUniverse provider reference](docs/reference/providers.md#tooluniverse)
for Python usage and configuration.

ToolUniverse can also augment an existing local agent. That agent retains its
own LLM, credentials, and research workflow; TU supplies the selected scientific
tools over MCP. This mode needs no smolagents installation:

```bash
uv add 'deep-research-client[tooluniverse-tools]'
deep-research-client research "Investigate therapeutic targets for Parkinson disease" \
  --provider claude_code --param tooluniverse=true
# Select specific tools using a JSON object:
deep-research-client research "Summarize recent Parkinson disease research" \
  --provider claude_code \
  --param 'tooluniverse={"tools":["PubMed_search_articles","PubMed_get_article"]}'
```

The same `tooluniverse` option works with Biomni and with Cyberian when it manages
a Claude agent. Hosted providers such as OpenScientist currently reject it
because their APIs do not expose toolset configuration. The standalone
`--provider tooluniverse` continues to use smolagents by default.

When Edison or OpenScientist produces diagrams, charts, figures, or other useful output artifacts, saved reports include an `Artifacts` section. The standard `research` command materializes recovered artifacts beside the output markdown in a sidecar directory such as `report_artifacts/`, and image artifacts are embedded with relative Markdown links. Rehydrated Edison trajectories also record `trajectory_id` and `artifact_sources` in frontmatter.

## Evaluation

The `eval` commands run research tools against a set of questions and score the
results. Benchmarks are data, not code: an *adapter* turns some source into an
eval set, and each task declares the shape of answer it expects, so the scorers
apply to any subject matter.

```bash
# List the benchmark formats this client can read
deep-research-client eval adapters

# Your own questions, as YAML or TSV
deep-research-client eval load questions.yaml
deep-research-client eval load questions.tsv --adapter tsv

# A published benchmark: LAB-Bench (Laurent et al. 2024, arXiv:2407.10362)
deep-research-client eval fetch LitQA2
deep-research-client eval load LitQA2 --adapter lab-bench

# Curated Monarch ground truth
deep-research-client eval load /path/to/dismech/kb/disorders --adapter dismech

# Run every question against every arm
deep-research-client eval run LitQA2 --adapter lab-bench \
  --arm edison=falcon --arm baseline=claude_code --limit 20

# Score a saved report
deep-research-client eval score report.md --source questions.yaml --task-id fgfr3_mech
```

The plainest eval set is just a list of questions:

```yaml
name: coscientist-v1
tasks:
  - id: fgfr3_mech
    prompt: What are the pathophysiological mechanisms of achondroplasia?

  - id: fgfr3_residue
    prompt: Which FGFR3 residue is most commonly mutated in achondroplasia?
    ideal: G380R
    distractors: [G375C, R248C, K650E]
```

A run materialises results rather than scoring them: every response is written
to disk beside the prompt that produced it, so how they get graded is a decision
you can make and revise later without paying any provider again. Report scoring
against a rubric is available today via `eval score` and uses an LLM judge; a
provisional regex-based grader for multiple choice sits behind `--grade` and is
not the intended design.

`eval run` sweeps the matrix of tasks against *arms* — a provider, optionally a
model, optionally provider parameters. Results land in a predictable tree (one
directory per task, one per arm beneath it, holding exactly what was sent and
what came back) with a manifest recording the arms and dataset revision. Cells
are written as they finish, so a run is resumable and one provider running out
of quota costs only its own cells.

Benchmark data is downloaded rather than bundled, and the dataset revision is
recorded with the eval set so a score can name the data behind it. See
[docs/how-to/evaluate-providers.md](docs/how-to/evaluate-providers.md).

## Development

### Essential Commands

```bash
# Run tests
just test

# Type checking
just mypy

# Format code
just format

# Install dependencies, including the edison extra mypy needs
just install

# Run CLI locally
uv run deep-research-client --help
```

### Adding New Providers

1. Create a new provider class in `src/deep_research_client/providers/`
2. Inherit from `ResearchProvider`
3. Implement the `research()` method
4. Declare what it needs on the class (`credential_env_var` and friends; see
   [Declaring what the provider needs](docs/reference/providers.md#declaring-what-the-provider-needs))
5. Register in `client.py`

Example:
```python
from . import ResearchProvider
from ..models import ResearchResult

class NewProvider(ResearchProvider):
    async def research(self, query: str) -> ResearchResult:
        # Your implementation
        return ResearchResult(...)
```

## Repository Structure

* [docs/](docs/) - mkdocs documentation
* [src/deep_research_client/](src/deep_research_client/) - main package
  * [client.py](src/deep_research_client/client.py) - main client class
  * [models.py](src/deep_research_client/models.py) - Pydantic models
  * [cache.py](src/deep_research_client/cache.py) - caching implementation
  * [providers/](src/deep_research_client/providers/) - research providers
  * [evaluation/](src/deep_research_client/evaluation/) - benchmark adapters and scorers
* [tests/](tests/) - test suite

## Potential Future Providers

The following providers were researched but not yet implemented:

### Research-Focused Providers
- **Semantic Scholar API** - Free access to 200+ million academic papers with comprehensive metadata
- **Elicit AI** - AI research assistant focused on answering research questions
- **Scite.ai** - Citation-based research with smart citations and paper analysis

### General AI Providers with Research Capabilities
- **Anthropic Claude** - Has web search API but lacks dedicated deep research mode
- **Google Gemini** - Deep Research feature exists but requires allowlist API access
- **Exa (Metaphor)** - AI-powered search API designed for research workflows

### Specialized Tools
- **Qatalog** - Enterprise knowledge search and research
- **Azure AI Search** - Microsoft's cognitive search capabilities
- **IBM Watson Discovery** - Enterprise document analysis and research

These providers could be added based on user demand and API availability. Contributions welcome!

## Agent Skills

This repository includes [run-deep-research](.claude/skills/run-deep-research/SKILL.md)
and [gene-set-enrichment](.claude/skills/gene-set-enrichment/SKILL.md) skills.
They provide agent instructions; install DRC and configure the chosen provider
separately using the instructions above.

### Installation

Use the [skills CLI](https://skills.sh/) (requires Node.js) to preview the skills
before selecting one:

```bash
npx skills add monarch-initiative/deep-research-client --list
npx skills add monarch-initiative/deep-research-client --skill run-deep-research
```

Installation defaults to the current project. Use `-a codex` or
`-a claude-code` to choose an agent; add `-g` for user-wide installation:

```bash
npx skills add monarch-initiative/deep-research-client --skill run-deep-research -a codex -g
```

For Claude Code, manual copying from a checkout also remains available:

```bash
# Copy to your local Claude skills directory
cp -r .claude/skills/run-deep-research ~/.claude/skills/
cp -r .claude/skills/gene-set-enrichment ~/.claude/skills/

# Or use it project-wide (already available in this repo)
# Claude Code will auto-detect skills in .claude/skills/
```

### Features

The skill provides:
- **Guided research workflow**: Uses your requested depth and clarifies unresolved cost/depth choices
- **Provider selection**: Helps choose the right provider and model for your needs
- **Template support**: Easy access to research templates for common patterns
- **Smart defaults**: Leverages caching and best practices automatically

### Usage with Claude Code

Once installed, simply ask Claude to research topics:

```
"Research the latest developments in CRISPR gene editing"
"Do a quick overview of quantum computing (fast approach)"
"I need a comprehensive analysis of TP53 gene in humans"
```

Claude will automatically:

1. Use your requested approach, clarifying depth and cost only when needed
2. Select the appropriate provider and model
3. Execute the research with proper caching
4. Save results with citations and metadata

Two more skills cover claim extraction: `extract-claims` runs `claims extract`
on a report or a curated file, and `review-claim-set` audits and filters the
claim set it produces. Install them the same way.

See [.claude/skills/README.md](.claude/skills/README.md) for more details.

## License

BSD-3-Clause
