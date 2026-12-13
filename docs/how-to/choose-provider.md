# How to Choose a Provider

This guide helps you select the right provider for your research needs.

## Quick Decision Guide

| Need | Best Provider | Command |
|------|---------------|---------|
| Quick summary | Perplexity (sonar) | `--provider perplexity --model sonar` |
| General research | Perplexity (sonar-pro) | `--provider perplexity --model pro` |
| Comprehensive report | OpenAI (o3) | `--provider openai` |
| Scientific literature | Edison | `--provider edison` |
| Academic papers only | Consensus | `--provider consensus` |
| Literature review with full-text extraction | Elicit | `--provider elicit` |
| Paper list with study-type filters | Elicit (search) | `--provider elicit --model search` |

## Provider Comparison

### Perplexity AI

Best for: **General web research with real-time data**

```bash
# Lighter research task
deep-research-client research "Summarize recent developments in room-temperature superconductor claims" \
  --provider perplexity --model sonar

# Comprehensive web research
deep-research-client research "Analyze the current landscape of AI chip startups and their differentiation strategies" \
  --provider perplexity --model sonar-deep-research
```

Strengths:

- Real-time web search
- Multiple speed/quality options
- Good citation quality
- Reasonable pricing

### OpenAI Deep Research

Best for: **Comprehensive, in-depth research reports**

```bash
deep-research-client research "Comprehensive analysis of CRISPR base editing versus prime editing: mechanisms, applications, limitations, and recent clinical developments" \
  --provider openai
```

Strengths:

- Most thorough analysis
- Excellent synthesis
- Code interpretation capability

Trade-offs:

- Slowest (can take several minutes)
- Most expensive

### Edison Scientific (Formerly Falcon)

Best for: **Scientific literature review**

```bash
deep-research-client research "Review molecular mechanisms of autophagy regulation and its role in cancer progression" \
  --provider edison
```

Strengths:

- Powered by PaperQA3
- Focus on peer-reviewed papers
- Good for biomedical research

### Consensus

Best for: **Academic paper search**

```bash
deep-research-client research "Synthesize clinical evidence on intermittent fasting effects on metabolic health markers" \
  --provider consensus
```

Strengths:

- Only peer-reviewed sources
- Evidence-based summaries
- Good for scientific claims

### Elicit

Best for: **A literature review that reads the papers in full**

```bash
deep-research-client research "Does PCSK9 loss of function lower LDL cholesterol in humans?" \
  --provider elicit

# Just the papers, filtered by study type
deep-research-client research "SGLT2 inhibitors HFpEF hospitalisation" \
  --provider elicit --model search --param type_tags=RCT,Meta-Analysis
```

Strengths:

- Extracts data from full texts into study tables
- Reads 40 papers in full by default (up to 80), and cites them by PMID, with the DOI alongside
- `--model search` gives a fast, filterable paper list (Elicit corpus or PubMed)

Trade-offs:

- Needs an Elicit Pro plan or above
- A report takes 5-15 minutes and uses plan quota

## Budget Considerations

From cheapest to most expensive:

1. **Perplexity sonar** - Best value for quick queries
2. **Consensus** - Good value for academic research
3. **Perplexity sonar-pro** - Mid-range, good quality
4. **Edison** - Mid-range, scientific focus
5. **Perplexity sonar-deep-research** - Higher cost, comprehensive
6. **OpenAI o4-mini** - Higher cost, good quality
7. **OpenAI o3** - Highest cost, most comprehensive

Example for budget-conscious usage:

```bash
# Use cheapest for initial exploration
deep-research-client research "Overview of CAR-T cell therapy landscape" \
  --provider perplexity --model sonar

# Then use comprehensive for final deep dive
deep-research-client research "Detailed analysis of CAR-T manufacturing challenges and novel approaches to reduce vein-to-vein time" \
  --provider openai
```

## Speed Considerations

From fastest to slowest:

1. **Perplexity sonar** - Seconds
2. **Consensus** - Seconds
3. **Perplexity sonar-pro** - ~30 seconds
4. **Perplexity sonar-deep-research** - 1-3 minutes
5. **Edison** - 2-5 minutes
6. **OpenAI o4-mini** - 2-5 minutes
7. **OpenAI o3** - 5-15 minutes

## Use Multiple Providers

For thorough research, combine providers:

```bash
# Quick landscape overview
deep-research-client research "Overview of alpha-synuclein aggregation in Parkinson's disease" \
  --provider perplexity --model sonar \
  --output synuclein-overview.md

# Scientific literature deep-dive
deep-research-client research "Molecular mechanisms of alpha-synuclein fibril formation and propagation" \
  --provider edison \
  --output synuclein-mechanisms.md

# Clinical evidence synthesis
deep-research-client research "Clinical trial evidence for alpha-synuclein targeting therapies" \
  --provider consensus \
  --output synuclein-trials.md
```

## Fall Back to Another Provider

A run can fail for reasons no retry fixes: an account out of credits, a spent
plan allowance, a rejected or missing key. `--fallback` lets a different
provider take the work instead.

```bash
deep-research-client research "Statins and myopathy" \
  --provider falcon --fallback --output report.md
```

It is **off by default, and deliberately so.** A report records the provider
that produced it, and downstream curation reads that field: silently swapping
providers would make those records wrong. So you have to ask for it.

`--fallback` tries the other configured providers in **registration order**,
which is a fixed sequence filtered down to whichever you have configured — not
a preference ranking, and not dependent on how your environment is set up:

    openai, falcon, asta, perplexity, openrouter, consensus, elicit, openscientist, cyberian, biomni, tooluniverse, claude_code, antigravity, rss_agent, toxindex

Most candidates are a paid account, and `biomni` is not: it is a local agent
that executes generated code and may pull down a multi-gigabyte data lake the
first time it runs. `tooluniverse` also executes code locally while using a
configured LLM backend and scientific tools. `rss_agent` returns a digest of
recent papers rather than an answer to the question. `openrouter` follows
`perplexity` and by default asks for the same model, Sonar Deep Research, on a
separate account: a `perplexity` run that fails for a rejected key or a spent
balance is then answered by the same model, billed to OpenRouter. When it matters which one does the work, name
them yourself rather than relying on that order:

```bash
deep-research-client research "CRISPR delivery mechanisms" \
  --provider falcon \
  --fallback-provider openai \
  --fallback-provider perplexity \
  --output report.md
```

Naming providers *replaces* the automatic ordering rather than adding to it, so
a configured provider you leave out is never tried. For a single fallback the
bare name works too — `fallback="openai"` from Python is the same as
`fallback=["openai"]`.

### What gets recorded

A report produced by a fallback says so in its frontmatter, and says why:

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

A report that came from the provider you asked for gains none of these fields:
their presence *is* the finding.

`remedy` is our reading of the failure, not the provider's own error text.
That text can quote whatever the provider chose to put in a response body —
including, for a rejected key, the key — and these reports get committed, so
the raw version stays on the result object and in the logs rather than on disk.

Every key in `provider_attempts` is one the client produces, which is what
makes the rule checkable by reading the list. A quota error's reset time is
withheld for the same reason even though it is harmless in itself: it is parsed
out of provider text, so keeping it would make the rule "ours, except one
field". The console still prints the provider's own words — an operator
diagnosing a failed provider needs them, and they are reading their own
terminal rather than a file someone else committed.

Two other places behave differently, and it is worth being precise about how:

- **Cache entries** do carry `requested_provider` and `provider_attempts`, as
  `null` and `[]`. Nothing from a run is stored in them — the entry is written
  before the provenance is stamped, so a cached answer can never be replayed as
  a fallback that never happened — but the keys themselves are present.
- **The result object** always populates both, so a library caller serialising
  a result sees them on every run, recording the single provider that answered.
  `fell_back` is a property rather than a stored field, so it is *not* in
  `model_dump()`; read it off the object, or derive it from
  `provider_attempts`.

### Which failures are followed

| Failure | Falls back? | Why |
|---------|-------------|-----|
| No credits (402), spent quota, rejected key (401/403), not configured | Yes* | This provider cannot do the work; another might |
| Rate limited (429) | No | The same provider will take it shortly -- wait and retry |
| Server error (5xx) | No | A temporary fault, not a reason to change who answers |
| Anything unrecognised | No | An unexplained failure is not evidence another provider would do better |

The last row is the conservative default: a fallback changes who produced your
report, so it is taken only where the failure type is evidence it should be.

**A "No" ends the run; it does not skip to the next candidate.** This is the
part that surprises people. If you write `--fallback-provider a
--fallback-provider b` and `a` returns a 429, the run stops there and `b` is
never called — the same failure that does not justify switching also does not
justify carrying on. So the trail lists what was tried, which on such a run is
a prefix of what you named, and the log says the run ended rather than that
everything failed.

\* Unless that provider has already answered this query, in which case its own
cached report is served and nothing falls back — see *A provider you can no
longer reach* below.

### Things to know

**A provider that could not answer is not a failure to fall back from.** When
a run completes but the provider reports it could not answer -- falcon when its
retrieval finds no papers -- the report is written and marked
`answer_status: unsuccessful`, the CLI exits with code 4, and the next
candidate is *not* tried. The run did complete, and trying another provider
would bill a second one for a question the first may have found no literature
for. To try another provider, rerun with `--provider`.

**`--model` and `--param` apply to the first provider only.** They were chosen
for the provider you named -- a Perplexity model name means nothing to OpenAI,
and an unknown parameter is a hard error. A fallback provider therefore runs on
its own defaults, and the run says so on stderr when it happens.

**Nothing is written until a provider succeeds.** When the run ends on a
failure it cannot follow — the last candidate failing, or an earlier one
failing in a way that does not justify a switch — it raises with that failure
and no report, no cache entry, and no partial file is left behind. Since there
is no result, there is no `provider_attempts` on one — so the trail is carried
on the error instead.
Read it with `getattr(err, "provider_attempts", ())`: it lists every candidate
tried, including the one whose failure ended the run, but only when that
failure is one the client classified. A provider that cannot recognise its own
SDK error re-raises it bare, and a plain exception has no field to carry a
trail; the run logs it in that case instead. `err.__cause__` is left alone
either way, because providers set it themselves to the upstream API error.

The CLI prints the same trail on any run that ends this way, so you do not need
to catch anything to see it.

**A provider you can no longer reach can still answer from its own cache.**
When a candidate cannot be prepared — its key revoked, say — and *another
candidate remains*, that candidate's cache is consulted before the next
provider is called. You get the original provider's report, attributed to it,
and no second provider is billed.

The rule is "another candidate remains", not "someone would otherwise be
billed", and the two come apart: `--fallback-provider deeper_med` unlocks the
read even though that stub could never be billed, while `--provider falcon
--fallback` with nothing else configured does not, because falcon is then the
only candidate. Without any fallback flag an unconfigured provider fails
exactly as it always did — which is the property the narrow rule protects.

Two more things worth knowing. Cache entries never expire, so a report served
this way may be arbitrarily old. And nothing falls back when the *first*
candidate answers from cache; if a later one does, the earlier failures are
still recorded and the report reads `fell_back: true` — accurate about them,
though silent about the serving candidate, as below.

**This is the case the report does not record.** When a candidate answers from
its own cache, nothing marks that it could not be reached this run. At the
first candidate the saved report is identical to an ordinary cache hit —
`provider: falcon`, `cached: true`, and no `fell_back` or `provider_attempts`
entry, because nothing fell back and the report really was produced by falcon.
At a later one the earlier failures are recorded and `fell_back` is true, but
the serving candidate is still listed only as having produced the report.
That the provider was unreachable *this* run is an operational fact about
the run rather than about the report, so it goes to the log and nowhere
else. If you need it durably, capture stderr: the run
warns `Provider falcon cannot do this run: … Serving the report it produced
for this query earlier`.

### Trying it without an outage

The mock provider can simulate any of these failures, so you can see the
behaviour before you rely on it. With a second provider configured, this
produces a real report whose frontmatter has the shape shown above, with
`requested_provider: mock` and whichever provider answered:

```bash
ENABLE_MOCK_PROVIDER=true deep-research-client research "test" \
  --provider mock --param error_type=billing --fallback \
  --output report.md
```

If you have no other provider configured, the run has nowhere to go and stops
with the mock's simulated billing failure -- which is the fail-closed behaviour,
not a bug. The run will say so itself if you ask it to -- `-v` is a global
option, so it goes before the subcommand:

```bash
ENABLE_MOCK_PROVIDER=true deep-research-client -v research "test" \
  --provider mock --param error_type=billing --fallback
```

```
INFO - Fallback was requested, but mock is the only candidate: no other provider is available. The run will behave as though no fallback was asked for
```

That line is `INFO` rather than a warning because it also fires on runs that
succeed, where a warning would be noise -- so it is there when you go looking
and quiet when you are not.

To watch the switch happen without configuring anything, name
`deeper_med` as the fallback: it is a permanently unavailable stub, so the run
still ends in an error and writes no report, but the log shows the fallback
being taken and each provider explaining itself:

```bash
ENABLE_MOCK_PROVIDER=true deep-research-client research "test" \
  --provider mock --param error_type=billing \
  --fallback-provider deeper_med
```

Swap `error_type=billing` for `error_type=quota` in the **first** command
above — the one that writes `report.md` — to watch the withholding happen. A
quota failure is the only kind whose remedy embeds a provider-supplied reset
time, so the console prints `renews at 3pm, pool quota_pool_7f21` while the
saved report keeps only `the plan's usage limit is spent`. Running it against
the `deeper_med` command just above shows you the console half and no report,
since that one is fail-closed by design.

Note that `mock` is reached by `--fallback-provider mock` but never by
`--fallback` on its own: a provider that invents its reports is excluded from
the automatic ordering, so a real run that runs out of credits fails rather
than quietly handing you a fabricated report.

## Default Provider

When `--provider` (or `provider=` in Python) is omitted, `deep-research-client`
defaults to `claude_code` **only** when running inside an active Claude Code
session (local, cloud, or Agent SDK session, detected via `CLAUDECODE`,
`CLAUDE_CODE_REMOTE`, or `CLAUDE_CODE_ENTRYPOINT`) **and** `claude_code` is
available. Outside a Claude Code session — or when `claude_code` is unavailable
or disabled — you must pass `--provider <name>` explicitly.

`claude_managed` is left out of the automatic fallback ordering too, for cost: a
run costs several dollars (up to its `max_cost_usd` cap), so a cheap run that
fails does not quietly become an expensive one. `--fallback-provider
claude_managed` still reaches it.

`unsloth` is left out as well, for a different reason: its reports come from
whichever local model Unsloth Studio has loaded, often a small one, so a
hosted provider that failed is not quietly replaced by it.
`--fallback-provider unsloth` still reaches it.

## Check Available Models

List all available models and their characteristics:

```bash
# All models
deep-research-client models

# Filter by provider
deep-research-client models --provider perplexity

# Show detailed info
deep-research-client models --detailed

# Filter by cost
deep-research-client models --cost low

# Filter by what a model can do, what it reaches, or what kind of tool it is
deep-research-client models --capability code_interpretation
deep-research-client models --resource pubmed
deep-research-client models --archetype co_scientist
```

The filters combine, so several flags ask for their intersection:

```bash
# Co-scientists that reach PubMed, not every co-scientist
deep-research-client models --archetype co_scientist --resource pubmed
```

`--help` lists the accepted values for each, generated from the vocabularies
themselves rather than restated here.

## See Also

- [Provider Reference](../reference/providers.md) - Full provider documentation
- [Model Reference](../reference/models.md) - Complete model specifications
