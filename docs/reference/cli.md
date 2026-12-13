# CLI Reference

Complete reference for all `deep-research-client` commands.

## Global Options

```
--verbose, -v    Increase verbosity (-v, -vv, -vvv)
--help           Show help and exit
```

## Commands

### research

Perform deep research on a query.

```bash
deep-research-client research [OPTIONS] [QUERY]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `QUERY` | Research query or question (not needed if using `--template`) |

#### Options

| Option | Description |
|--------|-------------|
| `--provider TEXT` | Provider to use (defaults to `claude_code` inside an active Claude Code session; required otherwise). `--help` names every registered provider |
| `--model TEXT` | Model to use (overrides provider default) |
| `--fallback` | If the chosen provider cannot do the work, try the other configured providers instead, in registration order (off by default; does not pick a starting provider on its own outside a Claude Code session) |
| `--fallback-provider TEXT` | Provider to fall back to, in preference order (repeatable); implies `--fallback` |
| `--output PATH` | Output file path (prints to stdout if not provided) |
| `--no-cache` | Disable caching for this query |
| `--separate-citations PATH` | Save citations to separate file |
| `--cache-dir PATH` | Override cache directory (default: `~/.deep_research_cache`) |
| `--template PATH` | Template file with variable placeholders |
| `--var TEXT` | Template variable as `key=value` (repeatable) |
| `--param TEXT` | Provider-specific parameter as `key=value` (repeatable; list-typed params accept `a,b`, a JSON list, or repeated flags; `artifact_*` fields are comma-separated only) |
| `--base-url TEXT` | Custom base URL for API endpoint |
| `--use-cborg` | Use CBORG proxy (`api.cborg.lbl.gov`) |
| `--api-key-env TEXT` | Environment variable name for API key |
| `--title TEXT` | Title for the research report |
| `--abstract TEXT` | Abstract or summary for the research |
| `--keyword TEXT` | Keyword/tag for the research (repeatable) |
| `--author TEXT` | Primary author of the research |
| `--contributor TEXT` | Contributor to the research (repeatable) |
| `--validate-references / --no-validate-references` | Resolve every cited identifier, check quotes attributed to it, and append a validation section (default: on) |
| `--validation-cache-dir PATH` | Directory for cached reference lookups (default: `~/.deep_research_cache/references`) |
| `--validation-email TEXT` | Contact email for the NCBI Entrez API (defaults to `$NCBI_EMAIL`) |
| `--validation-full-text` | Fetch full text as well as abstracts when validating (~23x slower) |
| `--validation-max-references INT` | Stop after validating this many references |
| `--validation-skip-prefix TEXT` | Identifier prefix to report as unverifiable rather than resolving (repeatable) |
| `--validation-rate-limit-delay FLOAT` | Seconds to wait between lookups (default: 0.5) |
| `--validation-relevance / --validation-no-relevance` | Weigh each resolved reference against the report's own vocabulary, flagging citations that exist but look off topic (default: on, costs no extra lookups) |
| `--validation-trust-cache` | Use references already in `--validation-cache-dir` (default: `~/.deep_research_cache/references`) exactly as they are on disk, never re-fetching or rewriting them; new references are still fetched and cached. For a cache committed to version control. See [trusting a committed cache](../how-to/validate-references.md#trusting-a-committed-cache) |
| `--ontology-config PATH` | OAK-style YAML whose `ontology_adapters` keys are the ontologies the report should cite terms from, and whose values say how each is looked up (an empty value uses `--term-adapter`). Asks the provider for CURIEs from those ontologies only, and validates them; terms from other ontologies are reported as not configured. Implies `--validate-terms` |
| `--validate-terms` | Resolve every cited ontology CURIE, whatever its ontology, check it against the label the report gave it, and append a validation section. Asks the provider for nothing |
| `--term-adapter TEXT` | OAK adapter to resolve terms through (default: `ols:`; `sqlite:obo:` for bulk work) |
| `--term-oak-config PATH` | `oak_config.yaml` mapping prefixes to adapters, for ontologies the default adapter does not serve |
| `--term-cache-dir PATH` | Directory for cached term labels (default: `./terms_cache`) |
| `--term-offline` | Resolve terms only from the label cache, never reaching the network |
| `--term-max-terms INT` | Stop after validating this many ontology terms |
| `--term-skip-prefix TEXT` | CURIE prefix to report as unverifiable rather than resolving (repeatable) |
| `--term-labels / --no-term-labels` | Compare the label written beside each CURIE with the term's own label (default: on, costs no extra lookups) |
| `--fail-on-unresolved` | Exit with code 2 if any reference, quote or ontology term fails validation |

When `--output` is provided, any non-text artifacts recovered with the report are written beside it in an `OUTPUT_STEM_artifacts/` directory and linked from the generated markdown.

Reference validation is on by default; see [validate-references](#validate-references) and the [Validate References how-to](../how-to/validate-references.md). Validation runs *after* the report has been written or printed, so a lookup service being unreachable never costs you the research result; that case exits with code `3`. On a cold cache it adds roughly 10-25% to the wall time of the research call, and next to nothing on a warm one.

Ontology terms are off by default: a report is neither asked for them nor checked for them unless you pass `--ontology-config` (or `--validate-terms`, to check whatever the report cites). The `--term-*` options require the optional `terms` extra; see [validate-terms](#validate-terms) and the [Validate Ontology Terms how-to](../how-to/validate-terms.md). Term validation also runs after the report is written. An ontology service that is unreachable for a given term marks *that term* unverifiable and the run carries on, so one slow or failing lookup no longer discards the validation of every other term; the report says which terms could not be reached and that a re-run may resolve them (the label cache resumes). The two validators are independent: when one fails, the other's section is still written.

A validator that fails is still recorded in the report, so the saved file shows that validation was requested and did not complete, not only stderr and the exit code. Its frontmatter key holds `status: failed`, the error, and `needs_review: true`, with no counts, and its section says the citations or terms were not checked. The run still exits `3`, unless writing the record into the file fails: like any failure to write the validation results, that exits `1`. Before this, a run in which both validators failed skipped that write and exited `3`; a script that branches on `3` should treat `1` there as a failed run too. Re-running `validate-references --in-place` or `validate-terms --in-place` on the file replaces the record with real results. See [when validation fails](../how-to/validate-references.md#when-validation-fails).

#### Examples

```bash
# Research a gene with comprehensive information
deep-research-client research "Research the human CFAP300 gene including molecular function, disease associations, and evolutionary conservation" --provider perplexity

# Use specific provider and model for tech research
deep-research-client research "Analyze current approaches to federated learning for privacy-preserving machine learning" \
  --provider perplexity \
  --model sonar-pro

# Save comprehensive report to file
deep-research-client research "Review the evidence on long-term effects of COVID-19 on cardiovascular health" \
  --provider openai \
  --output long-covid-cardio.md

# Separate citations file
deep-research-client research "Survey ethical considerations in clinical AI deployment" \
  --provider openai \
  --output ai-ethics.md \
  --separate-citations

# Use template
deep-research-client research \
  --provider openai \
  --template template.md \
  --var "gene=TP53" \
  --var "organism=human"

# Provider-specific parameters
deep-research-client research "Medical research" \
  --provider perplexity \
  --param "reasoning_effort=high" \
  --param "search_recency_filter=week"

# Skip cache
deep-research-client research "Current events" --provider openai --no-cache

# Use CBORG proxy
deep-research-client research "Quantum computing" --provider openai --use-cborg

# Add publication-style metadata
deep-research-client research "CFAP300 gene function" --provider openai \
  --title "CFAP300 Gene Function Review" \
  --author "Jane Doe" \
  --keyword "genetics" \
  --keyword "cilia" \
  --contributor "John Smith"

# Custom endpoint
deep-research-client research "AI" --provider openai \
  --base-url https://api.example.com \
  --api-key-env CUSTOM_API_KEY

# Let another provider take over if this one is out of credits
deep-research-client research "Statins and myopathy" --provider falcon --fallback

# Name the fallback order explicitly
deep-research-client research "CRISPR delivery" \
  --provider falcon --fallback-provider openai --fallback-provider perplexity

# Check every cited identifier before trusting the report
deep-research-client research "Statins and myopathy risk" --provider openai \
  --output statins.md \
  --validate-references

# Check that the ontology terms it cites are the terms it names them as
deep-research-client research "Marfan syndrome surveillance" --provider openai \
  --output marfan.md \
  --validate-terms
```

---

### validate-references

Check that the references cited in a saved report actually exist, and that quotes attributed to them really appear in the source. Handles PMIDs, DOIs, PMC accessions and GEO accessions.

```bash
deep-research-client validate-references [OPTIONS] FILES...
```

Part of the base install.

#### Arguments

| Argument | Description |
|----------|-------------|
| `FILES...` | One or more markdown report files to validate |

#### Options

| Option | Description |
|--------|-------------|
| `--check-quotes / --no-check-quotes` | Check quoted claims against the text of the reference they cite (default: on) |
| `--check-relevance / --no-check-relevance` | Weigh each resolved reference against the report's own vocabulary, flagging citations that exist but look off topic (default: on, costs no extra lookups) |
| `--cache-dir PATH` | Directory for cached reference lookups (default: `~/.deep_research_cache/references`) |
| `--email TEXT` | Contact email for the NCBI Entrez API (defaults to `$NCBI_EMAIL`) |
| `--full-text` | Fetch full text as well as abstracts (~23x slower, better quote checks) |
| `--max-references INT` | Stop after validating this many references per file |
| `--skip-prefix TEXT` | Identifier prefix to report as unverifiable rather than resolving (repeatable) |
| `--rate-limit-delay FLOAT` | Seconds to wait between lookups (default: 0.5); lowering it risks rate-limit errors being reported as unresolved references |
| `--trust-cache` | Use references already in `--cache-dir` (default: `~/.deep_research_cache/references`) exactly as they are on disk, never re-fetching or rewriting them; new references are still fetched and cached. For a cache committed to version control. See [trusting a committed cache](../how-to/validate-references.md#trusting-a-committed-cache) |
| `--in-place` | Replace or append the validation section in each input file |
| `--output PATH` | Write the markdown validation report to a file (single input file only) |
| `--json PATH` | Write the validation report as JSON (single input file only) |
| `--fail-on-unresolved` | Exit with code 2 if any reference or quote fails validation |

#### Notes

- Every PMID, DOI, PMC accession and GEO accession in the file is resolved against PubMed, Crossref, DataCite and Entrez. Identifiers that do not resolve are reported as likely confabulations — but see the caveat on [what the outcomes mean](../how-to/validate-references.md#what-the-outcomes-mean), since a lookup that failed for network reasons is indistinguishable from one that failed because the record does not exist.
- Quotes are checked only when they are directly attributed, as in `"quoted text" (PMID:12345678)`. A quote whose reference could not be fetched is reported as *not checked* rather than as unsupported.
- Every record that resolves is additionally weighed against the report's own vocabulary, so a citation that exists but is about an unrelated subject is flagged. That verdict is a clue rather than a finding: it is reported separately, excluded from `confabulation_rate`, and does not trip `--fail-on-unresolved`. See [topical relevance](../how-to/validate-references.md#topical-relevance).
- Fetched references are cached on disk, so re-running over the same corpus is fast and polite to the upstream APIs. A cold run costs roughly 1.6s per PMID or PMC accession and 6.5s per DOI; a warm one is 1-2s for a whole report. `--full-text` multiplies the cold cost by about 23. See [how long it takes](../how-to/validate-references.md#how-long-it-takes).
- `--in-place` is idempotent: an existing validation section is replaced rather than appended to, so repeated runs neither stack sections nor re-count the identifiers a previous run listed.
- Exit codes: `0` success, `1` usage, input or filesystem error, `2` validation found problems (only with `--fail-on-unresolved`), `3` a lookup service was unreachable.

#### Examples

```bash
# Validate a saved report
deep-research-client validate-references report.md

# Validate several reports and append the results to each
deep-research-client validate-references reports/*.md --in-place

# Fail a pipeline when any citation is fabricated
deep-research-client validate-references report.md --fail-on-unresolved

# Existence checks only, capped at 20 references
deep-research-client validate-references report.md --no-check-quotes --max-references 20

# Machine-readable output
deep-research-client validate-references report.md --json validation.json
```

---

### validate-terms

Check that the ontology terms cited in a saved report are the terms the report names them as. Resolves every CURIE through OAK and compares it with the label written beside it.

```bash
deep-research-client validate-terms [OPTIONS] FILES...
```

Requires the optional `terms` extra:

```bash
pip install "deep_research_client[terms]"
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `FILES...` | One or more markdown report files to validate |

#### Options

| Option | Description |
|--------|-------------|
| `--check-labels / --no-check-labels` | Compare the label written beside each CURIE with the term's own label (default: on, costs no extra lookups) |
| `--adapter TEXT` | OAK adapter to resolve terms through (default: `ols:`; `sqlite:obo:` downloads each ontology once and answers locally) |
| `--oak-config PATH` | `oak_config.yaml` mapping prefixes to adapters, for ontologies the default adapter does not serve |
| `--cache-dir PATH` | Directory for cached term labels (default: `./terms_cache`) |
| `--offline` | Resolve only from the label cache, never reaching the network; uncached terms are reported as unverifiable |
| `--max-terms INT` | Stop after validating this many terms per file |
| `--skip-prefix TEXT` | CURIE prefix to report as unverifiable rather than resolving (repeatable) |
| `--in-place` | Replace or append the term validation section in each input file |
| `--output PATH` | Write the markdown validation report to a file (single input file only) |
| `--json PATH` | Write the validation report as JSON (single input file only) |
| `--fail-on-unresolved` | Exit with code 2 if any term is unresolved or named as a different term |

#### Notes

- The check that matters most is the label comparison. `NCIT:C16814` is a real NCIT term that resolves cleanly, and it means Malaysia; a report that writes it beside "Echocardiography Test" passes every existence check ever written. See [what the outcomes mean](../how-to/validate-terms.md#what-the-outcomes-mean).
- Comparison runs against every name a term carries, not just its label. Exact synonyms count as the term's own names, so a report using one — up to case, punctuation, word order and plurals — reads as `MATCH`; a near miss on one reads as `VARIANT`, as do broad, narrow and related synonyms, which the ontology records precisely because they name something adjacent. Synonyms are read from OAK, or from the already-cached OLS payload on the default adapter, so they cost no extra request. See [synonyms](../how-to/validate-terms.md#synonyms).
- Labels are only read from positions where a label is the only thing the text can be — a table cell, an emphasised run, a bracket or separator immediately after the CURIE. A term mentioned in flowing prose is resolved but not label-checked, because reading a clause as a name would flag correctly cited terms. See [where labels are read from](../how-to/validate-terms.md#where-labels-are-read-from).
- A failed lookup is reported as `NOT_FOUND` only under a prefix this run has reason to believe is resolvable — an OBO-library prefix, one configured in `oak_config.yaml`, or one some other term resolved under. Anything else is `UNVERIFIABLE`, which is never evidence of fabrication.
- Obsolete terms and variant labels are reported separately, set `needs_review`, and do not trip `--fail-on-unresolved`: both are go-and-looks, not failures.
- Bibliographic prefixes — PMID, DOI, PMC, GEO — are left to [validate-references](#validate-references) rather than reported here as terms no ontology contains.
- Labels are cached on disk. A warm run costs about half a cold one rather than nothing, because obsolescence is asked per term on every run; `--adapter sqlite:obo:` makes both checks local after the first download. See [how long it takes](../how-to/validate-terms.md#how-long-it-takes).
- `--in-place` is idempotent: an existing term validation section is replaced rather than appended to, and a `## Reference Validation` section written by the other command is preserved in place. The same holds in reverse for [validate-references](#validate-references), so a report can carry both and be re-validated by either.
- A lookup that cannot determine anything — a connectivity failure, a 5xx, a 408 or a 429 — exits `3` rather than reporting the term as absent, so a rate-limited run costs a re-run rather than producing false `NOT_FOUND` findings. This is why there is no rate-limit delay option.
- Exit codes: `0` success, `1` usage, input or filesystem error, `2` validation found problems (only with `--fail-on-unresolved`), `3` an ontology service was unreachable.

#### Examples

```bash
# Validate a saved report
deep-research-client validate-terms report.md

# Validate several reports and append the results to each
deep-research-client validate-terms reports/*.md --in-place

# Fail a pipeline when a term is invented or mislabelled
deep-research-client validate-terms report.md --fail-on-unresolved

# Bulk work: download each ontology once, then answer locally
deep-research-client validate-terms reports/*.md --adapter sqlite:obo:

# Machine-readable output
deep-research-client validate-terms report.md --json terms.json
```

---

### edison-trajectory

Retrieve an existing Edison trajectory by ID, preserving any report artifacts recovered from the verbose trajectory payload.

```bash
deep-research-client edison-trajectory [OPTIONS] TRAJECTORY_ID
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `TRAJECTORY_ID` | Existing Edison trajectory/task ID |

#### Options

| Option | Description |
|--------|-------------|
| `--output PATH` | Output file path (prints to stdout if not provided) |
| `--separate-citations PATH` | Save citations to a separate file |

#### Notes

- Requires `EDISON_API_KEY` (or legacy `FUTUREHOUSE_API_KEY`) to be set.
- When `--output` is provided, recovered artifacts are written beside the report in an `OUTPUT_STEM_artifacts/` directory.
- Frontmatter includes `trajectory_id` and `artifact_sources` so it is clear where recovered artifacts came from.

#### Examples

```bash
# Retrieve an Edison trajectory into the current directory
deep-research-client edison-trajectory 784d73d5-da42-402e-9701-6c5b44beab14 \
  --output edison-report.md

# Write citations separately
deep-research-client edison-trajectory 784d73d5-da42-402e-9701-6c5b44beab14 \
  --output edison-report.md \
  --separate-citations edison-report.citations.md
```

---

### toxindex-conversation

Retrieve a finished ToxIndex Sage conversation as a report. ToxIndex has no API
route that submits a question yet, so ask Sage in the
[ToxIndex app](https://platform.toxindex.com) and fetch the answer here.

```bash
deep-research-client toxindex-conversation [OPTIONS] CONVERSATION_ID
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `CONVERSATION_ID` | Existing Sage conversation ID, from the ToxIndex app URL |

#### Options

| Option | Description |
|--------|-------------|
| `--output PATH` | Output file path (prints to stdout if not provided) |
| `--separate-citations PATH` | Save citations to a separate file |

#### Notes

- Requires `TOXINDEX_API_KEY`; `TOXINDEX_BASE_URL` overrides the API root.
- Each citation is the ToxIndex tool call behind a `[tc-...]` tag in the answer.
- Exits 1 if the conversation is unknown, still running, or did not end on an answer.

#### Examples

```bash
deep-research-client toxindex-conversation 6c906ccf-a1e9-4dc7-820f-5d4626155e9f \
  --output carbamate.md --separate-citations carbamate.citations.md
```

---

### transcript-stats

Summarize what an agent did, from the transcripts saved alongside a run.

```bash
deep-research-client transcript-stats [OPTIONS] PATHS...
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `PATHS...` | Transcript JSON files, or directories searched recursively for `*transcript*.json` |

#### Options

| Option | Description |
|--------|-------------|
| `--format [markdown\|json\|text]` | Output format (default: `markdown`) |
| `--output PATH` | Write to this file instead of stdout |

#### Notes

- Several transcripts merge into one summary, which is what a job writing one
  transcript per iteration needs.
- Reports distinct tools and call counts, per-tool failures, skills invoked,
  shell programs, web searches (total and distinct — a retried query is one
  query but several searches), files changed, models, token usage, and the
  tools a session declared but never called.
- Transcripts are dropped by the default artifact policy. To keep them, run the
  provider with `--param artifact_keep_runtime=true` (see
  [Artifact selection](providers.md#artifact-selection)).
- Exits 1 on a missing path or a transcript that is not a JSON list of objects.

#### Examples

```bash
# Summarize a job's provenance directory
deep-research-client transcript-stats run_artifacts/provenance/

# Machine-readable, for downstream tooling
deep-research-client transcript-stats run_artifacts/ --format json --output stats.json

# Compact terminal view
deep-research-client transcript-stats run_artifacts/ --format text
```

---

### providers

List available research providers.

```bash
deep-research-client providers [OPTIONS]
```

#### Options

| Option | Description |
|--------|-------------|
| `--show-params` | Show available parameters for each provider |
| `--provider TEXT` | Show details for specific provider only |
| `--check` | Probe the configured providers for live reachability. A provider whose key is accepted but whose balance the probe cannot read reports `OK (capacity unverified)`; see [Provider Detection](providers.md#provider-detection) for every status. With nothing configured, lists what every provider needs instead |

#### Examples

```bash
# List all providers
deep-research-client providers

# Show parameters
deep-research-client providers --show-params

# Specific provider
deep-research-client providers --provider perplexity --show-params
```

---

### models

Show available models and their characteristics.

```bash
deep-research-client models [OPTIONS]
```

#### Options

| Option | Description |
|--------|-------------|
| `--provider TEXT` | Filter by provider |
| `--cost TEXT` | Filter by cost level |
| `--capability TEXT` | Filter by what a model can do |
| `--resource TEXT` | Filter by the data resource a model wraps |
| `--archetype TEXT` | Filter by provider archetype |
| `--detailed` | Show detailed model information |

The accepted values for `--provider`, `--capability`, `--resource` and
`--archetype` are generated from the registry and the controlled vocabularies,
so `deep-research-client models --help` is the current list. Filters combine:
several flags ask for their intersection.

#### Examples

```bash
# List all models
deep-research-client models

# Filter by provider
deep-research-client models --provider perplexity

# Filter by cost
deep-research-client models --cost low

# Filter by capability, wrapped resource, or archetype
deep-research-client models --capability code_interpretation
deep-research-client models --resource pubmed
deep-research-client models --archetype co_scientist

# Combine filters: co-scientists that reach PubMed
deep-research-client models --archetype co_scientist --resource pubmed

# Detailed view
deep-research-client models --detailed

# Combined filters
deep-research-client models --provider perplexity --cost medium --detailed
```

---

### list-cache

List cached research files with metadata.

```bash
deep-research-client list-cache [OPTIONS]
```

#### Options

| Option | Description |
|--------|-------------|
| `--detailed, -d` | Show detailed metadata for each entry |
| `--provider, -p TEXT` | Filter by provider name |
| `--limit, -n INT` | Limit number of results |

#### Examples

```bash
# List all cached files
deep-research-client list-cache

# Detailed view with query, model, duration, citations
deep-research-client list-cache --detailed

# Filter by provider
deep-research-client list-cache --provider perplexity

# Show only last 10 entries
deep-research-client list-cache -n 10

# Combined
deep-research-client list-cache -p openai -d -n 5
```

---

### search-cache

Search cached research files by keyword.

```bash
deep-research-client search-cache [OPTIONS] KEYWORD
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `KEYWORD` | Keyword to search for in queries and content |

#### Options

| Option | Description |
|--------|-------------|
| `--detailed, -d` | Show detailed metadata for each match |
| `--query-only, -q` | Only search in queries, not content |
| `--context, -c INT` | Characters of context around matches (default: 60) |
| `--max-snippets, -m INT` | Maximum snippets to show per match (default: 3) |
| `--no-snippets` | Hide match snippets |

#### Examples

```bash
# Search for keyword
deep-research-client search-cache "BRCA1"

# With more context
deep-research-client search-cache "CRISPR" --context 100

# More snippets
deep-research-client search-cache "mutation" --max-snippets 5

# Only search queries
deep-research-client search-cache "gene" --query-only

# No snippets
deep-research-client search-cache "protein" --no-snippets
```

---

### browse-cache

Generate a standalone HTML browser for cached research results.

```bash
deep-research-client browse-cache [OPTIONS] OUTPUT_DIR
```

Requires the `browser` optional dependency:
```bash
pip install deep-research-client[browser]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `OUTPUT_DIR` | Output directory for browser files |

#### Options

| Option | Description |
|--------|-------------|
| `--title, -t TEXT` | Browser title |
| `--description, -d TEXT` | Browser description |
| `--force, -f` | Overwrite existing directory |
| `--export-only` | Only export JSON data, don't generate browser |
| `--no-pages` | Skip generating individual HTML pages |
| `--template PATH` | Custom Jinja2 template for individual pages |

#### Examples

```bash
# Generate browser with individual pages
deep-research-client browse-cache ./browser

# Overwrite existing
deep-research-client browse-cache ./browser --force

# Custom title
deep-research-client browse-cache ./browser -t "My Research Archive"

# Browser only (no individual pages)
deep-research-client browse-cache ./browser --no-pages

# Export JSON for customization
deep-research-client browse-cache ./data --export-only

# Custom template
deep-research-client browse-cache ./browser --template my-template.j2
```

#### Output

```
output_dir/
├── index.html      # Faceted browser
├── data.js         # Browser data
├── schema.js       # Browser schema
└── pages/          # Individual result pages
    ├── openai-xxx.html
    └── ...
```

---

### browse-files

Generate a standalone HTML browser from markdown research files.

```bash
deep-research-client browse-files [OPTIONS] SOURCES... -o OUTPUT_DIR
```

Requires the `browser` optional dependency:
```bash
pip install deep-research-client[browser]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `SOURCES...` | One or more directories or files to include |

#### Options

| Option | Description |
|--------|-------------|
| `--output, -o PATH` | Output directory for browser files (required) |
| `--pattern, -p TEXT` | Glob pattern for finding files in directories (default: `**/*.md`) |
| `--title, -t TEXT` | Browser title |
| `--description TEXT` | Browser description |
| `--force, -f` | Overwrite existing directory |
| `--export-only` | Only export JSON data, don't generate browser |
| `--no-pages` | Skip generating individual HTML pages |
| `--template PATH` | Custom Jinja2 template for individual pages |

#### Examples

```bash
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

# Export JSON only
deep-research-client browse-files ./research -o ./data --export-only

# Custom title
deep-research-client browse-files ./research -o ./browser -t "Research Archive"
```

#### Output

Same structure as `browse-cache`:

```
output_dir/
├── index.html      # Faceted browser
├── data.js         # Browser data
├── schema.js       # Browser schema
└── pages/          # Individual result pages
    ├── file1.html
    └── ...
```

---

### clear-cache

Clear all cached research results.

```bash
deep-research-client clear-cache
```

Removes all files from `~/.deep_research_cache/`.

---

### eval

Evaluate research tools against benchmark eval sets. A benchmark is read by an
*adapter*; see [Evaluate Providers](../how-to/evaluate-providers.md) for the
full workflow.

#### Subcommands

| Command | Purpose |
|---------|---------|
| `eval adapters` | List the benchmark formats this client can read |
| `eval fetch` | Download a benchmark dataset into the local cache |
| `eval load` | Load an eval set and show what it contains |
| `eval run` | Run every task in an eval set against every arm |
| `eval score` | Score a saved report against one task from an eval set |

#### eval adapters

Lists every registered adapter with its description, marking those that download
data.

#### eval fetch

| Argument/Option | Description |
|-----------------|-------------|
| `SUBSET` | LAB-Bench subset(s), comma-separated, or `all` (default: `LitQA2`) |
| `--cache-dir PATH` | Cache directory (default: `~/.deep_research_cache`) |
| `--revision TEXT` | Fail unless the dataset's current revision is this one (asserts; the API serves only the current revision) |
| `--refresh` | Re-download even if a cached copy exists |

Benchmark data is cached rather than committed: LAB-Bench ships a contamination
canary, is CC-BY-SA-4.0 where this project is BSD-3-Clause, and is large. The
revision downloaded is recorded so a score can name the data behind it.

#### eval load

| Argument/Option | Description |
|-----------------|-------------|
| `SOURCE` | Source for the adapter: a file, a directory, or a dataset subset |
| `--adapter`, `-a TEXT` | Eval set format (default: `yaml`) |
| `--output`, `-o PATH` | Write the eval set as JSON instead of summarising it |
| `--limit INTEGER` | Show only the first N tasks in the summary (default: 10) |

#### eval run

Runs every task in an eval set against every arm, writing results into a
predictable directory tree.

| Argument/Option | Description |
|-----------------|-------------|
| `SOURCE` | Eval set source: a file, a directory, or a dataset subset name |
| `--adapter`, `-a TEXT` | Eval set format (default: `yaml`) |
| `--arm TEXT` | Arm as `provider`, `provider:model`, or `id=provider:model` (repeatable) |
| `--arms PATH` | YAML file defining arms, for arms that need provider params |
| `--output-dir`, `-o PATH` | Run directory (default: `runs/<timestamp>`) |
| `--limit INTEGER` | Run only the first N tasks |
| `--task-id TEXT` | Run only these task ids (repeatable) |
| `--concurrency`, `-j INTEGER` | Cells to run at a time (default: 4) |
| `--no-resume` | Re-run cells an earlier run already completed (does not bypass the response cache; pair with `--no-cache`) |
| `--no-cache` | Never replay a response from the client cache; call the provider for every cell |
| `--cache-dir TEXT` | Override the response cache directory (default: `~/.deep_research_cache`) |
| `--grade` | Also score multiple-choice answers with the provisional regex extractor |
| `--dry-run` | Show the matrix and one prompt without calling any provider |

A run materialises results and does not score them: every response lands on disk
beside the prompt that produced it, so grading can be decided and redone later
without re-running any provider. `--grade` opts into a provisional regex-based
multiple-choice grader, which is fine for a quick look but is not the intended
design — see [Evaluate Providers](../how-to/evaluate-providers.md).

Responses are cached by default, keyed on prompt, provider, model and
parameters, so a cell can be served from an earlier run rather than measured in
this one. The end-of-run summary separates cells measured now, replayed from the
cache, and resumed from a previous run in the same directory; `results.tsv`
carries `resumed` and `cached` columns. Use `--no-cache` when the number has to
describe calls made now, and `--no-resume --no-cache` when the run directory
already holds results.

Output layout:

```
<run_dir>/
  manifest.json        arms, dataset revision, every cell
  results.tsv          one row per cell
  scores.tsv           per-arm aggregates, for multiple-choice runs
  <task_id>/<arm_id>/
    prompt.md          exactly what the provider was sent
    output.md          exactly what it returned
    cell.json          the cell record
    answer.json        the graded answer, for multiple-choice tasks
```

Cells are written as they finish, so a run is resumable: point `--output-dir` at
an existing run and completed cells are skipped. Failed cells are always
retried. A provider failure fails its own cell and no others.

#### eval score

| Argument/Option | Description |
|-----------------|-------------|
| `REPORT` | Markdown file with the report to score |
| `--source TEXT` | Eval set source (required) |
| `--adapter`, `-a TEXT` | Eval set format (default: `yaml`) |
| `--task-id TEXT` | Task to score against; required when the set has more than one |
| `--provider TEXT` | Name of the provider that generated the report |
| `--no-fact` | Skip FACT (citation support) scoring |
| `--no-recall` | Skip claim recall scoring |
| `--no-race` | Skip RACE (report quality) scoring |
| `--no-intrinsic` | Skip intrinsic (LLM-free) scoring |
| `--output`, `-o PATH` | Output file for results (JSON) |
| `--llm-base-url TEXT` | Base URL for the LLM judge API |
| `--llm-api-key-env TEXT` | Env var for the LLM judge API key (default: `OPENAI_API_KEY`) |
| `--llm-model TEXT` | Model for the LLM judge (default: `gpt-4o-mini`) |

FACT, claim recall and RACE need an LLM judge; the intrinsic scores do not.

#### Examples

```bash
# See what benchmark formats are available
deep-research-client eval adapters

# Check your own questions parse before spending money on providers
deep-research-client eval load questions.yaml
deep-research-client eval load questions.tsv --adapter tsv

# Download and inspect a published benchmark
deep-research-client eval fetch LitQA2
deep-research-client eval load LitQA2 --adapter lab-bench

# Load curated Monarch ground truth
deep-research-client eval load /path/to/dismech/kb/disorders --adapter dismech

# Price a matrix run before committing to it
deep-research-client eval run LitQA2 --adapter lab-bench --arms arms.yaml --limit 20 --dry-run

# Run a benchmark across several arms
deep-research-client eval run LitQA2 --adapter lab-bench \\
  --arm edison=falcon --arm baseline=claude_code --limit 20

# Score a saved report
deep-research-client eval score report.md --source questions.yaml --task-id fgfr3_mech

# Intrinsic scores only: no LLM judge, no API spend
deep-research-client eval score report.md --source questions.yaml \
  --no-fact --no-recall --no-race

# A local OpenAI-compatible judge, which needs no API key
deep-research-client eval score report.md --source questions.yaml \
  --llm-base-url http://localhost:8000/v1 --llm-model my-local-model
```

`eval score` refuses to start when a judge-backed score is enabled and no API
key is set, rather than running the intrinsic scores and then failing at the
judge. Set `OPENAI_API_KEY`, point `--llm-api-key-env` at a variable that is
set, pass `--llm-base-url`, or turn the judge-backed scores off with the three
flags above.

Any `--llm-base-url` skips that check, not only a local one: the command cannot
tell a keyless endpoint from one that checks keys, so it sends a placeholder and
says so. A local server accepts it; a remote proxy that does check will answer
401 on every judge call.

### claims

Extract the claims a source makes, with provenance, without judging whether
they are true. See [Extract Claims](../how-to/extract-claims.md).

#### claims extract

```bash
deep-research-client claims extract SOURCE [OPTIONS]
```

| Argument/Option | Description |
|-----------------|-------------|
| `SOURCE` | A markdown report, or a YAML/JSON document |
| `--format TEXT` | `auto` (default), `markdown`, `dismech`, `gene-review` or `structured` |
| `--output`, `-o PATH` | Write the claim set here; `.yaml`/`.yml` writes YAML, anything else JSON. Without it, JSON goes to stdout |
| `--llm-backend TEXT` | `openai` (default): any OpenAI-compatible API. `claude-code`: the local `claude` CLI, with no API key |
| `--llm-model TEXT` | Model that decomposes prose into claims (default: `gpt-4o-mini`, or `sonnet` with `--llm-backend claude-code`) |
| `--llm-base-url TEXT` | Base URL of an OpenAI-compatible API, e.g. CBORG or a local server. `openai` backend only |
| `--llm-api-key-env TEXT` | Env var holding the API key (default: `OPENAI_API_KEY`). `openai` backend only |
| `--concurrency INT` | Model requests in flight at once (default: 4) |
| `--llm-max-tokens INT` | Reply budget per section (default: 4096). A reply cut off at it is an error |
| `--citations PATH` | A report's separate citations file, from `research --separate-citations`. Default: `<report>.citations.md` or `<report>.md.citations.md` beside the report, if present |

Markdown and generic YAML/JSON prose need a model; curated dismech and
ai-gene-review files do not, and run with no key. `--llm-base-url` without a
key sends a placeholder, as for `eval score`: a local server accepts it, and
an endpoint that checks keys answers 401. `--llm-backend claude-code` needs
`claude` on PATH and logged in; it cannot set temperature. See
[Extract claims](../how-to/extract-claims.md#through-claude-code-with-no-api-key).

```bash
# A deep research report, via CBORG
deep-research-client claims extract report.md -o report.claims.json \
  --llm-base-url https://api.cborg.lbl.gov --llm-api-key-env CBORG_API_KEY \
  --llm-model <a model your endpoint serves>

# A deep research report, via a logged-in Claude Code
deep-research-client claims extract report.md -o report.claims.json \
  --llm-backend claude-code --llm-model opus

# A curated dismech disease file: no model involved
deep-research-client claims extract Marfan_Syndrome.yaml -o marfan.claims.yaml
```

#### claims align

```bash
deep-research-client claims align CLAIMS_A [CLAIMS_B] [OPTIONS]
```

Align one claim set against another — or, with a single input, against itself —
and classify each pair on two axes: the `semantic_relation` (judged by a model)
and the `evidential_relation` (derived from each claim's `about` and `basis`). See
[Align Claims](../how-to/align-claims.md).

| Argument/Option | Description |
|-----------------|-------------|
| `CLAIMS_A` | A claim set from `claims extract` (the A side) |
| `CLAIMS_B` | A second claim set (the B side). Omit to align `CLAIMS_A` with itself (the within-report case); `--rubric` is then refused |
| `--output`, `-o PATH` | Write the alignment here; `.yaml`/`.yml` writes YAML, anything else JSON. Without it, JSON goes to stdout |
| `--rubric / --no-rubric` | Also compute report-level rubric metrics and print a summary to stderr (default: off) |
| `--rubric-output PATH` | Write the rubric summary here (`.json`/`.yaml`); implies `--rubric` |
| `--reference TEXT` | Which side the rubric judges the other against: `a` or `b` (default: `b`). Two inputs only — refused for a within-report alignment |
| `--llm-backend TEXT` | `openai` (default) or `claude-code`, as for `claims extract` |
| `--llm-model TEXT` | Model that classifies the semantic relation (default: `gpt-4o-mini`, or `sonnet` with `--llm-backend claude-code`) |
| `--llm-base-url TEXT` | Base URL of an OpenAI-compatible API. `openai` backend only |
| `--llm-api-key-env TEXT` | Env var holding the API key (default: `OPENAI_API_KEY`). `openai` backend only |
| `--concurrency INT` | Model requests in flight at once (default: 4) |
| `--llm-max-tokens INT` | Reply budget per pair (default: 1024). A reply cut off at it is an error |
| `--min-overlap FLOAT` | Lexical overlap (Jaccard) at or above which a pair is a candidate (default: 0.34) |

Candidate pairs are proposed without a model (shared grounded entities, shared
resolved citations, lexical overlap); the model classifies only those. The
optional embedding signal is a Python-API hook (`embedder=`), not a CLI flag.

```bash
# Align a report against a curated gold file, via a logged-in Claude Code
deep-research-client claims align report.claims.json gold.claims.json \
  --llm-backend claude-code --rubric --reference b -o alignment.json

# Align a report with itself: find internal redundancy and self-contradiction
deep-research-client claims align report.claims.json \
  --llm-backend claude-code -o report.self-align.json
```

#### claims ground

```bash
deep-research-client claims ground CLAIMS_FILE [OPTIONS]
```

Ground a claim set's entities to ontology CURIEs: each distinct entity label is
searched against the configured ontologies with OAK, and a model chooses the term
it denotes (or none). Fills `EntityMention.id`; does not change labels. An opt-in
step; needs the `terms` extra (`pip install "deep_research_client[terms]"`). See
[Ground Claims](../how-to/ground-claims.md).

| Argument/Option | Description |
|-----------------|-------------|
| `CLAIMS_FILE` | A claim set from `claims extract` |
| `--output`, `-o PATH` | Write the grounded set here (.json/.yaml); else JSON to stdout |
| `--ontology-config PATH` | An `oak_config.yaml` of ontologies to ground against. Exactly one of this or `--ontologies` |
| `--ontologies TEXT` | A built-in set instead of a config file. One of: `biomedical` (MONDO, HP, GO, CHEBI, CL, UBERON) |
| `--max-terms INT` | Ground only the this-many most frequent distinct labels (search is the slow step) |
| `--adapter TEXT` | Default OAK adapter for a config entry with no value (`ols:`, `sqlite:obo:`) |
| `--terms-cache PATH` | Directory where OAK caches labels between runs |
| `--offline` | Resolve only from the cache; never reach the network |
| `--llm-backend TEXT` | `openai` (default) or `claude-code`, as for the other claims commands |
| `--llm-model TEXT` | Model that chooses among candidates |
| `--llm-base-url TEXT` / `--llm-api-key-env TEXT` | OpenAI-compatible endpoint settings |
| `--concurrency INT` | Terms grounded in flight at once (default 4) |
| `--llm-max-tokens INT` | Reply budget per term |

```bash
# Ground against the built-in biomedical ontologies, via a logged-in Claude Code
deep-research-client claims ground report.claims.json --ontologies biomedical \
  --llm-backend claude-code -o report.grounded.json

# A custom ontology set from a config, grounding only the 200 most frequent terms
deep-research-client claims ground report.claims.json \
  --ontology-config oak_config.yaml --max-terms 200 --adapter sqlite:obo:
```

#### claims verify

```bash
deep-research-client claims verify CLAIMS_FILE [OPTIONS]
```

Flag the claims and pairs that need review, and optionally check their citations.
Triage (always on) raises a flag for a domain finding that cites nothing, a
citation resolving to no identifier, a point framed as settled consensus, and
contradictions (with `--alignment`); each is tagged with who can settle it — a
machine, an agent, or only a person. `--check-citations` resolves each cited
identifier to catch fabricated citations (needs the `validation` extra and the
network). See [Verify Claims](../how-to/verify-claims.md).

| Argument/Option | Description |
|-----------------|-------------|
| `CLAIMS_FILE` | A claim set from `claims extract` |
| `--output`, `-o PATH` | Write the verification report here (.json/.yaml); else JSON to stdout |
| `--alignment PATH` | An alignment of this set from `claims align`, for contradiction flags |
| `--check-citations` | Resolve each cited identifier against its source (needs the `validation` extra and network); off by default |
| `--email TEXT` | Contact address for the NCBI API when checking citations (raises the rate limit) |
| `--cache PATH` | Directory where resolved references are cached between runs |
| `--trust-cache` | Use references already in `--cache` (default: `~/.deep_research_cache/references`) exactly as they are on disk, never re-fetching or rewriting them; for a cache committed to version control |
| `--max-claims INT` | Check citations for at most this-many claims (triage still sees every claim) |
| `--concurrency INT` | Citation checks in flight at once (default 4) |

```bash
# Triage a report against its own self-alignment (no network, nothing to install)
deep-research-client claims verify report.claims.json \
  --alignment report.self-align.json -o report.verified.json

# Also resolve every cited identifier to catch fabricated citations
deep-research-client claims verify report.claims.json --check-citations
```

---

## Environment Variables

| Variable | Provider | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | OpenAI | OpenAI API key |
| `EDISON_API_KEY` | Edison | Edison Scientific API key |
| `ASTA_API_KEY` | Asta | Asta retrieval API key |
| `PERPLEXITY_API_KEY` | Perplexity | Perplexity AI API key |
| `CONSENSUS_API_KEY` | Consensus | Consensus API key |
| `ELICIT_API_KEY` | Elicit | Elicit API key (Pro plan or above) |
| `CBORG_API_KEY` | CBORG | CBORG proxy API key |

## Output Streams

Every command follows one rule for where its output goes:

| Stream | Carries | Examples |
|--------|---------|----------|
| stdout | What the command produces: whatever you would redirect to a file | Research markdown, `providers` listing, `providers --check` report, `models` listing, `transcript-stats --format json`, eval summaries |
| stderr | Messages about this run, prefixed `Error:` or `Warning:` | An unknown provider, a missing input file, an option the chosen provider ignores, the providers a fallback tried, unresolved references |
| stderr, with `-v` | Tracing: progress, what was chosen, where a file was written | `Using provider: mock`, `Result saved to: report.md` |

So `deep-research-client research "..." > report.md` leaves only the report in
`report.md`, and warnings stay on the terminal. A report is kept whole on
stdout even when it describes failures: the `providers --check` health report
lists broken providers on stdout, because that list is the answer you asked
for.

The line is drawn at whether there is a report to give. `providers --check
--provider falcon` without `EDISON_API_KEY` still reports on falcon, so its
`falcon: NOT CONFIGURED` line goes to stdout. `providers --check --provider
flacon` names no provider at all, so there is nothing to report on: the
`Error: Unknown provider` goes to stderr and a redirected file stays empty.

Library code (the client and providers) still logs through Python's `logging`,
which the CLI sends to stderr.

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Error (invalid options, API failure, etc.); nothing was produced |
| 2 | `--fail-on-unresolved` and validation found unresolved references or terms |
| 3 | Reference or term validation itself failed (e.g. a service was unreachable); the report was already written |
| 4 | The output was written, but the provider reported it could not answer the question; the file is marked `answer_status: unsuccessful`, was not cached, and was not validated even if `--validate-references` / `--validate-terms` were given |

## Shell Completion

Install shell completion:

```bash
# Bash
deep-research-client --install-completion bash

# Zsh
deep-research-client --install-completion zsh

# Fish
deep-research-client --install-completion fish
```
