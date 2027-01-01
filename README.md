# podcast-knowledge-rag

A local-first Python pipeline that turns existing podcast transcripts into strictly grounded study materials. It discovers feeds through OPML, stores episode state in SQLite, builds hybrid keyword/vector indexes, and generates summaries, host-specific framing, flashcards, and quizzes with mandatory transcript citations.

The pipeline does not transcribe audio, use external summaries, or fill gaps from model pretraining. Episodes without a supported existing transcript are logged and skipped.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- A Mistral API key and a Mistral model with JSON-mode support for generation

Runtime dependencies are pinned in `pyproject.toml` and `uv.lock`. The default embedder is deterministic and local; it needs no model download or external embedding service.

## Install

```bash
uv sync
```

For development and verification:

```bash
uv sync --extra dev
```

## Quickstart

Run each stage explicitly. Ingestion and generation make network requests only when the user invokes those commands.

```bash
uv run podcast-rag ingestion --opml feeds.opml --db podcast_rag.sqlite3
uv run podcast-rag indexing --db podcast_rag.sqlite3
```

### Offline discovery and HTML evidence (Phase 1)

Use the separate discovery command when direct feed access is unavailable. It reads only local files, constructs no HTTP or Mistral client, and writes a strict JSON report for every OPML feed (and for each discovered RSS episode):

```bash
uv run podcast-rag discovery \
  --opml feeds.opml \
  --evidence 'https://example.com/feed.xml=/tmp/feed.xml' \
  --evidence 'https://example.com/transcript.txt=/tmp/transcript.txt' \
  --output /tmp/discovery-report.json
```

`--evidence URL=FILE` is repeatable. Map an OPML feed URL to its downloaded RSS file, or to a saved HTML page when no RSS evidence is available; map episode and transcript URLs to their corresponding local files. URL query strings are supported, and no CSS, JavaScript, image, or other asset directory is needed. Missing evidence is reported as `unreachable` or `incomplete`; malformed, truncated, or wrong-type evidence is `blocked`. Each file is capped at 5 MB by default, with at most 128 mappings and 50 MB total evidence per run. The command returns 0 only when all reports are `found`, 1 for blocked/incomplete/unreachable reports or unmatched evidence, and 2 for command or file-input errors.

The HTML reader supports explicit `transcription-N` rows with timestamp spans and `data-chunk-index` text spans. Optional `data-speaker` labels, canonical/title/duration metadata, and explicit episode-GUID metadata are retained. It does not infer speakers from dialogue colons or turn a canonical URL into an RSS GUID. Ends are derived only from the next row or an explicit duration; duplicate timestamps are preserved and flagged. HTML evidence is currently **report-only**: it is not converted into an RSS `TranscriptRef`, written to the ledger, indexed, or marked generation-eligible. Offline reports also leave completeness `unverified` unless a future evidence contract proves it.

TXT ingestion accepts plain paragraphs and timed Transistor blocks such as `[Speaker] (M:SS - M:SS)`, including `H:MM:SS` ranges and untimed continuation paragraphs. Malformed timed input fails loudly.

### Source-limited evidence profile — ingestion, chunking, storage, and retrieval

The additive `source_limited` models and `podcast_rag.ingestion.source_limited` API accept synthetic or caller-supplied TXT evidence with missing RSS identity, timestamps, or speaker labels. They preserve source text and its SHA-256, derive `labelled`/`partial`/`unlabelled` speaker status from actual segment labels, and keep unknown timestamps as `null`. Local episode keys are explicit user-supplied keys, deterministic `local-…` keys for unverified identity, or deterministic `rss-…` keys only after matching RSS metadata; a canonical URL is never converted into a GUID.

Source-limited chunking is deterministic and never interpolates timestamps within long segments or infers speakers from dialogue colons. Unverified completeness permits only `coverage_status="selective"`; comprehensive coverage requires verified completeness.

`SourceLimitedStore` adds separate `source_limited_documents`, `source_limited_chunks`, and `source_limited_chunks_fts` tables with nullable timing, transactional replacement, deterministic-chunk verification, and current-hash joins. It does not alter or migrate the strict tables. `SourceLimitedHybridRetriever` provides the existing lexical/vector hybrid behavior through `SourceLimitedRetrievalQuery`, which always requires both `local_episode_key` and `source_sha256`; stale hashes and other local episodes return no chunks. Readonly connections can retrieve but cannot replace evidence. Source-limited generation and its explicit CLI remain a separate later slice. The existing `strict` models, validators, tables, and eligibility gates are unchanged, and there is no silent profile fallback.

Inspect ranked context before generation:

```bash
uv run podcast-rag retrieval \
  --db podcast_rag.sqlite3 \
  --feed-url https://example.com/feed.xml \
  --episode-guid episode-1 \
  --query "retrieval and citations"
```

Configure the required Mistral API credentials, then generate and verify. Generation is restricted to the fixed Mistral API endpoint; there is no local or generic OpenAI-compatible fallback.

```bash
export PODCAST_RAG_MODEL=mistral-large-latest
export PODCAST_RAG_API_KEY=your-mistral-api-key

uv run podcast-rag generation \
  --db podcast_rag.sqlite3 \
  --feed-url https://example.com/feed.xml \
  --episode-guid episode-1 \
  --output-dir exports

uv run podcast-rag verification \
  --db podcast_rag.sqlite3 \
  --guide exports/EPISODE.json
```

Every stage also runs independently:

```bash
uv run python -m podcast_rag.ingestion --help
uv run python -m podcast_rag.ingestion.discovery --help
uv run python -m podcast_rag.indexing --help
uv run python -m podcast_rag.retrieval --help
uv run python -m podcast_rag.generation --help
uv run python -m podcast_rag.verification --help
uv run python -m podcast_rag.verification.golden_sets --help
```

Generation writes four deterministic files per episode:

- Structured JSON validated by strict Pydantic models.
- A Markdown summary, concept guide, host-framing guide, and quiz.
- Obsidian-compatible flashcard Markdown.
- Anki-compatible TSV flashcards, including cloze cards.

## Control-point candidates

Extract eight candidate facts, two host analogies or mental models, and one fixed unsupported topic from an indexed episode. Mistral returns only evidence selectors containing `chunk_id` and an exact `quote`; a deterministic assembler injects chunk timestamps, inline citations, episode metadata, and the transcript hash. Schema v3 groups facts as exactly 3 begin, 3 middle, and 2 end; each chunk is labeled with `ORDINAL` and `REGION`, and every citation must match its fact group. RSS `<podcast:person role="Host">` metadata supplies exactly two host names; full names must map unambiguously to transcript speaker labels. Every final candidate must contain only its exact supporting quote and citations, with no added prose, and pass chunk, timestamp, speaker, metadata, and transcript-hash validation.

```bash
uv run podcast-rag-control-points \
  --db podcast_rag.sqlite3 \
  --feed-url https://example.com/feed.xml \
  --episode-guid episode-1 \
  --rss-file feed.xml \
  --unsupported-topic "Definitive results not covered by this episode" \
  --output-dir control-point-plan \
  --offline-plan
```

Offline planning constructs no Mistral client and makes no paid request. A subsequent run with `--yes` makes exactly one paid call without retry and writes `control-points.json` only after validation. Candidates are labeled `mistral_candidate_not_independent_ground_truth`; they are not independent evaluation labels.

Schema v3 declares `analogy_host_policy`. The default `all_rss_hosts` requires both RSS hosts to be covered. The explicit `--analogy-host-policy any_rss_hosts` opt-in allows two framings from the same known RSS host, while preserving host/speaker checks and requiring distinct chunk IDs and normalized quotes. The deterministic assembler injects the policy; Mistral cannot supply it. Mechanical distinctness does not prove that two passages are independent analogies rather than extensions, so human semantic review remains mandatory before golden-set export. Schema-2 artifacts are not silently migrated.

### Human-reviewed golden sets

`podcast-rag-golden-set` (or `podcast-rag golden-set`) deterministically projects an approved schema-2 candidate artifact and its human review register into a separate schema-1 golden set. It rebuilds and validates the transcript chunks, validates every original citation before projection, verifies the approved replacement and input SHA-256 hashes, and reuses the schema-3 control-point grounding validator. It constructs no HTTP or Mistral client and makes no paid call.

```bash
uv run podcast-rag-golden-set \
  --source-artifact /path/control-points.json \
  --review-register /path/human-review.json \
  --transcript /path/transcript.txt \
  --transcript-url https://example.com/transcript.txt \
  --transcript-source podcast_ns \
  --host "Example Host" \
  --source-sha256 SOURCE_SHA256 \
  --review-sha256 REVIEW_SHA256 \
  --output /path/new-golden-set.json
```

Repeat `--host` for each approved RSS host. Optional chunk and context settings default to `1200`, `200`, and `120000` characters respectively. The command refuses to overwrite an existing output and returns status 2 without exporting on any validation failure. The original schema-2 artifact remains immutable; there is no silent migration or in-place replacement.

Golden-set provenance is explicitly `human_reviewed_selective_not_comprehensive`: the output is selective, is not a comprehensive episode summary, and does not establish real-world scientific truth. Human review must establish semantic independence of analogies; distinct chunks and quotes alone are insufficient. Real review registers, transcripts, and exported artifacts are not repository fixtures and must not be committed without separate permission.

## Local Mistral smoke test

Run this command yourself on your laptop from the repository root after checking out PR #1 and running `uv sync --extra dev`. The agent sandbox cannot see your laptop's environment. The output directory must be empty. The command makes exactly one paid API call with `--max-attempts 1`; larger `--segments` values increase token usage and cost. Check your Mistral Console for exact usage and billing.

Bash on Linux or macOS:

```bash
read -rsp "Mistral API key: " PODCAST_RAG_API_KEY; echo
export PODCAST_RAG_API_KEY
export PODCAST_RAG_MODEL=mistral-5-flash
uv run podcast-rag-mistral-smoke \
  --output-dir ./mistral-smoke-output \
  --segments 24 \
  --yes
unset PODCAST_RAG_API_KEY
```

PowerShell:

```powershell
$env:PODCAST_RAG_MODEL = "mistral-5-flash"
$secureKey = Read-Host "Mistral API key" -AsSecureString
$env:PODCAST_RAG_API_KEY = [Net.NetworkCredential]::new('', $secureKey).Password
uv run podcast-rag-mistral-smoke --output-dir ./mistral-smoke-output --segments 24 --yes
Remove-Item Env:PODCAST_RAG_API_KEY
```

The key lasts only for the current terminal session. Do not put it in the repository, an `.env` file, the PR, logs, or chat. The command prints only the model, fixture counts, output paths, and verification results, and redacts the key from error messages. Tests use a fake client and never make a live API call.

## Offline long-context evaluation

Run the deterministic 120-segment evaluation without credentials, a Mistral client, or network access:

```bash
uv run podcast-rag-evaluate \
  --segments 120 \
  --output-dir ./evaluation-120
```

The command writes `evaluation-report.json` with baseline and full-context chunk coverage, coverage per region, expected/covered/missing fact IDs, prompt size, estimated tokens, and cost scenarios. Token estimates use four characters per token and are not a substitute for actual API usage. Cost rates default to Mistral 5 Flash list prices and can be changed with `--input-cost-per-million` and `--output-cost-per-million`.

The default evaluation budget is 120,000 prompt characters, 16,000 output tokens, a 300-second timeout, and one attempt. If the complete prompt exceeds the character budget, the command still writes the report, prints `CONTEXT_BUDGET_EXCEEDED`, and exits with status 2 before constructing a client.

Add `--full-context` to the generation or smoke CLI to use every current chunk in source order when the complete prompt fits `PODCAST_RAG_MAX_CONTEXT_CHARS`. The smoke CLI also accepts `--fixture evaluation` for the long deterministic fixture. Overflow fails before client construction; over-budget episodes are not silently truncated. Evaluation smoke prompts include the fixture's expected abstention topic as a separate untrusted-data block and validate its exact presence in the output.

### Offline generated-guide evaluation

Add `--guide` to evaluate an existing generated JSON guide against the same deterministic fixture, again without credentials, a Mistral client, or network access:

```bash
uv run podcast-rag-evaluate \
  --segments 120 \
  --output-dir ./evaluation-120-guide \
  --guide ./mistral-full-context-120-fixed/evaluation-episode-68b43e3739.json
```

The updated `evaluation-report.json` adds `validation_status`, generated fact coverage overall and per region, expected abstention coverage, quiz/flashcard type counts, citation counts, bounded validation errors, and `mean_concept_quote_token_overlap`. The last metric is a lexical similarity signal between concept explanations and their supporting quotes, not a semantic quality score. Fact matching treats one sentence-final period before an inline citation as optional; all other text and citation requirements remain exact. Invalid guides produce exit status 2 while still writing the report. `--guide` cannot be combined with `--map-reduce`; actual API usage remains `null` unless separately supplied by a future usage-reporting integration.

### Offline map-reduce planning

Add `--map-reduce` to the evaluation command to plan contiguous batches without constructing a client or making network requests:

```bash
uv run podcast-rag-evaluate \
  --segments 120 \
  --output-dir ./map-reduce-120 \
  --map-reduce \
  --max-context-chars 20000 \
  --max-calls 8 \
  --max-total-cost 1.0
```

This writes `map-reduce-plan.json` with batch manifests, assigned and missing chunk IDs, prompt sizes, call counts, and cost estimates. The synthetic planning path chunks directly and creates no SQLite index or embeddings. `--max-calls` and `--max-total-cost` stop an executable plan before any client exists. The offline module also provides deterministic batch-guide merging and union citation validation. Paid batch orchestration and LLM-based reduce are not implemented; no batch generation starts from this planning command.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PODCAST_RAG_DB` | `podcast_rag.sqlite3` | SQLite ledger and index path |
| `PODCAST_RAG_OUTPUT` | `exports` | Generated-file directory |
| `PODCAST_RAG_API_KEY` | required for generation | Mistral bearer token; hidden from settings repr |
| `PODCAST_RAG_MODEL` | required for generation | Mistral model name with JSON-mode support |
| `PODCAST_RAG_TIMEOUT` | `30` | HTTP timeout in seconds |
| `PODCAST_RAG_MAX_RESPONSE_BYTES` | `20971520` | Maximum HTTP response size |
| `PODCAST_RAG_MAX_CONTEXT_CHARS` | `120000` | Total prompt character budget for `--full-context` |
| `PODCAST_RAG_MAX_OUTPUT_TOKENS` | `16000` | `max_tokens` sent to Mistral, including reasoning |
| `PODCAST_RAG_HTTP_ATTEMPTS` | `3` | Maximum ingestion HTTP attempts |
| `PODCAST_RAG_GENERATION_ATTEMPTS` | `2` | Maximum schema/grounding attempts |
| `PODCAST_RAG_CHUNK_CHARS` | `1200` | Maximum chunk characters |
| `PODCAST_RAG_CHUNK_OVERLAP` | `200` | Overlap for long speaker turns |
| `PODCAST_RAG_TOP_K` | `8` | Results per retrieval query, from 1 to 50 |
| `PODCAST_RAG_EMBEDDING_DIMS` | `256` | Local vector dimensions |
| `PODCAST_RAG_VECTOR_WEIGHT` | `0.5` | Vector weight; keyword weight is `1 - value` |

The generation endpoint is fixed to `https://api.mistral.ai/v1/chat/completions`; `PODCAST_RAG_API_BASE` is not used. Missing model or API-key configuration fails before any network request. Offline stages do not require Mistral credentials.

Use the same embedding dimensions for indexing, retrieval, and generation. Retrieval and verification open SQLite in read-only/query-only mode and do not create a missing database.

## Grounding contract

Every factual claim, concept explanation, host framing, flashcard answer, and quiz answer key must end with an inline citation:

```text
[chunk_id | HH:MM:SS]
```

The deterministic post-generation gate checks:

- Strict Pydantic schema and cross-field consistency.
- Episode identity, feed, title, and current transcript SHA-256.
- Chunk membership in the retrieved context for that episode/version.
- Citation timestamp ranges and inline-tag/metadata agreement.
- Exact supporting quotes within the cited chunk.
- Host names in host-specific framing.
- Concept relationships supported by the retrieved context, or an explicit abstention.
- Nonempty grounded content or an explicit abstention.
- For content-bearing final guides, at least 3 multiple-choice and 3 short-answer quiz items; abstention-only output remains allowed.
- Exact expected abstention topics when the evaluation fixture supplies them.
- Inline citation tags as the final characters of each cited field, without trailing punctuation or prose.
- Cloze flashcards require a `{{c1::...}}` marker in `front`, not in `back`; the prompt and JSON schema describe the same format.

Invalid output receives targeted validation feedback for a bounded retry. Exhausted retries fail loudly and no study files are exported. Unsupported topics use `[NOT IN TRANSCRIPT]`; contradictory host or guest positions remain separately cited. Final map-reduce merges enforce the same quiz composition, while partial batches do not.

## Security and efficiency controls

- Untrusted XML is parsed with `defusedxml`; DOCTYPE and ENTITY declarations are rejected.
- HTTP(S) schemes are allowlisted, URL credentials are rejected, responses are size-bounded, and redirects are limited.
- Generation is restricted to `api.mistral.ai` over HTTPS on port 443, including redirects; other hosts and insecure HTTP are rejected.
- Full-context overflow, map-reduce call/cost limits, and output-token limits fail before generation or export; offline evaluation and planning construct no API client.
- Transcript and model text is marked as untrusted data, never as system instructions.
- SQL values and FTS queries are parameterized or tokenized; no shell, eval, pickle, or YAML deserialization is used.
- Export filenames are sanitized and writes use temporary-file replacement.
- Retrieval and verification are read-only. Indexing and export occur only through explicit commands.
- Database inserts are batched, and citation validation caches normalized chunk text.

## Verification

```bash
uv run --extra dev pytest
uv run --extra dev ruff check src tests
uv run --extra dev ruff format --check src tests
uv run --extra dev mypy
uv export --locked --no-dev --no-editable --no-emit-project --no-hashes \
  --format requirements-txt --output-file /tmp/podcast-rag-requirements.txt
uvx --from pip-audit==2.10.1 pip-audit --requirement /tmp/podcast-rag-requirements.txt
```

## CI

`.github/workflows/ci.yml` runs on every push and on pull requests targeting `main`. It uses read-only repository permissions, commit-SHA-pinned actions, setup-uv checksum verification, and locked dependencies. The workflow runs `pytest`, Ruff lint and formatting, strict mypy, and the package build. No Mistral credentials are required; tests use fake transports and loopback-only servers.

Tests cover OPML/RSS/transcript parsing, offline discovery reports and HTML evidence extraction, malformed and active XML/HTML, truncation and wrong-type evidence, HTTP failures and redirects, mandatory Mistral configuration and endpoint restrictions, idempotency, transcript-version replacement, chunking, hybrid retrieval, full-context budgets and overflow preflight, offline context and generated-guide evaluation reports, recall composition and expected abstentions, map-reduce planning and deterministic merging, union citation validation, read-only behavior, schema violations, fabricated citations, prompt injection, exports, and a complete loopback pipeline.

## Current limits

- Only existing SRT, VTT, JSON, and TXT transcripts are ingested into the ledger; Phase 1 HTML evidence is report-only. Audio transcription is intentionally out of scope.
- The default local hashing vectors are deterministic lexical features, not semantic neural embeddings. The `Embedder` protocol allows a replacement without changing storage or retrieval interfaces.
- Topic retrieval is bounded by `top_k`. Full-context mode includes every current chunk only when the complete prompt fits `PODCAST_RAG_MAX_CONTEXT_CHARS`; otherwise it fails before client construction.
- Offline map-reduce planning and deterministic merging are available. Paid batch orchestration and LLM-based reduce are not implemented; over-budget generation still stops unless a separate run is explicitly approved. Unsupported context must produce abstentions rather than outside knowledge or silent truncation.
