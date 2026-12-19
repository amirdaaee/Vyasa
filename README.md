# Vyasa

Vyasa periodically summarizes GitLab repositories with an LLM and publishes one
knowledge base entry per repository to OpenViking. Each entry is written so that an
engineer or an AI agent can understand a repository and integrate with it without
opening the code.

## Architecture

```
GitLab API ──► discovery ──► per-repo pipeline ──► OpenViking (resources)
                 │               │   ▲
                 │               │   └── LLM (OpenAI-compatible chat API)
                 │               ▼
                 │          SQLite state (<data_dir>/vyasa.db)
                 ▼
            git clone (sparse, shallow, blob size limit)
```

```
src/vyasa/
├── cli.py, config.py, models.py, errors.py, log.py   # entry point, settings, shared types
├── pipeline.py        # per-repo decision logic (skip, incremental, full, error handling)
├── scheduler.py       # cycles with bounded concurrency, removed-repo cleanup, heartbeat, shutdown
├── health.py          # heartbeat file used by the Docker healthcheck
├── state.py           # local SQLite bookkeeping (<data_dir>/vyasa.db)
├── repos/             # git and GitLab
│   ├── gitlab.py      # discovery (groups, explicit paths, exclusions), heads, compares, languages
│   ├── ops.py         # clone_repo, run_git, remove_tree: exact-commit sparse checkout
│   └── ignore.py      # IgnoreMatcher: ignore rules for sparse checkout and walking
├── llm/               # LLM client and prompts
│   ├── client.py      # LLMClient (OpenAI-compatible chat API, retries, reasoning options)
│   ├── skill.py       # skill loading and hashing
│   ├── prompts.py     # full and update message assembly
│   └── default_skill/ # bundled SKILL.md and UPDATE.md (package data)
├── memory/            # upstream memory backends
│   └── openviking.py  # uploads section files as a zip and polls the import task
└── processor/         # text and content manipulation
    ├── sections.py    # parse, merge and render the eight output sections
    └── digest/        # token-budgeted repository digest (tree, tiered selection, outlines)
```

## Content strategy

Each repository is summarized into eight markdown sections, one file each:

| File | Covers |
| --- | --- |
| `overview.md` | Purpose, domain, tech stack, status, owners, links |
| `architecture.md` | Modules, layers, entry points, request and data flow |
| `interfaces.md` | HTTP, gRPC, GraphQL, events, queues, CLI, public SDK |
| `data-model.md` | Entities, tables, storage, migrations |
| `configuration.md` | Environment variables, config keys, feature flags, secret names (never values) |
| `operations.md` | Build, test, run, deploy, CI/CD, infrastructure, health and logging |
| `dependencies.md` | Internal services, message topics, shared databases, SaaS, key libraries |
| `conventions.md` | Code conventions, gotchas, known issues, glossary |

The digest sent to the LLM is ordered by tier (docs, manifests, deploy, contracts,
entry points, source, tests, other). Files are included in full when they fit the input
token budget, reduced to tree-sitter outlines (signatures only) when they do not, and
truncated or listed only as a last resort. The digest header and "Not included" section
state what was left out, so the model does not infer that missing files do not exist.

## Incremental mode

On each cycle Vyasa compares the default branch head with the commit it last published.

- Same head, same skill and model: the repo is skipped.
- New head: Vyasa asks GitLab for the diff between the two commits, builds a change
  digest (changed files, diff, current content of key changed files) and asks the LLM for
  only the sections whose facts changed. The LLM may answer `NO_CHANGES`.
- Only ignored files changed: no LLM call, the stored head is advanced.

A full re-summary is used instead when any of these hold: no previous summary, the skill
or model changed, `incremental.enabled` is false, `full_refresh_every` incremental runs
have happened, the last full run is older than `full_refresh_max_age_days`, the compare
failed or was truncated, the diff exceeds `max_diff_tokens`, or more than
`max_changed_files_ratio` of the files changed.

A failed run keeps the previously published head, marks the repo `error` in state, and is
retried on the next cycle.

## OpenViking layout

Each repository is imported as a directory under `openviking.prefix`, mirroring the GitLab
path. For `my-org/platform/billing-api` with the default prefix:

```
viking://resources/repos/my-org/platform/billing-api/
    overview.md
    architecture.md
    ...
    conventions.md
```

Every import carries tags: `source=gitlab`, `repo=<path>`, `group=<group path>`,
`project_id=<id>`, `sha=<12-char commit>` and `lang=<dominant language>`. Tag values are
sanitized to letters, digits, `.`, `_`, `/` and `-`.

With `openviking.delete_removed: true`, entries of repos that are no longer discovered
(deleted, archived, excluded or out of scope) are removed. Removal only runs after a
discovery in which every source succeeded, so a GitLab outage never deletes entries.

## Configuration

Copy `config.example.yaml` to `config.yaml`. Secrets are never stored in the file: each
section names an environment variable that holds the secret. Any setting can be overridden
with an environment variable using the `VYASA_` prefix and `__` between nested keys, for
example `VYASA_LLM__MODEL=openai/gpt-4o`. Unknown keys are rejected.

| Key | Default | Purpose |
| --- | --- | --- |
| `gitlab.url` | `https://gitlab.com` | GitLab base URL |
| `gitlab.token_env` | `GITLAB_TOKEN` | Env var with the token (`read_api`, `read_repository`) |
| `gitlab.groups` | `[]` | Groups to walk recursively |
| `gitlab.repos` | `[]` | Explicit `path_with_namespace` entries |
| `gitlab.exclude_repos` | `[]` | fnmatch globs on `path_with_namespace` |
| `gitlab.skip_archived` / `skip_forks` / `skip_empty` | `true` | Discovery filters |
| `gitlab.request_timeout` | `30.0` | Seconds per GitLab request |
| `gitlab.clone_depth` | `1` | Shallow clone depth |
| `gitlab.max_blob_size` | `1m` | Blobs larger than this are not downloaded |
| `ignore.patterns` | built-in list | Replaces the default ignore list |
| `ignore.extra_patterns` | `[]` | Appended to the defaults |
| `digest.input_token_budget` | `60000` | Token budget for the digest |
| `digest.max_file_bytes` | `200000` | Files larger than this are never read |
| `digest.max_lines_per_file` | `400` | Line cap for truncated files |
| `digest.outline_mode` | `treesitter` | `treesitter` or `none` (paths only) |
| `digest.tree_max_depth` | `6` | Directory tree depth |
| `digest.tree_max_entries_per_dir` | `30` | Tree entries per directory before eliding |
| `digest.include_tests` | `false` | Include test file contents |
| `llm.base_url` | `https://openrouter.ai/api/v1` | OpenAI-compatible endpoint |
| `llm.api_key_env` | `LLM_API_KEY` | Env var with the API key |
| `llm.model` | `anthropic/claude-sonnet-4.5` | Model identifier |
| `llm.reasoning_effort` | `low` | `default` omits the field; `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` set it |
| `llm.reasoning_max_tokens` | `null` | Reasoning token budget (openrouter style); overrides effort, must be below `max_output_tokens` |
| `llm.reasoning_exclude` | `true` | Hide reasoning text from the response (openrouter style; still billed) |
| `llm.mode` | `sync` | `sync` runs one request per repo; `batch` uses the OpenRouter Batch API (see below) |
| `llm.batch.min_requests` | `5` | Fewer pending repos than this run synchronously |
| `llm.batch.poll_interval` | `5m` | How often submitted batches are checked for results |
| `llm.batch.max_wait` | `26h` | Batches still running after this are cancelled (or deleted) and fall back |
| `llm.batch.fallback` | `sync` | `sync` or `next_cycle` for repos whose batch request failed or expired |
| `llm.batch.max_batch_bytes` | `150MB` | Batch size before splitting (hard limit 200MB) |
| `llm.batch.provider_only` | `[]` | Restrict batch routing to these upstream providers |
| `llm.reasoning_style` | `openrouter` | `openrouter` or `openai` request shape |
| `llm.max_output_tokens` | `8000` | Output token cap |
| `llm.temperature` | `0.2` | `null` omits the parameter |
| `llm.request_timeout` | `600.0` | Seconds per LLM request |
| `llm.max_retries` | `4` | Retries on rate limits and server errors |
| `llm.extra_headers` / `extra_body` | `{}` | Passed through to the request |
| `skill.path` | `null` | Custom skill directory (see below); `null` uses the bundled skill |
| `openviking.url` | `http://openviking:1933` | OpenViking server |
| `openviking.api_key_env` | `OPENVIKING_API_KEY` | Env var with the key; empty means no auth |
| `openviking.prefix` | `viking://resources/repos` | Root URI for repository entries |
| `openviking.processing_mode` | `semantic` | `semantic` or `vector` |
| `openviking.delete_removed` | `false` | Remove entries of repos no longer discovered |
| `openviking.request_timeout` / `task_timeout` | `120.0` / `1800.0` | Seconds |
| `incremental.enabled` | `true` | Allow incremental updates |
| `incremental.max_changed_files_ratio` | `0.3` | Above this share of changed files, re-summarize fully |
| `incremental.max_diff_tokens` | `30000` | Larger diffs trigger a full refresh |
| `incremental.full_refresh_every` | `10` | Full refresh after this many incremental runs |
| `incremental.full_refresh_max_age_days` | `30` | Full refresh when the last full run is older |
| `incremental.feed_previous_on_full` | `false` | Include the previous summary in full runs |
| `schedule.interval` | `6h` | Time between cycle starts (`90s`, `30m`, `6h`, `1d`, or seconds) |
| `schedule.concurrency` | `4` | Repos processed in parallel |
| `schedule.run_on_start` | `true` | Run a cycle immediately at startup |
| `state.data_dir` | `/data` | SQLite database and work directory |
| `logging.level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `logging.json` | `true` | JSON lines, or console output when false |

## Reasoning and output budget

Reasoning models spend part of `llm.max_output_tokens` on hidden reasoning before writing
the answer. Effort sets that share: `high` about 80%, `medium` about 50%, `low` about 20%
of the limit. Reasoning tokens are billed at output rates.

- If reasoning uses the whole budget, the reply is cut off with no visible content. Vyasa
  logs `completion_tokens`, `reasoning_tokens` and visible tokens, then fails the repo with
  an error that names the fix: raise `llm.max_output_tokens`, or lower
  `llm.reasoning_effort` or `llm.reasoning_max_tokens`.
- `llm.reasoning_max_tokens` caps reasoning directly (Anthropic, Gemini and some Qwen
  models). When set, it replaces `reasoning_effort` and must be lower than
  `max_output_tokens`. It requires `reasoning_style: openrouter`.
- `reasoning_effort: none` is rejected by models that always reason (mandatory reasoning).
  Check a model's `reasoning.mandatory` flag on `GET /api/v1/models` before using it.
- `reasoning_exclude: true` (openrouter style) keeps reasoning text out of the response.
  It does not reduce cost.
- `reasoning_effort: default` sends no reasoning field, so the model's own default applies.

Changing any of these values changes the model fingerprint and triggers a full re-summary.

## Batch mode (OpenRouter Batch API)

`llm.mode: batch` sends the repo summaries of one cycle as a single OpenRouter batch
instead of one request each.

- **When to use:** many repos and no need for same-hour results. Set it on a schedule
  where a summary arriving hours later is fine.
- **Cost:** batch requests are billed at about 50% of the standard price. The actual
  charge for each batch is logged as `batch_collected` with `cost_usd`.
- **Latency:** results arrive when the provider finishes, typically within hours and at
  most 24 hours. A repo summary can therefore appear one or more cycles later than in sync
  mode. `llm.batch.max_wait` (26h by default) cancels a stuck batch.
- **Privacy:** OpenRouter keeps batch inputs and results for 30 days. Batch requests
  cannot use zero data retention (ZDR). Do not use batch mode for private code unless that
  retention is acceptable.
- **Models:** only models with batch pricing and support work. Check the model page on
  openrouter.ai for batch rates. Batch mode needs `llm.reasoning_style: openrouter`.
- **Flow:** each cycle prepares every changed repo (clone and digest), skips repos with a
  batch still pending, and submits the rest. Fewer than `min_requests` repos run
  synchronously. A separate poll loop checks pending batches every `poll_interval`,
  finalizes each result that still matches the repo state, model and skill, and falls back
  per `llm.batch.fallback` when a request failed or the batch expired. Pending jobs live in
  `vyasa.db`, so a restart does not lose them. `vyasa status` lists them.
- **Limits:** batches are split above `llm.batch.max_batch_bytes`, and again if OpenRouter
  rejects a batch as too large. When the account lacks credit (HTTP 402), no batch is
  created and no sync fallback runs. The error is logged once per cycle, the repos are
  counted as errors, and they are retried on the next cycle.
- **Removed repos:** when discovery completes, pending jobs for repos that are no longer
  discovered (deleted, archived, or filtered out) are dropped. Their late results are
  never published.
- **Timeouts:** a batch still running after `llm.batch.max_wait` is cancelled. Providers
  that do not support cancel keep running and may still be billed. Vyasa deletes the batch
  and ignores its results in that case, and logs `batch_may_still_bill`.

## Custom skill

The skill is two markdown files that define the instructions for the LLM:

- `SKILL.md`: the full-ingest prompt. Its body is sent as the system prompt for full runs.
- `UPDATE.md`: the incremental prompt. Optional; when missing, the bundled one is used.

Each file may start with YAML frontmatter (`name`, `description`). Use the placeholder
`{{sections}}` where the section contract should appear; if it is absent, the contract is
appended. Output must be markdown with exactly the eight `## ` headings listed above.

To use a custom skill, copy the bundled files from `src/vyasa/llm/default_skill/`, edit them,
mount the directory, and set `skill.path`:

```yaml
# docker-compose.yml
services:
  vyasa:
    volumes:
      - ./skill:/config/skill:ro
```

```yaml
# config.yaml
skill:
  path: /config/skill
```

Changing either file changes the skill hash, which triggers a full re-summary of every
repository on the next cycle. Preview the effective prompt with `vyasa render-skill`.

## Running with Docker Compose

```sh
cp .env.example .env          # fill in GITLAB_TOKEN, LLM_API_KEY, OPENVIKING_API_KEY
cp config.example.yaml config.yaml
docker compose up -d --build
docker compose logs -f vyasa
```

The compose file mounts `config.yaml` read-only at `/config/config.yaml`, keeps state in
the `vyasa-data` volume at `/data`, and restarts the service unless stopped. An optional
OpenViking service is commented out in `docker-compose.yml`.

Check the setup before a long run:

```sh
docker compose run --rm vyasa check
docker compose run --rm vyasa run --once
```

## CLI

```
vyasa [--config PATH] [COMMAND]

run [--once]          run the scheduler (default); --once runs one cycle and exits
status                recent runs, tracked repos, errors and LLM cost
check                 validate config, skill, secrets, GitLab and OpenViking
refresh (--all | REPO...)
                      full refresh on the next cycle, even if HEAD is unchanged;
                      REPO is a repo path, a group path (all repos below it) or a
                      project id; works while the service is running
healthcheck [--max-age SECONDS]
                      exit 0 when the heartbeat is fresh (default max age 300)
render-skill [--mode full|update]
                      print the effective system prompt
```

The config file is chosen in this order: `--config`, then `VYASA_CONFIG`, then
`/config/config.yaml`. An explicitly named file that does not exist is an error; the
default path is optional, and defaults apply when it is absent.

Exit codes: `0` success, `1` failure (for `run --once`, any repo errored), `2` configuration
error.

The image runs as the non-root user `vyasa` (uid 10001). Its health check runs
`vyasa healthcheck`, which reads `<data_dir>/heartbeat`, touched once a minute while the
service is alive.

## State volume

`/data` holds:

- `vyasa.db`: SQLite database with one row per repository (last published head, sections,
  status, last error, OpenViking URI, token and cost totals) and one row per run.
- `work/`: temporary clones, removed after each repository.
- `heartbeat`: liveness marker used by the health check.

Back up `vyasa.db` to keep incremental state across host migrations. Deleting it forces a
full re-summary of every repository on the next run.

## Cost tips

- Keep `incremental.enabled: true`; most cycles only pay for changed repositories.
- Lower `digest.input_token_budget` for large monorepos, or add generated and vendored paths
  to `ignore.extra_patterns`.
- Use a cheaper `llm.model` for the first pass and keep `reasoning_effort: low` or `minimal`.
- Leave `incremental.feed_previous_on_full` false to avoid re-sending summaries on full runs.
- Watch `vyasa status`, which reports tokens and cost per run and in total.

## Development

```sh
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
