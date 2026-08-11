# Agent SDK Comparisons

`agentbench` is a reproducible, test-first coding-agent runner and benchmark for LangGraph,
Google ADK, PydanticAI, OpenAI Agents SDK, and Claude Agent SDK. OpenLIT is used as the shared
OpenTelemetry backend rather than treated as an agent runtime.

## What it measures

Every controlled run receives the same GitHub issue, base commit, prompt policy, model profile,
budgets, test commands, and stdio MCP workspace tools. The runner records correctness, generated
test validity, hidden-test results, tokens, cost, turns, tool and command calls, latency, patch size,
failures, and termination reasons. Native runs are deliberately reported as a separate track.

## Setup

```bash
uv sync --group dev --extra langgraph
uv run agentbench doctor
```

Install another SDK with its matching extra (`google-adk`, `pydantic-ai`, `openai-agents`, or
`claude-agent`), or use `--extra all-sdks`. Copy `.env.example` to `.env` and
`configs/models.example.yaml` to `configs/models.yaml`, then add your credentials. Every CLI
command automatically loads `.env` from the current directory; already-exported environment
variables take precedence. Both local files are ignored by Git.

Model profiles can price normal input, output, cache reads, and cache writes independently:

```yaml
input_cost_per_million: 0.25
output_cost_per_million: 2.0
cache_read_cost_per_million: 0.025
cache_write_cost_per_million: 0.25
```

`input_tokens` is normalized as the total input count, including cache reads and writes. The cost
calculator removes the cache buckets from normal input before applying their own rates, avoiding
double charging. If either cache rate is omitted, it conservatively falls back to the normal input
rate. Provider-reported total cost takes precedence when an SDK supplies it.

## Run one issue

Docker is the default executor. Target dependencies can use the network during setup, while agent
commands run without network access. Repositories containing `go.mod` use a Go image and
`go test ./...`; repositories containing `pyproject.toml` use the uv Python image and pytest.

```bash
uv run agentbench run \
  --repo https://github.com/owner/repository \
  --issue 123 \
  --sdk langgraph \
  --models configs/models.yaml \
  --model controlled \
  --base-sha COMMIT
```

`run` streams phase transitions, command status, MCP tool calls, failures, and usage updates while
the agent is working. Use `--no-stream` for quiet or CI execution. Model text is not streamed so
SDKs remain comparable and terminal output does not become part of benchmark artifacts.

Local execution is available only with both `--executor local --unsafe-local`. It executes
repository-controlled code on the host and should only be used with repositories you trust.
Override detection with `--docker-image`, repeatable `--setup-command`, and repeatable
`--test-command` options.

Failed runs print their stopping phase, command, exit code, and output. The same information is
available later with `agentbench report --run-dir .agentbench/runs/RUN_ID`; complete command output
is stored in the named JSON artifact.

### Controlled workspace tools

Every controlled SDK receives the same MCP tools and schemas. File discovery is bounded and
paginated: `list_files` reports `truncated` and `next_offset`, respects `.gitignore` when ripgrep or
Git is available, and can include ignored files explicitly. `read_file` returns numbered UTF-8 text,
a content SHA-256, byte and line limits, and `next_start_line`; it rejects binary files and clips
exceptionally long lines.

Writes are deterministic and conflict-aware:

- `write_file` creates files by default. Overwriting requires `overwrite=true` and the current
  SHA-256 returned by `read_file`.
- `edit_file` performs an exact, unique text replacement. It never uses regex or fuzzy matching;
  repeated matches require `replace_all=true`, and callers may provide an expected SHA-256.
- `apply_patch` preflights a Git-style patch before applying it and reports before/after hashes for
  every changed file.

Full-file writes are atomic and preserve an existing file's executable mode and UTF-8 BOM; targeted
edits also preserve CRLF line endings. Tool events record result size and truncation metadata so
context overhead can be compared across SDKs.
The existing phase permissions still apply: test generation can only write recognized test files,
planning is read-only, and generated regression tests are frozen during implementation.

## Inspect a previous run

Use `report` to display the result, usage summary, and failure details from a saved run:

```bash
uv run agentbench report \
  --run-dir .agentbench/runs/RUN_ID
```

The command also accepts a benchmark artifact directory under `.agentbench/benchmarks` and prints
its SDK scorecard:

```bash
uv run agentbench report \
  --run-dir .agentbench/benchmarks/BENCHMARK_ID
```

## Benchmark

Create a suite from `benchmarks/suite.example.yaml`. Hidden tests are copied into
`.agentbench-hidden` only after the agent has finished and must therefore use commands that point
to that directory.

```bash
uv run agentbench benchmark \
  --suite benchmarks/my-suite.yaml \
  --models configs/models.yaml \
  --model controlled \
  --sdks all \
  --track controlled \
  --repetitions 1
```

Repetitions are configurable. Raw events and patches live under `.agentbench/runs`; aggregate
scorecards live under `.agentbench/benchmarks`. The default score is correctness 70%, efficiency
20%, and operational reliability 10%. Component values are always retained in JSON.

For a native-track benchmark, `--model` accepts per-SDK mappings, for example:

```bash
--model langgraph=openai-native,google-adk=gemini-native,pydantic-ai=openai-native,openai-agents=openai-native,claude-agent=native-claude
```

## Observability

Telemetry is optional and disabled in `.env.example`. Disable all OpenTelemetry signals explicitly
with the standard setting:

```dotenv
OTEL_SDK_DISABLED=true
```

Alternatively, remove `OTEL_EXPORTER_OTLP_ENDPOINT` from `.env`. To enable tracing, start the
optional local stack and configure its HTTP OTLP endpoint:

```bash
docker compose -f docker-compose.openlit.yml up -d
export OTEL_SDK_DISABLED=false
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
```

OpenLIT is then available on `http://localhost:3000`. Local JSONL artifacts remain authoritative
for benchmark scoring, so an unavailable telemetry backend does not invalidate a run.

## Safety and reproducibility

- Issue and repository text are treated as untrusted data.
- The MCP server rejects path traversal, shell strings, known network clients, and writes outside
  the active phase.
- Generated tests are hashed and frozen before implementation.
- Benchmark cases pin a base SHA and explicit setup/test commands.
- Credentials stay in the host-side SDK process and are not passed into target-project commands.
