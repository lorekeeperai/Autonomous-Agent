# Autonomous Agent
Autonomous Agent is a reference implementation of a pipeline of AI roles that turns a plain-language feature request into tested code changes across many repositories. A Business role writes the requirements, an Architect designs the change as user stories, one Developer per story writes and tests the code, and a final integration pass builds and tests the whole result. Between the roles, automated gates check each hand-over, so every task traces back to a requirement and every requirement is covered by a task. Every role is grounded in Lorekeeper, a knowledge base of the organisation's code and documentation served through an MCP server, which is how the pipeline finds the repositories a change must reach without being told. The project also includes a benchmark harness that runs the pipeline against a single coding agent, with and without that knowledge base, and scores each on whether it changed the right repositories and broke nothing that worked before. It runs locally in containers or hosted on Amazon Bedrock AgentCore.

The pipeline (harness) follows spec-driven development (SDD): it writes the specification before any code. From a feature request in plain language it produces three documents: `requirements.md` (what is needed), `design.md` (how to build it) and `tasks.md` (the work, in order). Implementing the code is a separate, optional step that is off by default; turn it on when you want the change built as well as planned. The roles run on the AWS Strands Agents framework and read your existing code and documentation through Lorekeeper's MCP server, so the specification fits the system you actually have.

**Each stage runs exactly once.** There is no review loop and no iteration budget: work moves forward
through the roles in one pass, and a stage that cannot complete stops the run for a human rather than
sending work back — **with one exception, the Developer's integration pass**, whose failure is recorded
and reported instead. By the time that stage runs the documents and the code already exist, so a human
reading a status report saying no build was attempted is better served than a human reading a halt; the
three authoring agents still stop the run, because one that could not produce its document has left
nothing for a report to describe.

**"Once" is fixed by the shape of the graph, and it counts *nodes*.** One node per role, no cycle, one
traversal — always, in every configuration, which is why it is an enforcement and not a limit anything
has to respect. **Agent** count is the one part a setting can change: `fan_out_developers`
(`AA_FAN_OUT_DEVELOPERS`, **on by default**) runs one Developer agent per user story inside that same
`developer` node, up to `AA_MAX_CONCURRENT_DEVELOPERS` (10) at once, and merges their plans into the one
`tasks.md`. Each failed child is re-run as a fresh agent `AA_DEVELOPER_RETRIES` (2) more times, and the
progress is written to `DESIGN_BACKLOG.md`; `AA_FAN_OUT_DEVELOPERS=false` gives one agent per role.

On an implementing run a child whose plan ticked nothing and changed no file is retried as a fresh agent
while `AA_DEVELOPER_RETRIES` allows, and a story whose final plan is empty is a `not-built` row (a fifth
status, between `done` and `error`) rather than `done`; its dependants start, with a finding. A plan-only
run is not affected.

The Solutions-Architect may hand independent research questions to up to
`AA_MAX_CONCURRENT_RESEARCHERS` (10) **researcher** agents at once through a `dispatch_research` tool
(`AA_DISTRIBUTED_RESEARCH`, on by default). Each is a fresh agent run inside the one `architect_design`
node that returns a digest rather than its tool results; each failed job is re-run as a fresh agent
`AA_RESEARCH_RETRIES` (1) more time(s), and a last failure is recorded with its query and reason while
no new job starts.

The **Business Agent dispatches too** — the same `dispatch_research` tool under the same switch, cap,
retries and timeout, its researchers holding the Business Agent's own five discovery tools
(`IMPLEMENTER_TOOLS`) rather than the Architect's eight and recording under
`business[research-<job>.<attempt>]`, inside the one `business` node. There is one semaphore per
dispatching role, and the two roles run in sequence, so the cap is never exceeded across them.

A digest's notes are **measured against a 10,000-token budget** (`NOTES_BUDGET_TOKENS`; at this
repository's calibration of 4 characters per token, an estimate labelled as one, 40,000 characters,
`NOTES_BUDGET_CHARS`) and **reported, never refused** — the measure rides on the `JobRecord`
(`notes_chars`, `notes_tokens_est`, `notes_over_budget`), on the `research`/`job` trace event, in
`render_result`'s `over_budget` list and in `status.md`'s `**Over budget:**` block per role. Nothing
halts, nothing is truncated; the dispatching role reads the whole digest.

The node ids, the edges and the single pass are identical in every one of these configurations. See 
`autonomous_agent/nodes/dev_pool.py`.

The pipeline never guesses at the system it is building against, and it does not guess at how this
organization writes things down either. Every role reads the real estate — repositories, components,
call graphs, service boundaries — through Lorekeeper before it decides anything, and every authoring
role **first asks Lorekeeper how its document should be written**, falling back to a checked-in
steering file only when the corpus holds no guidance. Agents may add new services, APIs and code
**and change what already exists**. What bounds them is deliberately not the same for every role: the
authority roles reach no path outside the shared workspace, and that only through the shared tools,
and the Developer is jailed to the run workspace on this host and runs its builds and tests under a
sandboxed shell.

**One Developer role has two assignments.** Every story child implements its tasks, builds and tests
**its own modules** under a sandboxed shell (`mvn -o -q -pl <module> -am test`, the output under
`/tmp/<story>/`), repairs a pre-existing failing test only when it is related to its change and says so,
and writes its summary (`verification`: built, tests run and failed, failing, repairs with reasons,
module scope). Then **one integration pass** — the same Developer construction, label
`developer[integration]`, node `integration` — builds and tests the whole tree once after every story
and writes the `IntegrationReport` the build line is rendered from. A story child's `mvn` must name its
own modules (`-pl`; its story's `writes_under` is its build scope — a whole-tree build, the full test
command or another story's module is refused softly with the scope in the message), every `mvn` of the
run takes one build lock (`/workspace/.aa-build.lock`, a `build_lock`/`waited` trace event when
contended), and every Developer-family guard is soft and bounded by `AA_MAX_SOFT_REFUSALS`. The test
preflight is `developer[test_preflight]`; `build.sh` builds four images; the harness's `by_role` names
`developer`, `developer[integration]` and `developer[test_preflight]` with a `developer (all)` sum.

Every run has one `shared/` directory beside `workspace/`, reached by the Business Agent, the
Solutions-Architect, the Developer and every fan-out child through `shared_read`, `shared_write` and
`shared_list` — three tools that jail themselves to that directory (a run-relative path such as
`stories/S-7.md`; `..`, an absolute path or a symlink out is refused as text) and are therefore exempt
from the guardrail's path check by name (`read_only_tools`); researchers do not hold them.

```mermaid
  flowchart TD
      trigger(["Trigger: CLI prompt or Jira ticket"])
      business["Business Agent<br/>writes requirements.md"]
      reqgate{{"requirements gate"}}
      architect["Solutions-Architect<br/>writes design.md"]
      designgate{{"design gate"}}
      developer["Developer Agent<br/>writes tasks.md, then the code if configured"]
      taskgate{{"task gate"}}
      integration["Developer, integration pass<br/>builds the whole tree, runs the full tests"]
      report["run report<br/>writes status.md"]
      halt(["HALT.md: the run stops"])

      trigger --> business
      business --> reqgate
      reqgate -->|validated| architect
      reqgate -.->|blocked or unreadable| halt
      architect --> designgate
      designgate -->|covered and buildable| developer
      designgate -.->|refused| halt
      developer --> taskgate
      taskgate -->|implementing run| integration
      taskgate -->|plan-only run| report
      taskgate -.->|refused| halt
      integration --> report
```

The graph is acyclic, which is how "each stage runs exactly once" is enforced: it is a property of the
shape rather than a limit something has to respect. What the shape fixes is the *node* count, so a node
that builds more than one agent — the developer fan-out above, on by default — changes nothing
about it.

---

## Requirements

- **Python 3.14+** — **ten files** use PEP 758 unparenthesised `except A, B:` syntax, which 3.12 cannot
  parse. To audit: `grep -rEn 'except [A-Za-z_.]+, [A-Za-z_.]+:'`
- **`strands-agents >=1.52,<1.53`**
- **AWS credentials with Bedrock access** in your region (`InvokeModel` / `ConverseStream`)
- **A working Lorekeeper installation with an ingested corpus** — see step 1; this is a hard
  prerequisite, not an optional integration
- **A container runtime** (finch, docker, podman) — only for the Developer's sandbox and the
  benchmark's Maven gate. A plan-only run (the default) needs neither.

---

## Setup

**The order matters.** Lorekeeper comes first, because this project is a client of it: nothing
here can be verified — not a run, not the benchmark, not even the preflight check — until
Lorekeeper answers. Steps 1 and 2 are about pointing this project at a working server; steps 3–5
are about this project itself.

### Step 1 — Install and configure Lorekeeper, and ingest a corpus

Clone and set up [Lorekeeper](https://github.com/lorekeeperai/) first, following **its own** README, and read its
`CLAUDE.md` before touching anything that calls it. You need three things out of that setup:

1. **Its venv.** You will point at two different files inside it: `.venv/bin/lorekeeper` (the
   console script, for `.mcp.json` in step 2) and `.venv/bin/python` (the interpreter, for
   `LOREKEEPER_PYTHON` in step 4). Note the absolute path once.
2. **Its storage configuration** — the S3 knowledge-base bucket, the S3 Vectors bucket, the AWS
   region and the AWS profile that can read them.
3. **An ingested corpus.** An empty store is worse than no store: the agents would invent a
   system to build against and every artifact after that point would be fiction. The pipeline
   refuses to start on an empty corpus (`CorpusNotIngested`) rather than proceeding.

Lorekeeper's graph lives in S3, so this project needs no checkout of the corpus itself — only
credentials that can read those buckets.

### Step 2 — Fill in `.mcp.json` from the template

**Every agent reaches Lorekeeper through its MCP server, and `.mcp.json` is what launches that
server.** It is used during execution, so it has to be real before anything runs:

```bash
cp .mcp.json.template .mcp.json
```

Then replace the five placeholders with the values from step 1:

| Placeholder | Replace with |
|---|---|
| `${PATH_TO_LOREKEEPER_PROJECT}` | absolute path to your Lorekeeper checkout, so the `command` resolves to `<that>/.venv/bin/lorekeeper` |
| `$LOREKEEPER_S3_KB_BUCKET` | the knowledge-base bucket |
| `$LOREKEEPER_S3_VECTOR_BUCKET` | the S3 Vectors bucket |
| `$LOREKEEPER_AWS_REGION` | e.g. `us-east-1` |
| `$LOREKEEPER_AWS_PROFILE` | the profile that can read both buckets |

Four things worth knowing:

- **Use the absolute `.venv/bin/lorekeeper` console script**, as the template does — not
  `python -m lorekeeper.cli`. It is cwd-independent, and it dodges any shell function shadowing
  the name.
- **The `env` block is not optional.** The server is launched from this directory, where there is
  no `.env` or `lorekeeper.toml` of Lorekeeper's to fall back on, so its whole configuration has
  to arrive through that block.
- **`.mcp.json` is gitignored** — it carries an absolute path, bucket names embedding an AWS
  account id, and a profile name. `.mcp.json.template` is the copy that belongs in version
  control; edit your `.mcp.json` and leave the placeholders in the template alone.
- **Both buckets are load-bearing and fail independently.** The graph tools read only the
  knowledge-base JSON while the semantic tools read the S3 Vectors index, so a wrong vector bucket
  leaves every structural tool answering correctly.

### Step 3 — Install this project

```bash
python3.14 -m venv .venv
./.venv/bin/pip install -e '.[dev]'
```

### Step 4 — Configure the pipeline's own environment

**Every default in the table below, and every default of the agents, the harness and the AgentCore extension, is
written once in `autonomous_agent/defaults.toml`** (global keys, then `[local]` and `[agentcore]`: a key in a scope
table replaces the same global key in that environment only). `autonomous_agent.toml` is your sparse overlay in the
same schema and an environment variable wins. `python -m autonomous_agent.project_config show --env local|agentcore --origin`
prints the effective value of every key and where it came from; `check` validates the file. How to override a prompt,
a tool list, the MCP server, a guardrail rule or a harness default, and how the overlay reaches containers and
AgentCore sessions: `docs/operator-guide.md` → *Project configuration file*.

**Must-haves**: the project file holds no machine- or account-specific default. Three keys have no default and must be set in your `autonomous_agent.toml` (or exported) on a fresh instance or account: `lorekeeper_python` (`LOREKEEPER_PYTHON`), `aws_region` (`AWS_REGION`), `artifacts_dir` (`AA_ARTIFACTS_DIR`); a run with one unset is refused by a message naming the key, the variable and the operator file, before anything is spent, and `python -m autonomous_agent.project_config check` prints `must-have not set: <key> (set it in <operator file> or <VARIABLE>)` and exits 1. For a deploy, `[agentcore.deploy]` `region`, `account`, `vpc_id`, `subnets`, `image_tag` and a store bucket are must-haves too (`check` lists them as `must-have for a deploy not set: …` without failing). `autonomous_agent.example.toml` opens with the list.

`.mcp.json` configures MCP *hosts*. **The pipeline does not read it** — it spawns the server
itself, so it needs the same information a second time, through the environment:

```bash
# The interpreter the pipeline runs `-m lorekeeper.cli serve` with. Required; no default.
export LOREKEEPER_PYTHON=/abs/path/to/Lorekeeper/.venv/bin/python

# Lorekeeper's own configuration, inherited by that subprocess. Keep these in .env
# and source it: `set -a; . ./.env; set +a`
export LOREKEEPER_S3_KB_BUCKET=...
export LOREKEEPER_S3_VECTOR_BUCKET=...
export LOREKEEPER_AWS_REGION=us-east-1
export LOREKEEPER_AWS_PROFILE=...
```

**Keep these values identical to `.mcp.json`'s.** They are two configuration paths to one server,
and if they disagree the pipeline and your MCP host are grounded in different stores — which the
benchmark would report as an orchestration result.

Two traps in this step specifically:

- **Do not put `LOREKEEPER_PYTHON` in `.env`.** Lorekeeper's config model claims the whole
  `LOREKEEPER_*` namespace and forbids unknown keys, so the spawned server rejects it and *every*
  command fails, not just the one that needed it. Export it separately — or, to make it persistent
  without touching that namespace, put it in `autonomous_agent.toml` instead:

  ```toml
  lorekeeper_python = "/abs/path/to/Lorekeeper/.venv/bin/python"
  ```

  The environment variable wins when both are set. It must be the **Lorekeeper** venv, not this
  project's: the pipeline launches it as `-m lorekeeper.cli serve`, so an interpreter without
  `lorekeeper` installed fails at the first grounding call.
- **If your AWS profile uses a `credential_process`**, the launched server needs `PATH` and
  `SHELL` set to find that helper. MCP hosts normally inherit your environment so this is usually
  fine — but it is the first thing to check under launchd, cron or CI.

| Variable | Default | What it does |
|---|---|---|
| `LOREKEEPER_PYTHON` | — | **Required**, unless `lorekeeper_python` is set in `autonomous_agent.toml`. Interpreter that runs the MCP server; env wins over the file |
| `AA_RUNS_DIR` | `runs` | Where run directories are written |
| `AA_ARTIFACTS_DIR` | none — a must-have | Where the per-execution artifacts directory is written: the run's four documents (the three the roles author plus `prompt.md`, its input) and the role-to-role handoff prompts; it is additional to `AA_RUNS_DIR`, not a replacement for it. `artifacts_dir` in `autonomous_agent.toml` is the other source, and env wins |
| `AA_IMPLEMENT_CODE` | `false` | Whether the Developer writes the code for the plan it produced or stops at `tasks.md`; with it off the Developer is built with no write tool at all, so a plan-only run cannot touch a file and needs no container. `implement_code` in `autonomous_agent.toml` is the other source, env wins, and a typo raises rather than falling through to the default |
| `AA_FAN_OUT_DEVELOPERS` | `true` | Whether the `developer` node runs **one Developer Agent per user story**, merging their plans into the one `tasks.md` the run delivers, instead of one Developer for the whole plan; the graph is the same either way, and a fan-out that loses a story halts the run (`partial_fan_out`, see below). `fan_out_developers` in `autonomous_agent.toml` is the other source, and env wins |
| `AA_MAX_CONCURRENT_DEVELOPERS` | `10` | How many Developer children the fan-out dispatcher runs at once; `0` means unbounded on every backend and is the `[agentcore]` scope's value (`max_concurrent_developers = 0`), and a value that is not a whole number raises, `true` included. Also `max_concurrent_developers` in `autonomous_agent.toml`, where an `[agentcore]` key applies on AgentCore; env wins |
| `AA_DEVELOPER_RETRIES` | `2` | How many *more* times a Developer child that failed is re-run as a fresh agent before its story is marked `error` in `DESIGN_BACKLOG.md` and the dispatcher starts no new child; every retry is a paid model call. **`0` is legal** (no retry), a negative or a value that is not a whole number raises; also `developer_retries` in `autonomous_agent.toml`, and env wins |
| `AA_DISTRIBUTED_RESEARCH` | `true` | Whether the Solutions-Architect and the Business Agent may distribute their research to **researcher agents** through a `dispatch_research` tool: one fresh researcher per independent question, holding the dispatching role's read tools and nothing else and returning a `ResearchDigest`, so the tool results never enter the dispatching role's own conversation. `false` removes the tool, its prompt section and the researchers from both roles; also `distributed_research` in `autonomous_agent.toml`, env wins, and a misspelling raises rather than falling through to the default |
| `AA_MAX_CONCURRENT_RESEARCHERS` | `10` | How many researcher agents one dispatching role (the Solutions-Architect or the Business Agent) runs at once, shared by every `dispatch_research` call of that role; the `[agentcore]` scope sets `max_concurrent_researchers = 8`. **`0` raises**, as does a value that is not a whole number, `true` included; also `max_concurrent_researchers` in `autonomous_agent.toml`, where an `[agentcore]` key applies on AgentCore, and env wins |
| `AA_RESEARCH_RETRIES` | `1` | How many *more* times a research job that failed (an attempt that raised, returned no digest, or ran past `AA_RESEARCH_TIMEOUT`) is re-run as a fresh researcher before the job is marked `failed`; the run does not halt on it, and the dispatching role reads which queries went unanswered. **`0` is legal** (no retry), a negative or a value that is not a whole number raises; also `research_retries` in `autonomous_agent.toml`, and env wins |
| `AA_RESEARCH_TIMEOUT` | `900` | The wall clock one research attempt may take, in seconds, before it counts as failed and is retried; a job that was about to answer when it fires is paid for and retried. **`0` raises**, as does a value that is not a whole number; also `research_timeout` in `autonomous_agent.toml`, and env wins |
| `AA_MAX_SOFT_REFUSALS` | `3` | How many times a Developer-family agent's guardrail refuses a tool call **softly** (the call is cancelled with the refusal and its count, and the agent keeps its turn) before the refusal ends the agent's run; the Architect's and Business Agent's refusals stay hard. **At least 1**, refused at 0 and for a `bool`; every refusal is one `guardrail`/`refused` event in `trace.jsonl` |
| `AA_BOUND_CONTEXT` | `true` | Whether every role Agent bounds its tool traffic as it lands: Lorekeeper results compacted to one line per node with every component id verbatim, shell output compacted by `compact_shell_result` **by level, not position** (its `ERROR` / `WARN` / `FAIL` / exception / stack-frame / summary lines kept with context). Also `bound_context` in `autonomous_agent.toml`; a misspelling fails loud, and the caps are constants in `context_bounds.py`, not settings |
| `AA_MODE` | `autonomous` | `autonomous` or `interactive` (see below) |
| `AA_SEGMENT_AUTHORING` | `true` | Whether an authoring role writes its artifact as a *sketch* call plus one *detail* call per batch of items, or, when off, in **one** model response; the graph is the same either way (same nodes, edges, gates and documents) because the artifact is assembled in code and handed to the gate unchanged. Also `segment_authoring` in `autonomous_agent.toml`; a misspelling fails loud |
| `AA_SEGMENT_BATCH` | `3` | How many items one detail call emits: three stories, or three of one story's tasks. **`0` raises**, as does a value that is not a whole number; also `segment_batch` in `autonomous_agent.toml`, and the per-segment token ceiling is not a setting (`DEFAULT_SEGMENT_MAX_TOKENS` in `config.py`) |
| `AA_SEGMENT_WIDTH` | `10` | How many of the **design's** detail segments the Solutions-Architect authors at once: the detail batches run as a dependency-ordered pool, ready batches concurrently up to this width, and `1` runs batch after batch in document order; the Developer's task batches always run one at a time. **`0` raises**, as does `true`; also `segment_width` in `autonomous_agent.toml` |
| `AA_EMITS_LOOKUP_MAX` | `24` | How many of the identifiers the design says it **emits** (`UserStory.emits`, plus each `push` integration point's `api`) the design gate looks up by name across the estate with `search_code`; the consumers found are written to `shared/design/consumers.md`, and identifiers past the cap are `truncated`. 0 is refused |
| `AA_EMITS_LOOKUP_DESIGN_MAX` | `48` | The same lookup's ceiling over the **whole design**: after the per-story cap at most this many identifiers are looked up, one per story in turn, the rest is `truncated_design` on the event and named on the page, and the names the design itself introduces (`introduced`) are never looked up and do not count. 0 is refused |
| `AA_BLAST_RADIUS_PREFETCH_MAX` | `8` | How many seed spaces the requirements gate **pre-fetches** the blast radius for, both directions, before the Solutions-Architect reads anything: the start repository first, then every space a requirement's `existing_surfaces` names, with the pages under `shared/blast_radius/` so every later `blast_radius_of` is a cache hit. The rest is `prefetch_truncated`, and 0 is refused |
| `AA_SANDBOX_CONTAINER` | unset | An **already-running** container the Developer builds in (attach, don't create); it **wins over `AA_SANDBOX_IMAGE` when both are set**, its lifetime, mounts and credentials are yours, and attaching cannot add the workspace mount, so the build describes whatever the container already holds. Only consulted when `AA_IMPLEMENT_CODE` is on; `sandbox_container` in `autonomous_agent.toml` is the other source, and env wins |
| `AA_SANDBOX_IMAGE` | unset | The container **image** the Developer's sandbox is created from: the pipeline starts one container per implementing run with `runs/<id>/workspace/` bind-mounted at `/workspace` and removes it when the run ends, and nothing validates the image, which needs the toolchain the generated code builds with and a writable `/workspace`. Only consulted when `AA_IMPLEMENT_CODE` is on, with `sandbox_image` in `autonomous_agent.toml` as the other source; with neither this nor `AA_SANDBOX_CONTAINER` set an implementing run refuses to start, except in the benchmark harness, which defaults arm X to `maven:3.9.9-amazoncorretto-21` |
| `AA_SANDBOX_CACHE_MOUNT` | unset | An optional **second** bind mount, `HOST:CONTAINER` with both paths absolute (`/home/you/.m2:/root/.m2`), so a build in a fresh container does not re-download its dependencies; it is opt-in because the Developer runs model-authored commands and a second host path widens what they can reach. A malformed value raises at configuration time, before a model is paid for; `sandbox_cache_mount` in `autonomous_agent.toml` is the other source |
| `AA_READ_TIMEOUT` | `600` | Seconds botocore waits for the next byte of a streamed Bedrock response; the Solutions-Architect's default is 900 s (`DEFAULT_READ_TIMEOUT_BY_ROLE`), and whatever this resolves to is raised, never lowered, to cover `max_tokens` (`max_tokens ÷ 60 tokens/s + 120 s`). Per role with `AA_READ_TIMEOUT_<ROLE>`, or `read_timeout` in `autonomous_agent.toml`, where a file-wide `[models] read_timeout` does not reach the Solutions-Architect |
| `AA_THINKING_DISPLAY` | `summarized` | Whether the model's thinking is visible on the wire: with `summarized` summary deltas flow throughout the call and are billed as output tokens, and `none` (or `off`) sends **no** `thinking` field at all. Per role with `AA_THINKING_DISPLAY_<ROLE>`, or `thinking_display` in `autonomous_agent.toml`; a typo raises rather than falling through |
| `AA_EFFORT` | unset | The reasoning budget of every role: `low`, `medium`, `high`, `xhigh` or `max`, sent as `additionalModelRequestFields.output_config.effort`; **unset sends nothing**, and it does not move `AA_MAX_TOKENS` or any timeout. Also `effort` under `[models]` in `autonomous_agent.toml`; a typo raises rather than falling through |
| `AA_EFFORT_<ROLE>` | unset | The same for one role — `AA_EFFORT_ARCHITECT_DESIGN`, `AA_EFFORT_BUSINESS`, `AA_EFFORT_DEVELOPER` — or `effort` under `[models.<role>]`; wins over `AA_EFFORT`. A fan-out child, a detail-segment Architect and the integration pass carry their role's level (only `max_tokens` changes per segment call) |
| `AA_CHILD_CONTEXT_CLEAR_AT` | `0` | The prompt size, in tokens, at which a **fan-out Developer child's old tool results are cleared**, once per crossing of the threshold: every result older than the last `AA_CHILD_CONTEXT_KEEP_TURNS` assistant turns becomes one stub line, except Lorekeeper read results, `blast_radius_of`, the output tools' results and the latest `view` of each file path; `0` is off. A negative value raises, as does one that is not a whole number, `true` included; also `child_context_clear_at` in `autonomous_agent.toml`, and env wins |
| `AA_CHILD_CONTEXT_KEEP_TURNS` | `8` | How many of the most recent assistant turns a clearing leaves intact; read only when `AA_CHILD_CONTEXT_CLEAR_AT` is above `0`. **`0` raises**, as does a value that is not a whole number; also `child_context_keep_turns` in `autonomous_agent.toml`, and env wins |
| `AA_MODEL_RETRY_ATTEMPTS` | `2` | Total attempts for one role's model call, retries included, so the default is **one call, retried once**; a retry is one model call re-issued and never a second pass. Per role with `AA_MODEL_RETRY_ATTEMPTS_<ROLE>`, or `retry_attempts` in `autonomous_agent.toml`; values below 1 are corrected to 1 rather than refused |
| `AA_MODEL_SERVICE_RETRY_ATTEMPTS` | `6` | Total attempts for a model call that meets a **model-service error**, "service unavailable" (503) or throttling (429): waits of 8, 16, 32, 64, 120 s, each plus 0–25% jitter, at most 300 s waited per call whatever the attempts. Per role with `AA_MODEL_SERVICE_RETRY_ATTEMPTS_<ROLE>`, or `service_retry_attempts` in `autonomous_agent.toml`; never under the role's `AA_MODEL_RETRY_ATTEMPTS`, and `extensions.agentcore.client` forwards both variables (and their per-role forms) to a hosted flow as `overrides.env` |
| `AA_EXECUTION_TIMEOUT` | `3600` | Seconds for the whole graph; the A/B harness derives arm X's per-trial cap from this same value, so the instrument cannot measure the pipeline against a smaller budget than it declares. With contained roles on, it is also the period arm X's dispatcher freezes every role container's credentials against, and a run is refused before any spend when the host session expires inside it |
| `AA_INTEGRATION_SHELL_TIMEOUT` | `3600` | The **integration pass's shell window**: the largest per-call `timeout` its `sandbox_shell` accepts, in seconds, a larger argument being clamped; a build command put in the background (`nohup`/`setsid`/`disown` or a top-level `&`) is refused by the Guardrail's `background` rule for every role. **At least 1**, refused at 0 and for a `bool`; also `integration_shell_timeout` in `autonomous_agent.toml`, and env wins |
| `AA_MAX_CONCURRENT_BUILDS` | half the cores, at least 1 | How many **builds and test runs are in flight at once** across the per-repository keys of the build lock, for every Developer-family agent of a run and across its containers; the default is `max(1, cores // 2)` over the CPUs the process may run on. **`0` raises**, as does a non-number; also `max_concurrent_builds` in `autonomous_agent.toml`, and env wins |
| `AA_INTEGRATION_CALL_MAX_S` | `1200` | The limit of **one build or test call in the integration pass**, in seconds: a larger requested `timeout` on a build or test line is clamped to this (the tool result carries `timeout_clamped_from`), while a call that is no build keeps the window of `AA_INTEGRATION_SHELL_TIMEOUT`. **`0` raises**, as does a non-number; also `integration_call_max_s` in `autonomous_agent.toml`, and env wins |
| `AA_REPEAT_CALL_MULTIPLE` / `AA_REPEAT_CALL_FLOOR_S` | `4` / `300` | The bound of **a build or test call whose selection completed earlier in the session**, for every Developer-family agent: `max(floor, multiple × the longest earlier completed run)`, in seconds, applied when it is lower than the limit the call asked for and doubled for that selection each time it ends a call. **`0` raises**, as does a non-number; also `repeat_call_multiple` and `repeat_call_floor_s` in `autonomous_agent.toml`, and env wins |
| `AWS_REGION` | none — a must-have | Bedrock region (`aws_region` in `autonomous_agent.toml` is the other source, and env wins) |
| `AA_CONFIG` | `autonomous_agent.toml` | Path to the model config file |
### Step 5 — Choose models

Per role, resolved highest-wins: `AA_MODEL_<ROLE>` → `[models.<role>] id` →
`AA_AUTHORITY_MODEL` / `AA_IMPLEMENTER_MODEL` → `[models] default` →
`ANTHROPIC_DEFAULT_OPUS_MODEL`. Roles are `business`, `architect_design`, `developer` - the Developer's three assignments (the stories,
`developer[integration]`, `developer[test_preflight]`) all run under its model (`executer` is unread).
With nothing set, every role runs on your session's model — which is what makes a like-for-like
comparison against a single agent possible.

The **benchmark harness** has a default of its own — `us.anthropic.claude-fable-5-2`
(`autonomous_agent.harness.abx_harness.DEFAULT_MODEL_ID`), exported to every arm-X role as `AA_MODEL_<ROLE>` and
passed to the agent arms as `--model` — and does not read `ANTHROPIC_DEFAULT_OPUS_MODEL` to choose
one. The product's resolution above applies to a plain `autonomous-agent run`, which is not the benchmark.

`architect_review` is not a role: the Solutions-Architect designs and does not
return as a review gate. A `[models.architect_review]` table is simply unread.

Copy [`autonomous_agent.example.toml`](autonomous_agent.example.toml) to
`autonomous_agent.toml` to change it. Three things that will bite you otherwise:

- **Use a Bedrock model id.** `us.anthropic.claude-opus-5[1m]` is a CLI-side alias; Bedrock has no
  such id and every call fails with `ValidationException: not authorized`.
- **`temperature` is absent by default, deliberately.** Opus 4.7, Opus 4.8, Sonnet 5 and Opus 5
  all reject it as deprecated and fail the call. Set it only for a model that takes one.
- **`max_tokens` defaults to 32,000** because it bounds thinking *plus* output on a model that
  thinks by default. Lower it and roles run out of budget mid-artifact.
  Raise it with care too: the ceiling is reconciled with the read timeout, which is computed, not
  configured — 80,000 means a 1,454 s read timeout for that role, so raising this ceiling raises
  that role's timeout.
  With `AA_SEGMENT_AUTHORING` on (the default) this ceiling is not what the Architect's and the
  Developer's segmented stages ask for: a detail call asks for `DEFAULT_SEGMENT_MAX_TOKENS`
  (**64,000**) and the sketch call for `DEFAULT_SKETCH_MAX_TOKENS` (**80,000**), each clamped to the
  role's own `max_tokens` and neither a setting. A default 32,000 role reads a 32,000 detail ceiling
  (654 s) and, its sketch and batch ceilings coinciding, has no re-ask; an 80,000 role sketches under
  its own ceiling (1,454 s), a 128,000 role is built with the 1,454 s floor, and both read 64,000
  for detail calls, with a 1,187 s read timeout.
  A detail call **cut at its ceiling** (`MaxTokensReachedException`) is re-asked once, in a fresh
  conversation, under the sketch ceiling; a second cut fails and halts. The `segment` event phases are
  `exit`, `failed`, `retried`, `delegated`, and `retried` carries `ceiling` and `retry_ceiling`.
  The role's own ceiling governs the Business Agent and an **implementing** Developer's code-writing
  turns, which are not segments. Set it for the largest response a role may be asked for in one call.

A mixed tier — a strong model for the roles that decide, a cheap one for the roles that type — is
a legitimate cost/quality trade, but it makes any cost comparison measure model choice as much as
orchestration.

#### Prompt caching

**On by default.**
Turn it off per role or globally with
`AA_PROMPT_CACHE` / `AA_PROMPT_CACHE_<ROLE>`, or `cache` in
[`autonomous_agent.example.toml`](autonomous_agent.example.toml)

---

## Run

```bash
autonomous-agent run --prompt "Add a read-only endpoint that summarises food orders"
autonomous-agent run --prompt "..." --mode interactive
AA_IMPLEMENT_CODE=true autonomous-agent run --prompt "..."   # also write the code
AA_FAN_OUT_DEVELOPERS=false autonomous-agent run --prompt "..." # ONE Developer for the whole plan.
                                            # The per-story fan-out is ON by default;
                                            # AA_MAX_CONCURRENT_DEVELOPERS=10
                                            # and AA_DEVELOPER_RETRIES=2 bound it
autonomous-agent resume --run-id <id>       # continue a run that paused for a human
```

**By default a run produces the three documents and no code.** `requirements.md`, `design.md` and
`tasks.md`, with every task in the plan left unchecked — plus `prompt.md`, which is not a fourth
deliverable but the record of the ask they answer. Set `AA_IMPLEMENT_CODE=true` (or
`implement_code = true` in `autonomous_agent.toml`) to have the Developer implement its own plan, mark
each completed task done, and hand the result to the Developer to build and test.

**An implementing run needs a sandbox, and there are two ways to give it one.** Either name a
container image (`AA_SANDBOX_IMAGE`, or `sandbox_image` in `autonomous_agent.toml`) and the pipeline
starts one container per run with `runs/<id>/workspace/` bind-mounted at `/workspace`, removing it when
the run ends; or name an already-running container (`AA_SANDBOX_CONTAINER`) and it attaches to that
instead. **`AA_SANDBOX_CONTAINER` wins when both are set.** The image path is the one that makes the
Developer build *this run's code*: attaching cannot mount anything — Docker fixes a container's mounts
when it is created — so on that path the build describes the container's own contents.
`AA_SANDBOX_CACHE_MOUNT` adds one more mount for a
warm dependency cache if you want it. With neither container nor image set, an implementing run refuses
to start rather than quietly skipping the build; a plan-only run needs none of it and creates no
container. Under the benchmark harness a third case exists — set neither
and arm X builds in the gate's image, `maven:3.9.9-amazoncorretto-21` (Corretto 21; the corpus worktrees
carry the `java21` build overlay so the pinned Java 8 tree compiles under it; a host whose own
`java`/`javac` serve the agent arms' host-side Maven gets Corretto 21 with
`sudo dnf install -y java-21-amazon-corretto-devel`).

**The Developer has no path check at all.** What bounds it is **the container and its
mount set**: one bind mount on the image path, the cache mount if you set it, and your own container's
configuration on the attach path, which the pipeline neither inspects nor can constrain.
A relative path is anchored to `/workspace`: `sandbox_file_editor`'s
`path` is joined onto the mount root **textually**, against an unresolved root — deliberately not `Path.resolve()`,
which runs on the host and could rewrite a container path through a host symlink. `sandbox_shell`'s
`command` is left alone.
The tool allowlist, the Developer's jail and the authority roles' "no filesystem at all" are separate
from this. One
consequence to plan around rather than discover: anything the Developer writes outside `/workspace` dies
with the container and appears in no artifact, since the diff, `diff.patch` and `status.md` all render
the host workspace.

**An exception inside the Developer's integration pass does not end the run.** The stage is wrapped: the failure is
caught, recorded in `trace.jsonl` with the reason and,
where it can be recovered, the tool and path involved, and turned into a report saying the stage did not
finish, so `status.md`, `diff.patch`, the traceability matrix and the fulfilment annotation are all still
written. The build line reads `**Build:** not attempted (the integration pass did not finish)` with the
reason quoted underneath. **This holds for the integration pass and for nothing else**: a Developer that failed while authoring still halts,
because a role that aimed outside its jail has produced nothing correctable and, in an acyclic graph,
there is nobody to hand a correction to. What it does **not** do: it recovers the *reporting*
of work, never the work; it does not make the Developer more likely to succeed; nothing is retried, so the
graph is still acyclic and still one pass per role; and it makes that one stage unable to fail loudly, so
the trace event and the build state are the only things keeping "the stage did not finish" distinguishable
from "the build failed".

**A build result is not a verification.** `status.md` reports what the build and the tests did, in
**eight** states, on the `**Build:**` fragment of the header line. What you will see, and
what each one means:

| in `status.md` | what the Developer reported |
|---|---|
| `**Build:** ok` | it reported that **the build command exited 0**. It makes no claim that the code compiled and none that the tests passed — a build command can exit 0 without running a test. Beside a report that *also* says the code did not compile, the header stays `ok` (the exit status is all `ok` names) and a note says the report contradicts itself, because the one field claiming broken code has to appear somewhere |
| `**Build:** failed (compiled)` | the workspace was there, the build command exited non-zero, and the Developer says the code **compiled** — so whatever failed happened after compilation. The header deliberately does **not** name a cause: no field in the report records what failed, and "tests failed" is an inference that a checkstyle, coverage or packaging failure would falsify. Read the test counts on the same line |
| `**Build:** failed (did not compile)` | the workspace was there, the build command exited non-zero, and the Developer says the compilation itself failed. **This is the only one of the eight that says the generated code is broken.** The state is judged over the modules the run touched: a module that does not compile, that the run did not touch and that failed to compile at the preflight baseline does not put the run here — the headline then reads `ok` or `failed (compiled)` by the exit status and ends with `**Baseline:** <n> baseline module(s) do(es) not compile (<names>)`, with a note under it. The preflight report and `shared/baseline_tests.md` name those modules (`modules_not_compiling`), and whether the run touched one is read from its patch's paths. A report that says `compiled: false` and names no module is read the same way, over the baseline's modules: none touched gives the baseline wording, one touched keeps this state. |
| `**Build:** failed (compilation unstated)` | the workspace was there and the build did not exit 0, but the Developer said nothing readable about compilation — so a broken tree and a tree that compiles while its tests fail cannot be told apart from here. **This is what a report with no `compiled` field renders** when it said the workspace was there and the build did not exit 0 |
| `**Build:** not attempted (no workspace to build)` | it reported **no** run workspace in its build environment, so there was nothing of this run to compile and no tests of this run to run. Not a build failure. Reported even when the Developer also claims the build passed, with a note that its report contradicts itself — whatever built cannot have been this run's code |
| `**Build:** not attempted (the integration pass did not finish)` | the stage never got as far as a verdict: either the pipeline caught a failure inside it (a refused tool call, a provider error, anything unforeseen) or the Developer itself reported it could not finish. The reason is quoted under the header. A sibling of the row above rather than of the `failed` family — in both cases nothing of this run was built, and they differ only in *why*. **The other fields beside this one are not facts about a build**, because no build was observed, and the note says so; which side recorded it is in `trace.jsonl` and nowhere else |
| `**Build:** unknown (nothing to build, or a failed build)` | the build did not pass **and** the Developer either did not say whether the workspace was there or said something unreadable, so a failed build and a build that never had this run's code cannot be told apart from here |
| `**Build:** unknown (no readable exit status)` | `build_ok` itself was `null`, or was neither `true` nor `false`. Neither a pass nor a failure: a report this section could not read. Kept separate from the row above because that one's wording enumerates two possibilities and neither is this — here a **pass** is still among them |

`unknown` is what a report that lacks these fields renders as, and that is deliberate: **all three of the Developer's
three-state fields** — `workspace_present`, `compiled` and `build_ok` — default to or degrade to "the
Developer did not say" rather than to either claim, and each is matched against `true`/`false` **by
identity**, so `1`, `0`, `"yes"` and `"false"` are all read as unreadable rather than guessed at. A
truthiness test on `compiled` would read `0` as *the code did not compile*, which is the one accusation in
the report, and `"false"` as its opposite. Two renders worth having
exact: a report with neither `workspace_present` nor `compiled` renders
`unknown (nothing to build, or a failed build)`; a report with
`workspace_present` and no `compiled` renders `failed (compilation unstated)` when the build failed and
`ok` when it passed.
Those fields are the **Developer's own report**, asked for in its prompt; the product does not check the
container's filesystem to second-guess any of them. So on the attach path (`AA_SANDBOX_CONTAINER`), where the
workspace cannot be mounted, an Developer that answers honestly produces `not attempted` rather than
`failed` — but the honesty is the model's, not a guarantee. `did_not_finish`, the fourth field, is the one
the **pipeline** writes; a model may legitimately set it too, and nothing in the prompt mentions it.

An unstated report whose build *passed* still renders `**Build:** ok`, with a note under the header
saying what was built is unattributed. Every passing build carries a note that a green build is **not**
acceptance: nothing in this pipeline checks that a requirement was met, so none of these eight readings
tells you it was — and **every one of the eight carries at least one note**. Whether a failing test was already failing before the run is also
not something this pipeline knows.

The plan-only default is also what the fulfilment annotation on `requirements.md` reads as: in a plan-only run
no task is ticked, so **no requirement is marked filled** — correctly, because nothing was
implemented. And in an implementing run a tick is the Developer's **self-report**; no stage in the
pipeline verifies that the work behind it was done, so "filled" means "the tasks citing this
requirement were reported done", not "this requirement was verified as met".

**Autonomous mode** resolves each gap or conflict with the simplest and safest reading and records
the assumption in the trace. **Interactive mode** stops and offers three options — simplest and
safest, an enhanced alternative, or your own wording — and does not continue until one is chosen.
Either way, if requirement definition cannot be completed — an irreconcilable conflict, for
instance — the run stops and explains why rather than guessing.

A Jira trigger exists in `triggers/jira_poller.py` — a new ticket in the `MVP` project is a new
run — but it is **not yet wired to the CLI**; only the prompt trigger is.

### Contained roles

Every role runs in its own container by default:
`AA_CONTAINED_ROLES` is **on**, and one host-side dispatcher launches, caps, tracks, retries and sweeps
every agent, the Developer's fan-out children and the researchers included. Before the first run, build the
four images once (the integration pass and the test preflight run in the developer image):

```bash
autonomous_agent/images/build.sh        # aa-base, aa-business, aa-architect, aa-developer (:2026-09)
AA_CONTAINED_ROLES=false autonomous-agent run --prompt "..."   # the in-process path, byte for byte
```

**Images come from and go to ECR.** The three build scripts (`autonomous_agent/images/build.sh`,
`autonomous_agent/harness/arm_image/build.sh`, `extensions/agentcore/images/build.sh`) push every image they build to
the deployment's own registry as `<account-id>.dkr.ecr.<region>.amazonaws.com/<ecr_prefix>/<image name>`
and build each child on the parent pushed there: the Dockerfiles name their parent as
`${AA_REGISTRY}/<image name>`, an argument with no default, so a parent can never resolve to another
registry. The registry is `AA_IMAGE_REGISTRY`, else `[harness.images] registry`, else
`[agentcore.deploy] account` and `region`; with none configured a build is refused before it starts.
`python -m extensions.agentcore.image_registry base|login|push|pull` is the helper the scripts call: it
creates a missing repository, logs Docker in with the password on stdin and refuses a session of
another account. Containers start by the local image names.

`build.sh` also **smokes** every image right after building it — the image runs with the **dispatcher's
own command**, `/opt/aa/venv/bin/python -m autonomous_agent.agent_main --help`, as uid 1000 under the
dispatcher's own hardening flags, plus `java -version` (21) and `mvn -v` (3.9.9) for `aa-developer` — and
exits 1 on the first image that does not start; a `build.sh: smoke <tag> ok` line for every image means the
dispatcher can start what was built. The images declare `CMD` (the literal `containers.AGENT_COMMAND`) and no
`ENTRYPOINT`, because docker appends a `docker run` command to an entry point.

A role container receives only the **store keys** — `LOREKEEPER_S3_KB_BUCKET`,
`LOREKEEPER_AWS_REGION`, `LOREKEEPER_S3_VECTOR_BUCKET` (else `LOREKEEPER_LOCAL_KB_DIR`): `credentials.STORE_KEYS`, the
tuple arm B's container receives — plus the store identity frozen into `LOREKEEPER_AWS_ACCESS_KEY_ID`
/ `_SECRET_ACCESS_KEY` / `_SESSION_TOKEN`; never `LOREKEEPER_AWS_PROFILE`, which only the host's `~/.aws` can resolve
(`containers.agent_env` refuses it), never `LOREKEEPER_PYTHON` or a host path. A container's failure names its leaf
(`agent_main.describe_failure`) and every container leaves `<run>/agents/<id>/stderr.txt` — the last 8 KB of its
stderr; the `exited` row of `containers.jsonl` carries the last line as `stderr_tail`, and a `ContainerFailed` halt
names the file. **The rebuild rule is wider than `autonomous_agent/images/`:** `agent_main` and everything it imports
run *inside* the images, so run `build.sh` after pulling any change under `autonomous_agent/` before a contained run.

The wheel the base image installs carries the package's **runtime data files** — the five
role prompts under `autonomous_agent/grounding/prompts/` and the six guidance files under `autonomous_agent/guidance/`
— because `pyproject.toml` declares them as setuptools package data (`[tool.setuptools.package-data]`).
`python -m autonomous_agent.package_data`
lists and checks those files; `base.Dockerfile` runs it as uid 1000 after the install and `build.sh` smokes every image
with it, so an image without its data fails to build. A new file under `autonomous_agent/` read at run time must match
a package-data pattern (the suite's meta-test fails otherwise) and join `package_data.runtime_data_files` when a new
loader reads it — then rebuild.

`build.sh` — and `autonomous_agent/harness/arm_image/build.sh` — take the
**Lorekeeper source** from the operator's own checkout, in this order: `$AA_LOREKEEPER_SRC`; else the checkout
`autonomous_agent.toml`'s `lorekeeper_python` belongs to (`<checkout>/.venv/bin/python`, `~` expanded); else the
sibling `../Lorekeeper`. The line `build.sh: lorekeeper source: <path> (<provenance>)` says which, `build.sh
--print-source` stops after it (no docker needed), and a source without `pyproject.toml` and `lorekeeper/` is refused
with exit 2. The smoke then sends `initialize`, `initialized` and `tools/list` to the in-image server
(`/usr/bin/python3.12 -m lorekeeper.cli serve`, no store configured — it answers over an empty one) and fails the image
when a name of `required_tools` (= `LOREKEEPER_READ_TOOLS`, `space_blast_radius` included) is not advertised.

Inside a container, `autonomous_agent/roles/sandbox.py`'s
`LocalSandbox` runs `sh -c` as a local process in the mounted `/workspace` and vends `sandbox_shell` and
`sandbox_file_editor` exactly as the SDK's `DockerSandbox` does.

A run whose images are missing is refused before any spend (exit 2). While it runs, `<run>/containers.jsonl`
lists every container launched and how it ended; afterwards `status.md` has a `## Containers` section, and
`docker ps -a --filter label=aa.run_id=<run id>` is empty — the run sweeps its own containers on every exit
path. Under the switch the Developer builds inside `aa-developer` with the workspace mounted, so
`AA_SANDBOX_IMAGE` and `AA_SANDBOX_CONTAINER` are ignored (the launch prints one line saying so). Detail:
`docs/architecture.md` §Contained roles; the operator gotchas in `docs/gotchas.md` §Sandbox and run lifecycle.

An implementing run also starts a **test preflight** beside the
Business Agent: one more Developer instance, `developer[test_preflight]` — the Developer's image, model and shell with a
narrower task — runs the workspace's tests once before anything changes, and the baseline it measures reaches the
Developer children and the integration pass as one input block carrying the `PREFLIGHT_FAILED_TESTS: <n> — <ids>` line (the page is
`shared/baseline_tests.md`; the trace holds one `test_preflight` event). A test on that list is pre-existing: the
Developer repairs it only when it directly covers a file its job changes and records the repair in
`implementation.repaired_tests`; after the build the Developer's frame classifies every repaired pre-existing test —
*related*, *unrelated* (a policy violation, named in `status.md`) or *incidental* — into `ledger["test_repairs"]` and a
`test_repairs` event, and `status.md` carries both lines under the build line. `AA_TEST_PREFLIGHT=false`
(`test_preflight` in the toml) runs the graph without the preflight. The preflight's and the Developer's containers
mount `AA_MAVEN_CACHE_DIR` (`maven_cache_dir`) at `/home/agent/.m2` when set — the benchmark points it at the trial's
seeded copy, so the extra build pulls nothing.

### Deploy to AgentCore

`AA_AGENT_BACKEND=agentcore` (`agent_backend` in the toml; **default `docker`**, which leaves every
module, argv, file and figure above unchanged — the same graph, the same `add_node` lines, the
same halt reasons and exit codes) runs every role, story child, researcher, test preflight, integration pass and
benchmark arm as a **session of an Amazon Bedrock AgentCore Runtime** instead of a `docker run`. The code is the
package `extensions/agentcore/` (DESIGN.md, *Feature: Deploy to Amazon Bedrock AgentCore*); nothing under
`autonomous_agent/` imports it unless the backend says so — the one seam is
`roles/factory.dispatcher_for`, a function-local import — so the host suite needs no AgentCore extra. Building
images, deploying and invoking are **operator steps**: the suite and the regression never do any of them.

**Prerequisites.** An existing VPC with at least two private subnets whose egress reaches Bedrock, ECR (api and dkr),
S3, STS, CloudWatch Logs, X-Ray and the bedrock-agentcore data plane — VPC endpoints or NAT, the operator's call;
`deploy plan` lists the required endpoints that are missing and never creates one. The three parent image builders
first (`autonomous_agent/images/build.sh`, `autonomous_agent/harness/arm_image/build.sh`, then `extensions/agentcore/images/build.sh`,
which adds the AgentCore layer to each parent, smokes every image as those scripts do and **asserts each is under
2 GB**, printing the margin; `--build-arg REMOVE_PACKAGES=` is the lever when one fails; on the developer image it also
checks that `/workspace` is a link to an empty `/home/agent/workspace` owned by uid 1000 — the link the session's server
re-points at the launch's workspace). `pip install -e .[agentcore]`
for `bedrock-agentcore` and `aws-opentelemetry-distro` (`boto3` is already a Strands dependency).
The deploy input is the `[agentcore.deploy]` table of your `autonomous_agent.toml` (a deploy-only `extensions/agentcore/agentcore.toml` is refused; the `[agentcore.deploy]` section of `autonomous_agent.example.toml` documents every key) — account, the region, the VPC id and subnets and the image tag are yours to write (the region is a must-have with no default), the ECR prefix,
the model ids, an optional KMS key, the name prefix and the memory expiry have defaults in `autonomous_agent/defaults.toml`; the Lorekeeper store keys go under `[agentcore.deploy.store]`, tags under `[agentcore.deploy.tags]`,
`[agentcore.deploy.lifecycle]` (`idle_timeout_s`, `max_lifetime_s` ≤ 28,800). `store_model_ids` (default: the store server's embedding model, `global.cohere.embed-v4:0`): every execution role is granted `bedrock:InvokeModel` on it, the inference profile and the foundation model it routes to, statement `StoreEmbedding`; without the grant the hosted store server logs `Query embedding failed, falling back to substring` and searches by substring. `deploy apply` writes the grant (no image), the preflight's `models` check refuses a role that lacks it, `deploy status` prints `status: store model …`, and a store-server session that fell back ends with one line `store search: substring fallback <n> times in this session` in its log. The deploy
and the client run under the AWS profile `aws_profile` names at the top of `autonomous_agent.toml`; an `AWS_PROFILE` set in the environment before the command runs overrides it, and with neither the default
credential chain decides — both tools print `aws profile: <name> (<source>)` first, so the account is never a
surprise, and `deploy` refuses a session whose account is not the configured one. Only `Expiration` is printed.

```bash
set -a; . ./.env; set +a
python -m extensions.agentcore.deploy plan                       # what apply would create; the VPC endpoints missing
python -m extensions.agentcore.deploy apply                      # ECR -> EFS + 7 access points -> 5 roles -> memory
                                                                 # -> Transaction Search -> 5 runtimes -> `live` endpoints
python -m extensions.agentcore.deploy publish-config developer ./config/developer   # that type's read-only config dir
python -m extensions.agentcore.deploy publish-m2-snapshot ~/.cache/lorekeeper-corpora/aa-arm-cache-baseline
                                                                 # the operator's Maven snapshot -> /mnt/aa/m2/snapshot-<digest>,
                                                                 # `current` re-pointed; the preflight refuses a run without one
python -m extensions.agentcore.deploy update --only developer,arm    # rebuild + push, new runtime version, re-point live
python -m extensions.agentcore.deploy update --only arm --images-only  # push only; the next apply re-makes the version
python -m extensions.agentcore.deploy rollback --only developer --version 3   # re-point live, record the previous one
python -m extensions.agentcore.deploy status                     # runtimes, versions, endpoints, memory, EFS, log groups,
                                                                 # the dashboard URL, a Logs Insights query template
python -m extensions.agentcore.deploy destroy [--keep-efs | --delete-data]   # refuses while runs/ holds entries
```

**Maven snapshot for the sessions (DESIGN.md, *Feature: AgentCore build performance*).** Every Developer-family session on AgentCore (test preflight, story children, integration pass) builds **offline against the operator's Maven snapshot** read in place from EFS: `publish-m2-snapshot <dir>` ships `AA_ARM_CACHE_BASELINE`'s directory in 64 MiB chunks through the orchestrator to `/mnt/aa/m2/snapshot-<digest>/` (digest = `arm_cache.describe_baseline`'s, verified after the transfer, `current` re-pointed), the orchestrator then defaults `AA_ARM_CACHE_BASELINE` to `/mnt/aa/m2/current` so the harness prints `cache baseline: snapshot <digest> … Maven offline` as it does locally, the preflight's seventh check `maven_snapshot` refuses an absent snapshot or one whose digest differs from the client's, and each session sets `MAVEN_ARGS=-Dmaven.repo.local.tail=<snapshot>/m2/repository` with its own empty `~/.m2` as the writable head (Maven 3.9's chained local repository). Beside it: `mvn install`/`deploy` is refused for every role (`guardrail/refused` with `rule: install`), the gate's repository is swept for corpus artefacts before every baseline (`gate m2 residue: <n> paths removed`), the session's open-files soft limit is raised to the hard one (`container/limits`), and the children's build lock is keyed by the modules a command touches (`build_lock/released` with `held_s`; the whole tree is one key).

What `apply` does that the commands above do not say: it is idempotent over `extensions/agentcore/deployment.json`
(git-ignored) and saves it after every recorded resource, so an interrupted apply resumes where it stopped; each
runtime's execution-role policy is put **before** the runtime is created (the image pull runs under that role), and
the orchestrator's policy is put twice on the first apply because the ARNs it names exist only after the runtimes
do; `containerUri` is pinned by digest, and a runtime version is re-made only when the pushed image's digest differs
from the one the runtime serves — which is exactly what `update --images-only` leaves behind for the next `apply`;
`destroy` without a flag asks the orchestrator's `list_runs` and refuses over a non-empty `runs/`, or when no
orchestrator endpoint exists to ask; `--keep-efs` keeps the whole storage layer (file system, mount targets, access
points, both security groups); Transaction Search is account-level and stays enabled; `publish-config` compares the
orchestrator's digest of what it wrote with `efs.config_digest` of the local directory (a CRLF file differs). Two
things to know: `images/build.sh` builds all five images every time — the deploy exports `AA_BUILD_ONLY=<runtimes>`,
which the script ignores, so `update --only developer` still builds five and pushes one; and the ECR password
goes to `docker login --password-stdin`, never to an argv.

**The shared file system.** One EFS, mounted read-write at `/mnt/aa` on every runtime through the access point
`aa-shared` (POSIX 1000:1000): `runs/` (run directories in exactly `ledger.new_run`'s shape, `launches.jsonl` where
the docker backend writes `containers.jsonl`), `invocations/<invocation_id>/state.json`, `corpora/` (the corpus clone
and the gate's `.m2` seed, in place of `~/.cache/lorekeeper-corpora`: the orchestrator sets `AA_CORPUS_CACHE` to it and
its `abx` action clones the corpus there on first use), `m2/` (`maven_cache_dir`), `reports/`.
Each role runtime type also mounts **its own read-only configuration directory** at `/mnt/aa-config` (`settings.json`
in `settings_to_json` shape, optional `models.json`, steering overrides): read-only twice over — the role's policy has
`ClientMount` without `ClientWrite` on that access point, and the directory is owned by 1001:1001 while the process
is 1000:1000, so a write fails on POSIX before IAM is asked. Every runtime mounts exactly two access points — the
platform allows no more — so the orchestrator mounts `aa-shared` and `aa-config-admin`, the
writable view of every type's directory that `deploy publish-config` goes through, and reads its own configuration
from `/mnt/aa-config-admin/orchestrator`; being the one writer, it keeps no read-only lock on its own.

**Invoking.** `python -m extensions.agentcore.client run|abx|status|report|cancel|list|publish-config` talks to
the orchestrator runtime over SigV4 (boto3 `bedrock-agentcore`), **prints the `invocation_id` first** and then the
answer; `--wait` polls `status` until a terminal state; `--overrides file.json` carries the document below;
`--invocation-id` addresses an earlier flow from any session; `--runtime-arn`, `--region` and `--state` override the
ARN `deployment.json` recorded. The `invocation_id` is the orchestrator session's `runtimeSessionId`
(`aa-<stamp>-<uuid4 hex>`, ≥ 33 characters) and the directory under `invocations/`, so `status`, `report`, `cancel`
and `list` work from any orchestrator session, the original one included and after it has ended.

```bash
python -m extensions.agentcore.client run --requirements "Limit contacts per account" --overrides overrides.json --wait
python -m extensions.agentcore.client abx --arm A+B+X --tasks contacts-limit-v2 --wait
python -m extensions.agentcore.client status --invocation-id aa-<stamp>-0123456789abcdef0123456789abcdef
python -m extensions.agentcore.client report --invocation-id aa-<stamp>-0123456789abcdef0123456789abcdef
```

**The overrides document** (`extensions/agentcore/overrides.schema.json`, regenerated by
`python -m extensions.agentcore.schema`; a test refuses drift): `settings` — any `Settings` field in
`settings_to_json` shape, unknown keys refused as today; `models` — per-role `RoleModel` fields; `env` — `AA_*` and
`LOREKEEPER_*` non-secret keys; `harness` — every `abx_benchmark` option by its `dest`; `memory` —
`cross_invocation`. Precedence, lowest first: the image's defaults → `/mnt/aa-config/<type>/settings.json` → the
overrides; the merged result and the source of every key land in the run's `settings_sources` and in `status`.

**Limits.** A synchronous invocation is capped at
**15 minutes**, so every action answers at once and the work runs as an asynchronous task (`/ping` says
`HealthyBusy` for the whole launch); a session lives at most **`maxLifetime`** (8 h, the default and the ceiling), so
the preflight refuses a declared budget above `maxLifetime` minus a 600 s margin, the credential horizon's shape;
**2 vCPU / 8 GB** per session, not adjustable; images **≤ 2 GB**; `runtimeSessionId` **≥ 33 characters**; 25 new
sessions per second per account. **Memory** (`aa_memory`, SEMANTIC + SUMMARIZATION, 30-day expiry) is
**invocation-scoped by default**: namespaces are `/aa/<invocation_id>/…`, `recall_memory` reads only them,
`memory.cross_invocation: true` widens the recall to `/aa` and is recorded as a deviation and audited as the
contaminating channel `memory_recall`; arms A and B get no memory (the CLI baseline). **Figures from this backend
do not pool with docker rows** — `run-meta.json` and the report say `backend: agentcore`.
**Fan-out width** on this backend is two scoped settings of the project file (`[agentcore] max_concurrent_developers = 0`, 0 = unbounded; `max_concurrent_researchers = 8`): an operator's `[agentcore]` key and the environment variable (`AA_MAX_CONCURRENT_DEVELOPERS` /
`AA_MAX_CONCURRENT_RESEARCHERS`) apply on AgentCore, and 0 Developer children is legal on every backend and means unbounded: every ready story starts at once, the fan-out record's `max_concurrent` reads `unbounded`, and the runtime's concurrent-session quota is the remaining bound; every child is a paid session and all of them start together (`docs/operator-guide.md` → *Project configuration file*).
Detail: `docs/architecture.md` §AgentCore backend, `docs/gotchas.md`
§Sandbox and run lifecycle → *AgentCore*.

**Node gate and session limits.** `which` is in `autonomous_agent/images/base.Dockerfile` and `autonomous_agent/harness/arm_image/Dockerfile` (the five AgentCore layers inherit it; rebuild + `deploy update`) and `node_gate._local_env` drops `OTEL_*`, `PYTHONPATH` and `AGENT_OBSERVABILITY_ENABLED` and names `INSTALL=/usr/bin/install`; an unusable baseline is remembered for the run (`node_gate.BaselineMemory` on `Gate.baseline_memory`, keyed by repository, pin and an environment fingerprint — one install attempt per repository per run, never written to `_baselines`); `abx_harness.GATE_LOCK` is a `gate_slots.GateSlots` whose width is **`AA_GATE_WIDTH`** (default 1: the gates stay serialised on both backends, a 2 vCPU session cannot run two installs faster than one; every gate row records `wait_s` and `width` in `detail.gate`, run-meta `gate_width`); the Node gate prints one stderr line per event — `[<task>] gate <arm>: <repo> start`, `… <repo> end built=<built> tests=<n> elapsed=<mm:ss>`, `… baseline <repo> start|end` — which on AgentCore is the orchestrator's CloudWatch log, and `client status`'s `arms.<arm>.state` moves `accepted → running → <trial status>` while `client report` answers a partial table (`partial: true`) for a running `abx` flow (`extensions/agentcore/progress.py`); the gate's copies (`gate-<arm>-<trial>`) and baseline clones (`node-baseline-wt-*`) live on the session's local disk when it has 4 GiB free — **`AA_GATE_SCRATCH`** names a directory or `efs`, else `~/.cache/aa-gate-scratch` then `/tmp/aa-gate-scratch`, measured at run time (`gate scratch: <path> (<fstype>, <n> GiB free, local)` or `gate scratch: run directory — <reason>`, run-meta `gate_scratch`) while the baseline results stay under `runs/_baselines`; the docker backend keeps the run directory (the arms' and the Developer children's trees stay on EFS); `multirepo.cloned_repos` walks with `os.walk`, prunes `node_modules`/`.git`, stops at a repository and runs once per trial; the session's 1,024 open-files hard limit is the platform's (the same images read `soft 32768 / hard 65536` under docker as uid 1000; the arm server raises what it can and records `nofile` in `arm-exit.json`, `extensions/agentcore/nofile.py` is the one implementation).

#### Use a Lorekeeper MCP server already deployed to AgentCore

When Lorekeeper's MCP server is already deployed to AgentCore behind a gateway, use that server instead
of starting one on this machine. This is the recommended setup: every agent, on this machine and on
AgentCore, then reads the same store through the same server, and nothing has to be installed or kept
in step locally.

To reach it from your MCP host, add this entry to the `mcpServers` object of `.mcp.json`:

```json
"lorekeeper-gw": {
  "command": "uvx",
  "args": [
    "mcp-proxy-for-aws@latest",
    "https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp",
    "--service",
    "bedrock-agentcore",
    "--region",
    "<region>"
  ],
  "env": {
    "AWS_PROFILE": "<aws-profile>"
  }
}
```

The entry starts a small local proxy (`uvx` comes with `uv`) that signs each request with your AWS
credentials and forwards it to the gateway. Replace the three placeholders with the values of your own
deployment; the ones above are not real.

| Placeholder | What it is | Where to get it |
|---|---|---|
| `<gateway-id>` | The identifier of the AgentCore gateway in front of the Lorekeeper server; it is the first label of the gateway's address. | The output of the Lorekeeper deployment, or the gateway's page in the Amazon Bedrock AgentCore console (*Gateways*), which shows the whole address. From the command line: `aws bedrock-agentcore-control list-gateways`, then `aws bedrock-agentcore-control get-gateway --gateway-identifier <gateway-id> --query gatewayUrl`. Copy the whole address, ending in `/mcp`, into the entry. |
| `<region>` | The AWS Region the gateway is deployed in, for example the Region part of its address. It appears twice in the entry and both must be the same. | The gateway's address, or the Region you deployed Lorekeeper to. |
| `<aws-profile>` | The name of a profile on this machine whose identity is allowed to call the gateway. | `~/.aws/config` (`aws configure list-profiles`). The identity needs `bedrock-agentcore:InvokeGateway` on the gateway; ask whoever deployed Lorekeeper to grant it if a call is refused. |

The name of the entry (`lorekeeper-gw` here) is yours to choose. Keep `.mcp.json` out of version
control: it holds the address of your deployment and a profile name.

`.mcp.json` configures MCP hosts, and the pipeline does not read it to find Lorekeeper. To point the
pipeline's own roles and the benchmark's arms at the same hosted server, declare it in
`autonomous_agent.toml` as `[mcp_servers.lorekeeper]` with `transport = "http"` and the same address,
then run `autonomous-agent mcp-access` to grant the deployed roles the call. The declaration, its keys
and the steps are in `docs/operator-guide.md`.

### What the console says

A completed run prints one line:

```
run complete: /abs/path/to/runs/<run-id>
```

and, **on an implementing run whose build state is anything but `ok`**, a second:

```
note: build state: not attempted (the integration pass did not finish) — see status.md in the run directory
```

and, whenever a `HALT.md` is beside the report at all, a third — one line whose
**every clause is printed from a recorded fact**: the middle one from the reason *that document itself
names*, the next from the verdict *this attempt's own report was rendered from*, and the tail from the fact
that this attempt wrote the report:

```
note: HALT.md is here too — it names `design_rejected`, one of the refusals a completion of this run keeps rather than supersedes; this attempt's report accounts for what it found under that name in its earlier-halt section, as `kept`, and status.md is this attempt's own report
```

The three middle clauses are: a reason a completion **keeps** (the shape above — a gate's routed refusal,
left where it is on purpose); a reason a completion **falsifies**, still under that name (an earlier
run-level halt the move did not get to — `status.md` says `stale, and it could not be moved`); and
*"nothing here established that it is a halt of this run at all — it may be another run's, unreadable,
or not a regular file"*. The reason is read through the same three-test provenance check the halted line
uses, so a document this product cannot account for is described as one rather than having a verdict read
into it. The next clause has two shapes, and the second is the ordinary one on any directory where the halt
arrived *after* the report was written: `absent` is the one verdict that renders no earlier-halt section, so
the note then says the report **carries no earlier-halt section** and does not account for the file, rather
than pointing at a section that is not there.

The build state is read from `ledger.json`, where the run report writes it under the key **`build_state`** —
so the console cannot hold a second opinion about which of the eight readings a run was in, and a script can
read the key instead of parsing the document. An absent key prints nothing, which is what a plan-only run
and a run that never reached the Developer both do. **The exit code stays 0 for all of them**: the run
completed and its documents exist, so a non-zero code would report a delivered specification as a failed
invocation. Both notes exist because `run complete: <dir>` on its own is byte-identical for a run that
built and tested and a run whose build stage never finished — one observable for two outcomes.

**Which of the shapes you are in is read from two places.** The run directory is read **once**, through the same check the halt
writers consult, so the console and a writer that just declined to write cannot disagree about what is on
disk. But a directory cannot say *who* wrote what is in it, so the run report also records two facts in
`ledger.json` as it writes: **`status_report_written`** (`true`, set after the `status.md` write returns)
and **`status_report_earlier_halt`** (the verdict above). `run complete` and exit 0 are gated on the first
of them. Two plain `autonomous-agent run --prompt X` commands share one run directory (`cli._run_id` is
`sha1(prompt)[:8]` and the run directory is created with `exist_ok`), so an attempt that halts beside an earlier
attempt's `status.md` prints `error: run halted — design_rejected: … — this attempt wrote no
status.md, and the status.md in that directory is not this attempt's report` on stderr and exits **1**. A
`resume` rehydrates `ledger.json`, so it drops both keys plus `build_state` before replaying.

A halted run prints `error: <what stopped it>` on **stderr** and returns 1 — **every** halted run,
including a routed gate refusal, which prints

```
error: run halted — design_rejected: see HALT.md in /abs/path/to/runs/<run-id> — no status.md was written, so this run produced no report
```

and returns 1. The reason is read off `HALT.md` itself, and is left out of the sentence when nothing in the
directory established one — a halt document copied in from another run does not get its reason reported as
this run's. A cancelled run prints a sentence naming the halt document and returns 130.

Three more shapes print rather than guess, and all three exit 1: a run directory the command **could not
read** ("whether this run ended with a report or a halt is not established, and neither is being claimed"),
one holding **neither** document, which names what is missing, and one holding a
`status.md` **this attempt did not write** with no halt beside it, which says exactly that and no more. The
last two are unreachable by any known route — a terminal stage whose write fails raises, and the raise
writes a halt — so they are reports, not diagnoses.

**Observability on both backends (DESIGN.md, *Feature: Observability detail for every agent*).** Every
agent — role, researcher, story child, test preflight, integration pass, the arms A/B, the orchestrator and the harness —
emits OpenTelemetry at the detail `AA_OBSERVABILITY_DETAIL` (or `observability_detail` in the toml) names: `off`,
`summary` (one `aa.launch` span per launch, one `aa.trace` log record per `trace.jsonl` event), or **`detailed`, the
default** (one `aa.tool` span per tool call with `aa.ok`/`aa.elapsed_s`, one `aa.model` span per model call, readable record
messages, and one record per `stream-json` line of an agent arm). On AgentCore the images already run under ADOT, so the
records and spans reach the runtimes' CloudWatch log groups, per call; on docker set
`AGENT_OBSERVABILITY_ENABLED=true` and `OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector>:4318` in the harness's environment
and every role container and the harness export to that collector (the allow-list passes the `OTEL_EXPORTER_OTLP_*`
endpoint and protocol variables, `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES` and `AA_INVOCATION_ID`; never a header) —
without them nothing is installed and nothing leaves a process. The harness prints
`observability: detail=<d> enabled=<bool> exporter=<adot|otlp|none>` with its preflight lines and records the same under
`observability` in `run-meta.json`. `docs/architecture.md` → *Observability*, `docs/operator-guide.md`.

### What a run produces

Under `runs/<run-id>/`:

| | |
|---|---|
| `prompt.md` | the prompt this run was given, verbatim, between the `BEGIN PROMPT` and `END PROMPT` marker lines; it is written **before the graph is invoked**, so it is present even for a run that halts at the first gate, and `seed.json` beside it is the same text as JSON, which is what a resume reads the prompt back out of. Read it back with `ledger.prompt_from_document` rather than by hand — it takes the outermost marker pair, and returns nothing at all when a document has no markers |
| `requirements.md`, `requirements.json` | the validated requirements, as the document and as the structured set the gates join on. The run report **rewrites the `.md`** with a fulfilment marker per requirement and a summary section — the Business Agent's prose verbatim, markers added — and the `.json` is untouched |
| `design.md`, `design.json` | the architect's design and its user stories; `design.json` records the **buildable** test plans — an item no developer could ever discharge (a shell command against version control, an assertion about the diff, another repository's state, a booted service, mutate-then-restore) is taken out of the story the Developer receives and recorded verbatim in `trace.jsonl` and on the ledger — while `design.md` keeps every item in full and is never rewritten, and a story left with *nothing* buildable halts. What the **design gate hands the Developer** is a **hand-off note** — heading, verdict, three sentences of guidance, the file index — with the design in `ledger["design"]` and in pages under `shared/` |
| `DESIGN_BACKLOG.md`, `design_tasks/<story>.md` | the design as a backlog: the /sdd nine-column table with one row per story in delivery order (`not-started → started → done | error`, dated, with a comment) and one task file per story with the template's headings and a dated log, written by `design_gate`. Statuses are moved by the Developer dispatcher after every change (`AA_FAN_OUT_DEVELOPERS`, on by default; `AA_MAX_CONCURRENT_DEVELOPERS`, `AA_DEVELOPER_RETRIES` bound it) or filled by `task_gate` from the delivery account on a single-Developer run; they are **reported, never verified** — a `done` row is the Developer's own report, and `status.md`'s `## Design backlog` says so |
| `tasks.md`, `tasks.json` | the implementation plan, every task citing the requirement(s) or acceptance criteria it discharges |
| `implementation.json` | *implementing runs only* — the files claimed, with **every path verified against the filesystem and against the workspace's state before the run** |
| `diff.patch` | *implementing runs only* — the complete workspace diff, unbounded |
| `workspace/` | the code the Developer wrote — the only place the **Developer** may write, enforced, and, on the image path, the only host directory mounted into the integration pass's container, at `/workspace`. It is **not** the integration pass's boundary: it is bounded by the container instead, so anything it writes outside this mount dies with the container and appears in no artifact |
| `shared/` | the shared agents workspace: the one directory every agent of the run reads and writes, through `shared_read` / `shared_write` / `shared_list` and nothing else — the gates' pages (`requirements.md`, `requirements/R<n>.md`, `guidance/business.md`, `design/overview.md`, `design/blast_radius.md`, `design/guidance.md`, `delivery.md`, `stories.md`, `stories/S-<id>.md`), whatever notes the roles leave one another, and `shared/blast_radius/<space>.<direction>.md`, the raw `space_blast_radius` markdown reports that `blast_radius_of` fetched (misses are fetched concurrently at width 5, hits are served from the page, and one `blast_radius_tool` event per call is written to `trace.jsonl`). A sibling of `workspace/`, not part of it: nothing here is built, tested, diffed or mounted into the Developer's container, and the hand-off notes point at these files instead of carrying their contents |
| `ledger.json` | the run's own state as the pipeline recorded it: the joins each gate wrote (`requirement_ids`, `story_ids`, `task_ids`), the model each role ran, the activity counters, the harvested token usage per role, the peak context per role, and the build state. **It is the disk copy of a dict that is live during the run** and that Strands is handed as `invocation_state`: a stopped run's spend survives on disk, after the graph the file holds five keys of the SDK's own, and a value that cannot be serialised is written as `<not serialisable: <type>>` rather than dropped |
| `trace.jsonl` | every node entry and exit, each role's guidance report, each resolved gap, and a per-tool-call audit trail: one `attempt` and one `result` event per tool call (the role, a sequence number, the raw tool name, the call's arguments and, on the `result`, whether the call succeeded, `ok`, plus an optional `error` key with the tool's own failure message truncated at 512 characters), one event per model turn, one `model`/`context` event per model call (`context_tokens`, `output_tokens`, `call`), `model`/`retry`, `model`/`exhausted`, `history` (`malformed`, `repaired`, `unrepaired`), `integration`/`unfinished`, `pipeline`/`cancelled`, `pipeline`/`not_completed`, `run_report`/`earlier_halt`, `pipeline`/`never_ran` and `pipeline`/`completeness_unchecked`. The activity counters (tool calls, denied calls, Lorekeeper calls executed and failed, turns) can be **re-derived from these events after the run**, token counts cannot; argument values are **masked** where the key matches `token`, `secret`, `password`, `credential`, `authorization` or `api_key`, and **truncated** — strings over 512 characters, lists over 20 items, and the whole event capped at 8 KB |
| `status.md` | the run report: the documents, the guidance each role worked under, the traceability matrix (requirement → task → status) and, on an implementing run, the Developer's build and test result, whose build line has **eight** states and is also written into `ledger.json` as `build_state`. **One optional section may appear between the header and `## Documents`**: `## Earlier halt in this run directory — <verdict>`, present only when an **earlier attempt of this same run** had halted |
| `HALT.md` | *instead of* `status.md` when the run stopped for a human, and why. One case puts the two side by side on purpose: a run a **gate** refused, resumed and completed, keeps the refusal — see the next row |
| `HALT.superseded.md` | *only after a second attempt:* the halt of an **earlier attempt of this same run**, moved aside by the completion that replaced it — byte-identical to what the halt writer wrote — which `status.md` names together with the reason the earlier attempt gave and why the move happened; a collision takes `-2`, `-3`, … rather than overwriting. Only the **four** run-level reasons are moved (`pipeline_error`, `run_cancelled`, `graph_not_completed`, `node_never_ran`); a **gate's** refusal is left exactly where it is, because it is the only copy of that gate's reasoning and a human is meant to act on it |
| `failed-request-<role>.md` | *only when a model call finally failed:* the request that role was making when nothing would try again — the system prompt and the messages, **verbatim and unmasked**, between `<!-- BEGIN VERBATIM -->` / `<!-- END VERBATIM -->` markers, plus the error, the classification (`unclear` or `clear`), the attempts spent and the request's size in characters and estimated tokens, one file per role. It is **not** evidence that the request was at fault — an `unclear` classification means the provider said nothing about it (a 5xx, a throttle, a dropped socket) — and **nothing here is masked**, so treat it as sensitive if the request was |

In `trace.jsonl`, `error` is an optional key on the `result` event: it is omitted entirely — not `null`,
not `""` — when the failure carried no readable text, so an absent `error` means "nothing readable came
back" and never "the call succeeded"; `ok` is the field that says whether it did. Masking matches keys,
not values, and the `error` message is not an argument: a tool that echoes one of its own argument values
into its failure text has that text capped at 512 characters but **not** masked. `context_tokens` is the
call's prompt size, summed over uncached input plus cache reads plus cache writes, and `call` is the
ordinal of the model call the event describes: the SDK updates its usage counter *after* the hook that
reads it, so the harvest at the end of the role's invocation supplies the final one. The **peak** is also
kept in `ledger.json` under `context_by_role` (`peak_tokens`, `last_tokens`, `calls`). `model`/`exhausted`
names the `failed-request-<role>.md` that holds the request. No activity counter moves for any `model`,
`history`, `integration`, `pipeline` or `run_report` event, and neither the traceability matrix nor the
guidance table reads them. `pipeline`/`never_ran` and `pipeline`/`completeness_unchecked` are absent from
a run whose route checked out.

The build line of `status.md` is one of `**Build:** ok`, `**Build:** failed (compiled)`,
`**Build:** failed (did not compile)`, `**Build:** failed (compilation unstated)`,
`**Build:** not attempted (no workspace to build)`,
`**Build:** not attempted (the integration pass did not finish)`,
`**Build:** unknown (nothing to build, or a failed build)` and
`**Build:** unknown (no readable exit status)`. There is **no bare `**Build:** failed`**, and of its three
forms only `failed (did not compile)` says the generated code is broken. See "A build result is not a
verification" under [Run](#run) for what each one means; a passing build always carries a note that it is
not acceptance, and every one of the eight carries at least one note. The recorded citations behind the
traceability matrix are also what the fulfilment annotation in `requirements.md` is computed from,
resolved so a criterion-level citation credits its parent requirement.

The `## Earlier halt in this run directory — <verdict>` section names the earlier halt's reason and what
happened to the file: `superseded` (moved to `HALT.superseded.md`), `kept, deliberately` (a routed
refusal, left where it is because that document is the only copy of a deterministic refusal addressed to
a human), `not this pipeline's`, `not a regular file` (a symlink or a directory under that name: nothing
read, nothing moved, nothing claimed), `stale, and it could not be moved`, or `not established`. Every
shape of it closes on what the move does **not** establish: nothing re-checked any earlier attempt's
work. **Three** of the six verdicts are rendered without anything having read a halt (`not this
pipeline's`, `not a regular file`, `not established`), so there may have been no halted attempt at all.
The provenance check that decides whether a halt is moved is **positional and content-based, not
cryptographic**: the file's first line, a reason from the ten, and this run's own `**Run:**` marker on the
line the halt writer puts it on.

A run either completes with a `status.md` or halts with a `HALT.md`. There is no silent third
outcome — that is the floor the requirements document sets, and it holds for unhandled exceptions
too. The halt reasons are `blocked_requirements`, `malformed_payload`, `design_rejected`,
`tasks_rejected`, `nothing_implemented`, `pipeline_error`, `run_cancelled`, `graph_not_completed`,
`node_never_ran` and `partial_fan_out`, ten in all; each names, in `HALT.md`, exactly what a human has to
decide. `partial_fan_out` is `task_gate` refusing a **per-story fan-out** (`AA_FAN_OUT_DEVELOPERS`, on by
default) that did not deliver every story it was assigned — a story whose child failed
`AA_DEVELOPER_RETRIES` + 1 times, named with its attempts — and the halt names which stories are absent,
why, and what the workspace holds. The setting is described in the Invariants section, under "each agent
runs exactly once".

**The exit codes, and the one rule behind them.** `0` a completed run, `1` a halted one, `2` an
operator error (bad arguments, no corpus, no container — reported before any money is spent), `130` a
cancelled one. The rule is one line: **`0` means *this attempt* wrote `status.md`**, and a
run that ends without a report of its own exits `1` — the reasons a gate routes included — **except a
cancelled one, which keeps `130`**, because that code says something `1` does not: the caller stopped the run
rather than the run stopping itself. The
command reads the run directory once, reads one fact off the run's own ledger, and has five shapes: a report
**this attempt wrote** (exit 0, `run complete`, plus the build-state note and the kept-halt note where they
apply), a halt and no report of this attempt's (exit 1, the reason on stderr), a directory it could not read
(exit 1, claiming neither), a `status.md` this attempt did not write with no halt beside it (exit 1, saying
so), and neither document (exit 1, naming what is missing). A routed gate refusal is **not an error** — it
is the pipeline deciding correctly, and nothing re-decides it — but the caller is told the run halted. A
run that *did* complete is distinguished by a note (see "What the console says") and never by a code.

**A run stopped by its caller** writes `HALT.md` with `run_cancelled`, appends a `cancelled` event to
`trace.jsonl`, rewrites `ledger.json` so the run's token counts survive on disk, and re-raises so the
caller still sees the cancellation; the process exits **130**. An exception inside the **Developer** stage
produces no halt: the run completes with `status.md` saying no build was attempted and why. Five shapes
are not covered: a `SIGTERM` (Python runs no handler for it, so nothing can be written), a *second* Ctrl-C
while the first is being handled, a cancellation arriving before the run directory exists, a Ctrl-C at an
interactive prompt (the interrupt is raised inside the answer callback rather than into the awaiting
frame, so no cancellation path runs), and a `CancelledError` raised **inside** a graph node, which the SDK
absorbs — that last one is detected after the fact, as described below.

**A graph that exceeds its own execution budget** does not raise — the SDK's limit sets a failed status
and returns — so the CLI reads the result, writes `HALT.md` with `graph_not_completed`, records every
figure it quotes in `trace.jsonl`, prints nothing on stdout and returns **1**. The result object does
**not** carry the reason the graph stopped, so the document says which step is an inference from your
configuration and never asserts that it timed out.

**A run whose own record shows that a stage never ran halts instead of reporting success.** The run
compares the stages that ran against the shape it was built with: on a mismatch it writes `HALT.md` with
`node_never_ran`, records the comparison in `trace.jsonl`, and exits 1. It is a **detector, not a
prevention**, and it reports after the money is spent. It states **two facts and one inference** — the
stage is in the shape, it is not in the record, and the record is not producible by that shape, therefore
the run did not complete — and says that **why** the stage did not run is not established. Where a
document had already been written it **declines to overwrite it**, so such a run can keep a halt whose
named reason is a gate's, or a status report with no build line; the account of those is in `trace.jsonl`
and in what the command prints.

**A completion and an earlier halt.** A completion **moves** an earlier attempt's halt to
`HALT.superseded.md` when that halt names a run-level reason, and names it in `status.md`; it **keeps** a
gate's routed refusal — `blocked_requirements`, `malformed_payload`, `design_rejected`, `tasks_rejected`,
`nothing_implemented`. So a cancelled run resumed to completion ends with **one** terminal document; a run
refused by a gate and then resumed to completion ends with two, on purpose, and the report says which is
which and why. The order matters: a run that completed and was then run again in the same directory, and
refused or interrupted on that second attempt, ends with a halt beside the earlier report and neither
naming the other. Something under the halt's name that is not a regular file (a symlink, a directory) is
reported as exactly that instead of as an absence.

For an **arm** run, the harness's report (`ARM_REPORT.md`, or `RUN_REPORT.md` for a run of the engine itself) ends with
`## Artifacts of this execution`: the prompt every arm received, a link to each arm's kept
worktree and patch with how to inspect and apply them, and the arm-X documents below with what each
holds — see *Arm runs*.

**And, additionally, under `/home/ec2-user/Lorekeeper-Artifacts/<ddmmyyyy>T<hhmm>_<task-id>/`.**
`runs/<run-id>/` is the run's working record — the files
the pipeline itself reads back — and `--run-id` is the resume key. The artifacts directory is
the **deliverable**: the documents a human is handed, beside the record of what each role passed
the next.

That root is your `artifacts_dir` — a required setting with no default; the path here is this machine's
value. It is an **absolute, machine-specific path** — outside this
checkout and outside the run workspace, which is deliberate: the deliverable is written for a human
rather than read back by the pipeline, and nothing requires it to live under the workspace. Set it
with `AA_ARTIFACTS_DIR`, or `artifacts_dir` in `autonomous_agent.toml`; the env variable
wins over the file. `AA_RUNS_DIR` is relative to
your working directory.

| | |
|---|---|
| `prompt.md` | the prompt this run was given, verbatim, with the trigger it came from and the run's mode; it is written **before** the graph is invoked rather than by a role, so it is present even for a run that halts at the first gate. The prompt is delimited by explicit `BEGIN PROMPT` / `END PROMPT` marker lines — the provenance line and a computed map of which lines hold what are **above** the opening marker, and nothing follows the closing one — so parse it back with `ledger.prompt_from_document` rather than by hand, since a prompt may contain a rule, a fence, or a marker line of its own |
| `requirements.md`, `design.md`, `tasks.md` | the three documents, saved here as each is completed. `requirements.md` is written twice: once as the Business Agent authored it, then again by the run report with the fulfilment markers added, under the same name and in both roots, so the deliverable copy is the annotated one |
| `business_to_sa.md` | what the Business Agent handed the Solutions-Architect |
| `sa_to_dev.md` | what the Solutions-Architect handed the Developer: the `design_gate` **hand-off note** — the verdict, the guidance and the file index — because the design and the requirements are pages under the run's `shared/` and the design is `ledger["design"]` |
| `sa_to_dev.slices.md` | **only on a fan-out run** (`AA_FAN_OUT_DEVELOPERS`, on by default): what each Developer child was actually handed, one section per user story — the child's **story note**, naming its story page, the pages of the requirements it cites, `delivery.md`, `design/blast_radius.md` and `design/guidance.md`, with the instruction to `shared_read` them before planning. It exists because `sa_to_dev.md` records what the *node* received and no child received that; with one Developer agent nothing is written |
| `handoffs/<stem>/invocation-<n>.md` | a role's later message-loop passes, kept out of the aggregate a human opens but not discarded |

The two role-to-role handoffs are recorded by an agent-level hook rather than written by this codebase:
Strands assembles a node's input inside the Graph as a list of content blocks and stores it nowhere, so a
hook on the receiving agent is the only place those bytes exist. `sa_to_dev.slices.md` is the exception
and is written directly, because a hook on the `developer` node sees what the *node* was handed and each
child was handed something narrower — one writer and one file, so no story id ever reaches a path.

The directory name is `<ddmmyyyy>T<hhmm>_<task-id>` — e.g. a run of
`propagate-shared-entity-v2` started at 10:42 on day 17 of month 08 of year 2026 becomes
`17082026T1042_propagate-shared-entity-v2`. The `task-id` comes from the benchmark harness;
a CLI run has no task, so it falls back to the run id (`cli-<sha1(prompt)[:8]>`). Two honest
caveats, both known rather than accidental:

- **It does not sort chronologically.** Day-first means `17082026T1042` sorts *before*
  `01092026T0900`. Nothing globs these in order; `%Y%m%dT%H%M` is the one-line fix if that
  ever matters (`EXECUTION_DIR_STAMP` in `config.py`).
- **It is UTC, not local time.** A directory name is a record, so two machines in different zones
  must not disagree about which of two runs came first, and no name may be minted twice inside a
  DST-repeated hour. The cost is that the stamp will not match your shell's `date` unless you are
  on UTC.

Minute resolution plus a task id is not unique — a `--dry-run` or a blocked trial returns in
seconds — so a second execution in the same minute takes `-2`, then `-3`, rather than merging two
executions' handoffs into one unreadable directory. A `resume` writes into the *original*
directory: the resolved path is recorded in the ledger, never recomputed from the clock.
## Test

```bash
./.venv/bin/python -m pytest -q tests         # the product suite; the harness tests are in
                                             # tests/harness/; 1 live test is deselected
./.venv/bin/python -m pytest -m live         # needs real Bedrock and a corpus (plus a container
                                             # runtime and either an image or a running container,
                                             # only when AA_IMPLEMENT_CODE is on)
```

Markers: `unit` (fast, hermetic), `integration` (multi-component, still hermetic), `live`. The
`live` test is excluded by `addopts` rather than by an unset variable, so a machine with
credentials present spends no money on a bare `pytest`.

**Run the suite right after a paid run, and expect it to have moved.** A paid run grows a corpus
parts of the suite deliberately glob (the recorded runs' `aa-runs/*` directories — the rewrite note inside
`tests/unit/test_dev_pool.py::test_the_measured_width_and_shape_of_the_real_designs` records why),
so the counts above are measurements rather than stable facts, and a red test on an untouched
tree right after a run usually means a test helper's assumption met a new *legal* artifact. Fix
the helper to mirror the contract, never the artifact; the full reading rule is in `docs/gotchas.md` §Instruments and accounting.

## Arm runs

The arm harness (`autonomous_agent/harness/`, engine `autonomous_agent/harness/arm_run.py`) runs an
**arm** on a prompt against a registered corpus: **A** is one Claude Code agent without the Lorekeeper
store, **B** is the same agent with the store and an instruction to consult it first, **X** is this
pipeline with `implement_code` on. The harness owns the launch, the containment of each arm (one
container per trial locally, one session per arm on AgentCore), the MCP wiring, the dependency caches,
the build-and-test gate after the arm ends, the accounting (tokens at the Bedrock list price), the run
record and the run report.

An arm from a typed prompt (a paid run unless `--dry-run`):
`./.venv/bin/python local_arm_run.py -B --hyperspace <id> --prompt "<your prompt>"` locally,
`./.venv/bin/python -m extensions.agentcore.client arm -B --hyperspace <id> --prompt "<your prompt>" --wait`
on AgentCore (`--space <space id>` for one repository). The corpus is registered on first use and, on
AgentCore, its clones are sent once - no `add-corpus` step. `-A`, `-B`, `-X` select the arm; several may
be given. `docs/operator-guide.md` → *Invoking an arm: local or AgentCore*.

A corpus registered ahead of time, with no code edit:
`./.venv/bin/autonomous-agent list-corpus`, `./.venv/bin/autonomous-agent add-corpus --hyperspace <id>`
(or `--space <space id>`; several hyperspaces: `add-corpus <name> --hyperspace A --hyperspace B`), then
`--corpus <that name>` on the launch; `publish-corpus <name>` ships private repositories to AgentCore,
`unpublish-corpus <name>` removes them from there, `remove-corpus <name>` deletes a registration with its
clone cache (`--keep-cache` keeps it). There is no default corpus: a launch names `--hyperspace`,
`--space` or `--corpus`. `docs/operator-guide.md` → *Registering a corpus from the store*.

What a run leaves: `runs/arm-<arms>-<stamp>/` under the checkout (`[harness] runs_dir`) with
`trials.jsonl` (one row per arm: status, duration, list cost, tool usage, the gate result),
`diff-<arm>-1.patch`, the arm's stream, `run-meta.json` and the report `ARM_REPORT.md`; for arm X the
pipeline's own run directory is `aa-runs/<task>-x-<trial>/` inside it. A run of the engine itself
(`./.venv/bin/python -m autonomous_agent.harness.arm_run`) has the id `run-<task>-<stamp>` and the report
`RUN_REPORT.md`. Every default is a key of `[harness*]` in `autonomous_agent/defaults.toml`. The arm
image is built by `autonomous_agent/harness/arm_image/build.sh`.

## Layout

```
autonomous_agent/
  cli.py              run / resume, the one Lorekeeper client a run holds open, and
                      the four ordered checks after the graph returns: was it
                      cancelled, did it say it finished, did every stage in it
                      actually run, and — if that last question could not be
                      answered — a record saying so. Also the exit code: 0 only
                      when *this attempt* wrote status.md, which the run report
                      records in ledger.json and the directory cannot say
  graph.py            the Strands graph — acyclic, one node per role, every routing
                      condition; the shape is what enforces "each node runs once".
                      The developer node is one agent, or one per user story when
                      the fan-out is on (the default) — chosen at build
                      time, at one add_node line, so the ids and edges are the same
  config.py           settings, per-role model resolution, the implement switch
  contracts.py        the Pydantic artifacts each role must emit — and where the
                      architect is told what a component id looks like:
                      IntegrationPoint.evidence carries a description, an example
                      and a pattern, because this schema is itself the
                      forced-output tool definition the model fills and a field
                      validator is invisible in it. The validator is the only
                      enforcement: a description reduces how often the field
                      arrives malformed and closes nothing. All ten optional list
                      fields accept null as "none given" and store the empty list,
                      because Strands advertises every field with a default as
                      nullable; omitting one yields the same empty list. The
                      coercion wraps neither a lone object nor a bare string, and
                      null on a required list field is refused
  ledger.py           run state, and both on-disk roots: runs/<id>/ (what the
                      pipeline reads back) and the per-execution artifacts dir
  activity.py         per-role tool and turn counters, the token usage harvested
                      after each model call, the per-call audit events the
                      counters are recountable from, and the recount itself
  history.py          detects and repairs an orphaned tool call in a role's own
                      conversation before the request carrying it is sent, and
                      records that it did, through activity.py's single emit —
                      which is where the never-raise, redaction and size guards
                      on every trace.jsonl line live
  nodes/              deterministic nodes: req_gate, design_gate, task_gate,
                      workspace (path verification), diff (the rendered change),
                      escalate / run report, the four run-level halt writers and
                      the reader that answers what reason this run's own HALT.md
                      names (terminal.py) — and integration.py, the frame that
                      catches a failure inside the integration pass, records it in
                      trace.jsonl and reports it, so the run still writes its
                      status.md. Developer only; wrapping a second role fails a
                      test. It is the third module here that reads SDK internals,
                      after history.py and roles/sandbox.py, and the reason the
                      strands-agents pin is as narrow as it is.
                      dev_pool.py is the other exception: the per-story developer
                      fan-out, reached only when AA_FAN_OUT_DEVELOPERS is on (the
                      default) — the slicing and plan-merging are pure functions,
                      the dispatcher around them runs the agents
  roles/              role construction — prompt + model + scoped tools + guardrail
  grounding/          Lorekeeper MCP client, tool scoping, the role prompts, and
                      guidance.py — the Lorekeeper-first authoring guidance layer
                      research.py and research_dispatch.py — the distributed
                      research of the Architect and the Business Agent: the
                      ResearchDigest contract, the
                      overlap, the gaps and the role-keyed records (pure, a
                      leaf), then the dispatcher engine and the dispatch_research
                      tool each dispatching role holds
  guidance/           steering/  the fallback guidelines per authoring role
                      specs/     a finished example of each document
  guardrails/         the backstop hook: the tool allowlist, for every role, and
                      the workspace path jail — which bounds the Developer. The
                      Developer has no path check at all; it is bounded by its
                      container and the one directory mounted into it
  triggers/           CLI prompt and Jira ticket seeds
  harness/            the arm harness: launch, containment, MCP wiring, caches, the
                      build-and-test gate, accounting, run record and run report
                      (engine arm_run.py; arm_image/ builds the arm image)
local_arm_run.py      an arm from a typed prompt, on this machine

runs/                 written at run time: one directory per run id (AA_RUNS_DIR)

not in the checkout — the per-execution artifacts root is an absolute path (your `artifacts_dir`,
a required setting):
/home/ec2-user/Lorekeeper-Artifacts/
                      written at run time: one directory per execution, named
                      <ddmmyyyy>T<hhmm>_<task-id> — the four documents (three
                      authored, plus prompt.md) and the handoff prompts between roles. AA_ARTIFACTS_DIR (or
                      artifacts_dir in autonomous_agent.toml) moves this root

.mcp.json.template    copy to .mcp.json and fill in — step 2
```

The pytest-based live test is `tests/live/test_live_pipeline.py` (marker `live`, deselected by
default) — it runs the *pipeline* against a real server, real buckets and Bedrock, so `pytest`
stays hermetic and free.