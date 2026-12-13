# Operator guide

This guide tells an operator what the project is, how to set it up on one machine or on Amazon
Bedrock AgentCore, how to configure it, how to run it, and how to read what a run leaves behind.

## What this project is

The project turns a requirement written in plain language into a specification and, when asked,
into working code across one or many repositories. It does that with a pipeline of agents - a
Business Agent, a Solutions-Architect and Developers - that read a knowledge graph of the existing
code, the **Lorekeeper store**, before they write anything. The project also runs the same
prompt three ways (the **arms**) so the pipeline can be compared with a single coding
agent, with and without the store. Everything runs either in containers on one machine or as
sessions on Amazon Bedrock AgentCore.

## Terms

| Term | Meaning |
|---|---|
| **Lorekeeper store** | The knowledge graph of the ingested repositories: components, dependencies, call chains, documents. Agents query it through the Lorekeeper MCP server. |
| **Space** | One ingested repository at one branch, for example `billing-service@main`. |
| **Hyperspace** | A named group of spaces that belong together, for example every repository of one product. |
| **Corpus** | The set of repositories a run works on. It is registered from the store, by a launch that names a hyperspace or with `add-corpus`. |
| **Arm** | One way of carrying out a prompt. A run launches one arm or several. |
| **Arm A** | One Claude Code agent, without the Lorekeeper store. The reference arm. |
| **Arm B** | The same agent with the Lorekeeper store and an instruction to consult it first. |
| **Arm X** | This project's pipeline: Business Agent, Solutions-Architect, one Developer per story, then an integration pass over the whole tree. |
| **Typed prompt** | A requirement you type on the command line. |
| **Gate** | The build-and-test check after an arm ends. It builds the repositories the arm changed, runs their tests and compares the result with a baseline taken before the change. |
| **Local** | The `docker` backend: every role and arm runs in a container on this machine. The default. |
| **AgentCore** | The `agentcore` backend: every role and arm runs as a session of a runtime deployed on Amazon Bedrock AgentCore, with a shared file system for run records. |
| **Run directory** | The directory a run writes: diffs, the per-arm rows (`trials.jsonl`), the report, and for arm X the pipeline's documents. |

## Requirements

### A local machine

- **Python 3.14** and a virtual environment for this project.
- **A container runtime** (Docker). Roles, arms, the sandbox and the gate all run in containers.
- **Free disk:** a launch is refused below 40 GB free where runs are written (`[local.harness] min_free_disk_gb`).
- **AWS credentials** that can invoke the models on Amazon Bedrock in your region and read the store's buckets.
- **A Lorekeeper installation with an ingested store.** A run is refused when the store is empty.
- **The images**, built once and after every change of the code they carry:
  `autonomous_agent/images/build.sh` (the four role images) and `autonomous_agent/harness/arm_image/build.sh` (the arm image).
- **An ECR registry** in your account, and credentials that may create repositories in it and push
  to it. Every build pushes the images it builds there and builds each child image on the parent
  it pushed, so no parent image is taken from another registry. The registry is
  `<account-id>.dkr.ecr.<region>.amazonaws.com` of `[agentcore.deploy]`, or `[harness.images] registry`
  (`AA_IMAGE_REGISTRY`) when you build without that table. A build with no registry is refused
  before it starts.
- **For a Node corpus:** the public `node:<major>-bookworm` images of the majors listed in
  `[toolchains.node] gate_majors`.
- **`uv`**, when `.mcp.json` lists a server started with `uvx`.

### AgentCore

- An AWS account and region where AgentCore Runtime is available.
- An existing VPC with at least two private subnets in different zones. Their egress must reach
  Bedrock, ECR, S3, STS, CloudWatch Logs, X-Ray and the AgentCore data plane. `deploy plan` lists
  the endpoints that are missing; it creates none.
- The local requirements above on the machine you deploy from, plus the AgentCore extra:
  `./.venv/bin/pip install -e '.[agentcore]'`.
- An identity allowed to create ECR repositories, an EFS file system with access points, IAM
  roles, AgentCore runtimes and their endpoints.

## The Lorekeeper store

Every arm except A, and every role of arm X, reads the store through the Lorekeeper MCP server.
There are two ways to run that server.

### Preferred: the server on AgentCore, behind a gateway

Lorekeeper ships an extension that deploys its MCP server as an AgentCore Runtime behind an
AgentCore Gateway. One shared server then answers every agent over HTTPS, and no agent needs the
store's buckets or a Lorekeeper checkout. The full procedure is in the Lorekeeper project,
`docs/AGENTCORE_GW_DEPLOYMENT.md`. In short, from the Lorekeeper checkout with its virtual
environment active:

```bash
lorekeeper list-spaces                                        # what the gateway will serve
python -m extensions.agentcore.gateway.cli status             # proves the credentials and region
python -m extensions.agentcore.gateway.cli deploy             # builds the image, creates or updates the stack
python -m extensions.agentcore.gateway.cli smoke              # lists the tools through the gateway
python -m extensions.agentcore.gateway.cli client-config      # prints the .mcp.json block and the caller policy
```

**What it creates.** One CloudFormation stack with the runtime, the gateway, the gateway target
and two IAM roles, and one ECR repository for the image. The store itself (the knowledge-base
bucket, the vector bucket, the embedding model) already exists and is not changed.

**Permissions.**

| Who | Needs |
|---|---|
| The identity that deploys | CloudFormation change sets on the stack; IAM role creation and `iam:PassRole` for the two roles; ECR repository creation and image push; the AgentCore control-plane actions for runtimes, gateways and gateway targets; `sts:GetCallerIdentity`. |
| The runtime's execution role (created by the stack) | Pull from ECR, write logs and traces, read the knowledge-base bucket, query the vector index, invoke the embedding model. |
| The gateway's service role (created by the stack) | `bedrock-agentcore:InvokeAgentRuntime` on that one runtime. |
| Every identity that calls the gateway | `bedrock-agentcore:InvokeGateway` on the gateway. Nothing on S3 or Bedrock. |

The caller policy is one statement: allow the action `bedrock-agentcore:InvokeGateway` on the
resource `arn:aws:bedrock-agentcore:<region>:<account-id>:gateway/<gateway-id>`. `client-config`
prints it filled in.

**`.mcp.json`.** The gateway accepts requests signed with AWS credentials. The agent starts a
small proxy that signs each request with the credentials of the machine it runs on, so there is
no token and no login:

```json
{
  "mcpServers": {
    "lorekeeper-gw": {
      "command": "uvx",
      "args": [
        "mcp-proxy-for-aws@latest",
        "https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp",
        "--service", "bedrock-agentcore",
        "--region", "<region>"
      ],
      "env": { "AWS_PROFILE": "<profile>" }
    }
  }
}
```

Leave the `env` block out when the machine's default identity is the one that should sign.

### Alternative: a local server

The agent starts `lorekeeper serve` as a child process on the same machine. The server then needs
the store's settings and credentials that can read the buckets:

```json
{
  "mcpServers": {
    "lorekeeper": {
      "command": "<path-to-lorekeeper>/.venv/bin/lorekeeper",
      "args": ["serve"],
      "env": {
        "LOREKEEPER_S3_KB_BUCKET": "<knowledge-base-bucket>",
        "LOREKEEPER_S3_VECTOR_BUCKET": "<vector-bucket>",
        "LOREKEEPER_AWS_REGION": "<region>",
        "LOREKEEPER_AWS_PROFILE": "<profile>"
      }
    }
  }
}
```

`.mcp.json.template` at the checkout root is the copy to start from: `cp .mcp.json.template .mcp.json`,
then fill in the placeholders. `.mcp.json` is not committed.

### What the arms and roles of this project use

Arm B and the roles of arm X read the Lorekeeper server that `[mcp_servers.lorekeeper]` of the
project configuration declares. Arm A is never given a Lorekeeper server.

| `transport` | What arm B and the roles of arm X do |
|---|---|
| `"stdio"` (the default) | Each starts its own Lorekeeper server inside its container or session, against the same store: locally the interpreter named by `lorekeeper_python`, on AgentCore the server installed in the image, reading the bucket named in `[agentcore.deploy.store]`. |
| `"http"` | Each calls one hosted server, a gateway or a runtime on AgentCore, with requests signed by its own AWS identity. See the next section. |

A server entry in `.mcp.json` whose name starts with `lorekeeper` (for example `lorekeeper-gw`)
serves your own agents and tools on this machine and is not handed to an arm, so that arm A stays
without the store. Every other server listed in `.mcp.json` is granted to all arms alike.

### Pointing the arms at a hosted server

Arm B and the roles of arm X call the hosted server with signed requests instead of starting their
own. Arm A still gets no Lorekeeper server.

**The declaration**, in `autonomous_agent.toml`:

```toml
[mcp_servers.lorekeeper]
transport = "http"
url = "https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp"
tool_prefixes = ["<target-name>___"]
```

- `transport`: `"http"` is a hosted server; `"stdio"`, the default, is a server started as a child process.
- `url`: the address of the hosted server.
- `tool_prefixes`: the prefix the gateway puts before each tool name, which is the gateway target's
  name followed by three underscores. Agents see the names without it.
- `region`, `service`, `target`, `arn`: optional, taken from the URL when left out (`service` is
  `bedrock-agentcore`). `target` (`"gateway"` or `"runtime"`) and `arn` are needed only for an
  address that is not an AgentCore gateway's or runtime's own.

A server on an AgentCore runtime is declared with the runtime's invocation URL,
`https://bedrock-agentcore.<region>.amazonaws.com/runtimes/<url-encoded runtime ARN>/invocations`.
Its callers need `bedrock-agentcore:InvokeAgentRuntime` on the runtime and its endpoints; the
callers of a gateway need `bedrock-agentcore:InvokeGateway` on the gateway.

**Steps.**

1. Declare the server in `autonomous_agent.toml`, as above.
2. See the action, the resource, the roles and what would change:
   ```bash
   ./.venv/bin/autonomous-agent mcp-access --dry-run
   ```
3. Apply it to the deployed execution roles:
   ```bash
   ./.venv/bin/autonomous-agent mcp-access
   ```
   The command is safe to repeat. It also removes a grant whose server is no longer declared.
4. When the command says the identity used for local runs is refused, grant that identity the
   statement the command prints. The command never edits that identity.
5. Rebuild the local images and redeploy, so the agents carry the code:
   ```bash
   .venv/bin/python -m extensions.agentcore.deploy update --only business,architect,developer,arm,orchestrator
   ```
6. Launch as usual. The pre-run check refuses, before anything is spent and each with the fix: a
   wrong declaration, a server that cannot be reached, a refused caller, a missing tool, and a
   hosted server that does not list the spaces of the store named in the environment.

**Who needs what.**

| Where the agents run | Who needs the grant | Who grants it |
|---|---|---|
| AgentCore | The execution roles of the runtimes | `mcp-access` |
| A laptop with a profile, or an EC2 instance | That identity | Its administrator, with the statement `mcp-access` prints |
| Both | The server must be reachable: a VPC endpoint for `com.amazonaws.<region>.bedrock-agentcore.gateway`, or NAT egress | `mcp-access` reports a missing endpoint and never creates one |

**Other servers, per arm.** A table under another name declares another server and the arms that
get it:

```toml
[mcp_servers.team-docs]
transport = "http"
url = "https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp"
tool_prefixes = ["<target-name>___"]
tools = ["search", "read_page"]
arms = ["a", "b", "x"]
```

`arms` lists the arms the server is granted to; all three is the default. `tools` lists the tools
the arms may call; an empty list is every tool. A server started as a child process is declared
with `command`, `args` and `env` instead of `transport` and `url`. The servers of `.mcp.json`
still go to every arm, and a name declared in both files is taken from the toml. A server whose
name starts with `lorekeeper` is never given to arm A. Inside the contained role sessions of arm X
only the Lorekeeper server is available; the other servers reach the roles the harness builds in
its own process.

## Choosing local or AgentCore

| | Local | AgentCore |
|---|---|---|
| Where it runs | Containers on this machine | Sessions of the deployed runtimes |
| Setup | Build the images | Build the images, then deploy five runtimes into your VPC |
| Run records | `runs/<run>` on this machine | `/mnt/aa/runs/<invocation>` on the shared file system; fetched with the client |
| How to select | The default (`agent_backend = "docker"`) | The `extensions.agentcore.client` commands, or `--backend agentcore` on the harness |
| Good for | Development, a first run, small tasks | Running without tying up a machine, several runs side by side, a shared record |

The pipeline, the arms, the gate and the scoring are the same on both. Commands for both are in
*Invoking an arm: local or AgentCore*.

## Setting up locally

1. **Lorekeeper.** Install it from its own README, ingest your repositories, and note the path of
   its virtual environment.
2. **`.mcp.json`.** `cp .mcp.json.template .mcp.json` and fill in the store's values as *The Lorekeeper store* describes.
3. **This project.**
   ```bash
   python3.14 -m venv .venv
   ./.venv/bin/pip install -e '.[dev]'
   ```
4. **The operator file.** Create `autonomous_agent.toml` at the checkout root with the three
   must-have keys (see *Configuration*). `autonomous_agent.example.toml` documents every key.
5. **Credentials.** Put the model-service and store credentials in `.env`; it is read from the
   directory you run from. Never commit it.
6. **Images.**
   ```bash
   autonomous_agent/images/build.sh
   autonomous_agent/harness/arm_image/build.sh
   ```
   Each image must print `smoke <tag> ok`.
   Each script logs Docker in to the registry, creates a missing repository, and pushes every
   image after its smoke as `<registry>/aa/<image name>`; the role images are built on the base
   image it pushed. Containers still start by the local names (`aa-developer:2026-09`, `aa-arm:2026-09`).
7. **Check without spending.**
   ```bash
   .venv/bin/python -m autonomous_agent.project_config check
   .venv/bin/python local_arm_run.py -B --prompt "say hello" --dry-run
   ```
   The dry run ends with `dry run: preflight passed, no model invoked, no trial run`.

Your own repositories need no separate step: the first launch with `--hyperspace <id>` registers them
(see [Invoking an arm: local or AgentCore](#invoking-an-arm-local-or-agentcore)).

## Deploying to AgentCore

1. **Complete the local setup**, including the images.
   `extensions/agentcore/images/build.sh` (run by `apply` and `update`) pulls each parent image from
   the registry, so the role and arm images must have been built and pushed first.
2. **Write the deploy table** in `autonomous_agent.toml`:
   ```toml
   aws_profile = "<profile>"

   [agentcore.deploy]
   region    = "<region>"
   account   = "<account-id>"
   vpc_id    = "<vpc-id>"
   subnets   = ["<subnet-id-1>", "<subnet-id-2>"]
   image_tag = "<tag>"

   [agentcore.deploy.store]
   LOREKEEPER_S3_KB_BUCKET     = "<knowledge-base-bucket>"
   LOREKEEPER_S3_VECTOR_BUCKET = "<vector-bucket>"
   LOREKEEPER_AWS_REGION       = "<region>"
   ```
3. **Plan, then apply.**
   ```bash
   set -a; . ./.env; set +a
   .venv/bin/python -m extensions.agentcore.deploy plan      # what apply would create; missing VPC endpoints
   .venv/bin/python -m extensions.agentcore.deploy apply     # creates what the state lacks; safe to repeat
   .venv/bin/python -m extensions.agentcore.deploy status    # runtimes, versions, endpoints, log groups
   ```
   `apply` creates the image repositories, the shared file system with its access points, the
   runtime roles, the memory, and five runtimes (business, architect, developer, arm, orchestrator)
   with their `live` endpoints. Every resource is recorded in `extensions/agentcore/deployment.json`.
   A plugin the orchestrator must carry is named in `[agentcore.deploy] extra_dists` - a list of
   directories of the checkout, each with its own `pyproject.toml`. `apply` and `update` pass them
   to the image script, which installs them into the orchestrator image only; `plan` prints one
   line per directory. `AA_IMAGE_EXTRA_DISTS` (colon-separated), when set, replaces the list.
4. **For a Maven corpus, publish the dependency snapshot once:**
   ```bash
   .venv/bin/python -m extensions.agentcore.deploy publish-m2-snapshot <snapshot-directory>
   ```
5. **After a code change**, rebuild the local images, then:
   ```bash
   .venv/bin/python -m extensions.agentcore.deploy update --only business,architect,developer,arm,orchestrator
   ```
   `update` rebuilds and pushes the named images, makes a new runtime version and re-points `live`.
   `rollback --only <runtime> --version <n>` re-points it back. `destroy` removes everything.

**Launching without deploying.** `apply` records the deployment in
`extensions/agentcore/deployment.json` of the checkout it ran in, and the client finds the
orchestrator runtime there. The record is not tracked, so a second checkout or an unpacked copy
has none and the client refuses with `no orchestrator runtime ARN`. On such a machine either copy
`deployment.json` into `extensions/agentcore/`, or name the runtime in `autonomous_agent.toml`:
```toml
aws_profile = "<profile>"
orchestrator_runtime_arn = "<runtimes.orchestrator.arn of the record>"
```
`--runtime-arn`, the record and `AA_AGENTCORE_RUNTIME_ARN_ORCHESTRATOR` each win over the key. The
machine still needs the local setup and the profile of the deployment's account; `deploy` commands
need the record.

Your own repositories need no separate step: the first `client arm` launch with `--hyperspace <id>` registers
them on this machine and sends their clones to the shared file system.

The deploy and the client print `aws profile: <name> (<source>)` first, and the deploy refuses a
session whose account is not the configured one. Only the credentials' expiry is printed.

## Configuration

**One committed file holds every default:** `autonomous_agent/defaults.toml`. Every key has a
short comment on the line above it. You never edit it.

**Your overrides go in `autonomous_agent.toml`** at the checkout root (not committed). It is a
sparse file in the same shape: write only the keys you change.

**Layering, lowest first:** the project file, then your `autonomous_agent.toml`, then environment
variables, then command-line flags and AgentCore launch overrides.

**Three scopes.** A key outside `[local]` and `[agentcore]` applies everywhere. A key inside
`[local]` or `[agentcore]` replaces the same key in that environment only. To change a value the
project file scopes, write it in your own `[local]` or `[agentcore]` table.

**Keys you must set.** They have no default, and a run or a deploy is refused, before anything is
spent, with a message that names the key:

| Key | Variable | What it is |
|---|---|---|
| `lorekeeper_python` | `LOREKEEPER_PYTHON` | The interpreter of the Lorekeeper virtual environment on this machine |
| `aws_region` | `AWS_REGION` | The region of the model calls |
| `artifacts_dir` | `AA_ARTIFACTS_DIR` | The directory that receives each execution's documents |
| `[agentcore.deploy]` `region`, `account`, `vpc_id`, `subnets`, `image_tag` | - | Where and what a deploy creates (AgentCore only) |
| `[agentcore.deploy.store]` `LOREKEEPER_S3_KB_BUCKET` or `LOREKEEPER_LOCAL_KB_DIR` | - | The store the hosted sessions read (AgentCore only) |

A minimal operator file for local runs:

```toml
lorekeeper_python = "<path-to-lorekeeper>/.venv/bin/python"
aws_region        = "<region>"
artifacts_dir     = "<directory-for-documents>"
```

**See what is in force, and where each value came from:**

```bash
.venv/bin/python -m autonomous_agent.project_config show --env local --origin
.venv/bin/python -m autonomous_agent.project_config show --env agentcore --origin
.venv/bin/python -m autonomous_agent.project_config check
```

`check` also names keys of your file that nothing reads.

**Settings an operator most often looks at.** Each is a key of the project file; the variable
overrides it for one launch.

| Setting | Key | Variable | Default |
|---|---|---|---|
| Model of every role and arm | `[models] default` | `--model` on a launch | Claude Fable 5.2 |
| Reasoning effort of every role | `[models] effort` | `AA_EFFORT` | `medium` |
| One role's model settings | `[models.<role>]` | - | the `[models]` values |
| Write code, or documents only | `implement_code` | `AA_IMPLEMENT_CODE` | `false` for a pipeline run; arm X always implements |
| One Developer per story | `fan_out_developers` | `AA_FAN_OUT_DEVELOPERS` | `true` |
| Developers at once | `max_concurrent_developers` | `AA_MAX_CONCURRENT_DEVELOPERS` | 10 locally; `0` (unbounded) on AgentCore |
| Retries of a failed Developer | `developer_retries` | `AA_DEVELOPER_RETRIES` | 2 |
| Researchers at once | `max_concurrent_researchers` | `AA_MAX_CONCURRENT_RESEARCHERS` | 10 locally; 8 on AgentCore |
| Research jobs per dispatch | `research_max_jobs` | `AA_RESEARCH_MAX_JOBS` | 8 |
| Research dispatches per design role | `research_max_dispatches` | `AA_RESEARCH_MAX_DISPATCHES` | 1 |
| Business research digests handed to the Architect | `research_business_digests` | `AA_RESEARCH_BUSINESS_DIGESTS` | `true` |
| Research jobs per repository the questions name | `research_jobs_per_repository` | `AA_RESEARCH_JOBS_PER_REPOSITORY` | 2 (`0`: no repository cap) |
| The Architect may read the working copy | `design_source_read` | `AA_DESIGN_SOURCE_READ` | `false` |
| Stories of one in-module dependency chain merged into one | `merge_module_chain_max` | `AA_MERGE_MODULE_CHAIN_MAX` | 3 (`0`: off) |
| Criteria per clause of the ask before the Business Agent is asked once | `criteria_per_clause_max` | `AA_CRITERIA_PER_CLAUSE_MAX` | 3.0 (`0`: off) |
| One re-ask of a story description over its budget | `description_budget_reask` | `AA_DESCRIPTION_BUDGET_REASK` | `true` |
| Identical failures before a derived tool is withdrawn for the run | `tool_failure_limit` | `AA_TOOL_FAILURE_LIMIT` | 2 (`0`: off) |
| Seconds a story may wait inside a request before the design gate notes a `held_request` finding | `held_request_seconds` | `AA_HELD_REQUEST_SECONDS` | 30 (`0`: off) |
| The preflight publishes a build recipe that sessions and the gate use | `build_recipe` | `AA_BUILD_RECIPE` | `true` |
| Seconds one researcher may run | `research_timeout` | `AA_RESEARCH_TIMEOUT` | 900 |
| Seconds the whole pipeline may run | `execution_timeout` | `AA_EXECUTION_TIMEOUT` | 3,600 |
| Most seconds that budget may grow to | `execution_ceiling` | `AA_EXECUTION_CEILING` | `0` (no growth) |
| Seconds reserved per level of story depth | `story_floor_s` | `AA_STORY_FLOOR_S` | 1,200 |
| Seconds reserved for the integration pass | `integration_floor_s` | `AA_INTEGRATION_FLOOR_S` | 900 |
| Arm X's budget in an arm run | `[harness] arm_x_budget_s`, `arm_x_ceiling_s` | - | 8,700 growing to 12,600 |
| An agent arm's time limit | `[harness] agent_arm_timeout_s` | `--agent-timeout` | 5,400 locally; 9,000 on AgentCore |
| Guardrail refusals before a stage ends | `max_soft_refusals` | `AA_MAX_SOFT_REFUSALS` | 3 |
| Measure the tests before any change | `test_preflight` | `AA_TEST_PREFLIGHT` | `true` |
| Telemetry detail | `observability_detail` | `AA_OBSERVABILITY_DETAIL` | `detailed` |
| ECR registry the image builds push to | `[harness.images] registry` | `AA_IMAGE_REGISTRY` | the registry of `[agentcore.deploy] account` and `region` |

**Two AWS identities.** The model calls use the session's own credentials. The Lorekeeper server
on this machine may use a different profile, named by `LOREKEEPER_AWS_PROFILE`, when the store is
in another account. Containers never receive a profile; the store identity travels to them as
temporary credentials.

**Your file travels.** A role container receives your keys; on AgentCore the client sends them
with the launch (`operator file: <n> keys forwarded`). Machine-only keys - the interpreter, the
profile, paths, the deploy table - stay behind. No image rebuild is needed for a changed key.

The complete list of keys, and the rules for less common overrides, are in *Project configuration file*.

## Invoking an arm: local or AgentCore

Run every command from the checkout root. Local commands need the images; AgentCore commands need
the runtimes `READY` and the profile of the deployment: `aws_profile` of `autonomous_agent.toml`, or
`AWS_PROFILE` in the environment, which overrides it.
A run ends with one verdict line, `run: PASS` or `run: FAIL - <reason>`, and one line
per arm with its duration, list cost and gate result. An AgentCore command prints the invocation
id first; `client status`, `client report`, `client logs` and `client cancel` take
`--invocation-id <id>`, and `client list` lists the invocations.

**The commands.**

| Arm | Local | AgentCore |
|---|---|---|
| A, B or X, your prompt only: the store names the code | `.venv/bin/python local_arm_run.py -B --prompt "<your prompt>"` | `.venv/bin/python -m extensions.agentcore.client arm -B --prompt "<your prompt>" --wait` |
| A, B or X, your prompt, your hyperspace (preferred) | `.venv/bin/python local_arm_run.py -B --hyperspace <id> --prompt "<your prompt>"` | `.venv/bin/python -m extensions.agentcore.client arm -B --hyperspace <id> --prompt "<your prompt>" --wait` |
| A, B or X, your prompt, a registered corpus | `.venv/bin/python local_arm_run.py -B --corpus <name> --prompt "<your prompt>"` | `.venv/bin/python -m extensions.agentcore.client arm -B --corpus <name> --prompt "<your prompt>" --wait` |
| X, your prompt, design only | `./.venv/bin/autonomous-agent run --prompt "<your prompt>"` | `.venv/bin/python -m extensions.agentcore.client run --requirements "<your prompt>" --wait` |

**A prompt alone: the store names the code.** A launch of `local_arm_run.py` or `client arm` that gives none of
`--hyperspace`, `--space` and `--corpus` asks the store once which repository the prompt is about and runs on the
hyperspace that holds the first one it names (on that repository alone when no hyperspace holds it). One line says
what was chosen: `source: hyperspace <id> (chosen by the store from the prompt: <space>; next: …)`. From there the
launch is the one `--hyperspace <id>` makes. The store is not guessed for: when it cannot be asked, names no
repository, or names one that several hyperspaces hold, the launch is refused in one line that lists the
hyperspaces and the options to type. Where a default corpus is configured (`[harness] corpus`), a launch that
names no source runs on it and the store is not asked.

**Where the code comes from, and how it is laid out.** Every repository is fetched from the address the store
records for its space, at the commit the store ingested: a remote URL, or a local git directory when it is on
this machine and holds that commit (`--url-base <https://host/org/>` replaces local addresses with remotes). A
hyperspace of several spaces is a many-repository corpus; a hyperspace of one space, like `--space`, is that one
repository - a mono corpus when it is a Maven repository. A registration never takes a directory of the corpus
cache that is not its own: when one named like the source is already there, the corpus is registered as
`<id>-hyperspace` and the launch says `registered as <name>`.

**Your own repositories: name the hyperspace.** `--hyperspace <id>` (or `--space <space id>` for one
repository) on `local_arm_run.py` and on `client arm` runs the arm on the repositories of that hyperspace of the
store. No `add-corpus` step is needed: the first launch registers the corpus as `add-corpus` would (it reads the
store, checks access, fetches every repository at its pin and prints the same lines), and every later launch
reuses that registration. On AgentCore the launch also sends the clones to the shared file system, once per
registration (`--no-publish` sends none and leaves the runtimes to fetch the repositories). Give exactly one of
`--hyperspace`, `--space` and `--corpus`; `--corpus <name>` stays for a registration
made with `add-corpus` (a union of several hyperspaces, a layout override, or one made ahead of time) and for a
built-in corpus (one that a distribution installed in the environment registers; the project registers none). A
hyperspace whose id is the name of a built-in corpus is registered as `<id>-hyperspace` and the launch says
`registered as <name>`. One whose spaces the store knows by local addresses that cannot be cloned on this machine,
and which are all repositories of the built-in corpus of that name, runs on that built-in corpus in its
many-repository layout, and the launch says so in one line; with `--url-base <https://host/org/>` it is registered
from those remotes instead.

**Naming the arm.** `-A`, `-B` or `-X` selects the arm on `local_arm_run.py` and on `client arm`; several may be
given (`-A -B -X` runs the three together). `--arm B` is the long form and means the same (`--arm A+B+X` for
several); give one form, not both.

**Where the prompt comes from.** Any arm takes a prompt you type, on both backends:
`local_arm_run.py` (a script at the checkout root) and `python -m extensions.agentcore.client arm` launch the
arm - its image or runtime, its grounding, its CLI settings and system-prompt rules,
its containment, every default from the project file - over an ad hoc task built from your prompt (`--prompt`
takes the text or `@file`; the prompt is handed over verbatim). Nothing is registered and nothing is rebuilt for a
new prompt. **Nothing is scored against an expected set** for such a run - there is none: the
row carries `recall: null` with the reason `ad hoc prompt - no expected set`, the report says so in one line and the
run id is `arm-<arms>-<stamp>`. Cost (list cost), wall,
diff, tool usage and the stream are recorded, and the build-and-test gate runs (a
regression fails the run; `--no-gate` skips it).

**What `--start-repo` is for.** It names the repository the arm starts in when the corpus is laid out as many
repositories: the arm's working tree is that one repository and it reaches the others by cloning them. The
corpus registered as one tree needs none (given, the option selects the many-repository layout).
A many-repository corpus has no single tree, so a start repository is needed - and **you do not have to know it**:
omit the option and the launcher asks the store once, before any arm starts, which repository of the corpus the
prompt is about (the store's space search, no model call), prints
`start repository: <repo> (chosen by the store from the prompt; next: <repo>, <repo>)` and records the choice in
`run-meta.json` (`start_repo`, `start_repo_source: "auto"`, the candidates). This is the
default; `--start-repo auto` typed out means the same. To override, name the repository:
`--start-repo <repo>`. When the store has no answer the launch is refused before any spend, in one line naming
`--start-repo` - never a guessed repository. With the store's choice arm A too starts where the store pointed;
the console says so.

Several arms at once: join them with `+` (`--arm A+B+X`); they run concurrently and the run ends with one line,
`run: PASS` or `run: FAIL …`. An ad hoc run adds one line per arm (`arm b: ok in mm:ss, list cost
$n, diff <n> files, gate: …`) and the run directory. Every run then closes with a `summary:` block - each arm's
status, duration and list cost, the duration of each stage of arm X, the run's total - and, for arm X, `arm X
documents:` with the role and full path of each document the pipeline produced (`requirements.md`; `design.md`,
`DESIGN_BACKLOG.md`, one `design_tasks/S-n.md` per story; `tasks.md`). While it waits, `client … --wait` prints one line per poll (`--poll`, 30 seconds by default): the
UTC time, the time since the wait began, the state and, for arm X, the stage of the pipeline, the sessions live
now and the story counts - `10:52:37 +24:05 running (task <id>) — arm X: Developer fan-out · stories 2 done,
3 started, 1 not-started · live: S-3, S-4, S-5`. `client … --wait` prints the same block
when the flow ends; its paths are the orchestrator's (`/mnt/aa/…`). `local_arm_run.py` takes `-A` / `-B` / `-X` (or `--arm`), `--prompt`, one of `--hyperspace`, `--space` and `--corpus`, `--url-base`,
`--start-repo`, `--model`, `--agent-timeout`, `--run-id`, `--no-gate` and `--dry-run`, nothing else; `client arm`
takes `-A` / `-B` / `-X` (or `--arm`), `--prompt`, one of `--hyperspace`, `--space` and `--corpus`, `--url-base`,
`--no-publish`,
`--start-repo` and `--no-gate` beside `--overrides`, `--no-operator-file`, `--wait`, `--poll` and
`--invocation-id`. Both spend money (the local one not under `--dry-run`); `--dry-run` rehearses the launch with no model call.
`local_arm_run.py … --repeat N` runs the same launch N times one after another, each under its own run id (`<run id>-1` … `-N`), and after the last prints one line per run and, per arm, the minimum, median and maximum of duration and list cost with how many runs passed their gate; a launch refused before it started ends the loop, and the exit code is 0 only when every run's was.
`client arm … --wait --repeat N` does the same with one invocation per run; it is refused without `--wait` and with `--invocation-id`.
`--requirements` also takes `@file`.

**What the defaults do.** A pipeline run with a free prompt writes the requirements, the design and the plan and
**no code** (`implement_code = false`); `AA_IMPLEMENT_CODE=true` before the command, or `implement_code = true` in
your `autonomous_agent.toml`, makes it implement the plan too. As arm X the pipeline always implements,
and every arm's change is built and tested by the gate. Models, limits and timeouts are the project file's
(`python -m autonomous_agent.project_config show --env local|agentcore --origin` prints the effective values).

**Where an arm's configuration lives.** Neither command holds a setting of its own; every
value is the project file's (`autonomous_agent/defaults.toml`) under your `autonomous_agent.toml`:

- `[harness.arms]` - what arms A and B share: the allowed tools, the permission mode, the output format, the
  isolation flags; `[harness.arms.a]` and `[harness.arms.b]` - each arm's own keys, among them
  `system_prompt_files`, the packaged rule files `prompts/*.md` appended to the system prompt (the test-repair
  rule for both, the store-first and blast-radius rules for B); `[harness.arms.x]` - the pipeline as an arm
  (`implement_code = true`, its tools and its preamble file); `[harness.arms.sandbox]` - the inner sandbox.
- `[harness.mcp]` - the store server an arm is given; `[harness.container]` - what the arm's container
  may read and which caches it is given; `[harness.images]` - the image each arm runs in; `[models]` - the model of every role and arm;
  `[harness]` - the timeouts (`agent_arm_timeout_s` and the rest) and the runs directory.
- `python -m autonomous_agent.project_config show --env local --origin` (or `--env agentcore`) prints every
  effective value with the file it came from. To change one, write that key under the same table in your
  `autonomous_agent.toml` (for AgentCore under `[agentcore.…]`, or in an `--overrides` file for one invocation);
  the next launch reads it - a local arm at once, a hosted one because the client forwards the file.

**Reading the result.**

- Local pipeline run: the console prints `run complete: <run directory>`; `status.md` there is the report.
- Local arm run: `runs/arm-<arms>-<stamp>/` (`[harness] runs_dir`) - `trials.jsonl` (one row per arm), `diff-<arm>-1.patch`, the
  stream, `run-meta.json` and its report `ARM_REPORT.md` (on AgentCore the report `client report` returns carries the same name).
- AgentCore, either command: the first line printed is the **invocation id**; `--wait` polls to the end, and
  `.venv/bin/python -m extensions.agentcore.client status|report --invocation-id <id>` answers from any session
  afterwards.

## Registering a corpus from the store

A **corpus** is the set of repositories
an arm works on. Your own estate - one or more **hyperspaces** you
ingested into the Lorekeeper store, or one **space** - becomes a corpus by registration; no code is edited,
nothing is committed and no image is rebuilt to add one.

**Registration is automatic.** A launch with `--hyperspace <id>` or `--space <space id>` registers the corpus on
first use and reuses it afterwards (see *Invoking an arm*); that is the preferred way and needs none of the
commands below. Use `add-corpus` yourself for a named union of several hyperspaces, a URL base, a layout
override, or to register ahead of time; such a corpus is launched with `--corpus <name>`.

**Have in place first.** The store configured as for any run (`lorekeeper_python` in `autonomous_agent.toml`,
`.env`), and git access to the repositories from this machine with its own credentials (a credential helper or an
ssh agent - git is never allowed to prompt, and no credential is ever written to a registration, a log or an image).

**The three commands.**

1. What the store offers and what is registered:
   `./.venv/bin/autonomous-agent list-corpus`
2. Register - whole hyperspaces, or exactly one space, never both:
   `./.venv/bin/autonomous-agent add-corpus --hyperspace <id>` or
   `./.venv/bin/autonomous-agent add-corpus --space <space id>`
3. Launch on it, by the same name (no `--start-repo`: the store chooses the start repository from the prompt, and
   `--start-repo <repo>` overrides):
   `.venv/bin/python local_arm_run.py -B --corpus <that id> --prompt "<your prompt>" --dry-run`, then the
   same line without `--dry-run` - **a paid run: spend only when told.**

**The name.** With one `--hyperspace` or one `--space` the corpus name is that id, exactly as the store spells it
(`--corpus AnyCompany`, `--corpus billing-api@main`). Several hyperspaces in one corpus need a name, typed first:
`./.venv/bin/autonomous-agent add-corpus everything --hyperspace Payments --hyperspace Logistics` (the union; a
space listed by both is taken once), launched with `--corpus everything`. A typed name is 1-64 characters of
`A-Z a-z 0-9 . _ - @`, not starting with `.` or `-`, and may also be given with a single source. **Clashes are
refused with the way out:** an id equal to a built-in corpus (`add-corpus <name> --hyperspace <id>`), and a
name already registered (another name, or `--replace`).

**What `add-corpus` does, at $0.** Reads the hyperspaces and the store's listing; takes each repository's clone
URL, branch and commit from what the store recorded at ingest; checks that every repository can be reached;
fetches each at its commit into the corpus cache (`[harness] corpus_dir`); detects the toolchain of each
(`pom.xml` → maven, `package.json` → node, neither → none) and writes one registration file under
`[harness] corpus_registry_dir` (default `~/.config/autonomous-agent/corpora`; `AA_CORPUS_REGISTRY_DIR` wins).
A space that was ingested from a local path has no remote URL: pass `--url-base <https://host/org/>` (URL = base
+ repository name + `.git`).

**Layout.** A registered corpus is a many-repository estate: the arm starts in one repository and reads the others
through the store. One Maven repository can be registered as one tree instead:
`./.venv/bin/autonomous-agent add-corpus --space <space id> --layout mono`.

**Mixed estates.** The gate judges every changed repository by its own toolchain (Node, Maven per repository, or
listed test-less) and the row records `verified k of n changed repositories`. Arm X builds with one toolchain per
run - the start repository's; the launch prints `mixed estate: … ; arm X builds with <toolchain>`.

**A parent POM outside the repository.** Maven repositories split out of one build tree name their parent POM
by a path outside themselves (`../pom.xml`). Registration keeps each such parent with the corpus when it finds it
among the corpus's repositories or beside the local address a repository was cloned from, and prints
`gate: k parent POM(s) kept with the corpus (…)`; the gate installs the kept parents, and the corpus's repositories a
changed one depends on, before it builds. A parent found nowhere is named at registration and again by every
launch (`gate: n repositories name a parent POM … the corpus does not hold`): give the file with
`add-corpus … --parent-pom <file>` or `refresh-corpus <name> --parent-pom <file>` (repeatable).

**Later.** `show-corpus <name>` (repository, branch, pin, toolchain, host), `check-corpus <name>` (exit 1 and one
line per moved pin, added or removed space), `refresh-corpus <name>` (rewrites pins and membership, keeps
`--url-base` and the layout), `remove-corpus <name>` (the file and the corpus's clone cache and layout directories, each named; `--keep-cache` leaves them). A launch warns when
the store has moved past the pins: `> warning: corpus <name>: the store has moved past k of n pins … -
refresh-corpus <name>`.

**AgentCore.** The registration travels with the launch. With `--hyperspace <id>` or `--space <space id>` on
`client arm` the clones are sent too, once per registration, so nothing else is needed:
`.venv/bin/python -m extensions.agentcore.client arm -B --hyperspace <id> --prompt
"<your prompt>" --wait`. With a registration of your own the same name works:
`.venv/bin/python -m extensions.agentcore.client arm -B --corpus <that id> --prompt
"<your prompt>" --wait`. Public repositories are fetched there as the built-in ones are. **Private repositories
cannot be reached from AgentCore** (it holds no git credential); publish them once from this machine, and again
after a `refresh-corpus`:
`./.venv/bin/autonomous-agent publish-corpus <name>` (`unpublish-corpus <name>` removes the published copy from the shared mount; a built-in corpus and a name that is not published are refused). A launch whose repository cannot be
fetched stops at $0 naming it and that command.

**Refusals** are one line, exit 2, before anything is written or spent: no source, both kinds, `--space` twice, a
hyperspace named twice, several hyperspaces without a name, an unknown or empty hyperspace, an unknown space, a
local-path space without `--url-base`, a space without a commit, two spaces with one repository name, a
repository that cannot be reached, `--layout mono` with `--hyperspace` or on a repository that is not Maven; at
launch two of `--hyperspace`, `--space` and `--corpus` together, `--hyperspace` or `--space` given twice (a union
is `add-corpus <name> --hyperspace … --hyperspace …`, then `--corpus <name>`), an unknown `--corpus` (the built-in names, the registered names and `add-corpus` are named), a layout that
contradicts the registration, a start repository outside the corpus, and an estate with no Node or Maven
repository while the gate is on (`--no-gate`).

## Arm X: how it works

Arm X is a short production line. A Business Agent turns the request into requirements. A
Solutions-Architect turns the requirements into a design split into stories. One Developer per
story writes and tests the code. A last Developer pass builds and tests everything together.
Each step is checked in code before the next one starts, and each step reads the Lorekeeper store
instead of guessing how the existing system works.

### Components

```mermaid
flowchart LR
    op["Operator<br/>prompt"]
    subgraph host["Launcher"]
        cli["autonomous-agent run<br/>local_arm_run.py<br/>or the AgentCore orchestrator"]
        gate["Gate<br/>build and test the changed repositories"]
    end
    subgraph roles["Roles - one container or session each"]
        ba["Business Agent"]
        sa["Solutions-Architect"]
        res["Researchers"]
        dev["Developers<br/>one per story"]
        integ["Developer<br/>integration pass"]
    end
    subgraph deps["What the roles use"]
        lk["Lorekeeper MCP server<br/>the store"]
        llm["Models on Amazon Bedrock"]
        sbx["Sandbox<br/>build and test tools"]
        ws["Workspace<br/>clones of the repositories"]
    end
    rec["Run directory<br/>documents, diff, status, trace"]
    op --> cli
    cli --> ba --> sa --> dev --> integ
    ba -.-> res
    sa -.-> res
    roles --> lk
    roles --> llm
    dev --> sbx
    integ --> sbx
    sbx --> ws
    integ --> rec
    cli --> gate --> rec
```

Locally each role is a container on this machine and the run directory is under
`runs` (or `runs_dir`). On AgentCore each role is a session of its runtime, the
orchestrator runtime drives the flow, and the run directory is on the shared file system.

### Flow

```mermaid
flowchart TD
    p["Prompt"] --> ba["Business Agent<br/>requirements.md"]
    ba --> rg{"Requirements check"}
    rg -- "blocked or unreadable" --> halt["HALT.md"]
    rg -- "valid" --> sa["Solutions-Architect<br/>design.md, stories, blast radius"]
    sa -. "research jobs" .-> rs["Researchers<br/>read the store in parallel"]
    rs -. "digests" .-> sa
    sa --> dg{"Design check<br/>every requirement covered"}
    dg -- "not covered" --> halt
    dg -- "covered" --> pf["Test preflight<br/>baseline of the existing tests"]
    pf --> fan["Developers, one per story<br/>in dependency order, several at once"]
    fan --> tg{"Task check<br/>every task traced, paths verified"}
    tg -- "failed" --> halt
    tg -- "passed" --> ig["Developer, integration pass<br/>build the whole tree, run the tests"]
    ig --> st["status.md<br/>requirements.md re-issued with fulfilment"]
```

A run ends in exactly one of two ways: `status.md` (it completed) or `HALT.md` (it stopped and
says why). With `implement_code` off the Developers write the plan only and nothing is built.

**Reading the run-end documents.** `requirements.md` is re-issued with a compact `## Fulfilment`
section: one row per requirement with its summary
(`4 of 6 criteria reported done, 1 not demonstrated, 1 not covered`), one row per acceptance
criterion (`R1.2`) that is not reported done, and the closing sentence `Every other criterion is
reported done.` The table of every criterion is in `status.md`, under `### Fulfilment by criterion`
of `## Traceability`. A criterion reads
`not demonstrated` when it states a number and no task that cites it names a test of it, and
`not covered` when no task cites it; a task that cites the requirement and none of its criteria is
listed once under the requirement as `cited as a whole`. `tasks.md` is re-issued when the
integration pass reported: its `## Verification` opens with the pass's own build state and figures,
one row per repository, and the stories' self-reported runs follow under their own sub-heading; a
build that did not end ok never reads `Failed: 0`. When the pass lists no failure, the failing
tests are named from the run's classification of them, and when all of them were failing before
the run the figure reads `**Failed:** 3 failed, all predating this run`; `failed - not itemised by
the pass` means neither names one. The headline of `status.md` sorts the failed
tests into three classes - `**Tests failed:** 3 (1 at baseline, 1 new, 1 no baseline)` - and a
`**No baseline:**` note names the repositories the test preflight never measured: a failure there
is not known to be new. When every failing test was already failing before the run - at the
preflight's baseline, or reported by the integration pass as failing identically at the import
commit - the headline reads `**Tests failed:** 5 (all predate this run: 3 at baseline, 2 no
baseline)`, a `**Predating this run:**` note says why, and the build cell keeps the build tool's
state and adds the judgement: `**Build:** failed (compiled) - no failure from this change (5
predate the run)`. Under `### Deviations`, `**Assumed identifiers:** n named, m corrected by a
deviation` counts the existing identifiers the design relied on without reading them.

**What a run asks once, and what it leaves standing.** Each of these is one question in the
role's own conversation; the second answer is accepted, and what it leaves open is listed under
`## Findings left standing` of `status.md`.

| Question | Asked when | Trace event | Finding left standing |
|---|---|---|---|
| Fewer criteria | the requirements hold more acceptance criteria per clause of the ask than `criteria_per_clause_max`; the ask is the request as given, without a working-environment section a caller appended to it | `req_gate`/`ask_ratio` | `ask_ratio` |
| Who produces the outcome | a requirement names a system that must produce an outcome and cannot today (`**Producers:**` in `requirements.md`), and the design sketch has no story that writes it | `design`/`producer_reask` | `outcome_without_producer` |
| Who may call it | a story opens an entry point without a caller, or one open to the end user that changes money, status or ownership; the answer is a line of the story description starting `Callers:` | `design`/`entry_point_reask` | `entry_point_without_caller`, `entry_point_open_to_end_user` |
| A shorter description | a story description is over its budget (`description_budget_reask`) | `design`/`description_budget_reask` | - |
| - (never asked) | a story's contract waits inside a request for longer than `held_request_seconds` | `design_gate`/`design_checks` | `held_request` |

**Run-wide records.** A derived tool that fails the same way `tool_failure_limit` times is
withdrawn for every session of the run: the record is `shared/tool_breaker.json`, and a session
that cannot reach the shared directory keeps its own and writes one `tool`/`breaker_unshared`
event. The build recipe the preflight publishes holds, per repository, the command and the
properties it needed, without the three the gate sets itself (`maven.repo.local`, `skipTests`,
`maven.test.skip`). In a many-repository Maven gate the start repository's entry is the default
for every repository the recipe does not name; each gated row says which properties it was built
with (`recipe_properties`) and where they came from (`recipe_source`: `own entry` or `start
repository`). The preflight's baseline records the repositories it measured, so a failing test
of a repository cloned later reads `no baseline`, not new.

### Where each agent's work is

For a pipeline run started with `autonomous-agent run`, the run directory is under `runs_dir`.
For arm X of an arm run it is `<run directory>/aa-runs/<task>-x-<trial>/`.

| Agent | What it leaves | File |
|---|---|---|
| (input) | The request, verbatim | `prompt.md`, `seed.json` |
| Business Agent | The requirements | `requirements.md`, `requirements.json` |
| Solutions-Architect | The design, its stories and their order | `design.md`, `design.json`, `DESIGN_BACKLOG.md`, `design_tasks/S-<n>.md` |
| Solutions-Architect | Pages the Developers read | `shared/` (`stories/`, `design/`, `blast_radius/`, `requirements/`) |
| Business Agent's researchers | What they found, handed to the Solutions-Architect | `shared/research/business.md` |
| Test preflight | The build and test command that worked, per repository | `shared/build_recipe.md`, `build_recipe.json` |
| Every agent | The tools withdrawn for the run | `shared/tool_breaker.json` |
| Developers | The task plan and what was built per story | `tasks.md`, `tasks.json`, `implementation.json` |
| Developers | The code change | `diff.patch`; the tree itself in `workspace/` |
| Integration pass | The outcome of the run | `status.md` (or `HALT.md`) |
| Every agent | Each step, tool call and check | `trace.jsonl` |

The same documents are copied to `artifacts_dir/<stamp>_<task>/`: `prompt.md`, `requirements.md`,
`design.md`, `tasks.md`, the hand-over notes `business_to_sa.md` and `sa_to_dev.md`, and
`developer/` with the changed repositories. In an arm run's directory this is `artifacts/`.

**On AgentCore** the same files are written under `/mnt/aa/runs/<invocation>` on the shared file
system, with one directory per session under `agents/` (`role-business-1`,
`role-architect_design-1`, `child-S-<n>-1`, `role-integration-1`, the researchers), each holding
its input, its output, its trace and, for a story, `story.patch`. From your machine:

```bash
.venv/bin/python -m extensions.agentcore.client status --invocation-id <id>    # the state of the flow
.venv/bin/python -m extensions.agentcore.client report --invocation-id <id>    # the rendered report
.venv/bin/python -m extensions.agentcore.client logs   --invocation-id <id> --out <file>
```

---

The sections below are the reference behind the instructions above.

## Project configuration file

**One committed file holds every default**:
`autonomous_agent/defaults.toml` — the pipeline's settings, the model ladders, the agents (prompt file,
approved tools, withheld tools), the MCP server, the guardrail tables, the toolchains, the containers, the
harness (`[harness*]`) and the AgentCore extension (`[agentcore*]`). It ships in the wheel, so every image carries
it. The code's `DEFAULT_*` names are aliases that read it (`project_config.default("<dotted.path>")`): a default is
written once, there. Every key has a comment of at most 10 words on the line above it.

**Three scopes.** A key outside `[local]` and `[agentcore]` is global and applies in both environments. `[local]`
(the `docker` backend and in-process runs) and `[agentcore]` mirror the global tree (`[agentcore.harness]`,
`[agentcore.models.developer]`, …). A key written in a scope table **replaces the global key of the same path in
that environment only**; a key that exists in one environment only is written in that table alone. The project
file never repeats a global value in a scope table. The environment is the resolved backend: `AA_AGENT_BACKEND` →
the file's `agent_backend` → `docker`; the harness's `--backend` names it for harness values.

**Layering, lowest first**: the project file → the operator's `autonomous_agent.toml` (cwd, or `AA_CONFIG`; a sparse overlay in the same
schema, git-ignored, deep-merged over the project file) → environment variables → CLI flags and AgentCore launch
overrides. The scope is resolved **on the merged document**, so a scope key of the project file beats an operator's
*global* key in that environment: to change a value the project file scopes (the AgentCore widths, the agent-arm
cap), write it in your own `[agentcore]` / `[local]` table. `show --origin` says where each value came from.

`check` also names the keys of the operator's file that nothing reads (`unknown key in autonomous_agent.toml: …`)
without refusing them. TOML has no null: an unset string is `""`, and a number is `0` where its comment says so
(`max_concurrent_builds = 0` = half the cores, `execution_ceiling = 0` and `agent_timeout_s = 0` = unset,
`max_concurrent_developers = 0` = unbounded, `[harness] context_bound = 0` = off, `[models] temperature = ""` =
none sent).

**What to write in the operator's file** (each is a key of the project file; copy the table header and the key):

| To change | Write |
|---|---|
| a role's prompt | `[agents.<name>] system_prompt_file = "/abs/path.md"` (or package-relative), or `system_prompt = """…"""` inline, which wins. Names: `business`, `architect_design`, `developer`, `developer_story`, `developer_integration`, `developer_test_preflight`, `business_research`, `architect_research` |
| a role's approved tools | `[agents.<name>] tools = [...]` — the whole list; the run's conditions (`implement_code`, a sandbox, the shared workspace, distributed research) still decide which of them exist; a tool left out leaves the tool list and the Guardrail's allow-list |
| tools never handed to a role | `[agents.<name>] withheld_tools = [...]`, `withheld_prefixes = [...]` |
| the Lorekeeper MCP server | `[mcp_servers.lorekeeper] command`, `args`, `env_prefixes`, `tools`, `business_tools` (`command = ""` = `lorekeeper_python`); `transport` (`"stdio"` or `"http"`), `url`, `tool_prefixes`, and the optional `region`, `service`, `target`, `arn` for a hosted server |
| another MCP server, per arm | `[mcp_servers.<name>] transport`, `url`, `tool_prefixes`, `tools`, `arms` (`["a", "b", "x"]`), or `command`, `args`, `env` for a child process; a table under `[local]` or `[agentcore]` counts for that environment alone |
| an allowed operation | `[guardrails] rules = [...]` (a rule left out is not applied; the tool allow-list and the path boundaries are not rules), `tree_mutating_git`, `temporary_roots`, …; `[guardrails.commands]` for the command reader's word tables; `[toolchains.maven\|node]` (`[toolchains.node] gate_majors` (`[18, 20, 22, 24]`) lists the Node majors a repository's `.nvmrc` may select for the docker-backed Node gate - the gate runs that repository in `node:<major>-bookworm`, baseline and change each from its own `.nvmrc`; a declared major outside the list, and every declaration on the hosted gate (one Node), runs under the default and the gate row says so (`node_declared`, `node_used`, `node_fallback`); the launch refuses, before spend, a listed major some pin declares whose image is not on the box, naming the `docker pull`) |
| a harness default | `[harness] agent_arm_timeout_s`, `trials`, `arm`, `model`, …; `[harness.gate] maven_timeout_s`, `width`; a flag still wins |
| an agent arm's tools and prompt | `[harness.arms] allowed_tools`, `permission_mode`; `[harness.arms.a\|b] disallowed_tools`, `system_prompt_files`; `[harness.mcp]` for arm B's server and `mcp_json` |
| the deploy input | `[agentcore.deploy]` (+ `.store`, `.tags`, `.lifecycle`) - the one place: write `account`, `vpc_id`, `subnets`, `image_tag` and a store bucket; `region`, `ecr_prefix`, `model_ids`, `kms_key_arn`, `memory_expiry_days`, `name_prefix` and the lifecycle default from the project file. A leftover `extensions/agentcore/agentcore.toml` is refused by every deploy command with the mapping of its keys; `--config` names the operator file (`store_model_ids` defaults from the project file too - the embedding model of the store server's semantic search, granted to every runtime role as `bedrock:InvokeModel` (`StoreEmbedding`); the preflight checks the project file's value, so a deploy with another store model must also carry it in the image's project file) |
| the AgentCore widths | `[agentcore] max_concurrent_developers` (0 = unbounded, the default), `max_concurrent_researchers` (8). These are scoped settings: your `[agentcore]` key and `AA_MAX_CONCURRENT_*` apply there, and 0 Developer children is legal on every backend and means unbounded |

**The overlay travels.** A role container (docker) receives the operator's keys as `input/operator.json` and
`AA_CONFIG=/agent/input/operator.json`; on AgentCore `python -m extensions.agentcore.client run|abx` sends them as
the launch overrides' section `project` (stderr: `operator file: <n> keys forwarded`; `--no-operator-file` omits
it), the orchestrator holds it for the flow and hands it to every session. What travels is the operator's own keys
resolved for that environment, never the other scope table, never a key nothing reads, and never the host-only keys
(`project_config.HOST_ONLY_KEYS`: the interpreter, the profile, `agent_backend`, runs / artifacts / cache / sandbox
/ estate paths, the deploy table). Explicit `overrides.settings` / `models` / `harness` / `env` still win. Module
aliases (`DEFAULT_*` read at import) follow the project file only; `Settings`, the agent tables, the guardrail
tables and the harness's parser defaults follow the overlay.

**What stays in code**: record-shaping caps (quote lengths, list caps of trace and report records), exit codes,
the run layout's file and directory names, regexes, prompt and refusal sentences that are composed (toolchain
sentences, the run and story sections). `autonomous_agent.example.toml` keeps the long form of each top-level key's history.

## Pipeline and backend reference

Four roles, **one pass, no loop**. The Business Agent is both business authority and coordinator;
there is no separate orchestrator. **The graph's shape is the enforcement** (`graph.py` builds a
DAG, one node per role): no cycle, gates never raise, exits exhaustive and mutually exclusive,
completeness checked in code, never by a model. Full rules — including the build-time developer
fan-out, the ten halt reasons, exit codes, `trace.jsonl` conventions and the per-role guardrail
jails — are in **`docs/architecture.md`**.

```
Trigger (Jira MVP ticket | CLI prompt)
  -> prompt.md + seed.json     (the ask, verbatim, before the graph runs)
  -> Business Agent            requirements.md + RequirementSet
  -> req_gate                  validated | blocked | unreadable
  -> Solutions-Architect       design.md + Design (integration points, per-service API, stories,
                               blast radius of every change to existing code, traced in Lorekeeper)
  -> design_gate               every requirement covered; test plans a developer could deliver
                               payload = buildable design AND the requirement text AND the delivery
                               contract (every story, in dependency order; recorded once)
                               + DESIGN_BACKLOG.md and design_tasks/<id>.md
                               (the payload is a hand-off note; the design is
                               ledger["design"] + pages under shared/ (stories/S-<id>.md ...);
                               req_gate hands the Architect a note + requirements/R<n>.md the same way)
  -> Developer Agent           tasks.md + TaskPlan (blast radius re-traced at file level), then
                               the code iff settings.implement_code
                               (one child per story by default, <=10 at once,
                               2 retries; each row moved in DESIGN_BACKLOG.md as it goes)
  -> task_gate                 every task traced, dependencies acyclic, claimed paths verified;
                               the delivery account (built / partial / not built per story) recorded
  -> Developer, integration    build the whole tree, run the full tests, status report
                               (implementing runs only:
                                each story child builds and tests its own modules first under the
                                run's build lock and its module-scope guard, and writes `verification`)
  -> run_report                status.md (+ the Delivery line and section) + requirements.md
                               re-issued with fulfilment per acceptance criterion + tasks.md
                               re-issued with the integration pass's verification
```

Every authoring role searches Lorekeeper for guidance first and falls back to its steering file
only when there is none. **Traceability halts; provenance reports.** A run either completes with
`status.md` or halts with `HALT.md` — **there is no silent third outcome**. Exit codes are
0 / 1 / 2 / 130, and 0 means exactly one thing: *this attempt* wrote `status.md`.

Amazon Bedrock AgentCore (`extensions/agentcore`): **a second deployment
option, the same graph.** `AA_AGENT_BACKEND=agentcore` (`agent_backend`; default **`docker`**, byte-identical) runs
every role, child, researcher and arm as a session of an AgentCore Runtime instead of a container — the
dispatcher subclass `AgentCoreDispatcher` replaces `docker run` with `invoke_agent_runtime`, a container name with a
`runtimeSessionId`, a bind mount with a path under the shared EFS `/mnt/aa`, `containers.jsonl` with
`launches.jsonl`, `docker kill` with `StopRuntimeSession`; the one seam is `roles/factory.dispatcher_for`, a
function-local import, so nothing under `autonomous_agent/` imports `extensions` otherwise. An
orchestrator runtime answers `run` (a prompt as the requirements, an optional overrides document) and `abx` (the
three arms) with an **`invocation_id`** — its own `runtimeSessionId` — and `status`/`report`/`cancel`/`list` from any
session over `invocations/<id>/state.json`; each runtime type mounts its own read-only configuration directory
(`/mnt/aa-config`, POSIX owner 1001:1001 against a 1000:1000 process and `ClientMount` without `ClientWrite`);
AgentCore Memory is invocation-scoped by default and the arms A/B get none; every image runs under
`opentelemetry-instrument`. Building images, deploying and invoking are operator steps, never the suite's.
`README.md` → *Deploy to AgentCore*, `docs/architecture.md` → *AgentCore backend*.

**Before the first invocation on a fresh EFS, publish the operator's Maven snapshot** — `python -m extensions.agentcore.deploy publish-m2-snapshot <the AA_ARM_CACHE_BASELINE directory>` (64 MiB chunks through the orchestrator, digest-verified, `/mnt/aa/m2/current` re-pointed); the orchestrator defaults `AA_ARM_CACHE_BASELINE` to that link, so the harness prints `cache baseline: snapshot <digest> … Maven offline` on AgentCore and the preflight's seventh check `maven_snapshot` refuses an absent snapshot or one whose digest differs from the client's (`expected_m2_digest`, sent when the operator's `AA_ARM_CACHE_BASELINE` is set). Sessions read the snapshot in place as Maven's tail (`MAVEN_ARGS`, `container`/`maven_snapshot`); `mvn install`/`deploy` is refused for every role (`guardrail`/`refused` with `rule: install`); the gate repository is swept before every baseline (`gate m2 residue: <n> paths removed`); the session's open-files soft limit is raised to the hard one (`container`/`limits`); the build lock is keyed by the modules a command touches (`build_lock`/`waited` with `key`, `build_lock`/`released` with `held_s`). `README.md` → *Deploy to AgentCore*, `docs/gotchas.md` → *AgentCore*.

**OpenTelemetry observability is integrated
in every agent on both backends — every role, researcher, story child, test preflight, integration pass, the agent
arms A/B, the orchestrator and the harness — at a detail whose default is `detailed`.** Two knobs. (1) **`observability_detail`**
in `autonomous_agent.toml` or **`AA_OBSERVABILITY_DETAIL`**: `off` (no sink, no span), `summary` (one `aa.launch` span per
launch and one `aa.trace` log record per `trace.jsonl` event with the message `node/phase`),
`detailed` (the default: additionally one `aa.tool` span per tool call with `aa.ok`/`aa.elapsed_s`/`aa.error`, one `aa.model`
span per model call with `aa.stop_reason`, a readable record message `<role> <node>/<phase> <tool> ok=… <elapsed>s`, and for
the agent arms one record per `stream-json` line — `aa.stream_type`, `aa.tool`, `aa.is_error`, `aa.num_turns`,
`aa.total_cost_usd`); any other word is refused naming its source, before spend. (2) **`AGENT_OBSERVABILITY_ENABLED=true`**
and/or **`OTEL_EXPORTER_OTLP_ENDPOINT`** (an endpoint named is an exporter wanted) in the harness's environment: on docker
they travel to every role container through `containers.agent_env`'s allow-list (`OBSERVABILITY_ENV_KEYS` — never
`OTEL_EXPORTER_OTLP_HEADERS`) together with `AA_INVOCATION_ID`; without them nothing is installed and nothing leaves a
process. On AgentCore every image already runs under ADOT, so the detail alone decides what the CloudWatch log group
receives. The harness prints `observability: detail=<d> enabled=<bool> exporter=<adot|otlp|none>` beside the other preflight
lines and records it under `observability` in `run-meta.json`. Images (`autonomous_agent/images/build.sh`,
`autonomous_agent/harness/arm_image/build.sh`, `extensions/agentcore/images/build.sh` + `deploy update`) must be rebuilt for the
in-image code to carry it — operator steps. `docs/architecture.md` → *Observability*; `tests/unit/test_observability.py`.

**The Developer family builds and tests with one of two
toolchains.** **`AA_TOOLCHAIN`** (`toolchain` in `autonomous_agent.toml`; **`maven`** by default, or `node`; any other word is refused naming its source, before spend) selects
`autonomous_agent/toolchain.py`'s `MAVEN` or `NODE`: the Developer briefs' test literals (`mvn -o -q -pl <module> -am test` /
`npm run test:unit` inside the repository's own directory), the scope guard (`-pl` within the story's modules / a command
inside the start repository or `scratch/<repo>` for a repository the story writes under, never `scratch/` itself), the
install guard (`mvn install`/`deploy` / `npm publish`, `npm install -g`, `npm link`, `yarn global add`, `yarn link`, `yarn npm
publish`), the build-lock key (the modules / the repository), the preflight's and integration pass's report reader (surefire /
JUnit XML with ids `<repository>::<suite>::<test name>`), the compaction's level lines, the default sandbox image
(`maven:3.9.9-amazoncorretto-21` / `node:24-bookworm`; `AA_SANDBOX_IMAGE` wins) and the session shell's PATH (`/opt/node24/bin`
first under `node` — Node 24 sits beside the image's Node 20 in `aa-developer`, `aa-arm` and the AgentCore images; the Maven
snapshot step records `container`/`maven_snapshot` as `skipped: toolchain node`). **`AA_ESTATE_SOURCE`** (`estate_source`; absent by default) names the directory of a multirepo estate's bare repositories; when set, the Developer's implementing brief tells it to `git clone <src>/<name>.git scratch/<name>` — the arm harness sets it for arm X on AgentCore, where a child cannot see the seed's preamble. **`AA_ESTATE_NAMES_FILE`** (`estate_names_file`; absent by default) names a file listing that estate's repository names, one per line, readable by the process the design gate runs in: `consumers.run_corpus` prefers it over `AA_ESTATE_SOURCE`, which on the local multirepo layout is an in-container path the host-side gate cannot read — the arm harness writes `aa-runs/estate-names.txt` there, so the consumers lookup drops the hits of another corpus (`consumers_outside_corpus`). **`AA_NPM_CACHE_DIR`** (`npm_cache_dir`;
absent by default, `maven_cache_dir`'s shape) names the host npm cache the building containers mount read-write at
`/home/agent/.npm` under `node` — the arm harness points it at the trial's `npm/` cache; installs run online, there is no
offline npm snapshot. The arm harness sets both from the corpus (a Node corpus → `AA_TOOLCHAIN=node`; the AgentCore
orchestrator the same from the payload's `corpus`), so an operator's `run` on a Maven estate never needs them. Images must
be rebuilt for `/opt/node24` to exist — operator steps. `tests/unit/test_toolchain.py`.

**The AgentCore Node gate can judge node-rdkafka repositories and says what it is doing.** `which` is in the base and arm images (rebuild + `deploy update`), `node_gate._local_env` keeps the session's OTel environment out of npm and names `INSTALL`, an unusable baseline is remembered for the run (one install attempt per repository), `GATE_LOCK` is a `GateSlots` of width `AA_GATE_WIDTH` (default 1; every gate row records `wait_s`/`width`, run-meta `gate_width`), the gate prints `[<task>] gate <arm>: <repo> start|end …` lines, `client status` arm states advance per trial and `client report` answers a partial table while an `abx` flow runs, the gate's copies and baseline clones work on the session's local disk when 4 GiB are free (`AA_GATE_SCRATCH` = a directory or `efs`; `gate scratch:` line, run-meta `gate_scratch`), `cloned_repos` prunes `node_modules` and runs once per trial, and the arm server records the 1,024 open-files limit as `nofile` in `arm-exit.json` (the platform's; not raised). `README.md` → *Deploy to AgentCore*, `docs/gotchas.md` → *AgentCore*.

**The gate reads more of what ran and can be widened.** A Node repository with no reporter is read from the runner's own summary line (`source: summary`, counts without ids, regressions = the failing count above the baseline's); one with neither reads `unmeasured`, not one test. Test ids carry no running assertion number of a runner (baselines are `-v4`). A module or package an arm adds is an `added: true` row. A failed row carries `failure_class` (`network` | `native_build` | `compile` | `other`). `--gate-width N` (default `AA_GATE_WIDTH`, else 1; AgentCore `harness.gate_width`) runs N arms' gates at once and, above 1 under a container runtime, starts first-time Node baselines in a background worker; `wait_s`/`width` are on the `gate.<arm>` activity event.

**The Node gate records its baselines and reads summaries by title.** A Node gate row carries `baselines` - per repository `tests`, `failing`, `source`, `elapsed_s`, `cached`, `prewarmed` - also on the `gate.<arm>` activity event and in the facts dump (`baseline_tests_by_repository`). A `source: summary` row with a failure says `comparison: title` (failing titles read from ava, mocha or TAP output on both sides: one test fixed and another broken is a regression) or `comparison: count-only`. An added package that the root's `workspaces` declare and the root test script runs gets no second `added` row (`added_covered` on the repository's row). `--early-baselines` (default off; AgentCore `harness.early_baselines`) starts the baseline worker at gate width 1 on a package cache of its own per baseline; it needs a container runtime (refused before spend otherwise) and is unmeasured.

**Gate rows say what happened.** A Node gate row whose run exits non-zero although every reported test passes carries `exit_nonzero: true` and `baseline_exit_nonzero` (`true` / `false` from the exit status the baseline keeps in its `.install` sidecar, `null` when unknown); the gate summary ends `; <k> exit non-zero`; `failure_class` also names `missing_file` and `uncaught_exception`. No verdict changes. An `unmeasured` row (and its baseline record) keeps `output_tail`, the last 40 lines of what ran; a repository whose selected test script is a no-op reads `no-tests`; `vanished` comes with `vanished_ids` (first 20); the gate's stderr lines print `unmeasured`, not `tests=1`. A timed-out agent arm's token record counts each message of its cut stream once and estimates output from the stream's content lengths (`usage.output_estimated`); its `bedrock_cost_estimate_usd` is in the facts dump with `usage_partial` and `usage_output_estimated`. A completed arm's figures are unchanged. When the per-role harvest exceeds the graph total by exactly the `researchers` row the harness prints a `note:` naming it instead of `WARNING: USAGE DISAGREEMENT`, and an arm-X row records `billed_tokens_harvest` beside the graph's `billed_tokens`. **Gate rows compare like with like.** A Node gate row whose `source` differs from its baseline's is read again with the baseline's source when the run left that artifact (`reread_from`), else it carries `comparison: incomparable` with `baseline_source`, `failing_ids` and `output_tail` - no regression is claimed for it and the gate summary ends `; <k> incomparable`. No verdict changes. A JUnit document a test run prints in its output instead of writing a report file is read (`source: junit_stdout`) before the row is filed `unmeasured`; a cached baseline filed `exit_code` whose kept tail closes such a document is computed again once. The Maven gate runs the tests of a touched module outside its test command (`not_run`) in a second invocation: a `by_service` row marked `extra: true` with `failing` / `passing` ids and no baseline (nothing regresses, outside the totals and the verdict, summary `; <k> extra`); the reconciliation gains `declared_passing_extra` / `declared_failing_extra`.

## Developer commands

```bash
.venv/bin/python -m pytest                 # main suite (~46 s); the live test is deselected
.venv/bin/python -m pytest -m live         # needs real Bedrock, a corpus, and (when
                                             # AA_IMPLEMENT_CODE is on) a container runtime
.venv/bin/python -m black --check . && ./.venv/bin/ruff check . && .venv/bin/python -m mypy --cache-dir ~/.cache/aa-mypy
                                             # module form required — shebang paths in the launcher
                                             # scripts (.venv/bin/black etc.) still point at the
                                             # old /mnt/s3/... path and fail with "required file not
                                             # found". mypy excludes runs/. The count is the packages' own
                                             # modules only - what this command prints, listed one
                                             # by one by --linecount-report - and moves only when
                                             # this repo adds modules.
autonomous-agent run --prompt "..." [--mode interactive]
AA_IMPLEMENT_CODE=true autonomous-agent run --prompt "..."   # also write the code
AA_FAN_OUT_DEVELOPERS=false autonomous-agent run --prompt "..." # ONE Developer for the whole plan;
                                             # the per-story fan-out is on by default, bounded
                                             # by AA_MAX_CONCURRENT_DEVELOPERS=10 and
                                             # AA_DEVELOPER_RETRIES=2 (a fresh agent per retry)
autonomous-agent resume --run-id <id>        # continue a run that paused for a human
autonomous_agent/images/build.sh             # build the role images once (aa-base +
                                             # aa-business/aa-architect/aa-developer :2026-09);
                                             # a contained run refuses before spend when one is missing.
AA_CONTAINED_ROLES=false autonomous-agent run --prompt "..."   # the in-process path, byte for byte
```

- **Python 3.14 is required, not preferred** — several files use PEP 758 unparenthesised
  `except A, B:`, which 3.12 cannot parse. Audit with
  `grep -rEln 'except [A-Za-z_.]+, [A-Za-z_.]+:' --include='*.py' .`; don't enumerate the files in prose.
- **`strands-agents` is pinned `>=1.52,<1.53` deliberately** — four modules read SDK internals,
  verified against 1.52.0 only. Before widening, read `docs/architecture.md` §Strands SDK coupling
  and re-run the four tests it names. The fourth is `roles/model.py`: `CompatibleBedrockModel` never sends the forcing `tool_choice` (`{"any": {}}` / `{"tool": …}`) that Strands' structured-output mode falls back to after an `end_turn` without the output tool, because Bedrock refuses it for this model (`ValidationException: tool_choice: type "tool" and "any" are not supported for this model`); Bedrock gets `auto`, thinking stays on, and the SDK's narrowed tool specs and nudge still apply. A detail call that still answers in prose (`StructuredOutputException`) is re-asked once by `nodes/segments.py`, recorded `retried`. So is a detail call whose result carries **no** output model — `structured_output` None and no exception, which the SDK returns when a forced-phase turn ends in a non-output tool_use rather than a second `end_turn`; `nodes/segments.py` raises `MissingStructuredOutput` (a `ValueError`, same words) and re-asks once at the batch ceiling, recorded `retried`.
- `pytest.ini` carries two deliberate guards: `-m "not live"` in `addopts` (a bare `pytest` on a
  credentialled box would spend money) and `norecursedirs` naming `runs`. If
  `test_multirepo.py`'s `RepoDaemon` tests fail on a fresh box: `sudo dnf install -y git-daemon`.

## Running arm B locally

A checklist for a new host and a customer whose repositories are already ingested in a Lorekeeper
store. Nothing is ingested again: every step reads the existing store. The hyperspace is called
`MyHyperspace` here.

> **Prerequisite.** Run the commands below from the project directory, with these environment
> variables set correctly beforehand:
>
> ```bash
> LOREKEEPER_AWS_REGION=<AWS Region>
> LOREKEEPER_S3_VECTOR_BUCKET=<S3 vectors' bucket name>
> LOREKEEPER_S3_KB_BUCKET=<S3 Knowledge Base bucket name>
> LOREKEEPER_AWS_PROFILE=<AWS profile>
> ```

- [ ] **1. Start the host.** A Linux instance with Python 3.14, Docker and at least 40 GB of free
  disk where runs are written; the runs behind this guide were made on an 8-vCPU, 30 GB arm64
  instance. Give its role (or the profile you use on it) access to the models on Amazon Bedrock
  and read access to the store's buckets. See [A local machine](#a-local-machine).
- [ ] **2. Put the Lorekeeper server on AgentCore, without ingesting.** From a Lorekeeper
  checkout that is configured for the customer's store, run `list-spaces` to see that the store
  answers, then `deploy`, `smoke` and `client-config`. The deployment reads the existing buckets
  and changes nothing in them. See
  [Preferred: the server on AgentCore, behind a gateway](#preferred-the-server-on-agentcore-behind-a-gateway).
- [ ] **3. Install Lorekeeper's code on the host and point it at the same store.** Do not run an
  ingest. The arm starts its own Lorekeeper server from this installation
  ([What the arms and roles of this project use](#what-the-arms-and-roles-of-this-project-use));
  the gateway of step 2 serves your other agents and tools.
- [ ] **4. Install this project** on the host: the virtual environment, `.mcp.json`, the operator
  file with the must-have keys, `.env`, the images. See [Setting up locally](#setting-up-locally)
  and [Configuration](#configuration).
- [ ] **5. Check without spending.** The first launch on a hyperspace registers it as a corpus:
  it reads the hyperspace's repositories, their URLs and pinned commits from the store and clones
  them, so the host must be able to clone them.
  ```bash
  .venv/bin/python local_arm_run.py -B --hyperspace MyHyperspace --prompt "<your prompt>" --dry-run
  ```
  It ends with `dry run: preflight passed, no model invoked, no trial run` and names the start
  repository the store chose from the prompt. See
  [Registering a corpus from the store](#registering-a-corpus-from-the-store).
- [ ] **6. Run arm B.**
  ```bash
  .venv/bin/python local_arm_run.py -B --hyperspace MyHyperspace --prompt "<your prompt>"
  ```
  See [Invoking an arm: local or AgentCore](#invoking-an-arm-local-or-agentcore).
- [ ] **7. Read the result.** The console ends with the verdict line and one line for the arm:
  duration, list cost, gate result. The run directory is `runs/arm-b-<stamp>/`:

  | File | What it holds |
  |---|---|
  | `ARM_REPORT.md` | The report of the run |
  | `trials.jsonl` | The row of the arm: status, cost, gate, tool use |
  | `diff-b-1.patch` | The change the arm made |
  | `stream-b-1.jsonl` | Every turn and tool call of the agent |
  | `run-meta.json` | What was launched: prompt, corpus, start repository, model |
  | `harness-activity.jsonl` | The steps of the harness with their times |

  The console output is the harness log; redirect it to a file to keep it.

## Running arm X on AgentCore

The same customer and the same store, with the pipeline running on AgentCore.

Run the commands below from the project directory. The runtimes read the store named under
`[agentcore.deploy.store]`, so the shell needs no store variable.

- [ ] **1. Prepare the machine you deploy from** as in steps 1, 3 and 4 above, plus the AgentCore
  requirements. See [AgentCore](#agentcore).
- [ ] **2. Put the Lorekeeper server on AgentCore, without ingesting**, as in step 2 above. See
  [Preferred: the server on AgentCore, behind a gateway](#preferred-the-server-on-agentcore-behind-a-gateway).
- [ ] **3. Deploy this project to AgentCore**, with the customer's store named under
  `[agentcore.deploy.store]`. The roles read that store with the server in their image; nothing
  is ingested. See [Deploying to AgentCore](#deploying-to-agentcore).
- [ ] **4. Run arm X.** From a checkout other than the one that deployed, first set
  `orchestrator_runtime_arn` in `autonomous_agent.toml` or copy the deployment record
  ([Deploying to AgentCore](#deploying-to-agentcore)). The first launch registers the hyperspace on this machine and sends its
  clones to the shared file system, because the runtimes hold no git credential.
  ```bash
  .venv/bin/python -m extensions.agentcore.client arm -X --hyperspace MyHyperspace --prompt "<your prompt>" --wait
  ```
  It prints the invocation id first. See
  [Invoking an arm: local or AgentCore](#invoking-an-arm-local-or-agentcore) and
  [Registering a corpus from the store](#registering-a-corpus-from-the-store).
- [ ] **5. Read the result and the logs.**
  ```bash
  .venv/bin/python -m extensions.agentcore.client status --invocation-id <id>
  .venv/bin/python -m extensions.agentcore.client report --invocation-id <id>
  .venv/bin/python -m extensions.agentcore.client logs   --invocation-id <id> --out <file>
  ```
  `report` prints the run's report (`ARM_REPORT.md`); `logs` writes the runtimes' log lines.
- [ ] **6. Read each agent's artifacts.** They are under `/mnt/aa/runs/<id>` on the shared file
  system: the requirements of the Business Agent, the design and stories of the
  Solutions-Architect, the plan, the per-story patches and the diff of the Developers, and
  `status.md`. The table of files and the per-session directories are in
  [Where each agent's work is](#where-each-agents-work-is).
