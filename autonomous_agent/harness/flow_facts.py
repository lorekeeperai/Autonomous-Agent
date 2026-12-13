"""Facts dump — one JSON document per run for the FLOW document.

`python -m autonomous_agent.harness.flow_facts <run-dir>` prints `{run, meta, arms, x, activity}` (and `trials` for
a run with several trials per arm - see *A run with several trials* below):

* `run` — the run id, its path, the task, the arm-X directory it holds and `harness_log` (below);
* `meta` — `run-meta.json` (started_at as ISO, store probe attempts, task, arms, pinned sha, `role_settings`…);
* `arms[arm]` — the arm's `trials.jsonl` row (status, wall, list cost, recall, touched, overreach,
  gate, baseline repairs, denials, turns, tool and MCP calls, server status, usage by role),
  the files of `diff-<arm>-1.patch`, and for an agent arm the stream timeline of
  `stream-<arm>-1.jsonl` (one entry per `tool_use` with its result time, the `PREFLIGHT_FAILED_TESTS`
  and `REPAIRED_TEST` lines, the `is_error` count);
* `x` — `aa-runs/<task>-x-1/`: `containers` (one per container, keyed by the short name that is also
  its `agents/` directory), artifact mtimes, `trace` counters (the tick command's greps and the
  events the FLOW reads), `stories` with their backlog rows, `children`, `integration`, the
  `status.md` lines and the surefire report spans in `wt-x-1` (the
  containers are folded from `launches.jsonl` — the AgentCore record — when `containers.jsonl` is
  absent, each entry naming its `source` and carrying `session_id` / `runtime_arn`; `surefire` carries
  `reason`, stating why no span was read on a local-first run whose tree never sat under the run
  directory); also
  `role_usage` (the priced per-role token rows of `autonomous_agent.harness.plan_measures.role_usage` over the
  run's `trials.jsonl`, `None` when the arm-X row has no `metrics.usage.by_role`), `role_settings`
  (the `role`/`settings` trace events: `model_id`, `effort`, `max_tokens`, `read_timeout`,
  `thinking_display`, `context_clear_at`, `context_keep_turns` per built agent) and
  `context_cleared` (the `context`/`cleared` events: `role`, `context_tokens`, `results`,
  `chars_before`, `chars_after`, `kept_latest_views`) — the FLOW's `Tokens per role` section;
  also `storage` — the FLOW's
  `## Storage` section: `policy` (run-meta `storage_policy`, `unrecorded` when events exist without
  the key), `reason`, `local_work` (the chosen work root's record), `materialised` / `published` /
  `landed` (one entry per `efs` event across the run's `trace.jsonl` and every
  `agents/*/trace.jsonl`, a tailed copy counted once by `(phase, role, path)`: `agent`, `role`,
  `story`, `files`, `bytes`, `seconds`, `applied`, `how`, `error`, `maven_config`;
  every `landed` entry also `repos`, the event's per-repository results as
  `[{repo, applied, files}]`, `[]` for a single tree) and `efs_refusals` (the `refused` events with `rule: efs`);
  the key is **absent** on a run that records no `storage_policy` and no `efs` event;
  `arms[arm].exploration` (from the stream)
  and `x.exploration[role]` (from `trace.jsonl`) carry one block each, the same shape — how the arm or
  the role *looked* before it decided a scope: `estate_listings`, `clones`, `clone_commands`,
  `spaces_searched` / `spaces`, `searches`, `name_searches` / `name_search_queries`, `directions`,
  `lorekeeper_calls_by_tool`, `heuristic` (`EXPLORATION_KEYS`) and
  `search_code_calls` / `search_code_scoped` / `search_code_unscoped` (a `search_code` call is scoped
  when its `space_ids` names a space) with `search_code_scope`, the FLOW's phrase `scoped k of n`,
  and `search_code_defaulted` (a call that named none and was sent with the run's ids:
  one `search_scope`/`defaulted` event; neither scoped nor unscoped; the phrase then ends
  `, defaulted d`);
  `None` without a stream or a trace;
  also `scope` (the two gates'
  `scope` events: `terms`, `counts`, `surfaces`, `in_scope`, `findings`, `finding_kinds`) and `consumers`
  (the `blast_radius`/`consumers` event: `identifiers`, `looked_up`, `truncated`, `consumers`, `page`,
  `skipped`, `findings`, `finding_kinds`), each `None` without its event;
  also `blast_radius` — `prefetch` (the
  `blast_radius_prefetch`/`done` summary: `seeds`, `pages`, `affected`, `unresolved`, `truncated_seeds`,
  `errors`, `skipped`, `page_states`, `findings`) and `reach` (both gates' `blast_radius`/`reach` events
  by role: `counts`, `covered`, `dismissed`, `unaddressed`, `changed_outside_pages`, `findings`), each
  `None` without its event;
  also `conventions` — the design gate's `conventions` event (`conventions`, `owners`,
  `consumers`, `findings`, `finding_kinds`, `conflicts`), the task gate's under `plan` (`stories` by id
  with `unplanned` / `unused`, `findings`, `finding_kinds`), the totals `unplanned` / `unused` (`None`
  without the plan event) and `row`, the FLOW's Architect sub-table line (`shared conventions: n ·
  owners n · conflicts n · unplanned n`); `None` without the design gate's event;
  also `shape` (the design gate's `shape` event —
  `depth`, `p0_count`, `p0_files`, `findings`, `reasked` — the Architect's sketch rounds under `rounds`
  (`round`, `taken`, `error`), the task gate's `task_findings` and `row`, the FLOW's Architect sub-table
  line `shape: depth n · p0 n · findings n · re-asked yes|no`; `None` without any `shape` event) and
  `budget` (every `budget`/`phase` event: `elapsed`, `remaining`, `extended_to`, `ceiling`, `reason`;
  `[]` without one); `trace.fanout` carries `held_by` (`{}` on an event without the key),
  `budget_stopped` / `not_run_budget` when recorded, each `stories[*]` `waited_for` (the `held_by`
  reasons joined, `""` never held, `None` not recorded); `trace.research[<role>]` carries `cap` (the
  dispatch's width) and `refused` (the `research`/`refused` events) when recorded; `trace.output_tools`
  counts `truncated` under `StoryDetails` from the `segment`/`description_truncated` events;
  `role_settings` keeps every field of the event, `effort_note` included;
  also `shell_time` — per role `{calls, seconds}` from the
  shell tools' `tool`/`result` events (`elapsed_s` summed, rounded to 0.1) across the run's trace and
  every `agents/*/trace.jsonl`, a tailed copy counted once by `(container, role, seq)`; `None` without
  such an event; `not_applicable` — `{field: reason}` for a field that is
  null by construction (`containers` on in-process roles, `surefire` on a non-Maven toolchain,
  `storage.landed[*].seconds`), `{}` when none is; `integration` on in-process roles reads
  `report_present` from the `test_repairs` event and the build line from `status.md`;
  `artifacts["launches.jsonl"]`; `storage.tally` and the `landed` entries' `agent` / `bytes` / `how`
  joined from the same role's publication, a story child's `story` from its label;
  `trace.refused_by_rule`, `tree_mutating_git`, `ln_s`, `read_timeouts` and `tool_errors.by_kind`
  (a shell failure is `non_zero_exit` or `stderr_only`, by the event's `exit_code`,
  on a trace that records exit codes; `shell` on one that does not; a call the Guardrail
  refused is `refused` and one the sandbox timed out `timeout`, and `shell_time` carries `untimed` -
  the shell results without `elapsed_s` - where there are any);
  `search_code_scope` (the `search_code` calls summed per group: a role, its
  `researchers`, `segments`, `children`, `other` instances, `total`), `rule` and `seq` on each of
  `trace.refused.events`, `trace.tool_errors.events` (`role`, `seq`, `tool`, `kind`, `first_line`), and
  in `meta` the `backend`, `model_probe`, `arm_cli` and `runtime_versions` of `run-meta.json` - each
  `not_applicable` with its reason on a run that does not record it;
  `arms[*].gate.gate_requested_at` / `gate_started_at` (when the gate was requested and
  when it took its slot and really started - the request plus `wait_s`; `not_applicable` on a row
  without them);
  `trace.ids_composed` (`unknown_component` / `unknown_space` answers, by code and role);
  `x.stories[*]` carry `wall_s` / `wall_source` (`containers` | `trace`), `tasks`
  (`{done, total}`) and `verification`; `x.containers` holds the agent arms' AgentCore sessions
  (`kind: arm`, from `launch-<arm>-<n>/arm-exit.json`); `arms.x.exploration` is the whole trace's
  block; `trace.editor_notes` counts the editor's rewritten answers by kind; `not_applicable` names
  a local-first `surefire`, the stories no record times and, on the Node toolchain, the
  per-repository baseline counts;
  `x.integration.tests_failed` is the classification's count (`status.md`'s headline;
  a module that does not compile is one failure) with the report's own as `tests_failed_reported`;
  arm X's `baseline_repairs.verified_green_by` (one `{row, failing_added,
  failing_added_count, ids_from, by}` per gate row failing on tests the patch adds that a child or
  the integration pass reported green; counted under `counts`) and the same names on the gate row;
  `gate.not_compiled` (the gated modules of a Maven gate that did not
  compile and ran no test), `gate.compiled_all` and `gate.vanished_not_compiled` (the
  baseline-passing tests of those modules, in no comparison; `gate.vanished_not_compiled_ids` when
  there is one) - each `not_applicable` with its reason on a row without it and on a Node gate;
  `gate.not_compiled_at_baseline` (how many `not_compiled` modules did
  not compile at the baseline either, from the baseline's module record) - `not_applicable` with
  its reason when the baseline kept no such record, on a row without it and on a Node gate;
  `gate.suites_failed_to_run` (how many suites of a many-part gate the
  runner could not run), `gate.suites_failed_to_run_rows`, `gate.suites_failed_to_run_arm` (those
  the arm wrote or changed, or whose tests passed at the baseline: the gate does not read compiled)
  and `gate.suites_failed_to_run_baseline` - each `not_applicable` with its reason on a row
  without it and on a single-tree gate;
  each `verified_green_by` entry carries `kind` - `tests_failed`, or `failed_to_run` when its
  ids are files the patch wrote that the gate could not load or compile - and `counts` carries
  `verified_green_failed_to_run` (absent on a row without the list; an entry without `kind` is
  `tests_failed`); a third `kind`, `existing_suite_failed_to_run` - a
  suite the patch did not write that the gate could not run in a row the patch changed and that
  ran at the baseline - is counted as `verified_green_existing_suite` (absent likewise);
  `x.integration.tests_failed_difference` is `None` when the two agree,
  else `{headline, reported, modules_counted, reason}` (the non-compiling modules counted as one
  failed test each, and whether they are the whole difference);
  an arm's `finished_at` from `orchestration.json` when its journal row has none;
  `search_code_scope` counts `defaulted` per group (the phrase then ends
  `, defaulted d`); `run_spaces` (the `run_spaces`/`resolved` event: `corpus`, `space_ids`,
  `spaces_unmatched`); `blast_radius.late_fetched` (the `blast_radius`/`late_fetch` event: `seeds`,
  `pages`, `affected`, `errors`; empty when the reach events carry the key and no seed was fetched
  late) and `late_fetched` on each `blast_radius.reach[role]`; `scope.design_reask` and
  `scope.design_refusal` carry `round`, `retried`, `reasoning_dropped` and, when the repeated call
  failed, `retry_error`; `context_cleared[*].reasoning_dropped`; `trace.tool_errors.events[*]` of an
  output tool carry `first_error` (the first line under the validator's heading - `first_line` stays
  the heading); `trace.output_tools[tool].rejected_fields` (`{field: rejections}` by the last
  segment of each refused field's path, or by the field the refusal message names when
  it opens with one, so a refusal a container's validator speaks for a nested field, an `api`
  inside `integration_points`, is counted under the field; the opening is read with
  the validators' own helper, `autonomous_agent.authoring.nested_field_named`, imported inside the
  function - on a tool with a failed call);
  `trace.story_reask` (the `segment`/`story_reask` events - `events`, `segments` (per role
  and segment: `events`, `asked`, `taken`, `held`, `held_overlap` (the held stories that
  are also among the re-asked ones, 0 when disjoint), `fields` as `{field: {asked, taken}}`,
  `emits_not_identifiers`, `api_not_identifiers`, `description_truncated`), `by_role`, `totals`;
  `not_applicable` with its reason on a trace without the event) and `trace.segment_findings`
  (`description_truncated`: `events`, `stories`; `emits_not_identifiers`: `events`, `stories`,
  `entries`); `arms[arm].baseline_repairs.declared_in_module` is `[]` rather than absent; in `meta`
  `gate_width`, `gate_early_baselines`, `gates_deferred` and `deviation_names` (per sentence of `deviations` the
  harness constant that spells it, or that it starts with); in `run` `harness_log` (`sources`,
  `connection_pool_full`, `usage_notes` - the lines of `harness.log`, on AgentCore of the archived
  `agentcore-orchestrator-*.log`). Each reads `not_applicable` with its reason on a run that does
  not record it;
  `findings` (the gate findings left standing) also carries the
  fan-out's `claimed_files` (`path`, `stories`, `ordered`, `by`: `depends_on` | `fanout` | null),
  `path_claimed_twice` (the claims of stories that ran together - the finding) and
  `path_edited_in_order` (the claims of ordered stories - expected, never under `standing`), with
  its own `not_applicable` naming the reason on a run without the field;
  an unordered entry of `claimed_files` carries `reason` (`in flight together` |
  `no schedule recorded` | `earlier patch did not land`, the last with `not_landed`, the stories;
  also `dependency cycle` - two of the stories depend on each other - and the landing is
  read for the entry's own `path` when the ledger's landing entry names the paths that are missing);
  `findings.counts` is the fan-out event's `finding_counts` - the true length of
  `findings`, `claimed_files`, `claimed_paths`, plus `path_claimed_twice`, `path_edited_in_order`,
  `ordered_by` and `unordered_by` - `findings.counts_exact` says whether they are exact (`false`
  on an event without them, recounted from a cut list, with `not_applicable.counts`), and
  `findings.kinds.path_claimed_twice` is the event's count, whatever `standing` lists (whole
  when a record completes it, else what the trace line kept - `findings.capped`);
  `findings.texts` is every finding text of the fan-out, whole, and
  `findings.texts_source` where it was read: `trace` when the trace line was not cut, else
  `ledger.json` (the arm-X run directory's `developer_fan_out`) or `trials.jsonl` (the arm-X row's
  copy of it) - `null` with the reason under `findings.not_applicable.texts` when the line was cut
  and the run directory holds no such record, and on a trace without a fan-out event;
  the dump reads the whole record: `trace.segment_findings.emits_not_identifiers`
  also carries `entries_distinct` (the events' `entries` - an entry of both fields once) and
  `stories_reasked` (their `reasked` - one per story), `trace.story_reask` carries
  `not_identifiers` (rows, `totals`) and `stories_reasked` (rows, `by_role`, `totals`), each
  `{"not_applicable": <reason>}` where an event carries no such total; and the
  `standing`, `claimed_files` and `claimed_paths` of `findings` are completed from the record
  `texts` is read from when the trace line cut them - `findings.standing_source`,
  `claimed_files_source`, `claimed_paths_source` say `trace` or the file - while a cut list no
  record holds stays the capped one and is named under `findings.capped` with the reason (a run
  whose arm row was never journalled and whose ledger file was not kept has no such record);
  a capped list never keeps the trace line's cut mark - `findings.cut` maps each list
  under `findings.capped` to the number of entries its line dropped; a record holding any of the
  three lists is read (one without `findings` completes the claim lists) and, the record being
  the last fan-out's, completes the last fan-out event only; `findings.path_match` counts the
  claims matched to a recorded landing path by the match used (`exact` | `repository` - placed through the
  story's own repository - | `trailing`, the fallback; `null` with the reason under
  `findings.not_applicable.path_match`); `entries_distinct_across_events` and
  `segments_repeated` on `trace.segment_findings.emits_not_identifiers`,
  `not_identifiers_across_events` and `segments_repeated` in the totals of `trace.story_reask` (a
  role's segment answered again counts its entries per event: the last event of each segment is
  summed); and `blast_radius.reach[role]` carries `dismissed_by_design` (the list, and its length
  in `counts`; `not_applicable` / `null` on an event without it);
  `trace.design_gate.left_out` is the design gate's `left_out` event - `counts` per finding kind,
  their `total`, the `findings` - or `not_applicable` with its reason on a trace without it;
* `activity` — the events of `harness-activity.jsonl` through `autonomous_agent.harness.activity_log` when that
  module exists, else `[]`.
* `pair` — only with `--pair-with OTHER_RUN_DIR` (a pair split across two
  records, e.g. an AgentCore A+B invocation and an X re-invocation): `primary` / `secondary` (the two
  directories), `arms_from_secondary` and `sources` (`{arm: "primary" | "secondary"}`). An arm is the
  secondary's when the primary has no row for it or a refusal at $0 (`status` not ok and
  `bedrock_cost_usd` 0/None) and the secondary's is not; its diff, stream and exploration come from the
  same run as its row, and `x` (the `aa-runs/` block and the priced role usage) follows arm X. `run`,
  `meta` and `activity` stay the primary's. The key is absent without the flag.

**`x.profile`** - where arm X's dollars and seconds went, so a ranking needs no
hand extraction: `{roles, stages, critical_path, wall_s, top}`.

* `roles` - `test_preflight`, `business`, `architect` (its own calls and its detail segments'),
  `researchers` (every researcher of either role, one group), `developer_children` (every story's
  child, one group, with `stories` - the same figures per story id) and `integration`. Each:
  `model_calls` (the `model`/`call` events); `context_mean_tokens` / `context_peak_tokens` (the
  prompt size of one call - input, cache-read and cache-write tokens together - over the
  `model`/`context` events); `context_matches_usage` (do those sizes add up to the role's
  `role_usage` row: true means the per-call figures are the billed ones, whole); `call_usage`
  (`calls` - the `model`/`call` events that carry their own `usage` - and
  their `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens` summed, with
  `cache_read_share`, the cache-read tokens over the prompt tokens; `not_applicable` on a trace
  whose calls carry none; where every call of the role carries one, the context figures are the
  calls' own, not the `model`/`context` events' written one call late); `cost_usd` (the
  role's `role_usage` row) and `cost_share` (`cache_read` / `cache_write` / `output` / `input`:
  each counter of the row priced alone at the card `role_usage` prices the row with -
  `accounting.aggregate_cost_usd` at the run's one model - over their sum); `wall_s` with
  `wall_source` and `sessions` (`containers`: the summed `elapsed_s` of the role's sessions, which
  run side by side in a group, so a group's figure is session time, not a span; `trace`: the summed
  `elapsed_s` of its model calls and tool results on a run whose roles ran in-process); `shell_s` /
  `shell_calls` (`x.shell_time` summed); `reasks` (the events of phase `reask`, `scope_reask`,
  `story_reask`; a gate's event without a role is its node's) and `refusals` (the
  `guardrail`/`refused` events). A story also carries `cost_source`: `usage.json` - its sessions'
  own counters (`agents/*/usage.json`) priced at the same card - `calls` where every
  call of the story carries its own usage, priced as billed - or `estimate` where no record
  prices one story (roles in-process): the story's calls priced with the growth of the prompt from
  one call to the next as cache write and the rest as cache read, scaled so the stories add up to
  the group.
* `stages` - `test_preflight`, `business`, `architect`, `design_gate`, `fan_out`, `integration`,
  each `{wall_s, share, source}`, `share` of `wall_s` (the arm-X row's `metrics.wall_clock_s`).
  `source: containers` - the role's own session; the design gate from the Architect's exit to the
  first child's launch, the fan-out from there to the last child's exit. `source: artifacts`
  (roles in-process) - the mtimes of `prompt.md`, `requirements.json`, `design.json`, `tasks.json`
  and `status.md` in turn (the design gate is then inside `fan_out` and reads `not_applicable`),
  the test preflight from its `done` event (`source: trace`). The preflight runs beside Business:
  the shares do not add up to 1, its stage carries `overlapped:
  true` and `on_critical_path`, and its entry in `top.wall` `overlapped: true`.
* `critical_path` - `{preflight_end, first_child_start, slack_s, on_critical_path,
  source}`: the test preflight's end against the first child's start. `slack_s` is the first
  child's start minus the preflight's end; `on_critical_path` is true when it is zero or less -
  only then did the preflight hold the arm, and only then are its seconds wall time of the arm.
  `source: containers` - the preflight sessions' last exit stamp and the children's first launch
  stamp (exact); `source: events` (roles in-process, trace events stamped `at`) - the
  preflight's `done` event against a child's earliest event (exact);
  `source: artifacts` (roles in-process, an unstamped trace) - `prompt.md`'s mtime plus the `elapsed_s`
  of the preflight's `done` event against `design.json`'s mtime, a lower bound of the slack (the
  design gate runs before a child starts). `{"not_applicable": "<reason>"}` without the stamps.
  Beside it, `x.trace.story_reask.alone` counts the length re-asks made with one story
  alone: `count`, `request_tokens`, `output_tokens`, `seconds`, `taken`, `refused_again`,
  `failed`, `events_without` and `rows`; `not_applicable` when no re-ask event carries the list.
  The profile reads each recorded event once (`trace_events`): the run's trace, plus what
  a session's own `agents/<id>/trace.jsonl` holds that the dispatcher never tailed into it.
* `top` - `cost`: the `PROFILE_TOP` (5) largest `{name, kind: role | story, cost_usd}` (the
  children are listed story by story, not as a group); `wall`: the five largest `{name, kind:
  stage | story, wall_s}`.
* `design` (`x.profile.design`) - the design stage's model calls attributed to
  the phases of a design, from the usage each `model`/`call` event of a design role carries (a
  label whose base starts `architect`; another role's researchers are not counted):
  `{model_id, phases, total, research, segments, first_request_tokens, tool_definition_chars}`.
  `phases`, in the order the run met them, only those that have a call:
  `explore_before_research` (the role's own calls up to and including the one that sent its
  researchers; every call before the sketch on a design that sent none), `explore_after_research`
  (from the digests' return to the sketch), `sketch` (the first call that emits an output tool),
  `scope_round_<n>` / `scope_evidence` (each later sketch the gate's `scope_reask` event names,
  with the calls the role made before answering), `sketch_reask` (a later sketch no scope event
  names), `reach_reask` (the calls of the one look at the finished design, answered or
  failed), `scope_followup` (the
  calls of the one ask after the scope rounds, likewise), `after_sketch` (calls after the last sketch), `detail_segments` (every `[segment-…]`
  agent, re-asks included) and `researchers` (every `[research-…]` agent of the design role).
  Each phase: `calls` (`calls_without_usage` when some carry none), `input_tokens`,
  `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `cost_usd` (the counters priced at
  the card of the model the role's `role`/`settings` event names) and `cost_share` of the
  design's dollars, `model_s` / `tool_s` (the summed `elapsed_s` of its calls / tool results),
  `span_s` (clock time: for the role's own phases from the phase before to its last call or tool
  result, less `research_wait_s` - the `research`/`done` seconds it waited, which are the
  researchers'; for segments and researchers, which run side by side, the first event of any of
  them to the last) and `tools` (`calls`, `result_chars`, `by_tool`). `total` adds the phases up
  (no span). `research`: `jobs`, their `output_tokens` and `notes_chars`, and `digest_chars` -
  the size of what the research tool returned into the role's context. `reads`
  (`autonomous_agent/harness/design_reads.py` lists the keys): `per_call` by phase, the detail
  agents' calls per agent and tool calls by kind, exact `repeats` of a read, `first_calls` and
  `cold_calls` (a call that read no cached token, with the wait before it). `segments`: `segments`,
  `reasks` (the `story_reask` events) and the lone re-asks' `reask_output_tokens` / `reask_s`.
  `first_request_tokens`: the prompt of the first call of the role (`design`) and the mean over
  its segment agents and researchers - the system prompt and tool definitions each request
  carries, with the first user turn. `{"not_applicable": "<reason>"}` on a trace without a
  design role's call or whose calls carry no usage of their own; a phase's `cost_usd` and
  `cost_share` on a trace that names no model with a card.
* Facts of the run directory's files
  (`autonomous_agent/harness/run_files_facts.py` lists the keys): `x.stories[].cost_usd` / `tokens` and
  `x.story_costs`, `x.files`, `x.failures`, `x.trace.test_preflight.selection_durations`,
  `x.scope.reach_reask.lookup_detail`, and `role_tools_chars` beside `tool_definition_chars`.
* `x.profile.cold_calls` (`autonomous_agent/harness/cold_calls.py` lists the keys): per
  profile role the calls made after a wait over the cache's lifetime, the tokens they wrote to
  the cache, their dollars and the tool waited on, with up to twelve `rows`.

**Exact and estimated.** Exact on both backends: the calls, the mean and peak context (a session's
events are tailed into the run's trace with `container` added; the sizes are the provider's usage
deltas), `cost_usd` and `cost_share` of a role, a story's `cost_usd` from `usage.json`, the
`containers` walls and stages. Estimates: a story's `cost_usd` with `cost_source: estimate`;
a `trace` wall (tools one turn ran together are summed, so it over-reads; no wait is in it); an
`artifacts` stage (file mtimes). A field the run did not record reads `{"not_applicable":
"<reason>"}`, the whole block on a run without a trace.

**`arms[<arm>].profile`** - the same for an agent arm (every arm but `x`),
read from `stream-<arm>-1.jsonl` and the arm's `trials.jsonl` row: `turns` (the distinct message
ids of the session's `assistant` records; `num_turns` is the result event's figure),
`context_mean_tokens` / `context_peak_tokens` (one turn's prompt: uncached input, cache read and
cache write together) with `context_matches_usage`, `cost_usd` / `cost_by_kind` / `cost_share`
(`cache_read`, `cache_write`, `output`, `input`, each counter priced alone at the model's card;
`cost_source`: `trials.jsonl`, `stream result`, or `stream turns` on a session cut before its
result), `time` (`wall_s` and `model_s` - the result event's `duration_ms` and `duration_api_ms` -
`tool_s`, their difference, which holds the tool runs and the CLI's own time, and `model_share`),
`tools` (`{calls, result_chars}` per tool, the knowledge store's tools as one group `store` with
`by_tool`; `tool_calls` and `result_chars` are the totals), `compactions` (the
`system`/`compact_boundary` events: `count`, and `trigger`, `pre_tokens`, `post_tokens` of each)
and `context_bound` (the trial row's). A field the record does not hold reads
`{"not_applicable": "<reason>"}`, the whole block on an arm without a stream.
A session that compacted keeps every one of these - the split of its time is
`time.model_s` / `time.tool_s`, never a key of the profile itself, and the result event carries
both durations whatever the session did - and gains: `duration_ms` on each compaction event and
`compactions.seconds` / `time.compaction_s`, their sum (a compaction is a model call: its seconds
are inside `model_s`, not `tool_s`); `compactions.prompt_tokens`, the
input-side tokens of the compaction calls (the session's counters less the turns' prompts); and
`context_usage_basis`, which says that `context_matches_usage` is true because the turns add up
to the result event's own `usage` (the session's turns) while the session's counters also hold
the compaction calls, which are no turn of the stream. A difference no compaction explains
reads false.

**A run with several trials** - one where `run_record.trial_numbers` finds
more than one trial of an arm (the `trial` of its `trials.jsonl` rows, the `<n>` of its
`diff-<arm>-<n>.patch` and `stream-<arm>-<n>.jsonl`, of `aa-runs/<task>-x-<n>` for arm X). Its
dump also holds:

* `trials` - `{"<arm>": {"<n>": {...}}}`: per arm and trial the block `arms[<arm>]` is on a run of
  one trial, read from that trial's row, `diff-<arm>-<n>.patch` and `stream-<arm>-<n>.jsonl` alone
  (an agent arm's `profile` prices that trial's counters over that trial's turns); arm X's block
  also carries `x` - the whole `x` block read from `aa-runs/<task>-x-<n>`, with that trial's
  journal row behind `role_usage`, `profile` and the fan-out record, and `wt-x-<n>` behind
  `surefire`. A trial that has left files and no row yet has a block whose row fields are null;
* `run.trials` - `{arm: count}`;
* the single-trial keys, by one rule: **each is the arm's last journalled trial** (the trial of
  the arm's last row in `trials.jsonl`; the highest trial on
  disk for an arm without a row). `arms[<arm>]` is `trials[<arm>][<that trial>]` without `x` and
  says which in `trial`; `x` is `trials.x[<that trial>].x` - the same trial as `arms.x` - and
  says which in `x.trial`; `run.x_dir` is its directory. `finished_at` from `orchestration.json`
  (the arm's end) is given to the arm's last trial only. `x.containers` of a trial's block lists
  the agent arms' hosted sessions of that trial (`attempt` is the trial),
  so the top-level `x.containers` holds those of the trial `x.trial` names. The last
  trial's `x` block is in the dump twice, at the top level and under `trials.x`: a
  JSON document cannot hold a reference and every reader of either place finds a whole block.

A run of one trial per arm carries none of these keys (`arms[<arm>]`
from the arm's row and the `-1` files, `x` from `<task>-x-1`; no `x.trial`, no `run.trials`). With
`--pair-with`, an arm taken from the secondary run brings its `trials` entry with it. The per-arm
table of a FLOW over such a run has one row per arm and trial, read from `trials`.

Pure reading: every sub-function returns `None` for a missing or unreadable file, never raises, so
a partial or live run still dumps. Some runs spell the integration pass
`executer` (`agents/role-executer-1`, role `executer`); the readers accept both spellings. Every
timestamp converted from epoch seconds is ISO-8601 UTC; the stream's own timestamps are kept as
written. This module does not import `autonomous_agent` at module level; `_role_usage` imports
`autonomous_agent.harness.plan_measures` (which does) inside the function, the way `_activity` imports
`autonomous_agent.harness.activity_log`, so the dump keeps one pricing rule rather than a second spelling of it;
`_deviation_constants` imports the two harness modules the same way, for the names of
their deviation constants.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.harness import (
    cold_calls,
    design_reads,
    gate_slots,
    run_files_facts,
    run_record,
)
from autonomous_agent.harness.scope_followup_facts import (
    DESIGN_SCOPE_FOLLOWUP,
    FOLLOWUP_MARK,
    followup_facts,
    mark_followup_turns,
    round_extras,
    terms_facts,
)
from autonomous_agent.harness.second_look_facts import (
    DESIGN_REACH_REASK,
    issue_facts,
    mark_reach_turns,
    reach_extras,
)

Json = dict[str, Any]

#: How much of a tool input or a command the stream timeline and the trace heads keep.
HEAD_CHARS = 90
#: How much of a command the `mvn` lists and the refusal records keep.
COMMAND_CHARS = 300
#: The integration pass's agent directory and role label, in order of preference.
INTEGRATION_DIRS: tuple[str, ...] = ("role-integration-1", "role-executer-1")
INTEGRATION_ROLES: frozenset[str] = frozenset({"developer[integration]", "executer"})
#: The trace node of the three storage events (`extensions.agentcore.constants.EFS_NODE`; this module
#: imports neither package, so the word is spelled here).
EFS_TRACE_NODE = "efs"
PREFLIGHT_ROLES: frozenset[str] = frozenset(
    {"developer[test_preflight]", "executer[test_preflight]"}
)
#: The artifacts whose mtimes mark the stages (the tick command's `for f in …` loop, plus the rest
#: of the run record a FLOW cites).
ARTIFACTS: tuple[str, ...] = (
    "prompt.md",
    "requirements.json",
    "requirements.md",
    "design.json",
    "design.md",
    "DESIGN_BACKLOG.md",
    "tasks.json",
    "tasks.md",
    "implementation.json",
    "status.md",
    "diff.patch",
    "HALT.md",
    "trace.jsonl",
    "containers.jsonl",
    # the AgentCore record of the same facts (`_containers` reads either).
    "launches.jsonl",
)
#: The trial-row fields copied as they are.
_TRIAL_FIELDS: tuple[str, ...] = (
    "trial",
    "status",
    "scored",
    "reason",
    "sandbox",
    "read_boundary",
    "context_bound",
    "outside_reach",
    "registry_named",
    "bedrock_cost_usd",
    "bedrock_cost_usd_graph",
    # a timed-out agent arm's figure - an estimate, beside a null cost.
    "bedrock_cost_estimate_usd",
    "pricing_source",
    "pricing_basis",
    "preflight_failed_tests",
    "complete",
    "finished_at",
)
#: The `metrics` fields copied as they are.
_METRIC_FIELDS: tuple[str, ...] = (
    "wall_clock_s",
    "tool_calls",
    "denied_tool_calls",
    "denial_causes",
    "mcp_calls_executed",
    "mcp_calls_failed",
    "turns",
    "stories_planned",
    "stories_built",
    "stories_partial",
    "stories_not_built",
    "tasks_planned",
    "tasks_done",
)
#: The tool-input keys whose value heads a stream timeline entry, in order of preference.
_INPUT_HEAD_KEYS: tuple[str, ...] = (
    "command",
    "file_path",
    "pattern",
    "path",
    "query",
    "prompt",
    "description",
)
_CHILD_DIR = re.compile(r"^child-(?P<story>.+)-(?P<attempt>\d+)$")
_CHILD_LABEL = re.compile(r"^developer\[S-[^\]]+\]$")
_MARKER_LINE = re.compile(r"(?:PREFLIGHT_FAILED_TESTS|REPAIRED_TEST):[^\n]*")
_BACKLOG_ROW = re.compile(r"^\|\s*(?P<id>S-[^|]+?)\s*\|")
_BOLD_FIELD = re.compile(r"\*\*(?P<key>[^*]+?):\*\*\s*(?P<value>.*?)(?=\s+·\s+\*\*|$)")
_OUTPUT_TOOL = re.compile(r"^[A-Z][A-Za-z]+$")
#: The `segment` phase of a batch whose over-cap story descriptions were cut at a sentence
#: (`segments.SEGMENT_DESCRIPTION_TRUNCATED`), and the output tool it is counted under: the
#: story `description` cap sits on the design's detail call only.
DESCRIPTION_TRUNCATED = "description_truncated"
TRUNCATING_TOOL = "StoryDetails"


# --- small readers (never raise) ------------------------------------------------------------


def iso(epoch: float | None) -> str | None:
    """Epoch seconds as ISO-8601 UTC (`2026-10-02T13:05:39+00:00`), or None."""
    if epoch is None or isinstance(epoch, bool):
        return None
    try:
        return datetime.fromtimestamp(float(epoch), UTC).isoformat()
    except OverflowError, OSError, ValueError, TypeError:
        return None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _read_json(path: Path) -> Any:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _read_jsonl(path: Path) -> tuple[list[Json], int] | None:
    """Every object line of a JSON-lines file and the count of lines that did not parse."""
    text = _read_text(path)
    if text is None:
        return None
    rows: list[Json] = []
    errors = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            errors += 1
            continue
        if isinstance(payload, dict):
            rows.append(payload)
        else:
            errors += 1
    return rows, errors


def _head(value: Any, limit: int = HEAD_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return " ".join(text.split())[:limit]


def _count(value: Any) -> int | None:
    """The length of a list/dict, the int itself, else None — for fields that are lists or counts."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, (list, dict, str)):
        return len(value)
    return None


def _dict(value: Any) -> Json:
    """The value when it is a dict, else `{}` — so a reader can `.get` on a field of any shape."""
    return value if isinstance(value, dict) else {}


def _get(mapping: Any, *keys: str) -> Any:
    """Nested lookup tolerant of a non-dict at any level."""
    current = mapping
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


# --- run-meta.json --------------------------------------------------------------------------


def _gate_clean_reading(run_dir: Path, meta: Mapping[str, Any]) -> Json | None:
    """`meta.gate_clean_reading`: `{reading, changed_on, note}` for a many-part gate's
    run - `earlier` when every row was gated before the day the reading changed, `current` when
    none was, `mixed` otherwise (each row by its gate's own start, else the run's) - so a table
    that sets two runs side by side can say when their gate-clean cells are two readings."""
    if (meta.get("toolchain") or "maven") != "node":
        return None
    from autonomous_agent.harness import node_gate

    reading = node_gate.gate_clean_reading(
        node_gate.row_gate_moments(_journal_rows(run_dir), meta.get("started_at"))
    )
    if reading is None:
        return None
    return {
        "reading": reading,
        "changed_on": node_gate.GATE_CLEAN_READING_CHANGED.isoformat(),
        "note": node_gate.gate_clean_reading_note(reading),
    }


def _journal_rows(run_dir: Path) -> list[Json]:
    rows: list[Json] = []
    try:
        for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    except OSError:
        pass
    return rows


def _gate_wait(run_dir: Path, meta: Mapping[str, Any]) -> Json:
    """`meta.gate_wait`: the run record's when it has one, else the same record derived
    from each journal row's gate (`wait_s`, `queued_s`) - so a run whose record lacks the key
    reads the same way."""
    recorded = meta.get("gate_wait")
    if isinstance(recorded, dict):
        return recorded
    waits: list[tuple[str, int, float, float]] = []
    width: int | None = None
    for row in _journal_rows(run_dir):
        gate = _get(row, "score", "detail", "gate")
        if not isinstance(gate, dict) or not isinstance(gate.get("wait_s"), (int, float)):
            continue
        queued = gate.get("queued_s")
        waits.append(
            (
                str(row.get("arm")),
                int(row.get("trial") or 0),
                float(gate["wait_s"]),
                float(queued) if isinstance(queued, (int, float)) else 0.0,
            )
        )
        if isinstance(gate.get("width"), int):
            width = gate["width"]
    return gate_slots.gate_wait_record(waits, width=width)


def _meta(run_dir: Path) -> Json | None:
    # the one run record; on a recorded run that also holds a second file
    # (`run_meta.json`: the paths the trials used) its content is read with it.
    meta = run_record.read_run_record(run_dir)
    if not (run_dir / run_record.RUN_RECORD_NAME).is_file() or not meta:
        return None
    started = meta.get("started_at")
    out: Json = {
        "started_at": iso(started) if isinstance(started, (int, float)) else started,
        "started_at_epoch": started,
        "store_probe_attempts": meta.get("store_probe_attempts"),
        "store_probe": meta.get("store_probe"),
        "task": meta.get("task"),
        "arms": meta.get("arms"),
        "pinned_sha": meta.get("pinned_sha"),
        "model": meta.get("model"),
        "timeouts": meta.get("timeouts"),
        "read_boundary": meta.get("read_boundary"),
        # the agent arms' context bound; `None` on a meta without it.
        "context_bound": meta.get("context_bound"),
        "context_bound_source": meta.get("context_bound_source"),
        "corpus": meta.get("corpus"),
        "layout": meta.get("layout"),
        # `maven` or `node`; a run whose record lacks the key was gated by Maven.
        "toolchain": meta.get("toolchain") or "maven",
        # which gate-clean reading the run's rows use (`None` for a
        # single-tree gate, whose reading that day did not change).
        "gate_clean_reading": _gate_clean_reading(run_dir, meta),
        # what gates in sequence cost the run (the run record's, else
        # derived from the rows' own waits) and the gate containers' limits (`None` without it).
        "gate_wait": _gate_wait(run_dir, meta),
        "gate_limits": meta.get("gate_limits"),
        "sandbox_image": meta.get("sandbox_image"),
        "lorekeeper_health": meta.get("lorekeeper_health"),
        "credential_horizon": meta.get("credential_horizon"),
        "imds": meta.get("imds"),
        "mcp_surface": meta.get("mcp_surface"),
        "pricing": meta.get("pricing"),
        "arm_cache_baseline_digest": _get(meta, "arm_cache_baseline", "digest"),
        "gate_baseline_tests": _count(meta.get("gate_baseline")),
        # what the harness resolved before the first trial
        # (per role `effort` / `max_tokens` / `read_timeout`, `child_context_clear_at`,
        # `child_context_keep_turns`); `None` for a run without the key.
        "role_settings": meta.get("role_settings"),
        # `local-first` |
        # `mounted` with its reason, the chosen work root's record and the arms' worktree paths; `None`
        # for a run without the keys (`x.storage` is then absent too).
        "storage_policy": meta.get("storage_policy"),
        "storage_reason": meta.get("storage_reason"),
        "local_work": meta.get("local_work"),
        "worktrees": meta.get("worktrees"),
        # the paths the trials used (`worktrees` is the plan made before anything was
        # spent); `None` on a run that recorded none.
        "worktrees_made": meta.get(run_record.MADE_WORKTREES),
        # the harness's declared deviations
        # (a list of sentences) and the `--start-repo` override (`{name, source}`); `None` when absent.
        "deviations": meta.get("deviations"),
        "start_repo_override": meta.get("start_repo_override"),
        # the model-id probe's record, the arm CLI verdict, the
        # backend and - on AgentCore - each runtime's version as the preflight read it; a run
        # without a key reads `not_applicable` with its reason.
        "backend": meta.get("backend"),
        "model_probe": _recorded(meta, "model_probe", "model_probe"),
        "arm_cli": _recorded(meta, "arm_cli", "arm_cli (AA-669)"),
        "runtime_versions": _runtime_versions(meta),
        # the gate's width and whether baselines were taken early,
        # and the constant behind each sentence of `deviations`.
        "gate_width": _recorded(meta, "gate_width", "gate_width"),
        "gate_early_baselines": _recorded(meta, "gate_early_baselines", "gate_early_baselines"),
        # whether an arm's next trial started beside the previous one's gate.
        "gates_deferred": _recorded(meta, "gates_deferred", "gates_deferred (AA-866)"),
        "deviation_names": _deviation_names(meta.get("deviations")),
        # what the run held on disk at harness exit (`disk_space.run_sizes`).
        "sizes": _recorded(meta, "sizes", "sizes (AA-832)"),
        # what the launch measured before anything was spent
        # (`disk_space.FreeDisk.record`: free and total GB, the margin, its source, `ok`).
        "free_disk": _recorded(meta, "free_disk", "free_disk (AA-816)"),
    }
    return out


#: the suffixes of the harness's deviation constants - a whole sentence, or the opening of
#: one built at launch - and the modules that hold them.
_DEVIATION_SUFFIXES: tuple[str, ...] = ("_DEVIATION", "_DEVIATION_PREFIX")
_DEVIATION_MODULES: tuple[str, ...] = (
    "autonomous_agent.harness.abx_harness",
    "autonomous_agent.harness.arm_run",
)
NO_DEVIATIONS = "run-meta.json carries no deviations list"
NO_DEVIATION_CONSTANT = (
    "no deviation constant of this checkout spells the sentence or opens it: written in line at "
    "launch, or reworded since the run"
)
NO_HARNESS_MODULES = "the harness modules could not be imported: no constant to compare with"


def _deviation_constants() -> dict[str, str] | None:
    """`{name: sentence}` of the harness's deviation constants; None when a module does not import.
    Imported here, never at module level (the module docstring's rule)."""
    import importlib

    constants: dict[str, str] = {}
    for module_name in _DEVIATION_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001 - a facts dump never fails on an optional source
            return None
        for name, value in vars(module).items():
            if name.endswith(_DEVIATION_SUFFIXES) and isinstance(value, str) and value:
                constants.setdefault(name, value)
    return constants


#: The least a sentence shares with the template it was rendered from: characters, and the share
#: of the template.
_RENDERED_MIN_CHARS = 80
_RENDERED_MIN_SHARE = 0.5


def _rendered_from(sentence: str, constants: Mapping[str, str]) -> str | None:
    """The constant a sentence was rendered from: the one whose opening it shares the longest, when
    that opening is at least `_RENDERED_MIN_CHARS` and half the constant; else None."""
    best: tuple[int, str] | None = None
    for name, value in sorted(constants.items()):
        shared = len(os.path.commonprefix([sentence, value]))
        if shared >= max(_RENDERED_MIN_CHARS, _RENDERED_MIN_SHARE * len(value)) and (
            best is None or shared > best[0]
        ):
            best = (shared, name)
    return best[1] if best is not None else None


def _deviation_names(deviations: Any) -> Any:
    """`meta.deviation_names`: one entry per sentence of `meta.deviations`, in
    order - the name of the harness constant that is the sentence, else of the longest one the
    sentence starts with (a sentence built at launch from a constant), else of the one it shares
    its opening with for at least half the constant (a template whose clause was rendered at
    launch), else `not_applicable` with the reason. `not_applicable` for the whole list on a record
    without one."""
    if not isinstance(deviations, list):
        return {"not_applicable": NO_DEVIATIONS}
    constants = _deviation_constants()
    if constants is None:
        return {"not_applicable": NO_HARNESS_MODULES}
    by_sentence = {value: name for name, value in sorted(constants.items(), reverse=True)}
    names: list[Any] = []
    for sentence in deviations:
        text = sentence if isinstance(sentence, str) else ""
        name = by_sentence.get(text)
        if name is None:
            opening = max(
                (value for value in by_sentence if text.startswith(value)), key=len, default=None
            )
            name = by_sentence[opening] if opening is not None else _rendered_from(text, constants)
        names.append(name if name is not None else {"not_applicable": NO_DEVIATION_CONSTANT})
    return names


#: the two lines only the harness log holds - the store client's pool warning and the
#: usage note of a trial whose harvest and graph disagree by the researchers' row.
POOL_FULL_TEXT = "Connection pool is full"
#: the store client's filter prints the first such line of a server session
#: and sums the session in one line (`grounding.server_stderr.summary_line`: `<head> <n> in this
#: session, …`); the count reads the `<n>` and the printed line is not counted twice.
POOL_SUMMARY_TEXT = "store server: connection-pool warnings:"
_POOL_SUMMARY = re.compile(re.escape(POOL_SUMMARY_TEXT) + r"\s+(\d+)")
USAGE_NOTE_TEXT = "> note: usage"
HARNESS_LOG = "harness.log"
ARCHIVED_LOG_GLOB = "agentcore-orchestrator-*.log"
NO_HARNESS_LOG = (
    f"the run directory holds no {HARNESS_LOG} and no archived {ARCHIVED_LOG_GLOB}: nothing "
    "records the harness's own lines"
)


def harness_log_counts(run_dir: Path) -> Json:
    """`run.harness_log`: how many lines of the harness log name a full
    connection pool and how many are a usage note, with the files read (`sources`) - the run's
    `harness.log`, else every archived orchestrator log of an AgentCore record (the full archive,
    never the harness-only excerpt beside it). `not_applicable` with the reason without either."""
    local = run_dir / HARNESS_LOG
    try:
        paths = [local] if local.is_file() else sorted(run_dir.glob(ARCHIVED_LOG_GLOB))
    except OSError:
        paths = []
    counts = {"connection_pool_full": 0, "usage_notes": 0}
    sources: list[str] = []
    for path in paths:
        text = _read_text(path)
        if text is None:
            continue
        sources.append(path.name)
        for line in text.splitlines():
            counts["connection_pool_full"] += POOL_FULL_TEXT in line
            summed = _POOL_SUMMARY.search(line)
            if summed is not None:  # the session's count, less its one printed line
                counts["connection_pool_full"] += int(summed.group(1)) - 1
            counts["usage_notes"] += USAGE_NOTE_TEXT in line
    if not sources:
        return {"not_applicable": NO_HARNESS_LOG}
    return {"sources": sources, **counts}


def _recorded(meta: Json, key: str, named: str) -> Any:
    """`meta[key]`, or `not_applicable` with its reason on a run without the key."""
    value = meta.get(key)
    if value is None:
        return {"not_applicable": f"recorded before run-meta.json carried {named}"}
    return value


def _runtime_versions(meta: Json) -> Json:
    """`{runtime: version}` from the AgentCore preflight's `endpoints` check; else
    `not_applicable` with the reason - a docker run launched none, a record may name none."""
    if meta.get("backend") != "agentcore":
        return {"not_applicable": "docker backend: the run launched no AgentCore runtime"}
    runtimes = _get(meta, "agentcore", "checks", "endpoints", "runtimes")
    versions = (
        {
            str(name): entry.get("version")
            for name, entry in sorted(runtimes.items())
            if isinstance(entry, dict) and entry.get("version") is not None
        }
        if isinstance(runtimes, dict)
        else {}
    )
    if not versions:
        return {"not_applicable": "the AgentCore preflight record names no runtime versions"}
    return versions


# --- trials.jsonl, diff patches, streams ----------------------------------------------------


def _trial_facts(row: Json | None) -> Json:
    """The FLOW's per-arm table columns from one `trials.jsonl` row (all None without a row)."""
    row = _dict(row)
    metrics = _dict(row.get("metrics"))
    score = _dict(row.get("score"))
    tool_usage = _dict(row.get("tool_usage"))
    gate = _get(score, "detail", "gate")
    repairs = row.get("baseline_repairs")
    out: Json = {key: row.get(key) for key in _TRIAL_FIELDS}
    out.update({key: metrics.get(key) for key in _METRIC_FIELDS})
    out.update(
        {
            "task_id": row.get("task_id"),
            "recall": score.get("recall"),
            "touched": score.get("touched"),
            "overreach": score.get("overreach"),
            "expected": score.get("expected"),
            "gate": _gate_facts(gate),
            "baseline_repairs": _repairs_facts(repairs),
            "server_status": tool_usage.get("server_status"),
            "lorekeeper_first": tool_usage.get("lorekeeper_first"),
            "hook_injections": tool_usage.get("hook_injections"),
            "by_tool": tool_usage.get("by_tool"),
            "usage_by_role": _get(metrics, "usage", "by_role"),
            "billed_tokens": _get(metrics, "usage", "billed_tokens"),
            # `true` on a record that is not a total (a cut stream), and whether its
            # output count was estimated from the stream's content; `None` when the row says neither.
            # what the per-role harvest billed, beside the graph's figure above.
            "billed_tokens_harvest": row.get("billed_tokens_harvest"),
            "usage_partial": _get(metrics, "usage", "partial"),
            "usage_output_estimated": _get(metrics, "usage", "output_estimated"),
            "developer_fan_out": _fan_out_facts(row.get("developer_fan_out")),
        }
    )
    return out


#: Why a gate row has no `gate_started_at` / `gate_requested_at`.
NO_GATE_START = (
    "recorded before the gate row carried gate_started_at (AA-732), or the gate held no slot"
)


def _gate_facts(gate: Any) -> Json | None:
    if not isinstance(gate, dict):
        return None
    keys = (
        "ran",
        "compiled",
        "tests_total",
        "baseline_failures",
        "current_failures",
        "regressions",
        "newly_passing",
        "summary",
        "no_regressions",
        "by_service",
        "stale_modules",
        "stale_reports_ignored",
        "moved_aside",
        "findings",
        # how long the gate waited for its slot and how many there were.
        "wait_s",
        "width",
    )
    out: Json = {key: gate.get(key) for key in keys}
    # when the gate was requested and when it took its slot and started (the
    # request plus `wait_s`); `not_applicable` on a row without the keys.
    for key in ("gate_requested_at", "gate_started_at"):
        out[key] = (
            gate[key] if isinstance(gate.get(key), str) else {"not_applicable": NO_GATE_START}
        )
    # the Node gate's per-repository baseline record (`tests`, `failing`,
    # `source`, `elapsed_s`, `cached`, `prewarmed`); `None` for a row without it and for Maven.
    baselines = gate.get("baselines")
    out["baseline_tests_by_repository"] = baselines if isinstance(baselines, dict) else None
    out["failed_rows"] = _failed_gate_rows(gate.get("by_service"))
    # the rows the gate could not judge (`built: not gated`), by name.
    by_service = gate.get("by_service")
    out["not_gated"] = sorted(
        service
        for service, row in (by_service.items() if isinstance(by_service, dict) else ())
        if isinstance(row, dict) and row.get("built") == "not gated"
    )
    # of those, the parts whose tests cannot run on the platform - the
    # row's own list, else (a row without the key) derived by the same rule.
    recorded_ungated = gate.get("ungated")
    out["ungated"] = (
        [str(name) for name in recorded_ungated]
        if isinstance(recorded_ungated, list)
        else sorted(
            service
            for service, row in (by_service.items() if isinstance(by_service, dict) else ())
            if isinstance(row, dict)
            and row.get("built") == "not gated"
            and "unavailable" in (row.get("failure_class"), row.get("baseline_failure_class"))
        )
    )
    # the rows judged by the exit code alone (`unmeasured: true`), by name.
    out["unmeasured"] = sorted(
        service
        for service, row in (by_service.items() if isinstance(by_service, dict) else ())
        if isinstance(row, dict) and row.get("unmeasured")
    )
    # the rows of modules or packages the arm added (`added: true`), by name.
    out["added"] = sorted(
        service
        for service, row in (by_service.items() if isinstance(by_service, dict) else ())
        if isinstance(row, dict) and row.get("added")
    )
    # the rows of touched modules outside the gate's test command, run without
    # a baseline (`extra: true`), by name.
    out["extra"] = sorted(
        service
        for service, row in (by_service.items() if isinstance(by_service, dict) else ())
        if isinstance(row, dict) and row.get("extra")
    )
    # the rows whose source differs from their baseline's and could not be
    # re-read (`comparison: incomparable`), by name - no regression is claimed for them.
    out["incomparable"] = sorted(
        service
        for service, row in (by_service.items() if isinstance(by_service, dict) else ())
        if isinstance(row, dict) and row.get("comparison") == "incomparable"
    )
    # the rows read from a report whose baseline is the exit pseudo-test
    # alone, recomputed or not (`compared_with_nothing: true`), by name; its length is the count.
    out["compared_with_nothing"] = sorted(
        service
        for service, row in (by_service.items() if isinstance(by_service, dict) else ())
        if isinstance(row, dict) and row.get("compared_with_nothing")
    )
    # the touched pin modules the Maven gate's test command did not reach
    # (and its extra run did not reach either);
    # `None` for a row without the key and for a Node gate.
    not_run = gate.get("not_run")
    out["not_run"] = list(not_run) if isinstance(not_run, list) else None
    # the tests the arm added or changed under no row the gate ran
    # (`{count, files, by_directory}`); `None` when there is none and on a row without the key.
    outside = gate.get("tests_outside_gate")
    out["tests_outside_gate"] = dict(outside) if isinstance(outside, dict) else None
    # the gated modules that did not compile and ran no test, whether every
    # gated module compiled, and the baseline-passing tests that were therefore in no comparison;
    # `not_applicable` on a row without the keys and on a Node gate.
    for key in ("not_compiled", "compiled_all", "vanished_not_compiled"):
        out[key] = gate.get(key, {"not_applicable": NO_NOT_COMPILED})
    if isinstance(gate.get("vanished_not_compiled_ids"), list):
        out["vanished_not_compiled_ids"] = list(gate["vanished_not_compiled_ids"])
    # how many of those modules did not compile at the baseline either;
    # `not_applicable` when the baseline kept no module record (a cached one without it, a Node gate).
    out["not_compiled_at_baseline"] = gate.get(
        "not_compiled_at_baseline", {"not_applicable": NO_BASELINE_MODULES}
    )
    # the suites of a many-part gate the runner could not run - the total,
    # the rows, how many are the arm's (the gate then does not read compiled) and how many failed
    # at the baseline too; `not_applicable` on a row without the keys and on a single-tree gate.
    for key in (
        "suites_failed_to_run",
        "suites_failed_to_run_rows",
        "suites_failed_to_run_arm",
        "suites_failed_to_run_baseline",
    ):
        out[key] = gate.get(key, {"not_applicable": NO_SUITES_FAILED})
    return out


#: Why a gate row has no `not_compiled_at_baseline`.
NO_BASELINE_MODULES = (
    "the baseline kept no module record (cached before AA-877, or a row recorded before it), "
    "or a Node gate"
)
#: Why a gate row has no `suites_failed_to_run*` key.
NO_SUITES_FAILED = (
    "recorded before the many-part gate named the suites that failed to run (AA-876), "
    "or a single-tree gate"
)


#: Why a gate row has no `not_compiled` / `compiled_all` / `vanished_not_compiled`.
NO_NOT_COMPILED = (
    "recorded before the Maven gate named the modules that did not compile (AA-862), "
    "or a Node gate"
)


#: What a failed gate row says about its failure, copied into `failed_rows` when present.
_FAILED_ROW_KEYS = (
    "built",
    "source",
    "build_failed",
    "failure_class",
    "failure_tail",
    "install_error",
    # the run exited non-zero with every reported test passing.
    "exit_nonzero",
    "baseline_exit_nonzero",
    # the row could not be compared with its baseline.
    "comparison",
    "baseline_source",
    # on every row with a failing test, whatever its source.
    "failing_ids",
    "output_tail",
    # the arm's own reports that said the row's added tests were green.
    "verified_green_by",
)


def _failed_gate_rows(by_service: Any) -> list[Json]:
    """The gate rows that say why they failed, for the FLOW's *Failed tests*:
    one `{service, built, source, build_failed, failure_class, failure_tail, install_error}`
    (`failure_class`: `network` | `native_build` | `compile` | `other` |
    `missing_file` | `uncaught_exception` | `unavailable` | `no_space`, with `exit_nonzero` / `baseline_exit_nonzero`) per `by_service` row
    carrying `build_failed`, a `failure_tail` or an `install_error` - and every row
    with failing ids whose `comparison` is `incomparable` (with `baseline_source`, `failing_ids`,
    `output_tail`), and every row naming `failing_ids` (the first 50 failing ids of a
    row with a failing test, whatever its source) -
    in name order, absent keys left out. `[]` for a clean gate and for a journal without the keys - the rows
    themselves stay whole under `by_service`."""
    if not isinstance(by_service, dict):
        return []
    rows: list[Json] = []
    for service in sorted(by_service):
        row = by_service[service]
        if not isinstance(row, dict):
            continue
        if not any(
            row.get(key) for key in ("build_failed", "failure_tail", "install_error", "failing_ids")
        ):
            continue
        rows.append(
            {"service": service, **{key: row[key] for key in _FAILED_ROW_KEYS if key in row}}
        )
    return rows


def _repairs_facts(repairs: Any) -> Json | None:
    if not isinstance(repairs, dict):
        return None
    out: Json = dict(repairs)
    out["counts"] = {
        key: len(repairs[key])
        # `flaky_baseline`: only on a row that carries the list.
        for key in (
            "related",
            "unrelated",
            "incidental",
            "declared",
            "build_files",
            "flaky_baseline",
            # arm X's gate rows its own reports said green.
            "verified_green_by",
        )
        if isinstance(repairs.get(key), list)
    }
    # how many of those entries are suites the gate could not run; an entry
    # without a `kind` counts as tests that failed. Only on a row that carries the list.
    green = repairs.get("verified_green_by")
    if isinstance(green, list):
        out["counts"]["verified_green_failed_to_run"] = sum(
            1 for item in green if isinstance(item, dict) and item.get("kind") == "failed_to_run"
        )
        # ... and how many are existing suites a source change broke.
        out["counts"]["verified_green_existing_suite"] = sum(
            1
            for item in green
            if isinstance(item, dict) and item.get("kind") == "existing_suite_failed_to_run"
        )
    # the gate-vs-declared record's own counts.
    reconciliation = repairs.get("reconciliation")
    if isinstance(reconciliation, dict) and isinstance(reconciliation.get("counts"), dict):
        out["counts"]["reconciliation"] = dict(reconciliation["counts"])
    # Both spellings of the report flag (`executer_report`, `integration_report`).
    out["integration_report"] = repairs.get("integration_report", repairs.get("executer_report"))
    # the row carries the key only when a short id was resolved;
    # the dump says "none" with an empty list, not with an absent key.
    out.setdefault("declared_in_module", [])
    return out


def _fan_out_facts(fan_out: Any) -> Json | None:
    if not isinstance(fan_out, dict) or not fan_out:
        return None
    keys = (
        "assigned",
        "declared",
        "wave",
        "tail",
        "wave_limit",
        "max_concurrent",
        "failed",
        "attempts",
        "stopped",
        "produced",
        "demoted",
        "missing",
        "complete",
    )
    return {key: fan_out.get(key) for key in keys if key in fan_out}


def _trace_fan_out(fanout: Any) -> Json | None:
    """The trace's `fanout` event as `_fan_out_facts` reads it, plus `held_by`
    (what each story waited for; `{}` on an event without the key), `budget_stopped` and
    `not_run_budget` when the event carries them."""
    facts = _fan_out_facts(fanout)
    if facts is None:
        return None
    held = fanout.get("held_by")
    facts["held_by"] = (
        {str(k): v for k, v in held.items() if isinstance(v, list)}
        if isinstance(held, dict)
        else {}
    )
    for key in ("budget_stopped", "not_run_budget"):
        if key in fanout:
            facts[key] = fanout[key]
    return facts


def _diff_files(path: Path) -> list[str] | None:
    text = _read_text(path)
    if text is None:
        return None
    files: list[str] = []
    for line in text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                files.append(parts[3].removeprefix("b/"))
    return files


def _input_head(tool_input: Any) -> str:
    if isinstance(tool_input, dict):
        for key in _INPUT_HEAD_KEYS:
            value = tool_input.get(key)
            if isinstance(value, str) and value.strip():
                return _head(value)
        return _head(tool_input)
    return _head(tool_input)


def _marker_lines(text: str, into: dict[str, list[str]]) -> None:
    for match in _MARKER_LINE.finditer(text):
        line = match.group(0).strip()
        key = "preflight_lines" if line.startswith("PREFLIGHT") else "repaired_lines"
        if line not in into[key]:
            into[key].append(line)


def _blocks(record: Json) -> list[Json]:
    content = _get(record, "message", "content")
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


# --- exploration -------------------------------------------------------------------------------------

#: The keys of one `exploration` block, in the order the FLOW prints them.
EXPLORATION_KEYS: tuple[str, ...] = (
    "estate_listings",
    "clones",
    "clone_commands",
    "spaces_searched",
    "spaces",
    "searches",
    "name_searches",
    "name_search_queries",
    "directions",
    "lorekeeper_calls_by_tool",
    "search_code_calls",
    "search_code_scoped",
    "search_code_unscoped",
    "search_code_defaulted",
    "search_code_scope",
    "heuristic",
)

#: Every Lorekeeper read tool a stream (`mcp__lorekeeper__<tool>`) or a trace (`tool`) may name, plus
#: the harness's cached `blast_radius_of`. A literal set rather than an import: this module does not
#: import `autonomous_agent` at module level (see the module docstring).
LOREKEEPER_TOOLS: frozenset[str] = frozenset(
    {
        "list_repositories",
        "search_spaces",
        "get_space_overview",
        "search_code",
        "get_component",
        "get_file_components",
        "trace_dependencies",
        "find_call_chain",
        "space_blast_radius",
        "search_docs",
        "get_document",
        "blast_radius_of",
    }
)
#: The calls whose `space_ids` / `space_id` argument says which spaces were searched.
_SPACE_SEARCH_TOOLS = frozenset(
    {"search_code", "search_spaces", "get_space_overview", "search_docs"}
)
#: The calls counted as a search of the estate.
_SEARCH_TOOLS = frozenset({"search_code", "search_spaces", "search_docs"})
#: The calls whose `query` may be a name the arm introduced or read (the name-search heuristic).
_NAME_QUERY_TOOLS = frozenset({"search_code", "search_docs"})
#: The calls that take a `direction`.
_DIRECTION_TOOLS = frozenset({"trace_dependencies", "space_blast_radius", "blast_radius_of"})
_MCP_PREFIX = re.compile(r"^mcp__[^_]*lorekeeper[^_]*__")
_IDENTIFIER_MARK = re.compile(r"[_./{}:#\-]|[a-z][A-Z]")
_CLONE = re.compile(r"\bgit\s+clone\b")
_CLONE_TARGET = re.compile(r"\bgit\s+clone\b[^|;&\n]*?([^\s/\"']+)\.git\b")
_FOR_LOOP = re.compile(r"\bfor\s+(\w+)\s+in\s+([^;\n]+?)\s*;")
_LISTING = re.compile(r"\b(ls|find|tree|git\s+ls-remote)\b")
_ESTATE_PATH = re.compile(r"(/|\b)(estate|bare|corpora)(/|\b)")

EXPLORATION_HEURISTIC = (
    "heuristic: a name search is a `search_code`/`search_docs` query that is one identifier-shaped token "
    "(no whitespace, ≥ 3 chars, with a camel-case hump or one of _ . / { } : # -); an estate listing is a "
    "`list_repositories` call or a shell `ls`/`find`/`tree`/`git ls-remote` naming the estate path without "
    "cloning; a clone is a distinct `<name>.git` in a `git clone` command (a `for … in` loop's names "
    "expanded); directions read the `direction` argument, `default` when absent"
)


def _short_tool(name: Any) -> str | None:
    """`search_code` from `mcp__lorekeeper__search_code` or a trace's bare tool name; None otherwise."""
    if not isinstance(name, str):
        return None
    short = _MCP_PREFIX.sub("", name)
    return short if short in LOREKEEPER_TOOLS else None


def _is_name_query(query: Any) -> bool:
    if not isinstance(query, str):
        return False
    q = query.strip()
    return (
        len(q) >= 3 and not any(ch.isspace() for ch in q) and _IDENTIFIER_MARK.search(q) is not None
    )


def _cloned_names(command: str) -> list[str]:
    """The repository names a shell command clones: `<name>.git` targets, a loop variable expanded."""
    names: list[str] = []
    loops = {var: values.split() for var, values in _FOR_LOOP.findall(command)}
    for target in _CLONE_TARGET.findall(command):
        if target.startswith("$"):
            var = target.strip("${}")
            names.extend(loops.get(var, []))
        else:
            names.append(target)
    return names


def _is_scoped(args: Mapping[str, Any]) -> bool:
    """A call's `space_ids` names at least one space: a non-empty list holding a
    non-empty string. Absent, null, empty or a bare string is unscoped - the call reads every space.
    """
    ids = args.get("space_ids")
    return isinstance(ids, (list, tuple)) and any(isinstance(s, str) and s.strip() for s in ids)


def exploration_from_calls(
    calls: Iterable[tuple[str, Mapping[str, Any] | None]],
    commands: Iterable[str],
    *,
    defaulted: int = 0,
) -> Json:
    """One `exploration` block from `(tool, arguments)` pairs and shell commands.

    Pure: the stream reader and the trace reader both feed it, so an arm and an arm-X role are compared
    on one definition. `calls` may carry any tool name (`Bash`, `Edit`, a stream's `mcp__…` names, a
    trace's bare names); only Lorekeeper's read tools and `blast_radius_of` count. `defaulted`
    is how many of the `search_code` calls that named no `space_ids` the
    pipeline sent with the run's ids (a trace's `search_scope`/`defaulted` events; 0 for a stream):
    they are counted apart, neither scoped nor unscoped.
    """
    by_tool: Counter[str] = Counter()
    spaces: set[str] = set()
    searches = 0
    names: list[str] = []
    directions: Counter[str] = Counter()
    estate_listings = 0
    scoped = 0
    for raw_tool, raw_args in calls:
        tool = _short_tool(raw_tool)
        if tool is None:
            continue
        args = raw_args if isinstance(raw_args, Mapping) else {}
        by_tool[tool] += 1
        if tool == "list_repositories":
            estate_listings += 1
        if tool in _SEARCH_TOOLS:
            searches += 1
        if tool == "search_code" and _is_scoped(args):
            scoped += 1
        if tool in _SPACE_SEARCH_TOOLS:
            ids = args.get("space_ids")
            if isinstance(ids, (list, tuple)):
                spaces.update(str(s) for s in ids if isinstance(s, str))
            one = args.get("space_id")
            if isinstance(one, str):
                spaces.add(one)
        if tool in _NAME_QUERY_TOOLS and _is_name_query(args.get("query")):
            names.append(str(args["query"]).strip())
        if tool in _DIRECTION_TOOLS:
            direction = args.get("direction")
            directions[direction if isinstance(direction, str) and direction else "default"] += 1
    # Never more than the calls that named none: a retried call is one attempt more, not one default.
    sent = max(0, min(int(defaulted), by_tool["search_code"] - scoped))
    clones: set[str] = set()
    clone_commands = 0
    for command in commands:
        if not isinstance(command, str):
            continue
        if _CLONE.search(command):
            clone_commands += 1
            clones.update(_cloned_names(command))
        elif _LISTING.search(command) and _ESTATE_PATH.search(command):
            estate_listings += 1
    return {
        "estate_listings": estate_listings,
        "clones": len(clones),
        "clone_commands": clone_commands,
        "spaces_searched": len(spaces),
        "spaces": sorted(spaces),
        "searches": searches,
        "name_searches": len(names),
        "name_search_queries": names,
        "directions": dict(directions),
        "lorekeeper_calls_by_tool": dict(by_tool),
        # how many `search_code` calls named their spaces; the FLOW's phrase.
        "search_code_calls": by_tool["search_code"],
        "search_code_scoped": scoped,
        "search_code_unscoped": by_tool["search_code"] - scoped - sent,
        "search_code_defaulted": sent,
        "search_code_scope": f"scoped {scoped} of {by_tool['search_code']}"
        + (f", defaulted {sent}" if sent else ""),
        "heuristic": EXPLORATION_HEURISTIC,
    }


def _stream_calls(records: Sequence[Json]) -> tuple[list[tuple[str, Any]], list[str]]:
    calls: list[tuple[str, Any]] = []
    commands: list[str] = []
    for record in records:
        if record.get("type") != "assistant":
            continue
        for block in _blocks(record):
            if block.get("type") != "tool_use":
                continue
            name = block.get("name")
            tool_input = block.get("input")
            if isinstance(name, str):
                calls.append((name, tool_input if isinstance(tool_input, Mapping) else None))
            if name == "Bash" and isinstance(tool_input, Mapping):
                command = tool_input.get("command")
                if isinstance(command, str):
                    commands.append(command)
    return calls, commands


def exploration_from_stream(path: Path) -> Json | None:
    """The `exploration` block of one Claude Code stream; None when the file is missing or unreadable."""
    read = _read_jsonl(Path(path))
    if read is None:
        return None
    calls, commands = _stream_calls(read[0])
    return exploration_from_calls(calls, commands)


def exploration_from_trace(path: Path) -> dict[str, Json] | None:
    """One `exploration` block per role with a `tool`/`attempt` event in an arm-X `trace.jsonl`;
    None when the file is missing or unreadable."""
    read = _read_jsonl(Path(path))
    if read is None:
        return None
    calls: dict[str, list[tuple[str, Any]]] = {}
    commands: dict[str, list[str]] = {}
    defaulted: Counter[str] = Counter()
    for event in read[0]:
        if _is(event, "search_scope", "defaulted"):
            defaulted[_role(event)] += 1
        if not _is(event, "tool", "attempt"):
            continue
        role = _role(event)
        tool = event.get("tool")
        args = event.get("args")
        if isinstance(tool, str):
            calls.setdefault(role, []).append((tool, args if isinstance(args, Mapping) else None))
            commands.setdefault(role, [])
        if tool in ("sandbox_shell", "bash") and isinstance(args, Mapping):
            command = args.get("command")
            if isinstance(command, str):
                commands.setdefault(role, []).append(command)
    return {
        role: exploration_from_calls(calls[role], commands.get(role, []), defaulted=defaulted[role])
        for role in calls
    }


#: The suffix of a role label (`family[suffix]`) and the bucket it is summed under.
_ROLE_LABEL = re.compile(r"^(?P<family>[^\[]+)\[(?P<suffix>[^\]]*)\]$")
_SCOPE_BUCKETS: tuple[tuple[str, str], ...] = (
    ("research-", "researchers"),
    ("segment-", "segments"),
    ("S-", "children"),
)
NO_ATTEMPTS = "the trace holds no tool/attempt event: nothing records a call's arguments"


def _scope_bucket(role: str) -> tuple[str, str]:
    """`(group, bucket)` of a role label: the family before `[`, and `role` for the bare label,
    `researchers` / `segments` / `children` by the suffix, `other` for any other one."""
    match = _ROLE_LABEL.match(role)
    if match is None:
        return role, "role"
    suffix = match.group("suffix")
    bucket = next((name for prefix, name in _SCOPE_BUCKETS if suffix.startswith(prefix)), "other")
    return match.group("family"), bucket


def search_code_scope_by_group(path: Path) -> Json | None:
    """`x.search_code_scope`: the `search_code` calls of an arm-X trace summed
    per group - a role, its researchers, its segments, its story children, any other instance - as
    `{agents, calls, scoped, defaulted, scope}` with a `total`, from the per-role `exploration`
    blocks (`defaulted`: the calls sent with the run's ids; the phrase names them).
    `not_applicable` with its reason on a trace without a `tool`/`attempt` event; None when the file
    is missing or unreadable."""
    by_role = exploration_from_trace(path)
    if by_role is None:
        return None
    if not by_role:
        return {"not_applicable": NO_ATTEMPTS}
    groups: dict[str, dict[str, dict[str, int]]] = {}
    for role, block in by_role.items():
        group, bucket = _scope_bucket(role)
        for name in (bucket, "total"):
            entry = groups.setdefault(group, {}).setdefault(
                name, {"agents": 0, "calls": 0, "scoped": 0, "defaulted": 0}
            )
            entry["agents"] += 1
            entry["calls"] += int(block.get("search_code_calls") or 0)
            entry["scoped"] += int(block.get("search_code_scoped") or 0)
            entry["defaulted"] += int(block.get("search_code_defaulted") or 0)
    return {
        group: {
            name: {
                **entry,
                "scope": f"scoped {entry['scoped']} of {entry['calls']}"
                + (f", defaulted {entry['defaulted']}" if entry["defaulted"] else ""),
            }
            for name, entry in buckets.items()
        }
        for group, buckets in sorted(groups.items())
    }


def exploration_of_whole_trace(path: Path) -> Json | None:
    """One `exploration` block over every role's `tool`/`attempt` events of an arm-X `trace.jsonl`
    - arm X's row beside the agent arms' in the per-arm table; None when the
    file is missing, unreadable or holds no such event."""
    read = _read_jsonl(Path(path))
    if read is None:
        return None
    calls: list[tuple[str, Any]] = []
    commands: list[str] = []
    defaulted = 0
    for event in read[0]:
        if _is(event, "search_scope", "defaulted"):
            defaulted += 1
        if not _is(event, "tool", "attempt"):
            continue
        tool = event.get("tool")
        args = event.get("args")
        if isinstance(tool, str):
            calls.append((tool, args if isinstance(args, Mapping) else None))
        if tool in ("sandbox_shell", "bash") and isinstance(args, Mapping):
            command = args.get("command")
            if isinstance(command, str):
                commands.append(command)
    return exploration_from_calls(calls, commands, defaulted=defaulted) if calls else None


def _stream_facts(path: Path) -> Json | None:
    """One Claude Code stream-json transcript: init, timeline, result, marker lines, counts."""
    read = _read_jsonl(path)
    if read is None:
        return None
    records, parse_errors = read
    raw = _read_text(path) or ""
    init: Json | None = None
    timeline: list[Json] = []
    results_by_id: dict[str, Json] = {}
    markers: dict[str, list[str]] = {"preflight_lines": [], "repaired_lines": []}
    result: Json | None = None
    first_ts: str | None = None
    last_ts: str | None = None
    is_error = 0
    for record in records:
        ts = record.get("timestamp")
        if isinstance(ts, str):
            first_ts = first_ts or ts
            last_ts = ts
        kind = record.get("type")
        if kind == "system" and record.get("subtype") == "init":
            servers = record.get("mcp_servers")
            init = {
                "model": record.get("model"),
                "claude_code_version": record.get("claude_code_version"),
                "session_id": record.get("session_id"),
                "cwd": record.get("cwd"),
                "tools": _count(record.get("tools")),
                "mcp_servers": (
                    {str(s.get("name")): s.get("status") for s in servers if isinstance(s, dict)}
                    if isinstance(servers, list)
                    else None
                ),
                "permission_mode": record.get("permissionMode"),
            }
        elif kind == "assistant":
            for block in _blocks(record):
                if block.get("type") == "tool_use":
                    timeline.append(
                        {
                            "ts": ts,
                            "id": block.get("id"),
                            "tool": block.get("name"),
                            "head": _input_head(block.get("input")),
                            "result_ts": None,
                            "is_error": None,
                        }
                    )
                elif block.get("type") == "text" and isinstance(block.get("text"), str):
                    _marker_lines(block["text"], markers)
        elif kind == "user":
            for block in _blocks(record):
                if block.get("type") == "tool_result":
                    error = bool(block.get("is_error"))
                    is_error += error
                    use_id = block.get("tool_use_id")
                    if isinstance(use_id, str):
                        results_by_id[use_id] = {"ts": ts, "is_error": error}
        elif kind == "result":
            if isinstance(record.get("result"), str):
                _marker_lines(record["result"], markers)
            result = {
                "ts": ts if isinstance(ts, str) else last_ts,
                "subtype": record.get("subtype"),
                "duration_ms": record.get("duration_ms"),
                "duration_api_ms": record.get("duration_api_ms"),
                "num_turns": record.get("num_turns"),
                "stop_reason": record.get("stop_reason"),
                "is_error": record.get("is_error"),
                "total_cost_usd": record.get("total_cost_usd"),
                "permission_denials": _count(record.get("permission_denials")),
            }
    for entry in timeline:
        answer = results_by_id.get(str(entry.get("id")))
        if answer is not None:
            entry["result_ts"] = answer["ts"]
            entry["is_error"] = answer["is_error"]
    return {
        "file": path.name,
        "records": len(records),
        "parse_errors": parse_errors,
        "init": init,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "timeline": timeline,
        "tool_uses": len(timeline),
        "tools": dict(Counter(str(e["tool"]) for e in timeline)),
        "result": result,
        "preflight_lines": markers["preflight_lines"],
        "repaired_lines": markers["repaired_lines"],
        "is_error": is_error,
        "hook_responses": raw.count('"hook_response"'),
        "exploration": exploration_from_calls(*_stream_calls(records)),
    }


def _streams(run_dir: Path, trial: int = 1) -> dict[str, Json]:
    """`stream-<arm>-<trial>.jsonl` facts keyed by arm letter (only the arms that have one)."""
    out: dict[str, Json] = {}
    for path in sorted(run_dir.glob(f"stream-*-{trial}.jsonl")):
        arm = path.name.removeprefix("stream-").removesuffix(f"-{trial}.jsonl")
        facts = _stream_facts(path)
        if facts is not None:
            out[arm] = facts
    return out


def _arms(
    run_dir: Path, trial: int | None = None, last: Mapping[str, int] | None = None
) -> dict[str, Json] | None:
    """Per-arm facts: the trial row ∪ the diff ∪ the stream; None when none of the three exists.

    Without `trial` (a run of one trial per arm) the row is the arm's last and the files are
    trial 1's. With it (a run of several trials) the row, the diff and the stream
    are all that trial's, every block carries `trial`, and the arm's end from `orchestration.json`
    - the end of its last trial - is given to the trial `last` names for the arm only."""
    number = 1 if trial is None else trial
    rows_by_arm: dict[str, Json] = {}
    read = _read_jsonl(run_dir / "trials.jsonl")
    if read is not None:
        for row in read[0]:
            arm = row.get("arm")
            if isinstance(arm, str) and (trial is None or row.get("trial") == trial):
                rows_by_arm[arm] = row  # the last row of an arm wins (one trial per arm here)
    streams = _streams(run_dir, number)
    suffix = f"-{number}.patch"
    diffs = {
        p.name[len("diff-") : -len(suffix)]: p for p in sorted(run_dir.glob(f"diff-*{suffix}"))
    }
    arms = sorted(set(rows_by_arm) | set(streams) | set(diffs))
    if not arms:
        return None
    out: dict[str, Json] = {}
    # the journal row carries no `finished_at`; the orchestration record does.
    spans = _dict(_dict(_read_json(run_dir / "orchestration.json")).get("arms"))
    for arm in arms:
        facts = _trial_facts(rows_by_arm.get(arm))
        facts["arm"] = arm
        finished = _dict(spans.get(arm)).get("finished_at")
        if trial is not None:
            facts["trial"] = trial
            if last is not None and last.get(arm) != trial:
                finished = None
        if facts.get("finished_at") is None and isinstance(finished, (int, float)):
            facts["finished_at"] = iso(float(finished))
        facts["diff_files"] = _diff_files(diffs[arm]) if arm in diffs else None
        facts["stream"] = streams.get(arm)
        stream = streams.get(arm)
        facts["exploration"] = stream.get("exploration") if stream is not None else None
        if arm != PIPELINE_ARM:
            # an agent arm's cost and time profile; arm X's is `x.profile`.
            facts["profile"] = _agent_profile(
                run_dir / f"stream-{arm}-{number}.jsonl", rows_by_arm.get(arm)
            )
        out[arm] = facts
    return out


# --- arm X ----------------------------------------------------------------------------------


def _x_dir(run_dir: Path, task: str | None, trial: int | None = None) -> Path | None:
    aa_runs = run_dir / "aa-runs"
    if trial is not None:
        # one trial's directory of a run with several - that trial's or none.
        if task and (aa_runs / f"{task}-x-{trial}").is_dir():
            return aa_runs / f"{task}-x-{trial}"
        try:
            named = sorted(p for p in aa_runs.iterdir() if p.is_dir())
        except OSError:
            return None
        return next((p for p in named if p.name.endswith(f"-x-{trial}")), None)
    if task and (aa_runs / f"{task}-x-1").is_dir():
        return aa_runs / f"{task}-x-1"
    try:
        candidates = sorted(p for p in aa_runs.iterdir() if p.is_dir())
    except OSError:
        return None
    for candidate in candidates:
        if candidate.name.endswith("-x-1"):
            return candidate
    return candidates[0] if candidates else None


def _short_name(name: Any, x_dir: Path) -> str:
    return str(name).removeprefix(f"aa-{x_dir.name}-")


def _containers(x_dir: Path) -> Json | None:
    """`containers.jsonl` folded to one record per container, keyed by its short name; `launches.jsonl`
    — the AgentCore record, one `launched` and one `exited` row per session — folded the same way
    when `containers.jsonl` is absent. Every entry says its `source` and carries `session_id` and
    `runtime_arn` (None on the docker record)."""
    source = "containers.jsonl"
    read = _read_jsonl(x_dir / source)
    if read is None:
        source = "launches.jsonl"
        read = _read_jsonl(x_dir / source)
    if read is None:
        return None
    out: Json = {}
    for row in read[0]:
        key = _short_name(row.get("name"), x_dir)
        entry = out.setdefault(
            key,
            {
                "name": row.get("name"),
                "label": row.get("label"),
                "kind": row.get("kind"),
                "role": row.get("role"),
                "story": row.get("story"),
                "job": row.get("job"),
                "attempt": row.get("attempt"),
                "image": row.get("image"),
                "launched": None,
                "launched_epoch": None,
                "exited": None,
                "exited_epoch": None,
                "elapsed_s": None,
                "exit_code": None,
                "stderr_tail": None,
                "session_id": row.get("session_id"),
                "runtime_arn": row.get("runtime_arn"),
                "source": source,
            },
        )
        at = row.get("at")
        status = row.get("status")
        if status == "launched":
            entry["launched"] = iso(at) if isinstance(at, (int, float)) else None
            entry["launched_epoch"] = at
        elif status == "exited":
            entry["exited"] = iso(at) if isinstance(at, (int, float)) else None
            entry["exited_epoch"] = at
            entry["elapsed_s"] = row.get("elapsed_s")
            entry["exit_code"] = row.get("exit_code")
            tail = row.get("stderr_tail")
            entry["stderr_tail"] = _head(tail, 200) if isinstance(tail, str) else None
    return out


def _artifacts(x_dir: Path) -> Json:
    """mtime and size of every stage artifact; None per file that is not there."""
    out: Json = {}
    for name in ARTIFACTS:
        path = x_dir / name
        mtime = _mtime(path)
        if mtime is None:
            out[name] = None
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        out[name] = {"mtime": iso(mtime), "mtime_epoch": mtime, "size": size}
    return out


def _shared(x_dir: Path) -> Json | None:
    """The hand-off pages under `shared/` with their mtimes (ISO), keyed by relative path."""
    root = x_dir / "shared"
    if not root.is_dir():
        return None
    out: Json = {}
    try:
        files = sorted(p for p in root.rglob("*") if p.is_file())
    except OSError:
        return out
    for path in files:
        mtime = _mtime(path)
        if mtime is not None:
            out[path.relative_to(root).as_posix()] = iso(mtime)
    return out


def _events(x_dir: Path) -> tuple[list[Json], int, str] | None:
    """`trace.jsonl` parsed, with the parse-error count and the raw text for the grep counters."""
    read = _read_jsonl(x_dir / "trace.jsonl")
    if read is None:
        return None
    return read[0], read[1], _read_text(x_dir / "trace.jsonl") or ""


def preflight_facts(events: Sequence[Json] | None) -> Json | None:
    """`x.preflight`: how the pipeline's test preflight ended, from its
    trace - `{status: ok | failed | skipped, at}` and on a failure `class` and `error_name`.
    `None` without a trace or when no `test_preflight` event ended the measurement."""
    if not events:
        return None
    # Imported here: this module does not import the product at module level (docstring).
    from autonomous_agent.nodes.test_preflight import preflight_outcome_of_events

    found = preflight_outcome_of_events(events)
    return found or None


def _is(event: Json, node: str, phase: str | None = None) -> bool:
    return event.get("node") == node and (phase is None or event.get("phase") == phase)


def _role(event: Json) -> str:
    return str(event.get("role"))


#: The error codes Lorekeeper answers an id it does not hold with.
COMPOSED_ID_CODES = ("unknown_component", "unknown_space")
_COMPOSED_ID_CODE = re.compile(r'"code"\s*:\s*"(' + "|".join(COMPOSED_ID_CODES) + r')"')


def _ids_composed(tool_errors: Sequence[Json]) -> Json:
    """`x.trace.ids_composed`: the failed tool results whose error carries the
    code `unknown_component` or `unknown_space` - an id the role composed instead of copying -
    counted, by code and by role. Zeroes on a run without one."""
    by_code: Counter[str] = Counter()
    by_role: Counter[str] = Counter()
    for event in tool_errors:
        match = _COMPOSED_ID_CODE.search(str(event.get("error") or ""))
        if match is not None:
            by_code[match.group(1)] += 1
            by_role[_role(event)] += 1
    return {
        "count": sum(by_code.values()),
        "by_code": dict(sorted(by_code.items())),
        "by_role": dict(sorted(by_role.items())),
    }


def _shell_by_role(events: Sequence[Json]) -> Json:
    out: Json = {}
    for event in events:
        if not (_is(event, "tool", "attempt") and event.get("tool") == "sandbox_shell"):
            continue
        command = _get(event, "args", "command")
        entry = out.setdefault(_role(event), {"attempts": 0, "mvn": [], "heads": []})
        entry["attempts"] += 1
        if isinstance(command, str):
            entry["heads"].append(_head(command))
            if "mvn" in command:
                entry["mvn"].append(" ".join(command.split())[:COMMAND_CHARS])
        else:
            entry["heads"].append(None)
    return out


def _research(events: Sequence[Json]) -> Json:
    out: Json = {}
    for event in events:
        if not _is(event, "research"):
            continue
        entry = out.setdefault(
            _role(event), {"dispatches": 0, "jobs": 0, "done": 0, "failed": 0, "elapsed_s": []}
        )
        phase = event.get("phase")
        if phase == "dispatch":
            entry["dispatches"] += 1
        elif phase == "job":
            entry["jobs"] += 1
            if event.get("status") == "done":
                entry["done"] += 1
            else:
                entry["failed"] += 1
            if isinstance(event.get("elapsed_s"), (int, float)):
                entry["elapsed_s"].append(event["elapsed_s"])
        if phase == "dispatch" and event.get("cap") is not None:
            # the width the dispatch ran at, the last dispatch's; absent when not recorded.
            entry["cap"] = event["cap"]
        elif phase == "refused":
            # a refused or capped dispatch; the key absent without one.
            entry.setdefault("refused", []).append(
                {key: event.get(key) for key in ("dispatch", "requested", "admitted", "reason")}
            )
    return out


#: Why `trace.test_preflight.suite_s` is absent.
NO_SUITE_SECONDS = "recorded before the test preflight timed its suite run (AA-880)"


def _test_preflight(events: Sequence[Json]) -> Json | None:
    """The test preflight's `started` and `done` events. `suite_s` is the `done`
    event's: the seconds of the suite run itself per directory it ran in (`{}` when the session
    ran none the harness timed), beside `elapsed_s` - the whole session's; `not_applicable` on a
    trace whose event has no such key."""
    done = next((e for e in events if _is(e, "test_preflight", "done")), None)
    started = next((e for e in events if _is(e, "test_preflight", "started")), None)
    if done is None and started is None:
        return None
    done = done or {}
    return {
        "role": (done or started or {}).get("role"),
        "failed": done.get("failed"),
        "tests_total": done.get("tests_total"),
        "tests_listed": _count(done.get("tests")),
        "source": done.get("source"),
        "elapsed_s": done.get("elapsed_s"),
        "suite_s": (
            done["suite_s"]
            if isinstance(done.get("suite_s"), dict)
            else {"not_applicable": NO_SUITE_SECONDS}
        ),
        "command": done.get("command"),
        "timeout_s": (started or {}).get("timeout_s"),
        "done": bool(done),
    }


#: Why `trace.design_gate.left_out` is absent.
NO_LEFT_OUT = "recorded before the design gate wrote its left_out event (AA-736)"


def _left_out(events: Sequence[Json]) -> Json:
    """The design gate's `left_out` event: `counts` per finding kind, their `total` and the
    `findings` (`{kind, text}`); `not_applicable` with the reason on a trace without the event.
    The last event when a resumed run wrote two. Never raises on a shape it does not know."""
    event = next((e for e in reversed(events) if _is(e, "design_gate", "left_out")), None)
    if event is None:
        return {"not_applicable": NO_LEFT_OUT}
    raw = event.get("counts")
    counts = {str(k): _count(v) or 0 for k, v in raw.items()} if isinstance(raw, Mapping) else {}
    findings = event.get("findings")
    return {
        "counts": counts,
        "total": sum(counts.values()),
        "findings": (
            [f for f in findings if isinstance(f, Mapping)] if isinstance(findings, list) else []
        ),
    }


def _trace(x_dir: Path) -> Json | None:
    """The tick command's counters and the events the FLOW quotes, from `trace.jsonl`."""
    read = _events(x_dir)
    if read is None:
        return None
    events, parse_errors, raw = read
    lines = raw.splitlines()
    model_calls = [e for e in events if _is(e, "model", "call")]
    tool_results = [e for e in events if _is(e, "tool", "result")]
    tool_errors = [e for e in tool_results if e.get("ok") is False]
    # whether this trace records the shell's exit code at all.
    coded = any(_exit_code(e) is not None for e in tool_results)
    shell = _shell_by_role(events)
    context_peak: dict[str, int] = {}
    for event in events:
        if _is(event, "model", "context") and isinstance(event.get("context_tokens"), int):
            role = _role(event)
            context_peak[role] = max(context_peak.get(role, 0), event["context_tokens"])
    output_tools: Json = {}
    for event in tool_results:
        tool = event.get("tool")
        if isinstance(tool, str) and _OUTPUT_TOOL.match(tool):
            entry = output_tools.setdefault(tool, {"ok": 0, "failed": 0})
            entry["ok" if event.get("ok") is not False else "failed"] += 1
            if event.get("ok") is False:
                # which fields the validator refused, over the tool's failed calls.
                fields = entry.setdefault("rejected_fields", {})
                for name in _rejected_fields(event.get("error")):
                    fields[name] = fields.get(name, 0) + 1
    for event in events:
        if _is(event, "segment", DESCRIPTION_TRUNCATED):
            stories = event.get("stories")
            entry = output_tools.setdefault(TRUNCATING_TOOL, {"ok": 0, "failed": 0})
            entry["truncated"] = entry.get("truncated", 0) + (
                len(stories) if isinstance(stories, list) else 1
            )
    blast: Counter[str] = Counter()
    for event in events:
        if _is(event, "blast_radius_tool"):
            blast["calls"] += 1
            for key in ("fetched", "cached", "waited", "errors", "unstored"):
                blast[key] += _count(event.get(key)) or 0
    fanout = next((e for e in events if _is(e, "developer", "fanout")), None)
    design_exit = next((e for e in events if _is(e, "design_gate", "exit")), None)
    dependencies = next((e for e in events if _is(e, "design_gate", "dependencies")), None)
    delivery = next((e for e in events if _is(e, "task_gate", "delivery")), None)
    return {
        "events": len(events),
        "parse_errors": parse_errors,
        "model_calls": len(model_calls),
        "model_calls_by_role": dict(Counter(_role(e) for e in model_calls)),
        "stop_reasons": dict(
            Counter(str(e["stop_reason"]) for e in model_calls if e.get("stop_reason") is not None)
        ),
        "context_peak_by_role": context_peak,
        "reask": _listed(
            events,
            lambda e: e.get("phase") == "reask",
            ("role", "had_text", "reask_round", "rescued", "stop_reason", "reask_stop_reason"),
        ),
        "guardrail_violations": sum("GuardrailViolation" in line for line in lines),
        "refused": _refused(events),
        "transcript_note": sum("transcript note" in line for line in lines),
        "body_elided": sum("body elided" in line for line in lines),
        "content_filtered": sum("content_filtered" in line for line in lines),
        "retries": _listed(
            events,
            lambda e: e.get("phase") == "retry",
            ("role", "attempt", "of", "classification", "error", "repair"),
            heads={"error": 200},
        ),
        "malformed": sum(_is(e, "history", "malformed") for e in events),
        "history_repaired": sum(_is(e, "history", "repaired") for e in events),
        # the Lorekeeper answers to an id the role put together itself.
        "ids_composed": _ids_composed(tool_errors),
        "tool_errors": {
            "count": len(tool_errors),
            "by_role": dict(Counter(_role(e) for e in tool_errors)),
            "by_kind": dict(
                Counter(_error_kind(e, coded, _refused_calls(events)) for e in tool_errors)
            ),
            # the same events, one by one.
            "events": _tool_error_events(tool_errors, coded, _refused_calls(events)),
        },
        **_rule_counters(events),
        # the editor's rewritten answers by kind; `{}` when the trace has none.
        "editor_notes": dict(
            Counter(str(e["editor_note"]) for e in tool_results if e.get("editor_note"))
        ),
        "research": _research(events),
        "test_preflight": _test_preflight(events),
        "integration_unfinished": _listed(
            events,
            lambda e: _is(e, "integration", "unfinished"),
            ("role", "error", "cause", "tool"),
            heads={"error": 200},
        )["events"],
        "integration_no_report": _listed(
            events,
            lambda e: _is(e, "integration", "no_report"),
            ("role", "text", "stop_reason"),
            heads={"text": 200},
        )["events"],
        "build_lock": _build_lock(events),
        "build_roots": _build_roots(events),
        "shell": shell,
        "children_shell": {
            role: facts for role, facts in shell.items() if _CHILD_LABEL.match(role)
        },
        "agent_mcp": {_role(e): e.get("servers") for e in events if _is(e, "agent", "mcp")},
        "agent_tools": {_role(e): e.get("tools") for e in events if _is(e, "agent", "tools")},
        "segment_schedule": [
            {
                "role": e.get("role"),
                "batches": e.get("batches"),
                "width": e.get("width"),
                "max_in_flight": e.get("max_in_flight"),
                "waves": e.get("waves"),
            }
            for e in events
            if _is(e, "segment_schedule")
        ],
        "segment_exits": [
            {
                "role": e.get("role"),
                "segment": e.get("segment"),
                "of": e.get("of"),
                "wave": e.get("wave"),
                "items": _count(e.get("items")),
                "context_tokens": e.get("context_tokens"),
                "output_tokens": e.get("output_tokens"),
            }
            for e in events
            if _is(e, "segment", "exit")
        ],
        "dependencies": (
            {
                key: dependencies.get(key)
                for key in ("edges", "backed", "unbacked", "widest_without_unbacked", "skipped")
            }
            if dependencies is not None
            else None
        ),
        "design_gate": (
            {key: design_exit.get(key) for key in ("stories", "waves", "width")}
            # what the design left out, counted per kind (`not_applicable` without the event).
            | {"left_out": _left_out(events)}
            if design_exit is not None
            else None
        ),
        "plan_sketch_ok": sum(
            1 for e in tool_results if e.get("tool") == "PlanSketch" and e.get("ok") is not False
        ),
        "output_tools": output_tools,
        # the segments' two findings, counted (events, the stories they name, the entries).
        "segment_findings": _segment_findings(events),
        # the per-story re-asks, per role and segment (`not_applicable` without the event).
        "story_reask": _story_reask(events),
        "reconciled": [
            {
                "role": e.get("role"),
                "ticks_from_sketch": _count(e.get("ticks_from_sketch")),
                "detail_disagreed": _count(e.get("detail_disagreed")),
                "supplied": _count(e.get("supplied")),
                "dropped": _count(e.get("dropped")),
            }
            for e in events
            if e.get("phase") == "reconciled"
        ],
        "fanout": _trace_fan_out(fanout),
        "delivery": (
            {
                key: delivery.get(key)
                for key in (
                    "built",
                    "partial",
                    "not_built",
                    "tasks_done",
                    "tasks_total",
                    "deviations",
                    "stopped_at",
                )
            }
            if delivery is not None
            else None
        ),
        "blast_radius_tool": dict(blast),
        # A halt, a cancellation or an incomplete run is recorded under `node: "pipeline"`
        # (`nodes/terminal.py`); the phase names the kind.
        "pipeline": [
            {k: (_head(v, 200) if isinstance(v, str) else v) for k, v in e.items() if k != "node"}
            for e in events
            if e.get("node") == "pipeline"
        ],
    }


#: A validator's line for one refused field (`- Field 'a -> 0 -> b': <why>`), and the heading the
#: lines stand under (`Validation failed for <Tool>. Please fix the following errors:`).
_FIELD_LINE = re.compile(r"^\s*-\s*Field\s+'(?P<path>[^']*)'")
_VALIDATION_HEADING = re.compile(r"^Validation failed for\b")
EMITS_NOT_IDENTIFIERS = "emits_not_identifiers"
NO_ERROR_UNDER_HEADING = "the rejection carries no line under the validator's heading"


def _error_lines(error: Any) -> list[str]:
    """The non-empty lines of an event's error text; `[]` when it carries none."""
    if not isinstance(error, str):
        return []
    return [line for line in error.splitlines() if line.strip()]


def _nested_field_reader() -> Any:
    """The validators' own reader of a refusal that opens by naming a field of the refused value's
    entries (``the `api` of 2 `push` integration points is not an identifier``): a validator on a
    container speaks for a field nested in it, and the line's path ends at the container.
    The wording lives with the validators -
    `autonomous_agent.authoring.nested_field_opening` writes it, `nested_field_named` reads it -
    and the dump keeps no pattern of its own. Imported here, never at module level (the module
    docstring's rule); `None` when the module does not import, and a refusal is then named by its
    path alone."""
    try:
        from autonomous_agent import authoring
    except Exception:  # noqa: BLE001 - a facts dump never fails on an optional source
        return None
    return getattr(authoring, "nested_field_named", None)


def _rejected_fields(error: Any) -> list[str]:
    """The fields one output-tool rejection names, once per line: the field the message itself
    names when it opens with one (``the `api` of ...`` on `stories -> 0 -> integration_points` is
    `api`; read with the validators' helper), else the last segment of
    the line's path (`stories -> 2 -> description` is `description`)."""
    names: list[str] = []
    named = None
    for line in _error_lines(error):
        match = _FIELD_LINE.match(line)
        if match is None:
            continue
        if named is None:
            named = _nested_field_reader() or (lambda message: None)
        nested = named(line[match.end() :])
        names.append(
            nested
            if isinstance(nested, str) and nested
            else match.group("path").split("->")[-1].strip() or "unnamed"
        )
    return names


def _first_error(lines: Sequence[str]) -> Any:
    """`first_error` of an output-tool rejection: the first line that is not
    the validator's heading, bounded; `not_applicable` when the heading is all there is."""
    line = next((item for item in lines if not _VALIDATION_HEADING.match(item.strip())), None)
    return _head(line, 300) if line is not None else {"not_applicable": NO_ERROR_UNDER_HEADING}


def _segment_findings(events: Sequence[Json]) -> Json:
    """`trace.segment_findings`: the `segment`/`description_truncated` and
    `segment`/`emits_not_identifiers` events counted - how many, the story entries they list and,
    for the second, the `emits` entries left as they were. Zeros on a trace without them.

    The second also reads the event's once-per-entry totals:
    `entries_distinct` sums the events' `entries` - an entry a story both emits and pushes to is
    one, where `entries` here sums the per-field rows and counts it twice - and `stories_reasked`
    their `reasked`, one per story where `stories` counts the rows. Each is
    `{"not_applicable": <reason>}` when an event counted here carries no such total.

    The total is also read across events: a role's segment answered again writes a
    second event that counts the entries of the same stories again, so `entries_distinct` - a sum
    over the events - is distinct within an event only. `entries_distinct_across_events` sums the
    last event of each role's segment (the answer that was loaded; segments hold different
    stories), and `segments_repeated` counts the segments with more than one event - 0 means the
    two figures are equal."""
    truncated = {"events": 0, "stories": 0}
    emits: Json = {"events": 0, "stories": 0, "entries": 0}
    per_segment: dict[tuple[Any, Any], list[Any]] = {}
    distinct: list[Any] = []
    reasked: list[Any] = []
    for event in events:
        stories = event.get("stories")
        listed = stories if isinstance(stories, list) else []
        if _is(event, "segment", DESCRIPTION_TRUNCATED):
            truncated["events"] += 1
            truncated["stories"] += len(listed)
        elif _is(event, "segment", EMITS_NOT_IDENTIFIERS):
            emits["events"] += 1
            emits["stories"] += len(listed)
            emits["entries"] += sum(
                _count(story.get("entries")) or 0 for story in listed if isinstance(story, Mapping)
            )
            distinct.append(event.get("entries"))
            reasked.append(event.get("reasked"))
            per_segment.setdefault((str(event.get("role")), str(event.get("segment"))), []).append(
                event.get("entries")
            )
    emits["entries_distinct"] = _once_total(distinct)
    emits["stories_reasked"] = _once_total(reasked)
    emits["entries_distinct_across_events"] = _once_total([v[-1] for v in per_segment.values()])
    emits["segments_repeated"] = sum(1 for v in per_segment.values() if len(v) > 1)
    return {DESCRIPTION_TRUNCATED: truncated, EMITS_NOT_IDENTIFIERS: emits}


def _once_total(values: Sequence[Any]) -> Any:
    """The sum of the once-per-entry totals a group of events carries: 0 for no event,
    `not_applicable` with the reason when one of them carries none - a sum over the rest would
    read as the whole."""
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return sum(values)
    return {"not_applicable": NO_ONCE_PER_ENTRY_TOTALS}


#: The per-story re-ask event (`segment`/`story_reask`), and why
#: `trace.story_reask` has nothing to list.
STORY_REASK = "story_reask"
NO_STORY_REASK = (
    "the trace holds no segment/story_reask event: no detail batch refused a story's field, or the "
    "run was recorded before AA-692 (11/11/2026)"
)
_REASK_COUNTS = ("emits_not_identifiers", "api_not_identifiers", "description_truncated")
#: The once-per-entry totals of the re-ask event as `trace.story_reask` names them:
#: `{key in the dump: key on the event}`.
_ONCE_PER_ENTRY = {"not_identifiers": "not_identifiers", "stories_reasked": "reasked"}
#: Why a once-per-entry figure is not given: an event without the total carries the per-field
#: rows only, and a sum over them would count an entry of both fields twice.
NO_ONCE_PER_ENTRY_TOTALS = (
    "an event counted here carries no once-per-entry total: recorded before AA-718 (11/11/2026); "
    "the per-field figures beside this one count an entry of both fields once per field"
)


#: Why `trace.story_reask.alone` is not given.
NO_ALONE_ROWS = (
    "no segment/story_reask event of the trace carries an alone list: recorded before AA-813 "
    "(12/11/2026), when a length re-ask was first made with the story alone"
)


def _alone_asks(events: Sequence[Json]) -> Json:
    """`trace.story_reask.alone`: the length re-asks made with one story
    alone, from the `alone` lists of the `segment`/`story_reask` events - `count`,
    `request_tokens`, `output_tokens` and `seconds` summed, how many were `taken`, were
    `refused_again` or `failed` (the ask raised: the row's `why`), `events_without` (the events
    without the key) and `rows` (`role`, `segment`, `story`, `request_tokens`,
    `output_tokens`, `seconds`, `taken`, `refused_again`). `not_applicable` with the reason when
    no event carries the list."""
    rows: list[Json] = []
    carried = without = failed = 0
    for event in events:
        if not _is(event, "segment", STORY_REASK):
            continue
        alone = event.get("alone")
        if not isinstance(alone, list):
            without += 1
            continue
        carried += 1
        for ask in alone:
            if not isinstance(ask, Mapping):
                continue
            failed += 1 if ask.get("why") else 0
            rows.append(
                {
                    "role": event["role"] if isinstance(event.get("role"), str) else "?",
                    "segment": event.get("segment"),
                    "story": ask.get("story"),
                    "request_tokens": int(_number(ask.get("request_tokens")) or 0),
                    "output_tokens": int(_number(ask.get("output_tokens")) or 0),
                    "seconds": _number(ask.get("elapsed_s")) or 0.0,
                    "taken": ask.get("taken") is True,
                    "refused_again": ask.get("refused_again") is True,
                }
            )
    if not carried:
        return {"not_applicable": NO_ALONE_ROWS}
    return {
        "count": len(rows),
        "request_tokens": sum(r["request_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "seconds": round(sum(r["seconds"] for r in rows), 1),
        "taken": sum(1 for r in rows if r["taken"]),
        "refused_again": sum(1 for r in rows if r["refused_again"]),
        "failed": failed,
        "events_without": without,
        "rows": rows,
    }


def _story_reask(events: Sequence[Json]) -> Json:
    """`trace.story_reask`: the `segment`/`story_reask` events read.

    `events` counts them; `segments` is one row per role and segment in trace order - `events`,
    `asked` (the `{story, field}` re-asks), `taken` (the ones the model's next answer took),
    `held` (the stories of the refused answer that were kept as sent), `held_overlap` (how
    many of an event's held stories are also among its re-asked ones - 0 when the two are disjoint,
    as they are meant to be), `fields` (`{field: {asked, taken}}`) and the event's counts of what was loaded or cut afterwards (`emits_not_identifiers`,
    `api_not_identifiers`, `description_truncated`; zero on an event without the count); `by_role`
    sums `segments`, `asked`, `taken`, `held`, `held_overlap` per role and `totals` everything. `taken: false` is
    the model keeping its text, not a defect. `not_applicable` with the reason on a trace without
    the event. Never raises on an event of another shape.

    The event's once-per-entry totals are read beside the
    per-field ones: `not_identifiers` (the event's own - per story and distinct entry, so an entry
    of both fields is one where `emits_not_identifiers` + `api_not_identifiers` is two) on every
    row and in `totals`, and `stories_reasked` (the event's `reasked` - one per story, where `asked`
    counts the `{story, field}` rows) on every row, per role and in `totals`. Each is
    `{"not_applicable": <reason>}` where an event it would sum carries no such total.

    `totals` also carries `not_identifiers_across_events` - the last event of each
    role's segment, summed: a segment answered again counts the same stories' entries in each of
    its events, so `not_identifiers` is distinct within an event only - and `segments_repeated`,
    the rows with more than one event.

    `alone` counts the length re-asks made with a story alone
    (`_alone_asks`).
    """
    rows: dict[tuple[str, Any], Json] = {}
    once: dict[tuple[str, Any], dict[str, list[Any]]] = {}
    seen = 0
    for event in events:
        if not _is(event, "segment", STORY_REASK):
            continue
        seen += 1
        role = event["role"] if isinstance(event.get("role"), str) else "?"
        segment = event.get("segment")
        key = (role, segment if isinstance(segment, (int, str)) else None)
        row = rows.setdefault(
            key,
            {
                "role": role,
                "segment": key[1],
                "events": 0,
                "asked": 0,
                "taken": 0,
                "held": 0,
                "held_overlap": 0,
                "fields": {},
                **dict.fromkeys(_REASK_COUNTS, 0),
            },
        )
        row["events"] += 1
        carried = once.setdefault(key, {name: [] for name in _ONCE_PER_ENTRY})
        for name, event_key in _ONCE_PER_ENTRY.items():
            carried[name].append(event.get(event_key))
        stories = event.get("stories")
        asked: set[str] = set()
        for story in stories if isinstance(stories, list) else []:
            if not isinstance(story, Mapping):
                continue
            asked.add(str(story.get("story")))
            taken = 1 if story.get("taken") is True else 0
            field = row["fields"].setdefault(str(story.get("field")), {"asked": 0, "taken": 0})
            field["asked"] += 1
            field["taken"] += taken
            row["asked"] += 1
            row["taken"] += taken
        held = event.get("held")
        row["held"] += len(held) if isinstance(held, list) else 0
        # held and re-asked are meant to be disjoint - count the stories that are both.
        row["held_overlap"] += len(
            {str(s) for s in (held if isinstance(held, list) else [])} & asked
        )
        for name in _REASK_COUNTS:
            value = event.get(name)
            row[name] += value if isinstance(value, int) and not isinstance(value, bool) else 0
    if not seen:
        return {"not_applicable": NO_STORY_REASK}
    by_role: dict[str, Json] = {}
    totals: Json = {
        "asked": 0,
        "taken": 0,
        "held": 0,
        "held_overlap": 0,
        "fields": {},
        **dict.fromkeys(_REASK_COUNTS, 0),
    }
    of_role: dict[str, list[Any]] = {}
    for key, row in rows.items():
        for name in _ONCE_PER_ENTRY:
            row[name] = _once_total(once[key][name])
        of_role.setdefault(row["role"], []).extend(once[key]["stories_reasked"])
        role_sum = by_role.setdefault(
            row["role"], {"segments": 0, "asked": 0, "taken": 0, "held": 0, "held_overlap": 0}
        )
        role_sum["segments"] += 1
        for name in ("asked", "taken", "held", "held_overlap"):
            role_sum[name] += row[name]
            totals[name] += row[name]
        for name in _REASK_COUNTS:
            totals[name] += row[name]
        for field_name, counts in row["fields"].items():
            total = totals["fields"].setdefault(field_name, {"asked": 0, "taken": 0})
            total["asked"] += counts["asked"]
            total["taken"] += counts["taken"]
    for role, values in of_role.items():
        by_role[role]["stories_reasked"] = _once_total(values)
    for name in _ONCE_PER_ENTRY:
        totals[name] = _once_total([v for carried in once.values() for v in carried[name]])
    totals["not_identifiers_across_events"] = _once_total(
        [carried["not_identifiers"][-1] for carried in once.values()]
    )
    totals["segments_repeated"] = sum(1 for row in rows.values() if row["events"] > 1)
    return {
        "events": seen,
        "segments": list(rows.values()),
        "by_role": by_role,
        "totals": totals,
        # the length re-asks made with a story alone, counted.
        "alone": _alone_asks(events),
    }


#: The host-side roles' shell tool (`context_bounds.SHELL_TOOLS`, spelled here: this module
#: imports neither package), which `_is_shell_tool`'s suffix does not match.
_HOST_SHELL_TOOLS = frozenset({"bash"})


def _tool_kind(name: Any) -> str:
    """The family of a tool for `tool_errors.by_kind`: `shell`, `file_editor`,
    `lorekeeper` (a store read, bare or `mcp__`-prefixed), `output` (a structured-output tool, named
    like a class) or `other`."""
    if not isinstance(name, str):
        return "other"
    # the host shell is a shell to the error kinds - a refused call of it is `refused`.
    if _is_shell_tool(name) or name in _HOST_SHELL_TOOLS:
        return "shell"
    if name.endswith("file_editor"):
        return "file_editor"
    if _MCP_PREFIX.match(name) or name in LOREKEEPER_TOOLS:
        return "lorekeeper"
    if _OUTPUT_TOOL.match(name):
        return "output"
    return "other"


#: The two kinds of a failed shell result.
KIND_NON_ZERO_EXIT = "non_zero_exit"
KIND_STDERR_ONLY = "stderr_only"
#: a shell call the Guardrail refused, and one the sandbox timed out.
KIND_REFUSED = "refused"
KIND_TIMEOUT = "timeout"
#: The Guardrail's cancel text of a soft refusal (`guardrails.hooks`: `<why> - refusal <n> of <m>`).
_REFUSAL_TEXT = re.compile(r" - refusal \d+ of \d+")
#: The sandbox's timeout error (`SandboxTimeoutError - Execution timed out after <n> seconds`).
_TIMEOUT_TEXT = re.compile(r"SandboxTimeoutError|timed out after \d+")


def _refused_calls(events: Sequence[Json]) -> set[tuple[str, Any]]:
    """`(role, seq)` of every `guardrail`/`refused` event that carries a `seq`."""
    return {
        (_role(e), e.get("seq"))
        for e in events
        if _is(e, "guardrail", "refused") and e.get("seq") is not None
    }


def _exit_code(event: Json) -> int | None:
    """The integer `exit_code` of a `tool`/`result` event, else None (a bool is not one)."""
    code = event.get("exit_code")
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _error_kind(
    event: Json, coded: bool, refused: set[tuple[str, Any]] | frozenset[Any] = frozenset()
) -> str:
    """The `tool_errors.by_kind` key of one failed `tool`/`result` event:
    `_tool_kind`, with a shell failure split on the event's `exit_code` where the trace records exit
    codes (`coded`) - `non_zero_exit` when the event carries a non-zero one, `stderr_only` when it
    carries none (flagged on the payload's `error` text, or a tool error raised before any exit). A
    trace that records no exit code keeps `shell`: it cannot tell the two apart.

    A shell failure without an exit code is `refused` when the Guardrail
    refused it (`refused`: the `(role, seq)` of the `guardrail`/`refused` events; else its cancel
    text) and `timeout` when the sandbox timed it out.
    """
    kind = _tool_kind(event.get("tool"))
    if kind != "shell":
        return kind
    code = _exit_code(event)
    error = event.get("error")
    text = error if isinstance(error, str) else ""
    # a refused call and a timed-out one never ran to an exit code; told apart by the
    # Guardrail's event of the same `(role, seq)` or its cancel text, and by the sandbox's error.
    if code is None and ((_role(event), event.get("seq")) in refused or _REFUSAL_TEXT.search(text)):
        return KIND_REFUSED
    if code is None and _TIMEOUT_TEXT.search(text):
        return KIND_TIMEOUT
    if not coded:
        return kind
    return KIND_NON_ZERO_EXIT if code is not None and code != 0 else KIND_STDERR_ONLY


_LN_S = re.compile(r"(?:^|[\s;&|(])ln\s+-[a-zA-Z]*s[a-zA-Z]*\s")
#: The Guardrail's rule of a refused tree-mutating git command (`guardrails.hooks.RULE_GIT`, spelled
#: here: this module imports neither package).
_RULE_GIT = "git"


def _rule_counters(events: Sequence[Json]) -> Json:
    """The counters a status tick reads: Guardrail refusals by `rule`
    (`none` for a refusal that names no rule), the tree-mutating git ones among them, shell commands
    that create a symbolic link (`ln -s`, any flag spelling), and model retries on a read timeout.
    """
    refused = [e for e in events if _is(e, "guardrail", "refused")]
    by_rule = Counter(str(e.get("rule") or "none") for e in refused)
    links = 0
    for event in events:
        if _is(event, "tool", "attempt") and _is_shell_tool(event.get("tool")):
            command = _get(event, "args", "command")
            links += bool(isinstance(command, str) and _LN_S.search(command))
    timeouts = sum(
        1
        for e in events
        if e.get("phase") == "retry" and "ReadTimeout" in str(e.get("error") or "")
    )
    return {
        "refused_by_rule": dict(by_rule),
        "tree_mutating_git": by_rule.get(_RULE_GIT, 0),
        "ln_s": links,
        "read_timeouts": timeouts,
    }


#: what a refused event that records no rule reads.
NO_RULE_RECORDED = "recorded before the Guardrail's refusal event named its rule"
NO_ERROR_TEXT = "the result event carries no error text"


def _refused(events: Sequence[Json]) -> Json:
    """`trace.refused`: the `guardrail`/`refused` events, each with its `rule` and `seq`
    - `not_applicable` with the reason for an event that names no rule key."""
    selected = [e for e in events if _is(e, "guardrail", "refused")]
    listed = _listed(
        selected,
        lambda e: True,
        ("role", "seq", "tool", "rule", "command", "sub", "path", "count", "of", "hard", "cause"),
        heads={"command": COMMAND_CHARS},
    )
    for event, projected in zip(selected, listed["events"], strict=True):
        if "rule" not in event:
            projected["rule"] = {"not_applicable": NO_RULE_RECORDED}
    return listed


def _tool_error_events(
    tool_errors: Sequence[Json], coded: bool, refused: set[tuple[str, Any]]
) -> list[Json]:
    """`trace.tool_errors.events`: one `{role, seq, tool, kind, first_line}`
    per failed `tool`/`result` event, in trace order; `first_line` is the error's first non-empty
    line, bounded, or `not_applicable` when the event carries no error text. An output tool's
    rejection opens with the validator's heading, so it also carries `first_error`: the
    first line under it."""
    listed: list[Json] = []
    for event in tool_errors:
        lines = _error_lines(event.get("error"))
        kind = _error_kind(event, coded, refused)
        entry: Json = {
            "role": _role(event),
            "seq": event.get("seq"),
            "tool": event.get("tool"),
            "kind": kind,
            "first_line": _head(lines[0], 200) if lines else {"not_applicable": NO_ERROR_TEXT},
        }
        if kind == "output":
            entry["first_error"] = _first_error(lines)
        listed.append(entry)
    return listed


def _listed(
    events: Iterable[Json],
    predicate: Any,
    keys: Sequence[str],
    *,
    heads: Mapping[str, int] | None = None,
) -> Json:
    """`{"count": n, "events": [...]}` of the events a predicate selects, projected to `keys`."""
    heads = heads or {}
    selected: list[Json] = []
    for event in events:
        if not predicate(event):
            continue
        projected: Json = {}
        for key in keys:
            value = event.get(key)
            if key in heads and isinstance(value, str):
                value = " ".join(value.split())[: heads[key]]
            projected[key] = value
        selected.append(projected)
    return {"count": len(selected), "events": selected}


def _build_lock(events: Sequence[Json]) -> Json:
    waits = [e for e in events if _is(e, "build_lock", "waited")]
    total = 0.0
    listed: list[Json] = []
    for event in waits:
        waited = event.get("waited_s")
        if isinstance(waited, (int, float)):
            total += float(waited)
        command = event.get("command")
        listed.append(
            {
                "role": event.get("role"),
                "waited_s": waited,
                "command": _head(command) if isinstance(command, str) else None,
                # the build tool and the key behind the wait; None on a trace without them.
                "tool": event.get("tool"),
                "key": event.get("key"),
            }
        )
    return {"waits": len(waits), "waited_s": round(total, 3), "events": listed}


#: what `trace.build_roots.roots` reads when the trace holds no resolution event.
NO_BUILD_ROOTS_EVENT = (
    "the trace holds no build-roots resolution (none changed the list, or an older run)"
)


def _build_roots(events: Sequence[Json]) -> Json:
    """`trace.build_roots`: the build roots the run resolved - the `roots` of
    the last `build_roots`/`resolved` event (each event carries the whole list) with their `count`
    - and `resolutions`, how many resolutions changed the list. `roots` is `not_applicable` with
    the reason when the trace holds no such event."""
    resolved = [e for e in events if _is(e, "build_roots", "resolved")]
    if not resolved:
        return {"resolutions": 0, "roots": {"not_applicable": NO_BUILD_ROOTS_EVENT}}
    last = resolved[-1].get("roots")
    roots = [str(root) for root in last] if isinstance(last, list) else []
    return {"resolutions": len(resolved), "roots": roots, "count": len(roots)}


def _backlog_rows(text: str) -> dict[str, Json]:
    """`| S-n | task | description | priority | deps | effort | status | date | comment |` rows."""
    rows: dict[str, Json] = {}
    for line in text.splitlines():
        match = _BACKLOG_ROW.match(line)
        if not match:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 9:
            continue
        rows[match.group("id").strip()] = {
            "priority": cells[3],
            "dependencies": cells[4],
            "effort": cells[5],
            "status": cells[6],
            "date": cells[7],
            "comment": cells[8],
        }
    return rows


def _backlog(x_dir: Path) -> Json | None:
    """The summary lines of `DESIGN_BACKLOG.md` (`- Status:`, `- Dependencies:`, `- Design:`)."""
    text = _read_text(x_dir / "DESIGN_BACKLOG.md")
    if text is None:
        return None
    lines: dict[str, str | None] = {
        "status_line": None,
        "dependencies_line": None,
        "design_line": None,
    }
    for line in text.splitlines():
        if line.startswith("- Status:"):
            lines["status_line"] = line[len("- Status:") :].strip()
        elif line.startswith("- Dependencies:"):
            lines["dependencies_line"] = line[len("- Dependencies:") :].strip()
        elif line.startswith("- Design:"):
            lines["design_line"] = line[len("- Design:") :].strip()
    counts: dict[str, int] | None = None
    if lines["status_line"]:
        counts = {}
        for match in re.finditer(r"([a-z-]+)\s+(\d+)", lines["status_line"]):
            counts[match.group(1)] = int(match.group(2))
    rows = _backlog_rows(text)
    return {
        **lines,
        "status_counts": counts,
        "rows": len(rows),
        "by_status": dict(Counter(str(r["status"]) for r in rows.values())),
    }


def _stories(x_dir: Path) -> list[Json] | None:
    """`design.json` stories with their `DESIGN_BACKLOG.md` row; None without stories."""
    design = _read_json(x_dir / "design.json")
    stories = design.get("stories") if isinstance(design, dict) else None
    if not isinstance(stories, list) or not stories:
        return None
    backlog_text = _read_text(x_dir / "DESIGN_BACKLOG.md")
    rows = _backlog_rows(backlog_text) if backlog_text is not None else {}
    out: list[Json] = []
    for story in stories:
        if not isinstance(story, dict):
            continue
        story_id = str(story.get("id"))
        out.append(
            {
                "id": story.get("id"),
                "title": story.get("title"),
                "priority": story.get("priority"),
                "depends_on": story.get("depends_on"),
                "effort": story.get("effort"),
                "requirement_ids": _count(story.get("requirement_ids")),
                "writes_under": _count(story.get("writes_under")),
                "backlog": (
                    {
                        "status": rows[story_id]["status"],
                        "date": rows[story_id]["date"],
                        "comment": rows[story_id]["comment"],
                    }
                    if story_id in rows
                    else None
                ),
            }
        )
    return out


def _children(x_dir: Path, events: Sequence[Json] | None = None) -> Json | None:
    """`agents/child-<story>-<attempt>/output.json` each: verification, repairs, deviations; without
    `agents/` (roles in-process) the record the run does hold (`_children_from_record`)."""
    agents = x_dir / "agents"
    if not agents.is_dir():
        return _children_from_record(x_dir, events)
    out: Json = {}
    try:
        dirs = sorted(p for p in agents.iterdir() if p.is_dir() and _CHILD_DIR.match(p.name))
    except OSError:
        return out
    for path in dirs:
        match = _CHILD_DIR.match(path.name)
        assert match is not None  # the glob above guarantees it
        output = _read_json(path / "output.json")
        if not isinstance(output, dict):
            out[path.name] = None
            continue
        artifact = _dict(output.get("artifact"))
        failure = output.get("failure")
        out[path.name] = {
            "story": match.group("story"),
            "attempt": int(match.group("attempt")),
            "ok": output.get("ok"),
            "failure": _head(failure, 200) if isinstance(failure, str) else failure,
            "verification": artifact.get("verification"),
            "repaired_tests": _get(artifact, "implementation", "repaired_tests"),
            "files_modified": _count(_get(artifact, "implementation", "files_modified")),
            "files_added": _count(_get(artifact, "implementation", "files_added")),
            "tests_added": _count(_get(artifact, "implementation", "tests_added")),
            "deviations": _count(artifact.get("deviations")),
            "tasks": _count(artifact.get("tasks")),
            "implemented": _count(artifact.get("implemented")),
            "unfinished": _count(artifact.get("unfinished")),
        }
    return out


def _story_key(value: Any) -> str | None:
    """A story id as the record spells it (`S-n`), else None."""
    return value if isinstance(value, str) and value.startswith("S-") else None


def _children_from_record(x_dir: Path, events: Sequence[Json] | None) -> Json | None:
    """`x.children` when `agents/` is absent — a multirepo docker run whose roles run in-process.

    The stories are the `developer[S-n]` roles of `trace.jsonl`, the fan-out event's `assigned` /
    `produced` / `failed` and the `DESIGN_BACKLOG.md` rows; each entry is keyed
    `child-<story>-<attempt>` and carries the agents/-based field names: `attempt` and `ok` from the
    fan-out event (else 1 and the backlog status `done` / `failed`), `verification` and
    `repaired_tests` from its per-story `verification`, `tasks` and `unfinished` from `tasks.json`.
    `implementation.json` and `tasks.json`'s `deviations` are the merged plan's, so their counts go to a
    child only when the run has one story; every field the record cannot give is `None`. `source`
    names the files read, `backlog_status` the story's row. `None` when no story is found."""
    fanout: Json = {}
    roles: set[str] = set()
    for event in events or ():
        if _is(event, "developer", "fanout"):
            fanout = event
        role = _role(event)
        if _CHILD_LABEL.match(role):
            roles.add(role[len("developer[") : -1])
    backlog_text = _read_text(x_dir / "DESIGN_BACKLOG.md")
    rows = _backlog_rows(backlog_text) if backlog_text is not None else {}
    stories: list[str] = []
    for value in (
        *(fanout.get("assigned") or []),
        *(fanout.get("produced") or []),
        *(fanout.get("failed") or []),
        *rows,
        *sorted(roles),
    ):
        story = _story_key(value)
        if story is not None and story not in stories:
            stories.append(story)
    if not stories:
        return None
    sources: list[str] = []
    if roles or fanout:
        sources.append("trace.jsonl")
    if rows:
        sources.append("DESIGN_BACKLOG.md")
    tasks_doc = _read_json(x_dir / "tasks.json")
    tasks_doc = tasks_doc if isinstance(tasks_doc, dict) else None
    if tasks_doc is not None:
        sources.append("tasks.json")
    implementation = _read_json(x_dir / "implementation.json")
    implementation = implementation if isinstance(implementation, dict) else None
    single = len(stories) == 1
    if implementation is not None and single:
        sources.append("implementation.json")
    attempts = _dict(fanout.get("attempts"))
    verification_by_story = _dict(fanout.get("verification"))
    failed = {str(s) for s in fanout.get("failed") or []}
    produced = {str(s) for s in fanout.get("produced") or []}
    plan_tasks = tasks_doc.get("tasks") if tasks_doc is not None else None
    unfinished = tasks_doc.get("unfinished") if tasks_doc is not None else None
    out: Json = {}
    for story in stories:
        attempt = attempts.get(story)
        attempt = attempt if isinstance(attempt, int) and not isinstance(attempt, bool) else 1
        status = rows[story]["status"] if story in rows else None
        ok: bool | None
        if story in failed:
            ok = False
        elif story in produced or status == "done":
            ok = True
        elif status == "failed":
            ok = False
        else:
            ok = None
        verification = verification_by_story.get(story)
        verification = verification if isinstance(verification, dict) else None
        own = implementation if single else None
        out[f"child-{story}-{attempt}"] = {
            "story": story,
            "attempt": attempt,
            "ok": ok,
            "failure": None,
            "verification": verification,
            "repaired_tests": (
                verification.get("repaired")
                if verification is not None
                else (own.get("repaired_tests") if own is not None else None)
            ),
            "files_modified": _count(own.get("files_modified")) if own is not None else None,
            "files_added": _count(own.get("files_added")) if own is not None else None,
            "tests_added": _count(own.get("tests_added")) if own is not None else None,
            "deviations": (
                _count(tasks_doc.get("deviations")) if tasks_doc is not None and single else None
            ),
            "tasks": (
                sum(
                    1
                    for task in plan_tasks
                    if isinstance(task, dict) and story in (task.get("story_ids") or [])
                )
                if isinstance(plan_tasks, list)
                else None
            ),
            "implemented": None,
            "unfinished": (
                sum(
                    1
                    for entry in unfinished
                    if isinstance(entry, dict) and entry.get("story_id") == story
                )
                if isinstance(unfinished, list)
                else None
            ),
            "backlog_status": status,
            "source": " + ".join(sources),
        }
    return dict(sorted(out.items()))


def _integration_commands(events: Sequence[Json] | None) -> list[Json]:
    """The integration pass's `sandbox_shell` commands from the trace."""
    commands: list[Json] = []
    for event in events or ():
        if (
            _is(event, "tool", "attempt")
            and event.get("tool") == "sandbox_shell"
            and _role(event) in INTEGRATION_ROLES
        ):
            command = _get(event, "args", "command")
            commands.append(
                {
                    "seq": event.get("seq"),
                    "head": _head(command) if isinstance(command, str) else None,
                    "mvn": isinstance(command, str) and "mvn" in command,
                }
            )
    return commands


_BUILD_STATE_COMPILED = re.compile(r"^failed \((?P<detail>[^)]*)\)")


def _integration_from_trace(
    events: Sequence[Json] | None, x_dir: Path | None = None
) -> Json | None:
    """`x.integration` without `agents/` (roles in-process): the pass's role and shell
    commands from `trace.jsonl`; no `output.json` was written. `None` when the trace holds no
    integration-role event.

    `report_present` is what the run's own classification recorded - the
    `test_repairs` event's `integration_report: present`, the fact the journal carries - and, when it
    is, `build_ok` / `compiled` / `tests_passed` / `tests_failed` are read off `status.md`'s headline
    (the report's own figures, rendered by the product; `source` then names both records). The other
    report fields stay `None`: no record holds them.
    """
    seen = [_role(e) for e in events or () if _role(e) in INTEGRATION_ROLES]
    if not seen:
        return None
    present = any(
        _is(e, "test_repairs")
        and (e.get("integration_report") or e.get("executer_report")) == "present"
        for e in events or ()
    )
    headline = _status_md(x_dir) if present and x_dir is not None else None
    build = (headline or {}).get("build")
    build_ok: bool | None = None
    compiled: bool | None = None
    if isinstance(build, str):
        build_ok = build == "ok" if build == "ok" or build.startswith("failed") else None
        match = _BUILD_STATE_COMPILED.match(build)
        if match is not None:
            compiled = match.group("detail").startswith("compiled")
    return {
        "dir": None,
        "spelling": "executer" if "executer" in seen else "integration",
        "report_present": present,
        "ok": None,
        "failure": None,
        "build_ok": build_ok,
        "compiled": compiled,
        "compiled_reported": None,
        "baseline_modules_not_compiling": _compiled_over_touched(events, None)[1],
        "workspace_present": None,
        "tests_passed": _leading_number((headline or {}).get("tests_passed")),
        "tests_failed": _leading_number((headline or {}).get("tests_failed")),
        "tests_failed_reported": None,
        "tests_failed_difference": None,
        "failures": None,
        "baseline_failing": None,
        "repaired_tests": None,
        "did_not_finish": None,
        "commands": _integration_commands(events),
        "source": "trace.jsonl + status.md" if headline is not None else "trace.jsonl",
    }


def _leading_number(value: Any) -> int | None:
    """The integer a headline cell starts with (`3 (3 at baseline, 0 new)` -> 3), or None."""
    match = re.match(r"\s*(\d+)", value) if isinstance(value, str) else None
    return int(match.group(1)) if match else None


def _integration(x_dir: Path, events: Sequence[Json] | None) -> Json | None:
    """The integration pass's report (`role-integration-1`, else `role-executer-1`)
    and its shell commands from the trace."""
    agents = x_dir / "agents"
    found = next((agents / d for d in INTEGRATION_DIRS if (agents / d).is_dir()), None)
    if found is None:
        return _integration_from_trace(events, x_dir) if not agents.is_dir() else None
    output = _read_json(found / "output.json")
    report: Json = {}
    present = False
    ok: Any = None
    failure: Any = None
    if isinstance(output, dict):
        ok = output.get("ok")
        failure = output.get("failure")
        artifact = output.get("artifact")
        if isinstance(artifact, dict):
            present = True
            report = artifact
    commands = _integration_commands(events)
    counted = _classified_failures(events)
    compiled, baseline_modules = _compiled_over_touched(events, report.get("compiled"))
    return {
        "dir": found.name,
        "spelling": "executer" if "executer" in found.name else "integration",
        "report_present": present,
        "ok": ok,
        "failure": _head(failure, 200) if isinstance(failure, str) else failure,
        "build_ok": report.get("build_ok"),
        # over the modules the run touched; the report's own word beside it.
        "compiled": compiled,
        "compiled_reported": report.get("compiled"),
        "baseline_modules_not_compiling": baseline_modules,
        "workspace_present": report.get("workspace_present"),
        "tests_passed": report.get("tests_passed"),
        # one figure with `status.md`'s headline - the classification's count, in which a
        # module that does not compile is one failure - and the report's own beside it.
        "tests_failed": counted if counted is not None else report.get("tests_failed"),
        "tests_failed_reported": report.get("tests_failed"),
        # None when the two agree; else both figures, the modules counted and the reason.
        "tests_failed_difference": _tests_failed_difference(
            events, counted, report.get("tests_failed")
        ),
        "failures": report.get("failures"),
        "baseline_failing": _count(report.get("baseline_failing")),
        "repaired_tests": report.get("repaired_tests"),
        "did_not_finish": report.get("did_not_finish"),
        "commands": commands,
    }


#: the reason a run whose classification names no modules carries.
NO_MODULE_SPLIT = "recorded before AA-667: the classification names no modules"


def _compiled_over_touched(events: Sequence[Json] | None, reported: Any) -> tuple[Any, Any]:
    """`(compiled, baseline_modules_not_compiling)`: the build verdict over the
    modules the run touched, from the last `test_repairs` event's `non_compiling_modules` - the
    report's `compiled: false` reads true when every module that does not compile is untouched and
    failed at the baseline, and those are named. The report's own word, and `not_applicable` with
    its reason, on a run without the field."""
    for event in reversed(list(events or ())):
        if not _is(event, "test_repairs"):
            continue
        split = event.get("non_compiling_modules")
        if not isinstance(split, dict):
            break
        # a module off the baseline the patch did not touch counts as the touched ones do.
        touched = [*(split.get("touched") or []), *(split.get("untouched_off_baseline") or [])]
        untouched = [str(m) for m in split.get("untouched_baseline") or []]
        if reported is False and untouched and not touched:
            return True, untouched
        return reported, untouched
    return reported, {"not_applicable": NO_MODULE_SPLIT}


def _classified_failures(events: Sequence[Json] | None) -> int | None:
    """What `status.md`'s headline counts as failed: the last `test_repairs`
    event's `baseline_failing_now` plus `failing_new`, `None` when no event carries both lists."""
    for event in reversed(list(events or ())):
        if not _is(event, "test_repairs"):
            continue
        at_baseline, new = event.get("baseline_failing_now"), event.get("failing_new")
        if isinstance(at_baseline, list) and isinstance(new, list):
            return len(at_baseline) + len(new)
    return None


#: the reasons `x.integration.tests_failed_difference` carries.
MODULES_COUNTED_REASON = (
    "the headline counts each module that does not compile as one failed test; the report does not"
)
DIFFERENCE_UNEXPLAINED_REASON = "not explained by the modules that do not compile"


def _tests_failed_difference(
    events: Sequence[Json] | None, counted: int | None, reported: Any
) -> Json | None:
    """`x.integration.tests_failed_difference`: `None` when the headline's
    count and the report's own agree (or either is missing); else `{headline, reported,
    modules_counted, reason}` - the non-compiling modules the classification counted as one failed
    test each (the last `test_repairs` event's entries naming a module of its split), and whether
    they are the whole difference."""
    if counted is None or not isinstance(reported, int) or isinstance(reported, bool):
        return None
    if counted == reported:
        return None
    from autonomous_agent.nodes.test_preflight import counted_modules

    record = next((e for e in reversed(list(events or ())) if _is(e, "test_repairs")), None)
    modules = counted_modules(record)
    explained = bool(modules) and counted - reported == len(modules)
    return {
        "headline": counted,
        "reported": reported,
        "modules_counted": modules,
        "reason": MODULES_COUNTED_REASON if explained else DIFFERENCE_UNEXPLAINED_REASON,
    }


def _status_md(x_dir: Path) -> Json | None:
    """The headline lines of `status.md`: Mode/Build, Delivery, Story verification, Baseline repairs."""
    text = _read_text(x_dir / "status.md")
    if text is None:
        return None
    fields: dict[str, str] = {}
    preflight: str | None = None
    title: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if title is None and stripped.startswith("# "):
            title = stripped[2:].strip()
        if stripped.startswith("PREFLIGHT_FAILED_TESTS:") and preflight is None:
            preflight = stripped
        if stripped.startswith("## "):
            break
        if stripped.startswith("**"):
            for match in _BOLD_FIELD.finditer(stripped):
                key = match.group("key").strip().lower().replace(" ", "_")
                if key not in fields:
                    fields[key] = match.group("value").strip()
    return {
        "title": title,
        "mode": fields.get("mode"),
        "build": fields.get("build"),
        "tests_passed": fields.get("tests_passed"),
        "tests_failed": fields.get("tests_failed"),
        "delivery": fields.get("delivery"),
        "story_verification": fields.get("story_verification"),
        "baseline_repairs": fields.get("baseline_repairs"),
        # The line lists every failing test; the count is parsed and the
        # line kept to a head.
        "preflight_failed_tests": _head(preflight, COMMAND_CHARS) if preflight else None,
        "preflight_failed_count": _leading_int(preflight),
        "fields": fields,
    }


def _leading_int(marker_line: str | None) -> int | None:
    """The `n` of `PREFLIGHT_FAILED_TESTS: n — …`, or None."""
    if not marker_line:
        return None
    match = re.search(r":\s*(\d+)", marker_line)
    return int(match.group(1)) if match else None


def _report_span(dirs: Iterable[Path]) -> Json | None:
    modules = 0
    mtimes: list[float] = []
    for directory in dirs:
        try:
            reports = [p for p in directory.iterdir() if p.is_file() and p.suffix == ".xml"]
        except OSError:
            continue
        if not reports:
            continue
        modules += 1
        mtimes.extend(m for m in (_mtime(p) for p in reports) if m is not None)
    if not mtimes:
        return None
    return {
        "modules": modules,
        "reports": len(mtimes),
        "first": iso(min(mtimes)),
        "last": iso(max(mtimes)),
    }


#: `x.surefire.reason` of a local-first run: the arm-X tree lived on the orchestrator's disk.
SUREFIRE_LOCAL_FIRST_REASON = "no wt-x-1 under the run directory (local-first tree)"


def _surefire(
    run_dir: Path, toolchain: str = "maven", meta: Json | None = None, trial: int | None = None
) -> Json | None:
    """The surefire report spans in `wt-x-1`: `pre_gate` (moved aside by the gate) and
    `gate` (what the gate's own Maven wrote), with `reason: None`; None for any toolchain but maven
    (the Node gate runs on copies of the clones and writes no report into the
    worktree). Without the worktree: a run whose run-meta says `storage_policy: local-first` kept its tree
    on the orchestrator's disk, so the record states why no span was read (`reason`, both spans
    None); a mounted run without the tree stays None."""
    worktree = run_dir / f"wt-x-{1 if trial is None else trial}"
    if toolchain != "maven":
        return None
    if not worktree.is_dir():
        if (meta or {}).get("storage_policy") == "local-first":
            reason = SUREFIRE_LOCAL_FIRST_REASON
            if trial is not None:  # the tree of the trial that was read
                reason = reason.replace("wt-x-1", worktree.name)
            return {"reason": reason, "pre_gate": None, "gate": None}
        return None
    out: Json = {"reason": None}
    for key, name in (("pre_gate", "surefire-reports.pre-gate"), ("gate", "surefire-reports")):
        dirs = list(worktree.glob(f"*/target/{name}")) + list(worktree.glob(f"*/*/target/{name}"))
        out[key] = _report_span(sorted(dirs))
    return out


def _role_usage(run_dir: Path, trial: int | None = None) -> Json | None:
    """`plan_measures.role_usage(trials.jsonl, arm="x")` — `{role: {the four counters, cost_usd}}` —
    or None when there is no journal, no arm-X row with `metrics.usage.by_role`, or the module is
    absent. Priced at the run's one configured model; `cost_usd` None when the run names none."""
    try:
        from autonomous_agent.harness.plan_measures import role_usage
    except ImportError:
        return None
    try:
        if trial is not None:  # the row of one trial of a run with several
            return dict(role_usage(run_dir / "trials.jsonl", arm="x", trial=trial))
        return dict(role_usage(run_dir / "trials.jsonl", arm="x"))
    except FileNotFoundError, ValueError, OSError:
        return None


#: The keys of a `context`/`cleared` event the dump keeps (the event, minus node and phase).
_CLEARED_KEYS: tuple[str, ...] = (
    "role",
    "context_tokens",
    "results",
    "chars_before",
    "chars_after",
    "kept_latest_views",
)


def _context_cleared(events: Sequence[Json] | None) -> list[Json]:
    """Every `context`/`cleared` event (one per clearing of a child's old tool results), in order."""
    if events is None:
        return []
    return [
        {
            **{key: event.get(key) for key in _CLEARED_KEYS},
            # the reasoning blocks the clearing dropped.
            "reasoning_dropped": _event_field(event, "reasoning_dropped", NO_REASONING_DROPPED),
        }
        for event in events
        if _is(event, "context", "cleared")
    ]


NO_REASONING_DROPPED = "recorded before AA-678: the event does not count the reasoning it dropped"


def _event_field(event: Mapping[str, Any], key: str, reason: str) -> Any:
    """`event[key]`, or `not_applicable` with `reason` on an event without the key."""
    return event.get(key, {"not_applicable": reason})


def _role_settings(events: Sequence[Json] | None) -> list[Json]:
    """Every `role`/`settings` event (one per built agent), as written."""
    if events is None:
        return []
    return [dict(event) for event in events if _is(event, "role", "settings")]


#: The projection of an `efs` event the dump keeps, whatever its phase: the FLOW's per-session
#: table reads the same columns from the three lists.
_STORAGE_KEYS: tuple[str, ...] = (
    "role",
    "story",
    "files",
    "bytes",
    "seconds",
    "applied",
    "how",
    "error",
    "maven_config",
)
_STORAGE_PHASES: tuple[str, ...] = ("materialised", "published", "landed")


def _storage_traces(x_dir: Path) -> list[tuple[str | None, list[Json]]]:
    """The run's own `trace.jsonl` (agent `None`: the orchestrator's events, with the dispatcher's
    tailed copies of each session's) and every `agents/<id>/trace.jsonl` (agent `<id>`)."""
    traces: list[tuple[str | None, list[Json]]] = []
    read = _read_jsonl(x_dir / "trace.jsonl")
    if read is not None:
        traces.append((None, read[0]))
    agents = x_dir / "agents"
    try:
        agent_dirs = sorted(p for p in agents.iterdir() if p.is_dir()) if agents.is_dir() else []
    except OSError:
        agent_dirs = []
    for agent_dir in agent_dirs:
        read = _read_jsonl(agent_dir / "trace.jsonl")
        if read is not None:
            traces.append((agent_dir.name, read[0]))
    return traces


#: What the dispatcher's tailed copy of a session's event differs by from the session's own record:
#: the two keys the tail adds, and the arguments the second fit to the line budget may have dropped.
_TAILED_COPY_KEYS: frozenset[str] = frozenset({"container", "run_seq", "args", "args_omitted"})


def _event_identity(event: Mapping[str, Any]) -> str:
    return json.dumps(
        {k: v for k, v in event.items() if k not in _TAILED_COPY_KEYS}, sort_keys=True, default=str
    )


def trace_events(x_dir: Path) -> Iterator[tuple[str | None, Json]]:
    """Every trace event of an arm-X run directory **once**, as `(agent, event)`.

    A run whose roles ran in sessions records each session's events twice: in the session's own
    `agents/<id>/trace.jsonl` and, tailed by the dispatcher with `container` + `run_seq`, in the
    run's `trace.jsonl` - a count over every trace file of the directory doubles. This yields the run's
    trace first, in order (`agent`: the session's agent directory for a tailed event, `None` for the
    orchestrator's own), then, per agent directory, the events of its own record that the run's
    trace does not hold - a session whose tail never ran. A tailed copy is matched to its original by the whole event less
    `_TAILED_COPY_KEYS`, one copy to one original, so two identical events of a session are two.
    A run of in-process roles has one trace and reads as it is. Never raises."""
    sessions = _session_agents(x_dir)
    tailed: dict[str | None, Counter[str]] = {}
    for agent, events in _storage_traces(x_dir):
        if agent is None:
            for event in events:
                container = event.get("container")
                who = None
                if isinstance(container, str):
                    who = sessions.get(container) or _short_name(container, x_dir)
                    tailed.setdefault(who, Counter())[_event_identity(event)] += 1
                    # A session the launch record does not name: matched under any agent.
                    tailed.setdefault(None, Counter())[_event_identity(event)] += 1
                yield who, event
            continue
        own = tailed.get(agent) if agent in tailed else tailed.get(None)
        for event in events:
            identity = _event_identity(event)
            if own is not None and own[identity] > 0:
                own[identity] -= 1
                continue
            yield agent, event


_STORY_ROLE = re.compile(r"^developer\[(?P<story>S-[^\]]+)\]$")


def _storage_entry(
    event: Json, agent: str | None, x_dir: Path, sessions: Mapping[str, str] | None = None
) -> Json:
    container = event.get("container")
    if agent is None and isinstance(container, str):
        # a session-id container reads as its agent directory (`_session_agents`).
        agent = (sessions or {}).get(container) or _short_name(container, x_dir)
    entry: Json = {"agent": agent, **{key: event.get(key) for key in _STORAGE_KEYS}}
    if entry.get("story") is None:
        # A story child's label names its story; any other role has none.
        match = _STORY_ROLE.match(str(event.get("role") or ""))
        entry["story"] = match.group("story") if match else None
    if event.get("phase") == "materialised":
        patches = event.get("patches")
        patches = patches if isinstance(patches, list) else []
        entry["patches"] = len(patches)
        entry["patches_failed"] = sum(1 for p in patches if _dict(p).get("applied") is False)
        entry.update(_materialised_members(event))
    elif event.get("phase") == "landed":
        entry["repos"] = _landed_repos(event)
    return entry


def _landed_repos(event: Json) -> list[Json]:
    """An `efs/landed` event's per-repository results as `{repo, applied, files}`;
    `[]` for a single tree."""
    repos = event.get("repos")
    if not isinstance(repos, list):
        return []
    rows = [_dict(r) for r in repos]
    return [
        {"repo": r.get("repo"), "applied": r.get("applied"), "files": r.get("files")} for r in rows
    ]


def _is_shell_tool(name: Any) -> bool:
    return isinstance(name, str) and name.endswith("shell")


def _session_agents(x_dir: Path) -> dict[str, str]:
    """`{launch id: agent directory}` from every `agents/<id>/launch.json`: the
    name a session's tailed events carry as `container` - on AgentCore the session id, which does not
    reduce to the agent directory by `_short_name`. `{}` without such a file; never raises."""
    out: dict[str, str] = {}
    agents = x_dir / "agents"
    try:
        agent_dirs = sorted(p for p in agents.iterdir() if p.is_dir()) if agents.is_dir() else []
    except OSError:
        return out
    for agent_dir in agent_dirs:
        try:
            launch = json.loads((agent_dir / "launch.json").read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        launch_id = launch.get("launch_id") if isinstance(launch, dict) else None
        if isinstance(launch_id, str) and launch_id:
            out[launch_id] = agent_dir.name
    return out


def _shell_time(x_dir: Path) -> Json | None:
    """`x.shell_time`: per role
    `{calls, seconds}` from the `tool`/`result` events of a shell tool (`sandbox_shell`, `shell`, any
    name ending `shell`) with a numeric `elapsed_s`, across the run's trace and every session's own; a
    tailed copy is counted once by `(container, role, seq)` — the container's short name, or the
    agent directory for a session's own record. `None` without such an event.

    `untimed` per role - the shell results that carry no `elapsed_s`, by which
    `seconds` under-reads; absent when every result was timed. A role with untimed results only
    reads `calls: 0`.

    A `container` that is a session's `launch_id` (`_session_agents`) reads as
    that session's agent directory, so the tailed copy and the session's own record share a key under
    a session-id name too.
    """
    sessions = _session_agents(x_dir)
    seen: set[str] = set()
    calls: Counter[str] = Counter()
    untimed: Counter[str] = Counter()
    seconds: dict[str, float] = {}
    for agent, events in _storage_traces(x_dir):
        for event in events:
            if not _is(event, "tool", "result") or not _is_shell_tool(event.get("tool")):
                continue
            elapsed = event.get("elapsed_s")
            timed = isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
            container = event.get("container")
            who = agent
            if isinstance(container, str):
                who = sessions.get(container) or _short_name(container, x_dir)
            key = json.dumps([who, event.get("role"), event.get("seq")], default=str)
            if not timed:
                # counted apart, and keyed apart - an untimed result under a timed one's
                # `seq` is another call (the recorder's concurrent batches).
                key = json.dumps([who, event.get("role"), event.get("seq"), "untimed"], default=str)
            if key in seen:
                continue
            seen.add(key)
            role = str(event.get("role"))
            if not isinstance(elapsed, (int, float)) or not timed:
                untimed[role] += 1
                continue
            calls[role] += 1
            seconds[role] = seconds.get(role, 0.0) + float(elapsed)
    if not calls and not untimed:
        return None
    return {
        role: {
            "calls": calls[role],
            "seconds": round(seconds.get(role, 0.0), 1),
            # the results that carry no `elapsed_s` - `seconds` under-reads by
            # them; the key is absent when every result was timed.
            **({"untimed": untimed[role]} if untimed[role] else {}),
        }
        for role in sorted({*calls, *untimed})
    }


#: The roles of `x.profile` in the order a run meets them, and its stages.
PROFILE_ROLES: tuple[str, ...] = (
    "test_preflight",
    "business",
    "architect",
    "researchers",
    "developer_children",
    "integration",
)
PROFILE_STAGES: tuple[str, ...] = (
    "test_preflight",
    "business",
    "architect",
    "design_gate",
    "fan_out",
    "integration",
)
#: How many entries each list of `x.profile.top` holds.
PROFILE_TOP = 5
#: The `role_usage` row a profile role is priced from, first spelling present.
_PROFILE_USAGE_ROWS: dict[str, tuple[str, ...]] = {
    "test_preflight": ("developer[test_preflight]", "executer[test_preflight]"),
    "business": ("business",),
    "architect": ("architect_design", "architect"),
    "researchers": ("researchers",),
    "developer_children": ("developer",),
    "integration": ("developer[integration]", "executer"),
}
#: The phases that are a re-ask: an empty turn asked again, a scope re-ask, a detail segment's.
_PROFILE_REASK_PHASES: frozenset[str] = frozenset({"reask", "scope_reask", "story_reask"})
_RESEARCHER_ROLE = re.compile(r"\[research-[^\]]*\]$")
#: A session's `usage.json` counters, by the name the journal's rows spell them with.
_SESSION_USAGE_KEYS: dict[str, str] = {
    "input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "cache_read_tokens": "cacheReadInputTokens",
    "cache_creation_tokens": "cacheWriteInputTokens",
}
_COST_PARTS: dict[str, str] = {
    "cache_read": "cache_read_tokens",
    "cache_write": "cache_creation_tokens",
    "output": "output_tokens",
    "input": "input_tokens",
}
NO_PROFILE_TRACE = "no trace.jsonl: nothing recorded the roles' calls"
NO_CONTEXT_EVENT = "the trace holds no model/context event of this role (the prompt size per call)"
NO_ROLE_ROW = "trials.jsonl holds no arm-X row with metrics.usage.by_role for this role"
NO_ONE_MODEL = "the run names no single model with a rate card: the role's counters are not priced"
NO_ROLE_TIME = "neither a session record nor a timed trace event of this role"
NO_SHELL_TIME = "the trace holds no timed shell result"
NO_CALL_USAGE = (
    "recorded before AA-842: no model/call event of this role carries its own usage (the cache "
    "read and cache write of one call)"
)
#: The key of a trace event's stamp (`ledger.TRACE_STAMP_KEY`): epoch seconds.
EVENT_STAMP_KEY = "at"
#: A `model`/`call` event's `usage` counters, by the name `x.profile` and the rate card spell them.
_CALL_USAGE_FIELDS: dict[str, tuple[str, str]] = {
    "input": ("input_tokens", "input_tokens"),
    "output": ("output_tokens", "output_tokens"),
    "cache_read": ("cache_read_tokens", "cache_read_tokens"),
    "cache_write": ("cache_write_tokens", "cache_creation_tokens"),
}
NO_ARM_WALL = "trials.jsonl holds no arm-X row with metrics.wall_clock_s"
NO_PREFLIGHT_TIME = "no test-preflight session and no test_preflight/done event with elapsed_s"
#: The stages that run beside the others: the test preflight, beside Business and the
#: Architect. Their `wall_s` is not a slice of the arm's wall.
OVERLAPPED_STAGES: frozenset[str] = frozenset({"test_preflight"})
NO_PREFLIGHT_EXIT = "the session record holds no test_preflight session with an exit stamp"
NO_CHILD_LAUNCH = "the session record holds no child session with a launch stamp"
NO_PREFLIGHT_END = (
    "roles ran in-process: no prompt.md mtime, or no test_preflight/done event with elapsed_s, "
    "to place the preflight's end"
)
NO_DESIGN_STAMP = (
    "roles ran in-process and design.json is not there: nothing places the first child's start"
)
NO_GATE_TIME = (
    "roles ran in-process and trace events carry no timestamp: the design gate is inside the "
    "fan-out stage's figure"
)


def _na(reason: str) -> Json:
    return {"not_applicable": reason}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _profile_group(label: Any) -> tuple[str | None, str | None]:
    """The profile role a trace role label (or a session's label) belongs to, and its story."""
    if not isinstance(label, str):
        return None, None
    story = _STORY_ROLE.match(label)
    if story is not None:
        return "developer_children", story["story"]
    if label in INTEGRATION_ROLES:
        return "integration", None
    if label in PREFLIGHT_ROLES:
        return "test_preflight", None
    if _RESEARCHER_ROLE.search(label):
        return "researchers", None
    base = label.split("[", 1)[0]
    if base == "business":
        return "business", None
    if base.startswith("architect"):
        return "architect", None
    return None, None


def _session_group(entry: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """`_profile_group` of a `containers` entry: by its label, else by its kind and name."""
    group, story = _profile_group(entry.get("label"))
    if group is not None:
        return group, story
    kind, role, name = entry.get("kind"), entry.get("role"), str(entry.get("name"))
    if kind == "child":
        story_id = entry.get("story")
        return "developer_children", story_id if isinstance(story_id, str) else None
    if kind == "researcher":
        return "researchers", None
    if kind == "preflight":
        return "test_preflight", None
    if kind == "role":
        if any(word in name for word in ("integration", "executer")):
            return "integration", None
        return _profile_group(role)[0], None
    return None, None


def _profile_bucket() -> Json:
    return {
        "calls": 0,
        "context_calls": 0,
        "context": 0,
        "peak": 0,
        "last": 0,
        "written": 0,
        "output": 0,
        "trace_s": 0.0,
        "session_s": 0.0,
        "sessions": 0,
        "shell_s": 0.0,
        "shell_calls": 0,
        "reasks": 0,
        "refusals": 0,
        # the calls whose event carries its own usage, and their counters summed.
        "usage_calls": 0,
        "usage": dict.fromkeys(_CALL_USAGE_FIELDS, 0),
        "usage_context": 0,
        "usage_peak": 0,
    }


def _usage_whole(bucket: Mapping[str, Any]) -> bool:
    """Does every model call of the bucket carry its own usage? Then the context figures
    and a story's dollars are the calls' own; else they are read from the other records."""
    return bool(bucket["calls"]) and bucket["usage_calls"] == bucket["calls"]


def _call_usage(bucket: Mapping[str, Any]) -> Json:
    """`call_usage` of a role or a story: the calls that carry their own usage and their
    counters summed, cache read and cache write apart; `cache_read_share` is the cache-read tokens
    over the prompt tokens (input, cache read and cache write together) - what share of the
    prompts was served from the cache. `not_applicable` when no call carries one."""
    if not bucket["usage_calls"]:
        return _na(NO_CALL_USAGE)
    usage = bucket["usage"]
    prompt = usage["input"] + usage["cache_read"] + usage["cache_write"]
    return {
        "calls": bucket["usage_calls"],
        **{name: usage[key] for key, (name, _priced) in _CALL_USAGE_FIELDS.items()},
        "cache_read_share": round(usage["cache_read"] / prompt, 3) if prompt else 0.0,
    }


def _profile_journal(run_dir: Path, trial: int | None = None) -> tuple[Any, float | None]:
    """The pricing of the arm-X row `role_usage` reads - `price(counters)` at the run's one model
    through `accounting.aggregate_cost_usd`, the arithmetic `plan_measures.role_usage` prices a row
    with; `None` when the run names no single model or the modules are absent - and the row's
    `metrics.wall_clock_s`. Never raises."""
    read = _read_jsonl(run_dir / "trials.jsonl")
    rows = [r for r in (read[0] if read else []) if r.get("arm") == "x"]
    if trial is not None:  # the row of one trial of a run with several
        rows = [r for r in rows if r.get("trial") == trial]
    wall = next(
        (w for w in (_number(_get(r, "metrics", "wall_clock_s")) for r in rows) if w is not None),
        None,
    )
    usage = next(
        (u for u in (_get(r, "metrics", "usage") for r in rows) if _dict(u).get("by_role")), None
    )
    if usage is None:
        return None, wall
    try:
        from autonomous_agent.harness.plan_measures import _one_model
    except ImportError:
        return None, wall
    model_id = _one_model(usage)
    if model_id is None:
        return None, wall

    return _price_at(model_id), wall


def _session_usage(x_dir: Path) -> dict[str, dict[str, int]]:
    """`{story: the four counters}` summed over every `agents/*/usage.json` (`usage_by_role`) of a
    Developer child - the per-session record a container backend writes; `{}` without one."""
    out: dict[str, dict[str, int]] = {}
    agents = x_dir / "agents"
    try:
        agent_dirs = sorted(p for p in agents.iterdir() if p.is_dir()) if agents.is_dir() else []
    except OSError:
        return out
    for agent_dir in agent_dirs:
        by_role = _dict(_dict(_read_json(agent_dir / "usage.json")).get("usage_by_role"))
        for role, counters in by_role.items():
            story = _profile_group(role)[1]
            if story is None or not isinstance(counters, dict):
                continue
            row = out.setdefault(story, dict.fromkeys(_SESSION_USAGE_KEYS, 0))
            for key, spelled in _SESSION_USAGE_KEYS.items():
                row[key] += int(_number(counters.get(spelled)) or 0)
    return out


def _profile_figures(bucket: Mapping[str, Any], shell_recorded: bool) -> Json:
    """The figures every role and every story of the profile carries, from its bucket."""
    seen, total, peak = bucket["context_calls"], bucket["context"], bucket["peak"]
    if _usage_whole(bucket):
        # every call carries its own usage - the prompt sizes are the calls' own.
        seen, total, peak = bucket["usage_calls"], bucket["usage_context"], bucket["usage_peak"]
    timed = bucket["session_s"] if bucket["sessions"] else bucket["trace_s"]
    source = "containers" if bucket["sessions"] else "trace"
    return {
        "model_calls": bucket["calls"],
        "context_mean_tokens": round(total / seen) if seen else _na(NO_CONTEXT_EVENT),
        "context_peak_tokens": peak if seen else _na(NO_CONTEXT_EVENT),
        "call_usage": _call_usage(bucket),
        "wall_s": round(timed, 1) if timed else _na(NO_ROLE_TIME),
        "wall_source": source if timed else None,
        "sessions": bucket["sessions"],
        "shell_s": round(bucket["shell_s"], 1) if shell_recorded else _na(NO_SHELL_TIME),
        "shell_calls": bucket["shell_calls"] if shell_recorded else _na(NO_SHELL_TIME),
        "reasks": bucket["reasks"],
        "refusals": bucket["refusals"],
    }


def _profile_cost(row: Any, price: Any) -> tuple[Any, Any]:
    """`(cost_usd, cost_share)` of one `role_usage` row: the row's dollars, and the share of each
    counter priced alone at the same card (the four add up to 1)."""
    if not isinstance(row, dict):
        return _na(NO_ROLE_ROW), _na(NO_ROLE_ROW)
    cost = _number(row.get("cost_usd"))
    parts = {name: price({key: row.get(key)}) for name, key in _COST_PARTS.items()} if price else {}
    whole = sum(p for p in parts.values() if p is not None)
    if not parts or None in parts.values() or whole <= 0:
        return (cost if cost is not None else _na(NO_ONE_MODEL)), _na(NO_ONE_MODEL)
    share = {name: round(part / whole, 3) for name, part in parts.items()}
    return (cost if cost is not None else _na(NO_ONE_MODEL)), share


def _critical_path(
    x: Mapping[str, Any],
    events: Sequence[Json],
    sessions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Json:
    """`x.profile.critical_path`: the test preflight's end against the first
    child's start. The preflight runs beside Business and the Architect and the children are the
    first to need its baseline, so `slack_s` - the first child's start minus the preflight's end -
    says whether it held the arm: `on_critical_path` is true when the slack is zero or less.

    `source: containers` - the last exit stamp of the preflight's sessions and the first launch
    stamp of a child's. `source: events` (roles in-process, the trace events stamped) - the
    `at` of the preflight's `done` event and the earliest `at` of a child's event: exact.
    `source: artifacts` (roles in-process, no stamp on a trace event) - the
    preflight's end is `prompt.md`'s mtime plus the `elapsed_s` of its `done` event, the first
    child's start is `design.json`'s mtime: the design gate runs before a child starts, so the
    slack is a lower bound. `not_applicable` with the reason on a run without the stamps."""

    def edge(group: str, key: str, pick: Any) -> float | None:
        stamps = [t for t in (_number(s.get(key)) for s in sessions.get(group, ())) if t]
        return pick(stamps) if stamps else None

    def stamp(event: Mapping[str, Any] | None) -> float | None:
        return _number(_dict(event).get(EVENT_STAMP_KEY))

    stamped_end = stamp(next((e for e in events if _is(e, "test_preflight", "done")), None))
    stamped_first = min(
        (
            at
            for at in (stamp(e) for e in events if _profile_group(e.get("role"))[1] is not None)
            if at is not None
        ),
        default=None,
    )
    if sessions:
        source = "containers"
        end = edge("test_preflight", "exited_epoch", max)
        first = edge("developer_children", "launched_epoch", min)
        no_end, no_first = NO_PREFLIGHT_EXIT, NO_CHILD_LAUNCH
    elif stamped_end is not None and stamped_first is not None:
        # roles in-process on a stamped trace - the preflight's `done` event against the
        # first event of a child. Exact: the design gate's seconds are before that event.
        source = "events"
        end, first = stamped_end, stamped_first
        no_end, no_first = NO_PREFLIGHT_END, NO_DESIGN_STAMP
    else:
        source = "artifacts"
        done = next((e for e in events if _is(e, "test_preflight", "done")), None)
        began = _number(_get(x.get("artifacts"), "prompt.md", "mtime_epoch"))
        elapsed = _number(_dict(done).get("elapsed_s"))
        end = began + elapsed if began is not None and elapsed is not None else None
        first = _number(_get(x.get("artifacts"), "design.json", "mtime_epoch"))
        no_end, no_first = NO_PREFLIGHT_END, NO_DESIGN_STAMP
    if end is None:
        return _na(no_end)
    if first is None:
        return _na(no_first)
    slack = round(first - end, 1)
    return {
        "preflight_end": iso(end),
        "first_child_start": iso(first),
        "slack_s": slack,
        "on_critical_path": slack <= 0,
        "source": source,
    }


def _profile_stages(
    x: Mapping[str, Any],
    events: Sequence[Json],
    sessions: Mapping[str, Sequence[Mapping[str, Any]]],
    wall: float | None,
    critical: Mapping[str, Any] | None = None,
) -> Json:
    """`x.profile.stages`: each stage's `wall_s`, its `share` of the arm's wall and the `source`.

    With a session record (`containers`): the test preflight's, Business's, the Architect's and the
    integration pass's own sessions; the design gate from the Architect's exit to the first child's
    launch; the fan-out from there to the last child's exit. Without one (roles in-process): the
    stage artifacts' mtimes - `prompt.md` to `requirements.json` (Business), to `design.json`
    (Architect), to `tasks.json` (fan-out, the design gate inside it), to `status.md` (integration
    pass) - and the test preflight from its `done` event. The preflight runs beside Business, so
    the shares do not add up to 1: its stage carries `overlapped: true` and
    `on_critical_path` (`critical`'s, or that block's `not_applicable`)."""

    def span(first: Any, last: Any) -> float | None:
        a, b = _number(first), _number(last)
        return round(b - a, 1) if a is not None and b is not None and b >= a else None

    def whole(group: str) -> float | None:
        timed = [t for t in (_number(s.get("elapsed_s")) for s in sessions.get(group, ())) if t]
        return round(sum(timed), 1) if timed else None

    def edge(group: str, key: str, pick: Any) -> float | None:
        stamps = [t for t in (_number(s.get(key)) for s in sessions.get(group, ())) if t]
        return pick(stamps) if stamps else None

    def mtime(name: str) -> Any:
        return _get(x.get("artifacts"), name, "mtime_epoch")

    walls: dict[str, tuple[float | None, str, str]] = {}
    if sessions:
        first_child = edge("developer_children", "launched_epoch", min)
        for stage in ("test_preflight", "business", "architect", "integration"):
            walls[stage] = (whole(stage), "containers", f"no timed session of {stage}")
        walls["design_gate"] = (
            span(edge("architect", "exited_epoch", max), first_child),
            "containers",
            "no Architect exit or no child launch in the session record",
        )
        walls["fan_out"] = (
            span(first_child, edge("developer_children", "exited_epoch", max)),
            "containers",
            "no child session in the session record",
        )
    else:
        done = next((e for e in events if _is(e, "test_preflight", "done")), None)
        walls["test_preflight"] = (
            _number(_dict(done).get("elapsed_s")),
            "trace",
            NO_PREFLIGHT_TIME,
        )
        steps = (
            ("business", "prompt.md", "requirements.json"),
            ("architect", "requirements.json", "design.json"),
            ("fan_out", "design.json", "tasks.json"),
            ("integration", "tasks.json", "status.md"),
        )
        for stage, first, last in steps:
            walls[stage] = (
                span(mtime(first), mtime(last)),
                "artifacts",
                f"{first} or {last} is not there (or is older than the stage before it)",
            )
        walls["design_gate"] = (None, "artifacts", NO_GATE_TIME)
    out: Json = {}
    for stage in PROFILE_STAGES:
        seconds, source, reason = walls[stage]
        if seconds is None:
            out[stage] = _na(reason)
            continue
        share: Any = round(seconds / wall, 3) if wall else _na(NO_ARM_WALL)
        out[stage] = {"wall_s": round(seconds, 1), "share": share, "source": source}
        if stage in OVERLAPPED_STAGES and critical is not None:
            # this stage runs beside the others - its seconds are not a slice of the wall.
            out[stage]["overlapped"] = True
            out[stage]["on_critical_path"] = critical.get("on_critical_path", dict(critical))
    return out


def _profile(
    run_dir: Path, x_dir: Path, x: Mapping[str, Any], events: Sequence[Json] | None
) -> Json:
    """`x.profile`: where arm X's dollars and seconds went - `roles`, `stages`,
    `wall_s` and `top`; the module docstring lists the keys and says which figures are exact."""
    if events is None:
        return _na(NO_PROFILE_TRACE)
    # each recorded event once - the run's trace, and what a session recorded that the
    # dispatcher never tailed into it.
    events = [event for _agent, event in trace_events(x_dir)] or events
    groups: dict[str, Json] = {role: _profile_bucket() for role in PROFILE_ROLES}
    stories: dict[str, Json] = {}

    def buckets(label: Any) -> list[Json]:
        group, story = _profile_group(label)
        if group is None:
            return []
        found = [groups[group]]
        if story is not None:
            found.append(stories.setdefault(story, _profile_bucket()))
        return found

    for event in events:
        node, phase = event.get("node"), event.get("phase")
        elapsed = _number(event.get("elapsed_s")) or 0.0
        if node == "model" and phase == "call":
            usage = event.get("usage")
            counted = (
                {key: int(_number(usage.get(key)) or 0) for key in _CALL_USAGE_FIELDS}
                if isinstance(usage, dict) and usage
                else None
            )
            for bucket in buckets(event.get("role")):
                bucket["calls"] += 1
                bucket["trace_s"] += elapsed
                if counted is None:
                    continue
                # this call's own counters - the prompt is its input, cache read and
                # cache write together.
                prompt = counted["input"] + counted["cache_read"] + counted["cache_write"]
                bucket["usage_calls"] += 1
                bucket["usage_context"] += prompt
                bucket["usage_peak"] = max(bucket["usage_peak"], prompt)
                for key, count in counted.items():
                    bucket["usage"][key] += count
        elif node == "model" and phase == "context":
            size = _number(event.get("context_tokens"))
            if size is None:
                continue
            for bucket in buckets(event.get("role")):
                bucket["context_calls"] += 1
                bucket["context"] += int(size)
                bucket["peak"] = max(bucket["peak"], int(size))
                # What one call adds to the prompt of the call before it is what it writes to the
                # cache; the rest it reads (a story's estimate, where no record prices it).
                bucket["written"] += max(int(size) - bucket["last"], 0)
                bucket["last"] = int(size)
                bucket["output"] += int(_number(event.get("output_tokens")) or 0)
        elif node == "tool" and phase == "result":
            for bucket in buckets(event.get("role")):
                bucket["trace_s"] += elapsed
        elif phase in _PROFILE_REASK_PHASES:
            # A gate's re-ask event names no role: it is its node's (`business`, `architect_…`).
            for bucket in buckets(event.get("role") or node):
                bucket["reasks"] += 1
        elif node == "guardrail" and phase == "refused":
            for bucket in buckets(event.get("role")):
                bucket["refusals"] += 1
    shell = x.get("shell_time")
    for role, figures in _dict(shell).items():
        for bucket in buckets(role):
            bucket["shell_s"] += _number(_dict(figures).get("seconds")) or 0.0
            bucket["shell_calls"] += int(_number(_dict(figures).get("calls")) or 0)
    sessions: dict[str, list[Mapping[str, Any]]] = {}
    for entry in _dict(x.get("containers")).values():
        group, story = _session_group(entry) if isinstance(entry, dict) else (None, None)
        if group is None:
            continue
        sessions.setdefault(group, []).append(entry)
        for bucket in [
            groups[group],
            *([stories.setdefault(story, _profile_bucket())] if story else []),
        ]:
            bucket["sessions"] += 1
            bucket["session_s"] += _number(entry.get("elapsed_s")) or 0.0

    price, wall = _profile_journal(run_dir, x.get("trial"))
    usage = _dict(x.get("role_usage"))
    roles: Json = {}
    for role in PROFILE_ROLES:
        row = next((usage[key] for key in _PROFILE_USAGE_ROWS[role] if key in usage), None)
        cost, share = _profile_cost(row, price)
        bucket = groups[role]
        prompt = sum(int(_number(_dict(row).get(k)) or 0) for k in _COST_PARTS.values()) - int(
            _number(_dict(row).get("output_tokens")) or 0
        )
        roles[role] = {
            **_profile_figures(bucket, shell is not None),
            "cost_usd": cost,
            "cost_share": share,
            # Do the calls' prompt sizes add up to the row's input, cache-read and cache-write
            # tokens? True: the per-call figures are the billed ones, whole.
            "context_matches_usage": (
                (bucket["usage_context"] if _usage_whole(bucket) else bucket["context"]) == prompt
                if isinstance(row, dict) and (bucket["context_calls"] or _usage_whole(bucket))
                else _na(NO_ROLE_ROW if not isinstance(row, dict) else NO_CONTEXT_EVENT)
            ),
        }
    children = roles["developer_children"]
    recorded = _session_usage(x_dir)
    group_cost = children["cost_usd"]
    by_story: Json = {}
    # No record prices one story of an in-process run: each story's calls are priced at the same
    # card - the growth of the prompt from one call to the next as cache write, the rest of the
    # prompt as cache read, the output as output - and scaled so the stories add up to the group.
    raw = {
        story: price(
            {
                "cache_creation_tokens": bucket["written"],
                "cache_read_tokens": bucket["context"] - bucket["written"],
                "output_tokens": bucket["output"],
            }
        )
        for story, bucket in stories.items()
        if price and bucket["context_calls"]
    }
    raw_total = sum(r for r in raw.values() if r)
    for story in sorted(stories, key=lambda s: (_leading_number(s.split("-")[-1]) or 0, s)):
        cost_of: Any = _na(NO_ROLE_ROW if isinstance(group_cost, dict) else NO_ONE_MODEL)
        cost_source = None
        exact = price(recorded[story]) if price and story in recorded else None
        # every call of the story carries its own usage - priced as it was billed.
        called = (
            price(
                {
                    priced: stories[story]["usage"][key]
                    for key, (_name, priced) in _CALL_USAGE_FIELDS.items()
                }
            )
            if price and _usage_whole(stories[story])
            else None
        )
        if exact is not None:
            cost_of, cost_source = round(exact, 4), "usage.json"
        elif called is not None:
            cost_of, cost_source = round(called, 4), "calls"
        elif isinstance(group_cost, float) and raw.get(story) and raw_total:
            cost_of, cost_source = round(group_cost * raw[story] / raw_total, 4), "estimate"
        by_story[story] = {
            **_profile_figures(stories[story], shell is not None),
            "cost_usd": cost_of,
            "cost_source": cost_source,
        }
    children["stories"] = by_story

    critical = _critical_path(x, events, sessions)
    stages = _profile_stages(x, events, sessions, wall, critical)
    priced = [
        {"name": role, "kind": "role", "cost_usd": figures["cost_usd"]}
        for role, figures in roles.items()
        # The children are listed story by story: the group is their sum.
        if isinstance(figures["cost_usd"], float)
        and not (role == "developer_children" and by_story)
    ] + [
        {
            "name": story,
            "kind": "story",
            "cost_usd": figures["cost_usd"],
            "cost_source": figures["cost_source"],
        }
        for story, figures in by_story.items()
        if isinstance(figures["cost_usd"], float)
    ]
    timed = [
        {
            "name": stage,
            "kind": "stage",
            "wall_s": figures["wall_s"],
            **({"overlapped": True} if figures.get("overlapped") else {}),
        }
        for stage, figures in stages.items()
        if "wall_s" in figures
    ] + [
        {"name": story, "kind": "story", "wall_s": figures["wall_s"]}
        for story, figures in by_story.items()
        if isinstance(figures["wall_s"], float)
    ]
    no_cost = next(
        (
            f["cost_usd"]["not_applicable"]
            for f in roles.values()
            if isinstance(f["cost_usd"], dict)
        ),
        NO_ROLE_ROW,
    )
    return {
        "roles": roles,
        "stages": stages,
        # the preflight's end against the first child's start.
        "critical_path": critical,
        "wall_s": wall if wall is not None else _na(NO_ARM_WALL),
        # the design stage's calls, tokens, dollars and seconds by phase.
        "design": design_profile(x_dir, events),
        # what a wait over the cache's lifetime cost each role.
        "cold_calls": cold_calls.cold_calls(events, price, lambda label: _profile_group(label)[0]),
        "top": {
            "cost": sorted(priced, key=lambda e: -e["cost_usd"])[:PROFILE_TOP] or _na(no_cost),
            "wall": sorted(timed, key=lambda e: -e["wall_s"])[:PROFILE_TOP] or _na(NO_ROLE_TIME),
        },
    }


#: `x.profile.design`: the phases of a design, in the order a run meets them.
DESIGN_EXPLORE_BEFORE = "explore_before_research"
DESIGN_EXPLORE_AFTER = "explore_after_research"
DESIGN_SKETCH = "sketch"
DESIGN_SKETCH_REASK = "sketch_reask"
DESIGN_SCOPE_EVIDENCE = "scope_evidence"
DESIGN_AFTER_SKETCH = "after_sketch"
DESIGN_SEGMENTS = "detail_segments"
DESIGN_RESEARCHERS = "researchers"
#: The base of a design role's label, and the suffixes of its detail segments and researchers.
_DESIGN_BASE = "architect"
_DESIGN_SEGMENT = re.compile(r"\[segment-[^\]]*\]$")
_RESEARCH_TOOL = "dispatch_research"
NO_DESIGN_CALLS = "the trace holds no model/call event of a design role"
NO_DESIGN_CALL_USAGE = (
    "recorded before AA-842: no model/call event of a design role carries its own usage, so its "
    "calls cannot be attributed to phases"
)
NO_DESIGN_MODEL = (
    "no role/settings event names the design role's model, or the model has no rate card: the "
    "phase's counters are not priced"
)


def _design_kind(label: Any) -> str | None:
    """`main`, `segment` or `researcher` for a design role's label; `None` for any other role."""
    if not isinstance(label, str) or not label.split("[", 1)[0].startswith(_DESIGN_BASE):
        return None
    if _RESEARCHER_ROLE.search(label):
        return "researcher"
    if _DESIGN_SEGMENT.search(label):
        return "segment"
    return "main" if "[" not in label else None


def _design_bucket() -> Json:
    return {
        "calls": 0,
        "calls_without_usage": 0,
        **dict.fromkeys(_CALL_USAGE_FIELDS, 0),
        "model_s": 0.0,
        "tool_s": 0.0,
        "span_s": 0.0,
        "research_wait_s": 0.0,
        "tools": {},
    }


def _design_add_call(bucket: Json, event: Mapping[str, Any]) -> None:
    usage = event.get("usage")
    bucket["calls"] += 1
    bucket["model_s"] += _number(event.get("elapsed_s")) or 0.0
    if not isinstance(usage, dict) or not usage:
        bucket["calls_without_usage"] += 1
        return
    for key in _CALL_USAGE_FIELDS:
        bucket[key] += int(_number(usage.get(key)) or 0)


def _design_add_tool(bucket: Json, event: Mapping[str, Any]) -> None:
    bucket["tool_s"] += _number(event.get("elapsed_s")) or 0.0
    row = bucket["tools"].setdefault(str(event.get("tool")), {"calls": 0, "result_chars": 0})
    row["calls"] += 1
    row["result_chars"] += int(_number(event.get("chars")) or 0)


def _design_figures(bucket: Mapping[str, Any], price: Any, whole: float | None) -> Json:
    """One phase of `x.profile.design` from its bucket; `whole` is the design's dollars."""
    cost: Any = _na(NO_DESIGN_MODEL)
    share: Any = _na(NO_DESIGN_MODEL)
    if price is not None:
        priced = price({name: bucket[key] for key, (_n, name) in _CALL_USAGE_FIELDS.items()})
        if priced is not None:
            cost = round(priced, 4)
            share = round(priced / whole, 3) if whole else 0.0
    by_tool = bucket["tools"]
    return {
        "calls": bucket["calls"],
        **(
            {"calls_without_usage": bucket["calls_without_usage"]}
            if bucket["calls_without_usage"]
            else {}
        ),
        **{name: bucket[key] for key, (name, _priced) in _CALL_USAGE_FIELDS.items()},
        "cost_usd": cost,
        "cost_share": share,
        "model_s": round(bucket["model_s"], 1),
        "tool_s": round(bucket["tool_s"], 1),
        "span_s": round(bucket["span_s"], 1),
        **(
            {"research_wait_s": round(bucket["research_wait_s"], 1)}
            if bucket["research_wait_s"]
            else {}
        ),
        "tools": {
            "calls": sum(row["calls"] for row in by_tool.values()),
            "result_chars": sum(row["result_chars"] for row in by_tool.values()),
            "by_tool": by_tool,
        },
    }


def design_profile(x_dir: Path, events: Iterable[Json] | None = None) -> Json:
    """`x.profile.design`: the design stage's model calls attributed to the
    phases of a design, from the usage each `model`/`call` event carries - the module
    docstring lists the keys. Each recorded event is read once (`trace_events`, or `events` when
    the caller has read them). `not_applicable` with the reason on a trace without a design role's
    call, or whose calls carry no usage of their own. Never raises."""
    turns: list[Json] = []  # the design role's own calls, each with the events up to its next call
    start: float | None = None
    groups = {"segment": _design_bucket(), "researcher": _design_bucket()}
    stamps: dict[str, list[float]] = {"segment": [], "researcher": []}
    first: dict[str, dict[str, int]] = {"main": {}, "segment": {}, "researcher": {}}
    model_id: Any = None
    definition_chars: Any = None
    research = {"jobs": 0, "output_tokens": 0, "notes_chars": 0, "digest_chars": 0}
    reasks = {"reasks": 0, "reask_output_tokens": 0, "reask_s": 0.0}
    if events is None:
        events = (event for _agent, event in trace_events(x_dir))
    events = list(events)  # read twice - the phases here, the reads per call below
    for event in events:
        node, phase, label = event.get("node"), event.get("phase"), event.get("role")
        at = _number(event.get(EVENT_STAMP_KEY))
        kind = _design_kind(label)
        if kind is None:
            # A gate's scope event names no role: it is its node's, after the call it judged.
            if phase == "scope_reask" and str(node).startswith(_DESIGN_BASE) and turns:
                turns[-1]["scope"] = event
            elif phase == DESIGN_REACH_REASK and str(node).startswith(_DESIGN_BASE):
                # the second look's event marks the calls that were its own.
                mark_reach_turns(turns, event, EVENT_STAMP_KEY)
            elif phase == DESIGN_SCOPE_FOLLOWUP and str(node).startswith(_DESIGN_BASE):
                # the ask after the scope rounds marks the calls that were its own.
                mark_followup_turns(turns, event, EVENT_STAMP_KEY)
            continue
        is_call = node == "model" and phase == "call"
        if is_call and str(label) not in first[kind]:
            usage = _dict(event.get("usage"))
            first[kind][str(label)] = sum(
                int(_number(usage.get(key)) or 0) for key in ("input", "cache_read", "cache_write")
            )
        if kind != "main":
            if at is not None:
                stamps[kind].append(at)
            if is_call:
                _design_add_call(groups[kind], event)
            elif node == "tool" and phase == "result":
                _design_add_tool(groups[kind], event)
            continue
        if node == "role" and phase == "settings" and model_id is None:
            model_id = event.get("model_id")
            definition_chars = event.get("tool_definition_chars")
        if start is None and at is not None:
            start = at - ((_number(event.get("elapsed_s")) or 0.0) if is_call else 0.0)
        if is_call:
            turns.append({"call": event, "tools": [], "end": at, "wait": 0.0})
            continue
        if node == "research" and phase == "job":
            research["jobs"] += 1
            research["output_tokens"] += int(_number(event.get("output_tokens")) or 0)
            research["notes_chars"] += int(_number(event.get("notes_chars")) or 0)
        elif node == "segment" and phase == "story_reask":
            reasks["reasks"] += 1
            alone = event.get("alone")
            for row in alone if isinstance(alone, list) else []:
                reasks["reask_output_tokens"] += int(_number(_dict(row).get("output_tokens")) or 0)
                reasks["reask_s"] += _number(_dict(row).get("elapsed_s")) or 0.0
        if not turns:
            continue
        turn = turns[-1]
        if node == "research" and phase == "dispatch":
            turn["dispatch"] = True
        elif node == "research" and phase == "done":
            turn["wait"] += _number(event.get("elapsed_s")) or 0.0
        elif node == "tool" and phase in ("attempt", "result"):
            if _OUTPUT_TOOL.match(str(event.get("tool"))):
                turn["output"] = True
            if phase == "result":
                turn["tools"].append(event)
                if event.get("tool") == _RESEARCH_TOOL:
                    research["digest_chars"] += int(_number(event.get("chars")) or 0)
                if at is not None:
                    turn["end"] = max(turn["end"] or at, at)

    calls = [t["call"] for t in turns]
    every = len(calls) + groups["segment"]["calls"] + groups["researcher"]["calls"]
    if not every:
        return _na(NO_DESIGN_CALLS)
    without = (
        sum(1 for c in calls if not _dict(c.get("usage")))
        + groups["segment"]["calls_without_usage"]
        + groups["researcher"]["calls_without_usage"]
    )
    if without == every:
        return _na(NO_DESIGN_CALL_USAGE)

    # Each of the role's own calls belongs to the phase the next closing call ends: the call that
    # sent the researchers, the sketch, each later sketch (a scope round, or a re-ask).
    named: list[tuple[str, Json]] = []
    pending: list[Json] = []
    sketched = dispatched = False
    for turn in turns:
        pending.append(turn)
        explore = DESIGN_EXPLORE_AFTER if dispatched else DESIGN_EXPLORE_BEFORE
        if turn.get("reach") and sketched:
            # the one look at the finished design - answered or failed - is its own phase.
            named += [(DESIGN_AFTER_SKETCH, t) for t in pending[:-1]] + [(DESIGN_REACH_REASK, turn)]
            pending = []
        elif turn.get(FOLLOWUP_MARK) and sketched:
            # the one ask after the scope rounds - answered or failed - likewise.
            named += [(DESIGN_AFTER_SKETCH, t) for t in pending[:-1]]
            named.append((DESIGN_SCOPE_FOLLOWUP, turn))
            pending = []
        elif turn.get("output") and not sketched:
            named += [(explore, t) for t in pending[:-1]] + [(DESIGN_SKETCH, turn)]
            sketched, pending = True, []
        elif turn.get("output"):
            scope = turn.get("scope")
            name = DESIGN_SKETCH_REASK
            if isinstance(scope, dict):
                name = (
                    DESIGN_SCOPE_EVIDENCE
                    if scope.get("kind") == "evidence"
                    else f"scope_round_{scope.get('round') or 1}"
                )
            named += [(name, t) for t in pending]
            pending = []
        elif turn.get("dispatch") and not sketched and not dispatched:
            named += [(explore, t) for t in pending]
            dispatched, pending = True, []
    explore = DESIGN_EXPLORE_AFTER if dispatched else DESIGN_EXPLORE_BEFORE
    named += [(DESIGN_AFTER_SKETCH if sketched else explore, t) for t in pending]

    buckets: dict[str, Json] = {}
    last = start
    for name, turn in named:
        bucket = buckets.setdefault(name, _design_bucket())
        _design_add_call(bucket, turn["call"])
        for result in turn["tools"]:
            _design_add_tool(bucket, result)
        end = turn["end"]
        if last is not None and turn.get("reach_start") is not None:
            last = max(last, turn["reach_start"])  # the detail segments ran in between
        if end is not None and last is not None:
            # Less the seconds the role waited for its researchers: those are the researchers'.
            bucket["span_s"] += max(end - last - turn["wait"], 0.0)
        bucket["research_wait_s"] += turn["wait"]
        last = end if end is not None else last
    for kind, name in (("segment", DESIGN_SEGMENTS), ("researcher", DESIGN_RESEARCHERS)):
        if groups[kind]["calls"]:
            # Sessions that run side by side: the first event of any of them to the last.
            groups[kind]["span_s"] = max(stamps[kind]) - min(stamps[kind]) if stamps[kind] else 0.0
            buckets[name] = groups[kind]

    total = _design_bucket()
    for bucket in buckets.values():
        for key in ("calls", "calls_without_usage", *_CALL_USAGE_FIELDS, "model_s", "tool_s"):
            total[key] += bucket[key]
        for tool, row in bucket["tools"].items():
            into = total["tools"].setdefault(tool, {"calls": 0, "result_chars": 0})
            into["calls"] += row["calls"]
            into["result_chars"] += row["result_chars"]
    price = _price_at(model_id)
    whole = (
        price({name: total[key] for key, (_n, name) in _CALL_USAGE_FIELDS.items()})
        if price is not None
        else None
    )
    if whole is None:
        price = None
    figures = _design_figures(total, price, whole)
    del figures["span_s"], figures["cost_share"]

    def mean(sizes: Mapping[str, int]) -> Any:
        return round(sum(sizes.values()) / len(sizes)) if sizes else None

    phases = {name: _design_figures(b, price, whole) for name, b in buckets.items()}
    return {
        "model_id": model_id,
        "phases": phases,
        # per call and per detail agent (`autonomous_agent/harness/design_reads.py`).
        "reads": design_reads.reads(events, phases),
        "total": figures,
        "research": research,
        "segments": {
            "segments": len(first["segment"]),
            **reasks,
            "reask_s": round(reasks["reask_s"], 1),
        },
        "first_request_tokens": {
            "design": mean(first["main"] and dict([next(iter(first["main"].items()))])),
            "segment": mean(first["segment"]),
            "researcher": mean(first["researcher"]),
        },
        "tool_definition_chars": definition_chars,
    }


#: The arm whose profile is `x.profile`: every other arm is one CLI session.
PIPELINE_ARM = "x"
#: The group the knowledge store's tools are counted under in `arms[<arm>].profile.tools`.
STORE_TOOLS_GROUP = "store"
#: The trial row's counters by the name a CLI stream's `usage` spells them with.
_STREAM_USAGE_KEYS: dict[str, str] = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_read_tokens": "cache_read_input_tokens",
    "cache_creation_tokens": "cache_creation_input_tokens",
}
#: What one turn's prompt is made of: uncached input, cache read and cache write together.
_TURN_CONTEXT_KEYS: tuple[str, ...] = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
NO_ARM_STREAM = "no stream-<arm>-1.jsonl: nothing recorded the session's turns"
NO_TURN_USAGE = "the stream's assistant records carry no usage (the prompt size per turn)"
NO_ARM_USAGE = "neither the trial row nor the stream holds the session's token counters"
NO_ARM_CARD = "the record names no model with a rate card: the counters are not priced"
NO_STREAM_RESULT = (
    "the stream holds no result event with duration_ms and duration_api_ms (a session cut "
    "before its end)"
)
NO_ARM_ROW = "trials.jsonl holds no row of this arm"
#: `arms[<arm>].profile.context_usage_basis` of a session that compacted: what the
#: turns' prompts were found to add up to.
COMPACTED_USAGE_BASIS = (
    "the result event's usage - the session's own turns; the session's counters also hold the "
    "compaction calls, which are no turn of the stream (compactions.prompt_tokens)"
)
NO_CONTEXT_BOUND = "the trial row carries no context_bound (recorded before AA-795)"


def _price_at(model_id: Any) -> Any:
    """`price(counters)` at one model's card through `accounting.aggregate_cost_usd` - the
    arithmetic `x.profile` prices a role with - or `None` when the modules are absent or the id is
    not a string. `price` returns `None` for a model without a card. Never raises."""
    if not isinstance(model_id, str) or not model_id:
        return None
    try:
        from autonomous_agent.harness.accounting import UnknownModelRate, Usage, aggregate_cost_usd
    except ImportError:
        return None

    def price(counters: Mapping[str, Any]) -> float | None:
        def count(key: str) -> int:
            return int(_number(counters.get(key)) or 0)

        try:
            usage = Usage(
                input_tokens=count("input_tokens"),
                output_tokens=count("output_tokens"),
                cache_read_tokens=count("cache_read_tokens"),
                cache_creation_tokens=count("cache_creation_tokens"),
            )
            return float(aggregate_cost_usd(usage, model_id))
        except UnknownModelRate, TypeError, ValueError:
            return None

    return price


def _result_chars(content: Any) -> int:
    """The characters of one `tool_result` block's content: a string, or its text parts."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(
            len(part["text"])
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return 0


def _agent_counters(row: Json, result_usage: Json, turns: Sequence[Json]) -> tuple[Json, str]:
    """The session's four counters and where they were read: the trial row's `metrics.usage`,
    else the stream's result event, else the turns' own usage summed (a cut session: every
    turn's prompt, and the output the stream had counted when each record was written)."""
    usage = _dict(_get(row, "metrics", "usage"))
    if any(_number(usage.get(key)) for key in _STREAM_USAGE_KEYS):
        return {key: usage.get(key) for key in _STREAM_USAGE_KEYS}, "trials.jsonl"
    if any(_number(result_usage.get(key)) for key in _STREAM_USAGE_KEYS.values()):
        return (
            {key: result_usage.get(name) for key, name in _STREAM_USAGE_KEYS.items()},
            "stream result",
        )
    summed = {
        key: sum(int(_number(turn.get(name)) or 0) for turn in turns)
        for key, name in _STREAM_USAGE_KEYS.items()
    }
    return (summed, "stream turns") if any(summed.values()) else ({}, "")


def _agent_model(row: Json, records: Sequence[Json]) -> Any:
    """The session's one model: the trial row's, else the stream's init line's."""
    usage = _get(row, "metrics", "usage")
    if isinstance(usage, dict):
        try:
            from autonomous_agent.harness.plan_measures import _one_model

            found = _one_model(usage)
        except ImportError:
            found = None
        if found is not None:
            return found
    for record in records:
        if record.get("type") == "system" and record.get("subtype") == "init":
            return record.get("model")
    return None


def _agent_profile(stream_path: Path, row: Json | None) -> Json:
    """`arms[<arm>].profile`: where one agent arm's dollars and seconds went,
    from its CLI stream and its trial row - the block `x.profile` is for the pipeline.

    * `turns` - the model calls of the session: the distinct message ids of its `assistant`
      records (one answer arrives as several records of one id), a sub-agent's left out;
      `num_turns` is the result event's own figure.
    * `context_mean_tokens` / `context_peak_tokens` - the prompt of one turn (uncached input,
      cache read and cache write together) over the turns that carry usage;
      `context_matches_usage`: do those prompts add up to the session's input-side counters.
    * `cost_usd`, `cost_by_kind` and `cost_share` (`cache_read` / `cache_write` / `output` /
      `input`): each counter priced alone at the model's card, their sum, and each one's share;
      `cost_source` says which record the counters are (`trials.jsonl`, `stream result`, or
      `stream turns` on a session cut before its result).
    * `time` - `wall_s` and `model_s` (the result event's `duration_ms` and `duration_api_ms`),
      `tool_s` (their difference: tool runs and the CLI's own time) and `model_share`.
    * `tools` - per tool `{calls, result_chars}` (the characters of its `tool_result` contents);
      the knowledge store's tools are one group, `store`, with `by_tool` under it; `tool_calls`
      and `result_chars` are the totals.
    * `compactions` - the `system`/`compact_boundary` events: `count` and per event `trigger`,
      `pre_tokens`, `post_tokens`.
    * `context_bound` - the bound the arm was launched with (the trial row's).

    A field the record does not hold reads `{"not_applicable": <reason>}`; the whole block on an
    arm without a stream. Never raises."""
    read = _read_jsonl(stream_path)
    if read is None:
        return _na(NO_ARM_STREAM)
    records = read[0]
    row = _dict(row)
    turns: dict[str, Json] = {}
    names: dict[str, str] = {}
    tools: dict[str, Json] = {}
    compactions: list[Json] = []
    result: Json = {}

    def bucket(into: dict[str, Json], name: str) -> Json:
        return into.setdefault(name, {"calls": 0, "result_chars": 0})

    def buckets(name: str) -> list[Json]:
        short = _short_tool(name)
        if short is None:
            return [bucket(tools, name)]
        group = tools.setdefault(STORE_TOOLS_GROUP, {"calls": 0, "result_chars": 0, "by_tool": {}})
        return [group, bucket(group["by_tool"], short)]

    for ordinal, record in enumerate(records):
        kind = record.get("type")
        if kind == "assistant":
            if record.get("parent_tool_use_id") is None:
                message_id = _get(record, "message", "id")
                key = message_id if isinstance(message_id, str) else f"record-{ordinal}"
                # The last record of an id wins: its usage is the turn's, whole.
                turns[key] = _dict(_get(record, "message", "usage"))
            for block in _blocks(record):
                if block.get("type") == "tool_use" and isinstance(block.get("name"), str):
                    names[str(block.get("id"))] = block["name"]
                    for entry in buckets(block["name"]):
                        entry["calls"] += 1
        elif kind == "user":
            for block in _blocks(record):
                name = names.get(str(block.get("tool_use_id")))
                if block.get("type") == "tool_result" and name is not None:
                    chars = _result_chars(block.get("content"))
                    for entry in buckets(name):
                        entry["result_chars"] += chars
        elif kind == "system" and record.get("subtype") == "compact_boundary":
            meta = _dict(record.get("compact_metadata"))
            compactions.append(
                {key: meta.get(key) for key in ("trigger", "pre_tokens", "post_tokens")}
            )
            if _number(meta.get("duration_ms")) is not None:  # its own model time
                compactions[-1]["duration_ms"] = meta.get("duration_ms")
        elif kind == "result":
            result = record

    sizes = [
        sum(int(_number(usage.get(key)) or 0) for key in _TURN_CONTEXT_KEYS)
        for usage in turns.values()
        if any(_number(usage.get(key)) is not None for key in _TURN_CONTEXT_KEYS)
    ]
    counters, source = _agent_counters(row, _dict(result.get("usage")), list(turns.values()))
    out: Json = {"turns": len(turns), "num_turns": result.get("num_turns")}
    compaction_prompt: int | None = None
    if sizes:
        billed = sum(
            int(_number(counters.get(key)) or 0)
            for key in ("input_tokens", "cache_read_tokens", "cache_creation_tokens")
        )
        out["context_mean_tokens"] = round(sum(sizes) / len(sizes))
        out["context_peak_tokens"] = max(sizes)
        out["context_matches_usage"] = sum(sizes) == billed
        # a compaction is a model call of the session and no turn of the stream, so a
        # compacted session's counters are larger than its turns' prompts. The result event's
        # own `usage` holds the turns alone: when the turns add up to it, they are whole and
        # the rest of the counters is the compaction calls'.
        own = sum(
            int(_number(_dict(result.get("usage")).get(key)) or 0) for key in _TURN_CONTEXT_KEYS
        )
        if compactions and billed > sum(sizes) == own:
            out["context_matches_usage"] = True
            out["context_usage_basis"] = COMPACTED_USAGE_BASIS
            compaction_prompt = billed - own
    else:
        for key in ("context_mean_tokens", "context_peak_tokens", "context_matches_usage"):
            out[key] = _na(NO_TURN_USAGE)

    price = _price_at(_agent_model(row, records)) if counters else None
    parts = (
        {name: price({key: counters.get(key)}) for name, key in _COST_PARTS.items()}
        if price
        else {}
    )
    whole = sum(part for part in parts.values() if part is not None)
    out["cost_source"] = source or None
    if not counters:
        reason: str | None = NO_ARM_USAGE
    elif not parts or None in parts.values() or whole <= 0:
        reason = NO_ARM_CARD
    else:
        reason = None
    if reason is not None:
        for key in ("cost_usd", "cost_by_kind", "cost_share"):
            out[key] = _na(reason)
    else:
        out["cost_usd"] = round(whole, 4)
        out["cost_by_kind"] = {name: round(part, 4) for name, part in parts.items()}
        out["cost_share"] = {name: round(part / whole, 3) for name, part in parts.items()}

    wall, model = _number(result.get("duration_ms")), _number(result.get("duration_api_ms"))
    compacting = [_number(event.get("duration_ms")) for event in compactions]
    compaction_s = round(sum(ms for ms in compacting if ms is not None) / 1000, 1)
    timed = any(ms is not None for ms in compacting)
    if wall is None or model is None or wall <= 0:
        out["time"] = _na(NO_STREAM_RESULT)
    else:
        out["time"] = {
            "wall_s": round(wall / 1000, 1),
            "model_s": round(model / 1000, 1),
            "tool_s": round(max(wall - model, 0.0) / 1000, 1),
            "model_share": round(model / wall, 3),
        }
        if timed:  # the compactions' own seconds, part of `model_s`
            out["time"]["compaction_s"] = compaction_s
    out["tools"] = {name: tools[name] for name in sorted(tools)}
    for entry in out["tools"].values():
        if "by_tool" in entry:
            entry["by_tool"] = {name: entry["by_tool"][name] for name in sorted(entry["by_tool"])}
    out["tool_calls"] = sum(entry["calls"] for entry in tools.values())
    out["result_chars"] = sum(entry["result_chars"] for entry in tools.values())
    out["compactions"] = {"count": len(compactions), "events": compactions}
    if timed:
        out["compactions"]["seconds"] = compaction_s
    if compaction_prompt is not None:
        out["compactions"]["prompt_tokens"] = compaction_prompt
    if not row:
        out["context_bound"] = _na(NO_ARM_ROW)
    elif "context_bound" not in row:
        out["context_bound"] = _na(NO_CONTEXT_BOUND)
    else:
        out["context_bound"] = row.get("context_bound")
    return out


def _materialised_members(event: Json) -> Json:
    """`members` / `bases` counts and the `cloned` names of an `efs/materialised` event, whichever
    shape it has: the compact one (`members`/`bases` counts, `cloned` a name
    list) or the full report (`members` a `{"repo", "dest", "cloned"}` list, `bases` a
    `{repo: sha}` map). Zeros and no names for a single tree or a missing key."""
    members = event.get("members")
    bases = event.get("bases")
    if isinstance(members, list):
        rows = [_dict(m) for m in members]
        cloned = [str(m.get("repo")) for m in rows if m.get("cloned")]
        count = len(rows)
    else:
        count = members if isinstance(members, int) and not isinstance(members, bool) else 0
        names = event.get("cloned")
        cloned = [str(n) for n in names] if isinstance(names, list) else []
    if isinstance(bases, dict):
        base_count = len(bases)
    else:
        base_count = bases if isinstance(bases, int) and not isinstance(bases, bool) else 0
    return {"members": count, "bases": base_count, "cloned": cloned}


def _storage(x_dir: Path, meta: Json | None) -> Json | None:
    """`x.storage`: the policy and
    the work root from run-meta, one entry per `efs` event across every trace of the run (the
    dispatcher tails a session's events into the run's trace with `container` + `run_seq`, so an event
    seen in both is counted once — keyed by `(phase, role, path | destination | patch)`,
    the first record read wins), the `efs` refusal count. `None` — the key absent — when run-meta has
    no `storage_policy` and no trace holds an `efs` event or refusal.
    """
    lists: dict[str, list[Json]] = {phase: [] for phase in _STORAGE_PHASES}
    seen: set[str] = set()
    refusals: set[str] = set()
    sessions = _session_agents(x_dir)
    for agent, events in _storage_traces(x_dir):
        for event in events:
            if event.get("node") == EFS_TRACE_NODE and event.get("phase") in lists:
                entry = _storage_entry(event, agent, x_dir, sessions)
                key = json.dumps(
                    [
                        event.get("phase"),
                        event.get("role"),
                        event.get("path") or event.get("destination") or event.get("patch"),
                    ],
                    default=str,
                )
                if key in seen:
                    continue
                seen.add(key)
                lists[str(event.get("phase"))].append(entry)
            elif _is(event, "guardrail", "refused") and event.get("rule") == EFS_TRACE_NODE:
                container = event.get("container")
                who = agent if agent is not None else container
                refusals.add(
                    json.dumps(
                        [
                            who,
                            event.get("role"),
                            event.get("command"),
                            event.get("path"),
                            event.get("count"),
                        ],
                        default=str,
                    )
                )
    policy = (meta or {}).get("storage_policy")
    if policy is None and not any(lists.values()) and not refusals:
        return None
    _join_landed(lists)
    return {
        "policy": policy if isinstance(policy, str) else "unrecorded",
        "reason": (meta or {}).get("storage_reason"),
        "local_work": (meta or {}).get("local_work"),
        **lists,
        "tally": {phase: _storage_tally(lists[phase]) for phase in _STORAGE_PHASES},
        "efs_refusals": len(refusals),
    }


def _join_landed(lists: Mapping[str, list[Json]]) -> None:
    """A `landed` entry's `agent`, `bytes` and `how` from the `published` entry of the same role:
    the dispatcher's landing event names the patch and its files only, and the
    session that published that patch recorded the rest. The last publication of a role wins; an
    entry's own value is never replaced, and `seconds` stays None - no record times a landing."""
    published = {str(entry.get("role")): entry for entry in lists.get("published") or []}
    for entry in lists.get("landed") or []:
        source = published.get(str(entry.get("role")))
        if source is None:
            continue
        for key in ("agent", "bytes", "how"):
            if entry.get(key) is None:
                entry[key] = source.get(key)


def _storage_tally(entries: Sequence[Json]) -> Json:
    """`{count, files, bytes, seconds}` over one phase's entries; a missing figure adds nothing, and
    a figure no entry carries is None, not a zero."""

    def total(key: str) -> float | None:
        values = [e.get(key) for e in entries]
        numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return sum(numbers) if numbers else None

    files, size, seconds = total("files"), total("bytes"), total("seconds")
    return {
        "count": len(entries),
        "files": None if files is None else int(files),
        "bytes": None if size is None else int(size),
        "seconds": None if seconds is None else round(float(seconds), 3),
    }


def _x(
    run_dir: Path,
    x_dir: Path,
    toolchain: str = "maven",
    meta: Json | None = None,
    trial: int | None = None,
) -> Json:
    """The `x` block of one arm-X directory. `trial` is given on a run with several
    trials: the block then carries it and reads that trial's journal row and tree, where a run of
    one trial reads the arm's row and `wt-x-1`."""
    if meta is None:
        meta = _dict(_read_json(run_dir / "run-meta.json")) or None
    read = _events(x_dir)
    events = read[0] if read is not None else None
    out: Json = {
        "dir": (
            x_dir.relative_to(run_dir).as_posix() if x_dir.is_relative_to(run_dir) else str(x_dir)
        ),
        "containers": _containers(x_dir),
        "artifacts": _artifacts(x_dir),
        "shared": _shared(x_dir),
        "trace": _trace(x_dir),
        "stories": _stories(x_dir),
        "backlog": _backlog(x_dir),
        "children": _children(x_dir, events),
        "integration": _integration(x_dir, events),
        "preflight": preflight_facts(events),
        "status_md": _status_md(x_dir),
        "surefire": _surefire(run_dir, toolchain, meta, trial),
        "role_usage": _role_usage(run_dir, trial),
        "role_settings": _role_settings(events),
        "context_cleared": _context_cleared(events),
        "exploration": exploration_from_trace(x_dir / "trace.jsonl"),
        # the per-role blocks' `search_code` figures, summed per group.
        "search_code_scope": search_code_scope_by_group(x_dir / "trace.jsonl"),
        "scope": _scope(events),
        "consumers": _consumers(events),
        # the spaces the run resolved for its searches.
        "run_spaces": _run_spaces(events),
        "blast_radius": {
            "prefetch": _prefetch(events),
            "reach": _reach(events),
            # the seeds the design gate fetched late.
            "late_fetched": _late_fetched(events),
        },
        "conventions": _conventions(events),
        "shape": _shape(events),
        "findings": _standing_findings(events, *_ledger_fan_out(run_dir, x_dir, trial)),
        "budget": _budget(events),
        "shell_time": _shell_time(x_dir),
    }
    _note_waited_for(out["stories"], events)
    _note_story_records(out["stories"], x_dir, out["containers"], out["children"], events)
    sessions = _arm_sessions(run_dir)
    if trial is not None:
        # a trial's block lists the hosted sessions of its own trial (`attempt`).
        sessions = {key: entry for key, entry in sessions.items() if entry.get("attempt") == trial}
    if sessions:
        out["containers"] = {**(out["containers"] or {}), **sessions}
    storage = _storage(x_dir, meta)
    if storage is not None:
        out["storage"] = storage
    if trial is not None:
        out["trial"] = trial
    # where the arm's dollars and seconds went, per role, per stage, and the largest.
    out["profile"] = _profile(run_dir, x_dir, out, events)
    # facts of the run directory's files (`autonomous_agent/harness/run_files_facts.py`).
    run_files_facts.add(out, x_dir, events, _profile_journal(run_dir, trial)[0])
    out["not_applicable"] = _not_applicable(x_dir, out, toolchain)
    return out


def _not_applicable(x_dir: Path, x: Mapping[str, Any], toolchain: str) -> dict[str, str]:
    """`x.not_applicable`: `{field: reason}` for a field of `x` that is null
    because the run has no such record by construction - never because a record is missing. A reader
    of a null then knows which of the two it is; `{}` when nothing is."""
    notes: dict[str, str] = {}
    if x.get("containers") is None and not (x_dir / "agents").is_dir():
        notes["containers"] = (
            "roles ran in-process: the run wrote no containers.jsonl, no launches.jsonl and no "
            "agents/ directory"
        )
    if x.get("surefire") is None and toolchain != "maven":
        notes["surefire"] = (
            f"toolchain {toolchain}: the gate runs on copies and writes no surefire report into "
            "the worktree"
        )
    if _dict(x.get("storage")).get("landed"):
        notes["storage.landed[*].seconds"] = (
            "the dispatcher's efs/landed event records the patch and its files, not a duration"
        )
    # a local-first run's surefire record says why it read no span.
    surefire = x.get("surefire")
    if (
        isinstance(surefire, dict)
        and surefire.get("reason")
        and surefire.get("pre_gate") is None
        and surefire.get("gate") is None
    ):
        notes["surefire"] = str(surefire["reason"])
    untimed = [
        str(story.get("id"))
        for story in x.get("stories") or ()
        if isinstance(story, dict) and "wall_s" in story and story["wall_s"] is None
    ]
    if untimed:
        notes["stories[*].wall_s"] = (
            "no child session record and no timed trace event of the story's role: "
            + ", ".join(untimed)
        )
    if toolchain == "node":
        notes[BASELINE_COUNTS_FIELD] = BASELINE_COUNTS_REASON
    return notes


#: The one field the dump cannot fill when the gate row holds no `baselines`: the Node gate takes a
#: baseline per touched repository and its progress lines are then the only place each count is
#: written. The note is dropped on a run whose gate row carries `baselines`
#: (`_without_filled_baseline_note`).
BASELINE_COUNTS_FIELD = "arms[*].gate.baseline_tests_by_repository"
BASELINE_COUNTS_REASON = (
    "the gate prints each repository's baseline count to harness.log only: no journal row and no "
    "activity-log event carries it (the row's `gate.baseline_failures` is the total of failures)"
)


def _without_filled_baseline_note(notes: dict[str, str], arms: Any) -> dict[str, str]:
    """`notes` without `BASELINE_COUNTS_FIELD` when an arm's gate row holds the record
    (`gate.baseline_tests_by_repository` is filled, so the field is not "not applicable");
    unchanged for a run whose rows hold no such record."""
    filled = any(
        isinstance(_dict(_dict(arm).get("gate")).get("baseline_tests_by_repository"), dict)
        for arm in (arms.values() if isinstance(arms, dict) else ())
    )
    if not filled:
        return notes
    return {field: reason for field, reason in notes.items() if field != BASELINE_COUNTS_FIELD}


def _tasks_by_story(x_dir: Path) -> dict[str, Json]:
    """`{story: {"done", "total"}}` from `tasks.json` (a task counts for each of its `story_ids`);
    `{}` without the file."""
    document = _read_json(x_dir / "tasks.json")
    tasks = document.get("tasks") if isinstance(document, dict) else None
    out: dict[str, Json] = {}
    for task in tasks if isinstance(tasks, list) else ():
        if not isinstance(task, dict):
            continue
        for story in task.get("story_ids") or ():
            entry = out.setdefault(str(story), {"done": 0, "total": 0})
            entry["total"] += 1
            entry["done"] += 1 if task.get("done") is True else 0
    return out


#: The keys of a child's `verification` a story row carries.
_STORY_VERIFICATION_KEYS = ("built", "tests_run", "tests_failed")


def _note_story_records(
    stories: list[Json] | None,
    x_dir: Path,
    containers: Json | None,
    children: Json | None,
    events: Sequence[Json] | None,
) -> None:
    """Each story's `wall_s` / `wall_source`, `tasks` and `verification` - the
    FLOW's *Arm X — children* columns, joined from the records that hold them:

    * `wall_s` - the summed `elapsed_s` of the story's child sessions (`containers`, every attempt),
      else of the `model`/`call` and `tool`/`result` events of its role `developer[<id>]` (`trace`:
      one role's calls run one after another, so their sum is its session's working time); `None`
      when neither record times it (`not_applicable` then names the stories);
    * `tasks` - `{"done", "total"}` from `tasks.json`, `None` without it;
    * `verification` - `built` / `tests_run` / `tests_failed` of the story's last attempt in
      `children`, `None` when no child reported one.
    """
    if not stories:
        return
    tasks = _tasks_by_story(x_dir)
    for story in stories:
        story_id = str(story.get("id"))
        sessions = [
            c.get("elapsed_s")
            for c in (containers or {}).values()
            if isinstance(c, dict) and c.get("kind") == "child" and c.get("story") == story_id
        ]
        timed = [s for s in sessions if isinstance(s, (int, float)) and not isinstance(s, bool)]
        source: str | None = "containers" if timed else None
        if not timed:
            role = f"developer[{story_id}]"
            timed = [
                e["elapsed_s"]
                for e in events or ()
                if e.get("role") == role
                and (_is(e, "model", "call") or _is(e, "tool", "result"))
                and isinstance(e.get("elapsed_s"), (int, float))
                and not isinstance(e.get("elapsed_s"), bool)
            ]
            source = "trace" if timed else None
        story["wall_s"] = round(sum(timed), 1) if timed else None
        story["wall_source"] = source
        story["tasks"] = tasks.get(story_id)
        attempts = sorted(
            (
                c
                for c in (children or {}).values()
                if isinstance(c, dict) and c.get("story") == story_id
            ),
            key=lambda c: c.get("attempt") or 0,
        )
        verification = attempts[-1].get("verification") if attempts else None
        story["verification"] = (
            {key: verification.get(key) for key in _STORY_VERIFICATION_KEYS}
            if isinstance(verification, dict)
            else None
        )


def _arm_sessions(run_dir: Path) -> Json:
    """The agent arms' sessions as `x.containers` entries: one per
    `launch-<arm>-<trial>/arm-exit.json` - the AgentCore arm runtime's record - keyed by its
    `launch_id`, `kind: "arm"`, with the session id and runtime ARN of the activity log's
    `launch.<arm>` mark. `{}` on a docker run, which writes no such file."""
    marks: dict[str, Json] = {}
    for event in _activity(run_dir):
        step = event.get("step")
        if isinstance(step, str) and step.startswith("launch.") and event.get("phase") == "mark":
            marks[step[len("launch.") :]] = _dict(event.get("data"))
    out: Json = {}
    try:
        paths = sorted(run_dir.glob("launch-*-*/arm-exit.json"))
    except OSError:
        return out
    for path in paths:
        record = _read_json(path)
        if not isinstance(record, dict):
            continue
        arm = str(record.get("arm"))
        started, finished = record.get("started_at"), record.get("finished_at")
        elapsed = (
            round(float(finished) - float(started), 1)
            if isinstance(started, (int, float)) and isinstance(finished, (int, float))
            else None
        )
        mark = marks.get(arm, {})
        out[str(record.get("launch_id") or path.parent.name)] = {
            "name": record.get("launch_id"),
            "label": f"arm {arm}",
            "kind": "arm",
            "role": None,
            "story": None,
            "job": None,
            "attempt": record.get("trial"),
            "image": None,
            "launched": iso(started) if isinstance(started, (int, float)) else None,
            "launched_epoch": started,
            "exited": iso(finished) if isinstance(finished, (int, float)) else None,
            "exited_epoch": finished,
            "elapsed_s": elapsed,
            "exit_code": record.get("returncode"),
            "stderr_tail": (
                _head(record["stderr_tail"], 200)
                if isinstance(record.get("stderr_tail"), str) and record["stderr_tail"]
                else None
            ),
            "session_id": mark.get("session_id"),
            "runtime_arn": mark.get("runtime_arn"),
            "source": f"{path.parent.name}/{path.name}",
        }
    return out


# --- scope resolution --------------------------------------------------------------------------------


def _finding_kinds(findings: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for f in findings if isinstance(findings, list) else []:
        if isinstance(f, Mapping) and isinstance(f.get("kind"), str):
            counts[f["kind"]] += 1
    return dict(counts)


def _scope(events: Sequence[Json] | None) -> Json | None:
    """The two gates' `scope` events folded into one block: the Business layer's `terms` and `counts`
    (`req_gate`), the design's `surfaces` and `in_scope` (`design_gate`), every finding of both with the
    kinds counted. `None` on a run without a `scope` event."""
    if not events:
        return None
    req = next((e for e in events if _is(e, "req_gate", "scope")), None)
    design = next((e for e in events if _is(e, "design_gate", "scope")), None)
    if req is None and design is None:
        return None
    findings = [
        f
        for e in (req, design)
        if e is not None
        for f in (e.get("findings") or [])
        if isinstance(f, Mapping)
    ]
    # the Business run's one re-ask,
    # each exclusion's basis, and the Architect's decision on every assumed exclusion. `None` for a run
    # whose `req_gate`/`scope` event carries no `reasked_terms` key.
    featured = req is not None and "reasked_terms" in req
    reask = next((e for e in events if _is(e, "business", "scope_reask")), None)
    assumed = next((e for e in events if _is(e, "design_gate", "assumed_exclusion")), None)
    # the Architect's decisions counted (`reused` to read beside recall), the
    # in-scope surfaces the design only calls, and the sketch's one scope re-ask. `None` without them.
    unwritten = next((e for e in events if _is(e, "design_gate", "unwritten")), None)
    surfaces = [s for s in (unwritten or {}).get("surfaces") or [] if isinstance(s, Mapping)]
    decisions = (design or {}).get("decisions")
    reasks = [e for e in events if _is(e, "architect_design", "scope_reask")]
    design_reask = next((e for e in reasks if e.get("round", 1) == 1), None)
    # the one refusal of the re-ask's answer (`round: 2`) and the surfaces the
    # design leaves neither written nor decided (`open` on the `unwritten` event). `None` without them.
    refusal = next((e for e in reasks if e.get("round") == 2), None)
    open_ = (unwritten or {}).get("open")
    # the one extra ask (`kind: evidence`) and the surfaces it left open.
    evidence = next((e for e in reversed(reasks) if e.get("kind") == "evidence"), None)
    left_out = next((e for e in reversed(events) if _is(e, "design_gate", "left_out")), None)
    counted = isinstance((left_out or {}).get("counts"), Mapping) and "scope_open" in (
        (left_out or {}).get("counts") or {}
    )
    return {
        "decisions": decisions if isinstance(decisions, Mapping) else None,
        "reused": (
            decisions.get("reused")
            if isinstance(decisions, Mapping)
            else (
                sum(1 for s in surfaces if s.get("stated") == "reused")
                if unwritten is not None
                else None
            )
        ),
        "unwritten": surfaces if unwritten is not None else None,
        "design_reask": _reask_facts(design_reask),
        "design_refusal": _reask_facts(refusal),
        "design_evidence": (
            _evidence_facts(evidence)
            if evidence is not None
            else (None if counted else {"not_applicable": NO_EVIDENCE_ROUND})
        ),
        "reused_lookup": _reused_lookup_facts(events),
        "reach_reask": _reach_reask_facts(events),
        # the ask after the scope rounds and the terms the rules read
        # (`autonomous_agent/harness/scope_followup_facts.py`; `terms` below is the requirements gate's list).
        "followup": followup_facts(events),
        "scope_terms": terms_facts(events),
        "unwritten_open": open_ if isinstance(open_, list) else None,
        "evidence_open": (
            _event_field(unwritten, "evidence_open", NO_EVIDENCE_ROUND)
            if unwritten is not None
            else None
        ),
        "terms": (req or {}).get("terms"),
        "counts": (req or {}).get("counts"),
        "surfaces": (design or {}).get("surfaces"),
        "in_scope": (design or {}).get("in_scope"),
        "findings": findings,
        "finding_kinds": _finding_kinds(findings),
        "reasked_terms": (req or {}).get("reasked_terms") if featured else None,
        "basis": (req or {}).get("basis") if featured else None,
        "reask": (
            {"reasked": reask.get("reasked"), "unresolved": reask.get("unresolved")}
            if reask is not None
            else None
        ),
        "assumed_exclusions": (
            list((assumed or {}).get("decisions") or []) if featured or assumed else None
        ),
    }


NO_REASK_ROUND = "recorded before AA-640: the event names no round (there was one)"
NO_REASK_OUTCOME = "recorded before AA-657: the event does not say what the call took"


def _reask_facts(event: Json | None) -> Json | None:
    """One `architect_design`/`scope_reask` event as the dump keeps it: the counts, `taken`,
    its `round` and what the call took - `retried`, `reasoning_dropped`,
    `retry_error` when the repeated call failed - each `not_applicable` with its reason on
    an event without it. None without the event."""
    if event is None:
        return None
    facts: Json = {
        "issues": len(event.get("issues") or []),
        "taken": event.get("taken"),
        "left": len(event.get("left") or []),
        "round": _event_field(event, "round", NO_REASK_ROUND),
        "retried": _event_field(event, "retried", NO_REASK_OUTCOME),
        "reasoning_dropped": _event_field(event, "reasoning_dropped", NO_REASK_OUTCOME),
    }
    if "retry_error" in event:
        facts["retry_error"] = _head(event["retry_error"], 200)
    # how the round's issues ended - `by_story`, `by_decision`, `left`; the
    # key is absent on an event without the split.
    if isinstance(event.get("resolved"), Mapping):
        facts["resolved"] = dict(event["resolved"])
    # the story ids of the sketch the ask was put to that the answer no
    # longer has, and the surfaces no story of the answer writes any more.
    facts["dropped_stories"] = _event_field(event, "dropped_stories", NO_DROPPED_STORIES)
    if "dropped_writes" in event:
        facts["dropped_writes"] = event["dropped_writes"]
    # the stories the answer merged into others (`{id, into}`), and the
    # sketch the ask was put to (`stories` with their surfaces, `decisions`), as the event cut it.
    facts["merged_stories"] = _event_field(event, "merged_stories", NO_MERGED_STORIES)
    facts["before"] = _event_field(event, "before", NO_SKETCH_BEFORE)
    # what the answer changed (`changed`, `beside_entries`), the behaviour
    # a merge lost, where the round's sketches are kept and - the evidence round - `unchecked`.
    facts.update(round_extras(event))
    return facts


NO_DROPPED_STORIES = "recorded before AA-860: the answer's stories were not compared"
NO_MERGED_STORIES = "recorded before AA-874: a merged story was listed as dropped"
NO_SKETCH_BEFORE = "recorded before AA-874: the sketch the ask was put to was not recorded"
NO_NOT_ASKED = "recorded before AA-873: a surface past the ask's bound was judged, not listed"


NO_EVIDENCE_ROUND = "recorded before AA-852: a decision-only scope round was not asked again"
NO_NOT_NEEDED = "recorded before AA-859: `not needed` was not an accepted answer"


def _evidence_facts(event: Json) -> Json:
    """The Architect's one extra scope ask as the dump keeps it: `_reask_facts` of the
    event, the surfaces it left `open` and, per surface, what was answered - `story`, `component`,
    `not_needed` (with a reason; only for a citation outside its
    surface) or `none` - the surfaces answered `not_needed`, and the ones the ask's bound cut (`not_asked`: each with the
    kind it would have had). `resolved` carries `not_needed` and `not_asked` counts."""
    facts = _reask_facts(event) or {}
    open_ = event.get("open")
    facts["open"] = [str(s) for s in open_] if isinstance(open_, list) else []
    facts["answers"] = [
        {"surface": a.get("surface"), "answered": a.get("answered")}
        for a in event.get("answers") or []
        if isinstance(a, Mapping)
    ]
    facts["not_needed"] = _event_field(event, "not_needed", NO_NOT_NEEDED)
    facts["not_asked"] = _event_field(event, "not_asked", NO_NOT_ASKED)
    # per issue its kind and verdict, and the verdicts counted.
    facts.update(issue_facts(event))
    if "error" in event:
        facts["error"] = _head(event["error"], 200)
    return facts


NO_REUSED_LOOKUP = (
    "the trace holds no reused_lookup event: recorded before AA-853, or no `reused` decision "
    "left an in-scope surface unwritten"
)


def _reused_lookup_facts(events: Sequence[Json]) -> Json:
    """The store lookup of the design's `reused` scope decisions, from the last
    `reused_lookup` event (the Architect's sketch or the design gate): whether the store could be
    asked, the calls and their seconds, the checks counted by verdict and the surfaces whose
    decision the lookup did not bear out (`asked_again`)."""
    event = next((e for e in reversed(events) if e.get("phase") == "reused_lookup"), None)
    if event is None:
        return {"not_applicable": NO_REUSED_LOOKUP}
    checks = [c for c in event.get("checks") or [] if isinstance(c, Mapping)]
    verdicts = Counter(str(c.get("verdict")) for c in checks)
    return {
        "by": event.get("node"),
        "lookup": event.get("lookup"),
        "calls": event.get("calls"),
        "lookup_s": event.get("lookup_s"),
        "checks": len(checks),
        "verdicts": dict(sorted(verdicts.items())),
        "asked_again": [
            c.get("surface")
            for c in checks
            if c.get("verdict") not in ("supported", "not_looked_up")
        ],
    }


NO_RUN_SPACES = (
    "the trace holds no run_spaces/resolved event: recorded before AA-658, or the run resolved "
    "no spaces"
)


def _run_spaces(events: Sequence[Json] | None) -> Json | None:
    """`x.run_spaces`: the `run_spaces`/`resolved` event - how many names the
    corpus holds, how many space ids the run's searches are scoped to, how many names matched no
    space. `not_applicable` with the reason on a trace without the event; None without a trace."""
    if events is None:
        return None
    event = next((e for e in events if _is(e, "run_spaces", "resolved")), None)
    if event is None:
        return {"not_applicable": NO_RUN_SPACES}
    return {key: event.get(key) for key in ("corpus", "space_ids", "spaces_unmatched")}


def _consumers(events: Sequence[Json] | None) -> Json | None:
    """The design gate's `blast_radius`/`consumers` event: the counts, the consumer surfaces, the page,
    `skipped`, the findings with their kinds counted. `None` without the event."""
    if not events:
        return None
    event = next((e for e in events if _is(e, "blast_radius", "consumers")), None)
    if event is None:
        return None
    findings = [f for f in (event.get("findings") or []) if isinstance(f, Mapping)]
    return {
        "identifiers": event.get("identifiers"),
        "looked_up": event.get("looked_up"),
        "truncated": event.get("truncated"),
        # the design ceiling's cut, the names the design introduces, the distinct
        # search calls and the lookup's seconds; `None` on a run without them.
        "truncated_design": event.get("truncated_design"),
        "introduced": event.get("introduced"),
        "calls": event.get("calls"),
        "design_cap": event.get("design_cap"),
        "lookup_s": event.get("lookup_s"),
        "consumers": event.get("consumers"),
        "inside_hits": event.get("inside_hits"),
        "outside_corpus": event.get("consumers_outside_corpus"),
        # how many of the run's spaces the lookups named, the corpus names no
        # space carries, and whether the calls were filtered; `None` on a run without them.
        "space_ids": event.get("space_ids"),
        "spaces_unmatched": event.get("spaces_unmatched"),
        "space_filtered": event.get("space_filtered"),
        "emits_not_identifiers": event.get("emits_not_identifiers"),
        "errors": event.get("errors"),
        "page": event.get("page"),
        "skipped": event.get("skipped"),
        "findings": findings,
        "finding_kinds": _finding_kinds(findings),
    }


# --- pre-fetched blast radius and the reach check ---------------------------


def _prefetch(events: Sequence[Json] | None) -> Json | None:
    """The requirements gate's `blast_radius_prefetch` record: the `done` summary plus the per-page
    states counted. `None` on a run without a `done` event."""
    if not events:
        return None
    done = next((e for e in events if _is(e, "blast_radius_prefetch", "done")), None)
    if done is None:
        return None
    states: Counter[str] = Counter(
        str(e.get("state") or e.get("phase"))
        for e in events
        if e.get("node") == "blast_radius_prefetch" and e.get("phase") != "done"
    )
    return {
        "seeds": done.get("seeds"),
        "pages": done.get("pages"),
        "affected": done.get("affected"),
        "unresolved": done.get("unresolved"),
        "truncated_seeds": done.get("truncated_seeds"),
        "errors": done.get("errors"),
        "skipped": done.get("skipped"),
        "repositories_error": done.get("repositories_error"),
        "page_states": dict(states),
        "findings": [f for f in (done.get("findings") or []) if isinstance(f, Mapping)],
        "finding_kinds": _finding_kinds(done.get("findings")),
    }


def _reach(events: Sequence[Json] | None) -> Json | None:
    """Both gates' `blast_radius`/`reach` events keyed by role: the counts, the unaddressed services,
    the changed components outside every page, the findings. `None` without any. The
    counts carry `dismissed_by_design` (the dismissals a later gate took over from the
    design's record - `None` on an event without the field) and the block lists them."""
    if not events:
        return None
    out: Json = {}
    for e in events:
        if not _is(e, "blast_radius", "reach"):
            continue
        role = _role(e)
        lists: dict[str, list[Any]] = {}
        for key in ("covered", "dismissed", "unaddressed"):
            value = e.get(key)
            lists[key] = list(value) if isinstance(value, list) else []
        out[role] = {
            "counts": {
                "affected": e.get("affected"),
                "covered": len(lists["covered"]),
                "dismissed": len(lists["dismissed"]),
                "unaddressed": len(lists["unaddressed"]),
                "dismissed_by_design": (
                    len(e["dismissed_by_design"])
                    if isinstance(e.get("dismissed_by_design"), list)
                    else None
                ),
            },
            "dismissed_by_design": _event_field(e, "dismissed_by_design", NO_DISMISSED_BY_DESIGN),
            "covered": [str(r.get("service")) for r in lists["covered"] if isinstance(r, Mapping)],
            "dismissed": [
                str(r.get("service")) for r in lists["dismissed"] if isinstance(r, Mapping)
            ],
            "unaddressed": [
                str(r.get("service")) for r in lists["unaddressed"] if isinstance(r, Mapping)
            ],
            "changed_outside_pages": e.get("changed_outside_pages") or [],
            # the seeds fetched late that this record read.
            "late_fetched": _event_field(e, "late_fetched", NO_LATE_FETCH),
            "findings": [f for f in (e.get("findings") or []) if isinstance(f, Mapping)],
            "finding_kinds": _finding_kinds(e.get("findings")),
        }
    return out or None


NO_DISMISSED_BY_DESIGN = (
    "recorded before AA-695 (11/11/2026): the reach event carries no dismissed_by_design"
)
NO_LATE_FETCH = (
    "recorded before AA-680: no blast_radius/late_fetch event and no reach event carrying "
    "late_fetched"
)


def _late_fetched(events: Sequence[Json] | None) -> Json:
    """`x.blast_radius.late_fetched`: the design gate's
    `blast_radius`/`late_fetch` event - the `seeds` it fetched late, their `pages`, the `affected`
    services they added, the `errors`. A run whose reach events carry `late_fetched` and that
    fetched none reads empty; one whose reach events carry no such key reads `not_applicable`."""
    selected = events or ()
    event = next((e for e in selected if _is(e, "blast_radius", "late_fetch")), None)
    if event is not None:
        seeds = event.get("late_fetched")
        affected = event.get("affected")
        return {
            "seeds": list(seeds) if isinstance(seeds, list) else [],
            "pages": event.get("pages"),
            "affected": list(affected) if isinstance(affected, list) else [],
            "errors": event.get("errors"),
        }
    if any(_is(e, "blast_radius", "reach") and "late_fetched" in e for e in selected):
        return {"seeds": [], "pages": 0, "affected": [], "errors": 0}
    return {"not_applicable": NO_LATE_FETCH}


# --- the activity log -----------------------------------------------------------------------


def _activity(run_dir: Path) -> list[Json]:
    """The events of `harness-activity.jsonl` through `autonomous_agent.harness.activity_log` as
    plain dicts; `[]` when the module is absent or the file unreadable."""
    try:
        from autonomous_agent.harness.activity_log import read_events
    except ImportError:
        return []
    try:
        events = read_events(run_dir)
    except Exception:  # noqa: BLE001 - a facts dump never fails on its optional source
        return []
    out: list[Json] = []
    for event in events:
        if dataclasses.is_dataclass(event) and not isinstance(event, type):
            out.append(dataclasses.asdict(event))
        elif isinstance(event, Mapping):
            out.append(dict(event))
        else:
            out.append(dict(vars(event)))
    return out


# --- the stage table's preflight row --------------------------------------------------


def preflight_stage(run_dir: Path, x_dir: Path) -> Json | None:
    """The test preflight as the generated stage table shows it: the
    `x.profile.stages.test_preflight` figures (`wall_s`, `source`, `overlapped`) with
    `critical_path` (`x.profile.critical_path`: `slack_s`, `on_critical_path`, `source`, or its
    `not_applicable`) and the stage's `start_epoch` / `end_epoch` - the first launch and the last
    exit of its sessions, else `prompt.md`'s mtime and that plus the `done` event's `elapsed_s`.
    Built by the functions the dump's profile uses, from the trace, the session record and the
    artifacts' mtimes alone, so the table and the dump agree on whether the stage exists: `None`
    where the dump's stage is `not_applicable`. Never raises."""
    try:
        read = _events(x_dir)
        events = read[0] if read is not None else []
        x: Json = {"artifacts": _artifacts(x_dir)}
        containers = {**(_containers(x_dir) or {}), **_arm_sessions(run_dir)}
        sessions: dict[str, list[Mapping[str, Any]]] = {}
        for entry in containers.values():
            group = _session_group(entry)[0] if isinstance(entry, dict) else None
            if group is not None:
                sessions.setdefault(group, []).append(entry)
        critical = _critical_path(x, events, sessions)
        stage = _profile_stages(x, events, sessions, None, critical)["test_preflight"]
        if "wall_s" not in stage:
            return None
        own = sessions.get("test_preflight", ())
        starts = [t for t in (_number(s.get("launched_epoch")) for s in own) if t]
        ends = [t for t in (_number(s.get("exited_epoch")) for s in own) if t]
        if sessions:
            start, end = (min(starts) if starts else None), (max(ends) if ends else None)
        else:
            start = _number(_get(x["artifacts"], "prompt.md", "mtime_epoch"))
            end = start + stage["wall_s"] if start is not None else None
        return {
            "wall_s": stage["wall_s"],
            "source": stage["source"],
            "overlapped": bool(stage.get("overlapped")),
            "critical_path": dict(critical),
            "start_epoch": start,
            "end_epoch": end,
        }
    except Exception:  # noqa: BLE001 - a row of a document, never the document
        return None


# --- assembly -------------------------------------------------------------------------------


def _refused_at_zero(arm: Json | None) -> bool:
    """No row for the arm, or a row that is not ok and cost nothing (`bedrock_cost_usd` 0/None) —
    the arm never ran in this record, so a paired run's attempt stands in for it."""
    if arm is None:
        return True
    return arm.get("status") != "ok" and arm.get("bedrock_cost_usd") in (0, None)


def collect(run_dir: Path | str, *, pair_with: Path | str | None = None) -> Json:
    """Every fact the FLOW needs from one run directory. Never raises on a missing file.

    With `pair_with` the arms are merged from two runs of one pair: each arm comes from the
    run whose record has it — the secondary's when the primary has no row for it or a refusal at $0,
    else the primary's — with its diff, stream and exploration from that same run, and the `x` block
    follows arm X. `run`, `meta` and `activity` stay the primary's. `pair` names both directories,
    the arms taken from the secondary and each arm's `sources` (`primary` / `secondary`)."""
    facts = _collect_one(Path(run_dir))
    if pair_with is None:
        return facts
    other = _collect_one(Path(pair_with))
    arms: dict[str, Json] = dict(facts.get("arms") or {})
    secondary_arms: dict[str, Json] = other.get("arms") or {}
    taken: list[str] = []
    for arm in sorted(secondary_arms):
        if _refused_at_zero(arms.get(arm)) and not _refused_at_zero(secondary_arms[arm]):
            arms[arm] = secondary_arms[arm]
            taken.append(arm)
    if "x" in taken:
        facts["x"] = other.get("x")
    facts["arms"] = {arm: arms[arm] for arm in sorted(arms)} or None
    # an arm's per-trial blocks come from the run its row came from.
    per_trial: dict[str, Json] = dict(facts.get("trials") or {})
    for arm in taken:
        per_trial.pop(arm, None)
        if arm in (other.get("trials") or {}):
            per_trial[arm] = other["trials"][arm]
    if per_trial:
        facts["trials"] = {arm: per_trial[arm] for arm in sorted(per_trial)}
    else:
        facts.pop("trials", None)
    facts["pair"] = {
        "primary": str(Path(run_dir)),
        "secondary": str(Path(pair_with)),
        "arms_from_secondary": taken,
        "sources": {arm: "secondary" if arm in taken else "primary" for arm in sorted(arms)},
    }
    return facts


def _collect_one(root: Path) -> Json:
    """`collect` over one run directory."""
    numbers = run_record.trial_numbers(root)
    if any(len(found) > 1 for found in numbers.values()):
        return _collect_trials(root, numbers)
    meta = _meta(root)
    arms = _arms(root)
    task = meta.get("task") if meta else None
    if task is None and arms:
        task = next((a.get("task_id") for a in arms.values() if a.get("task_id")), None)
    x_dir = _x_dir(root, task)
    toolchain = str((meta or {}).get("toolchain") or "maven")
    if task is None and x_dir is not None and x_dir.name.endswith("-x-1"):
        task = x_dir.name[: -len("-x-1")]
    # arm X has no stream; its exploration row is its whole trace's.
    arm_x = (arms or {}).get("x")
    if arm_x is not None and arm_x.get("exploration") is None and x_dir is not None:
        arm_x["exploration"] = exploration_of_whole_trace(x_dir / "trace.jsonl")
    x = _x(root, x_dir, toolchain, meta) if x_dir is not None else None
    if x is not None and isinstance(x.get("not_applicable"), dict):
        x["not_applicable"] = _without_filled_baseline_note(x["not_applicable"], arms)
    return {
        "run": {
            "id": root.name,
            "path": str(root),
            "task": task,
            "x_dir": (
                x_dir.relative_to(root).as_posix()
                if x_dir is not None and x_dir.is_relative_to(root)
                else (str(x_dir) if x_dir is not None else None)
            ),
            "collected_at": datetime.now(UTC).isoformat(),
            # the two counts only the harness log holds.
            "harness_log": harness_log_counts(root),
        },
        "meta": meta,
        "arms": arms,
        "x": x,
        "activity": _activity(root),
    }


def _last_trials(root: Path, numbers: Mapping[str, Sequence[int]]) -> dict[str, int]:
    """The trial each single-trial key of a run with several trials is read from: per
    arm the trial of its last journal row - the one the
    report's last line of an arm is - else, for an arm no row was journalled for, the highest
    trial the directory holds."""
    last = {arm: max(found) for arm, found in numbers.items() if found}
    journalled: dict[str, int] = {}
    read = _read_jsonl(root / "trials.jsonl")
    for row in read[0] if read is not None else []:
        arm, trial = row.get("arm"), row.get("trial")
        if isinstance(arm, str) and isinstance(trial, int) and not isinstance(trial, bool):
            journalled[arm] = trial
    return {**last, **journalled}


def _collect_trials(root: Path, numbers: Mapping[str, Sequence[int]]) -> Json:
    """`collect` over a run directory that holds several trials of an arm.

    `trials[arm][str(n)]` is the block `arms[arm]` is on a run of one trial, read from trial n's
    row, diff and stream alone; arm X's also carries `x`, the whole `x` block read from that
    trial's `aa-runs/<task>-x-<n>` (its journal row, its tree). The single-trial keys follow one
    rule, `_last_trials`: `arms[arm]` is the block of the arm's last journalled trial and says
    which (`trial`), `x` is the block of the same trial as `arms.x` (`x.trial`, `run.x_dir`), and
    `run.trials` counts the trials per arm."""
    meta = _meta(root)
    last = _last_trials(root, numbers)
    every = sorted({n for found in numbers.values() for n in found})
    by_trial: dict[int, dict[str, Json]] = {n: _arms(root, n, last) or {} for n in every}
    task = meta.get("task") if meta else None
    if task is None:
        task = next(
            (
                a.get("task_id")
                for arms in by_trial.values()
                for a in arms.values()
                if a.get("task_id")
            ),
            None,
        )
    toolchain = str((meta or {}).get("toolchain") or "maven")
    x_dirs: dict[int, Path] = {}
    for n in numbers.get(PIPELINE_ARM, ()):
        x_dir = _x_dir(root, task, n)
        if x_dir is None:
            continue
        x_dirs[n] = x_dir
        if task is None and x_dir.name.endswith(f"-x-{n}"):
            task = x_dir.name[: -len(f"-x-{n}")]
    trials: dict[str, Json] = {}
    for arm in sorted(numbers):
        blocks: Json = {}
        for n in numbers[arm]:
            block = by_trial[n].get(arm)
            if arm == PIPELINE_ARM:
                block = block if block is not None else {"arm": arm, "trial": n}
                x_dir = x_dirs.get(n)
                if x_dir is not None and block.get("exploration") is None:
                    block["exploration"] = exploration_of_whole_trace(x_dir / "trace.jsonl")
                x = _x(root, x_dir, toolchain, meta, n) if x_dir is not None else None
                if x is not None and isinstance(x.get("not_applicable"), dict):
                    x["not_applicable"] = _without_filled_baseline_note(
                        x["not_applicable"], by_trial[n]
                    )
                block = {**block, PIPELINE_ARM: x}
            if block is not None:
                blocks[str(n)] = block
        if blocks:
            trials[arm] = blocks
    arms: dict[str, Json] = {}
    for arm in sorted(trials):
        block = trials[arm].get(str(last[arm]))
        if block is not None and (
            arm != PIPELINE_ARM or last[arm] in by_trial and arm in by_trial[last[arm]]
        ):
            arms[arm] = {key: value for key, value in block.items() if key != PIPELINE_ARM}
    picked = last.get(PIPELINE_ARM)
    x_dir = x_dirs.get(picked) if picked is not None else None
    return {
        "run": {
            "id": root.name,
            "path": str(root),
            "task": task,
            "x_dir": (
                x_dir.relative_to(root).as_posix()
                if x_dir is not None and x_dir.is_relative_to(root)
                else (str(x_dir) if x_dir is not None else None)
            ),
            "collected_at": datetime.now(UTC).isoformat(),
            "harness_log": harness_log_counts(root),
            "trials": {arm: len(found) for arm, found in numbers.items()},
        },
        "meta": meta,
        "arms": arms or None,
        "x": _dict(_get(trials, PIPELINE_ARM, str(picked))).get(PIPELINE_ARM) if x_dir else None,
        "activity": _activity(root),
        "trials": trials,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.harness.flow_facts",
        description="Print one JSON document of facts about a recorded benchmark run.",
    )
    parser.add_argument("run_dir", help="the run directory (<runs directory>/<run-id>)")
    parser.add_argument(
        "--pair-with",
        metavar="OTHER_RUN_DIR",
        default=None,
        help="the other run of a pair split across two records: an arm the run lacks or refused at $0 "
        "is read from it (AA-552)",
    )
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    pair_with = Path(args.pair_with) if args.pair_with is not None else None
    for directory in (run_dir, pair_with):
        if directory is not None and not directory.is_dir():
            print(f"flow_facts: {directory} is not a directory", file=sys.stderr)
            return 2
    try:
        print(json.dumps(collect(run_dir, pair_with=pair_with), indent=1, default=str))
        sys.stdout.flush()
    except BrokenPipeError:
        # `… | head -c 300` closes the pipe early: hand stdout to /dev/null so the interpreter's
        # final flush does not print a traceback, and exit clean.
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
    return 0


# --- shared conventions ------------------------------------------------------------------------------


def _conventions(events: Sequence[Json] | None) -> Json | None:
    """The design gate's `conventions` event with the task gate's folded in under `plan`, the finding
    kinds counted, and the FLOW's Architect row. `None` without the design gate's event; `plan`,
    `unplanned` and `unused` `None` without the task gate's."""
    if not events:
        return None
    design = next((e for e in events if _is(e, "design_gate", "conventions")), None)
    if design is None:
        return None
    plan = next((e for e in events if _is(e, "task_gate", "conventions")), None)
    findings = [f for f in (design.get("findings") or []) if isinstance(f, Mapping)]
    kinds = _finding_kinds(findings)
    plan_record: Json | None = None
    unplanned: int | None = None
    unused: int | None = None
    if plan is not None and "skipped" not in plan:
        plan_findings = [f for f in (plan.get("findings") or []) if isinstance(f, Mapping)]
        plan_kinds = _finding_kinds(plan_findings)
        plan_record = {
            "stories": plan.get("stories"),
            "findings": plan_findings,
            "finding_kinds": plan_kinds,
        }
        unplanned = plan_kinds.get("convention_unplanned", 0)
        unused = plan_kinds.get("convention_unused", 0)
    conflicts = kinds.get("convention_conflict", 0)
    row = (
        f"shared conventions: {design.get('conventions')} · owners {design.get('owners')} · "
        f"conflicts {conflicts} · unplanned {'n/a' if unplanned is None else unplanned}"
    )
    return {
        "conventions": design.get("conventions"),
        "owners": design.get("owners"),
        "consumers": design.get("consumers"),
        "findings": findings,
        "finding_kinds": kinds,
        "conflicts": conflicts,
        "plan": plan_record,
        "unplanned": unplanned,
        "unused": unused,
        "row": row,
    }


# --- design and fan-out time budget ------------------------------------------------------------------

#: The projection of an Architect `shape` round the dump keeps.
_SHAPE_ROUND_KEYS: tuple[str, ...] = (
    "round",
    "depth",
    "p0_count",
    "p0_files",
    "findings",
    "taken",
    "error",
)
#: The projection of a `budget`/`phase` event (`autonomous_agent.budget.RunBudget.extend_to`).
_BUDGET_KEYS: tuple[str, ...] = ("elapsed", "remaining", "extended_to", "ceiling", "reason")


def _shape(events: Sequence[Json] | None) -> Json | None:
    """`x.shape`: the design gate's `shape` event (the final design) with the Architect's sketch rounds
    under `rounds` and the task gate's `task_findings`, plus `row`, the FLOW's Architect sub-table line
    (`shape: depth n · p0 n · findings n · re-asked yes|no`). Without the design gate's event (a run that
    stopped before it) the last measured round stands in. `None` without any `shape` event."""
    if not events:
        return None
    gate = next((e for e in events if _is(e, "design_gate", "shape")), None)
    rounds = [
        {key: e.get(key) for key in _SHAPE_ROUND_KEYS if key in e}
        for e in events
        if _is(e, "architect_design", "shape")
    ]
    plan = next((e for e in events if _is(e, "task_gate", "shape")), None)
    if gate is None and not rounds and plan is None:
        return None
    source: Mapping[str, Any] = gate or next((r for r in reversed(rounds) if "depth" in r), {})
    findings = source.get("findings")
    findings = list(findings) if isinstance(findings, list) else []
    reasked = bool(gate.get("reasked")) if gate is not None else len(rounds) > 1
    task_findings = plan.get("task_findings") if plan is not None else None
    row = (
        f"shape: depth {source.get('depth', 'n/a')} · p0 {source.get('p0_count', 'n/a')} · "
        f"findings {len(findings)} · re-asked {'yes' if reasked else 'no'}"
    )
    return {
        "depth": source.get("depth"),
        "p0_count": source.get("p0_count"),
        "p0_files": source.get("p0_files"),
        "findings": findings,
        "reasked": reasked,
        "task_findings": list(task_findings) if isinstance(task_findings, list) else None,
        "rounds": rounds,
        "row": row,
    }


#: Where the ledger's fan-out record is read from, and why `x.findings.texts` is absent.
LEDGER_FILE = "ledger.json"
TRIALS_FILE = "trials.jsonl"
LEDGER_FAN_OUT = "developer_fan_out"
TEXTS_FROM_TRACE = "trace"
#: a run whose arm row was never journalled (and whose ledger file was not kept) has no
#: uncapped fan-out record at all - the reasons say so.
_NO_RECORD_WHERE = (
    f"neither {LEDGER_FILE}'s {LEDGER_FAN_OUT} in the arm-X run directory nor the arm-X row of "
    f"{TRIALS_FILE} - a run whose arm row was never journalled and whose {LEDGER_FILE} was not "
    "kept has no uncapped fan-out record at all"
)
TEXTS_CUT_NO_RECORD = (
    "the fan-out trace line cut its findings and the run directory holds no ledger fan-out record "
    f"with them: {_NO_RECORD_WHERE}"
)
#: Why a list of `x.findings` (`standing`, `claimed_files`, `claimed_paths`) is the capped one.
LIST_CUT_NO_RECORD = (
    "the fan-out trace line cut this list and the run directory holds no ledger fan-out record "
    f"with it, so it is what the line kept: {_NO_RECORD_WHERE}"
)


#: The lists of the fan-out record its trace line caps.
_CAPPED_LISTS = ("findings", "claimed_files", "claimed_paths")
#: Why `x.findings.standing` is capped although the record completed the last fan-out.
EARLIER_FAN_OUT_CUT = (
    "the trace holds several fan-out events and the line of an earlier one cut its findings: the "
    "ledger's fan-out record is the last fan-out's, so the entries of an earlier event are what "
    "its line kept"
)
#: Why `x.findings.path_match` is not given.
PATH_MATCH_FROM_CAPPED = (
    "the fan-out event carries no path_match in its finding_counts and no shape version (recorded "
    "before AA-765, 11/11/2026: before the count existed, or no claim met a landing path) and its "
    "claimed_files list was cut with no record to complete it: a recount would cover the listed "
    "entries only"
)


def _ledger_fan_out(
    run_dir: Path | None, x_dir: Path, trial: int | None = None
) -> tuple[Json | None, str | None]:
    """The ledger's fan-out record - uncapped, unlike its trace line - and the file it was read
    from: `ledger.json`'s `developer_fan_out` in the arm-X run directory, else
    the arm-X row of the run's `trials.jsonl` (the harness copies the record off the ledger). A
    record is one that holds any of the lists the trace line caps - `findings`, `claimed_files`,
    `claimed_paths` (a record without `findings` still completes the claim lists)
    - and the first such record is read for every list. `(None, None)` when the run
    directory holds neither.
    """

    def usable(record: Any) -> bool:
        return isinstance(record, dict) and any(
            isinstance(record.get(key), list) for key in _CAPPED_LISTS
        )

    own = _dict(_read_json(x_dir / LEDGER_FILE)).get(LEDGER_FAN_OUT)
    if usable(own):
        return own, LEDGER_FILE
    read = _read_jsonl(run_dir / TRIALS_FILE) if run_dir is not None else None
    for row in reversed(read[0]) if read is not None else []:
        if trial is not None and row.get("trial") != trial:
            continue  # the row of one trial of a run with several
        if row.get("arm") == "x" and usable(row.get(LEDGER_FAN_OUT)):
            return row[LEDGER_FAN_OUT], TRIALS_FILE
    return None, None


def _standing_findings(
    events: Sequence[Json] | None, record: Json | None = None, source: str | None = None
) -> Json:
    """`x.findings`: the gate findings left standing, read from the events a run
    already wrote - every gate's `verbosity` count above 0 and `overview_oversize`, `task_gate`/`shape`
    `task_findings` (`p0_tasks`, `story_tasks`), the design gate's `design_checks` findings, the
    fan-out's "claimed by n stories" - as
    `standing` (`{node, kind, text}` in trace order) with `kinds` counted, and the fan-out's ordered
    pairs (`claimed_paths`, `None` on a run without them). Empty on a run without one.

    A path two stories list says whether the stories were ordered:
    `claimed_files` is the fan-out's list (`path`, `stories`, `ordered`, `by`: `depends_on` |
    `fanout` | null), `path_claimed_twice` counts the findings - the claims of stories that ran
    together - and `path_edited_in_order` the claims of ordered stories, which are expected and
    never under `standing`; the event's own counts win over a recount of its capped lists. On a
    fan-out event without `claimed_files` every claim was written as
    a finding: `claimed_files` and `path_edited_in_order` are `None` and `not_applicable` holds the
    reason for each.

    The fan-out event's `finding_counts` are read as `counts` - the true
    length of `findings`, `claimed_files` and `claimed_paths`, `path_claimed_twice`,
    `path_edited_in_order`, `ordered_by` (`by` -> claims) and `unordered_by` (`reason` -> claims) -
    and `kinds.path_claimed_twice` is the event's count, so a fan-out with more findings than the
    trace line's cap reads true whether or not `standing` could be completed (below). `counts_exact` is `True`
    then, and on an event without them whose lists were not cut (recounted here, `claimed_paths` `None`
    when the event has none); `False` on such an event with a cut list, where each length adds the
    cut's own figure, the per-claim counts cover the listed entries only and `not_applicable.counts`
    says so; `counts` and `counts_exact` are `None` without a fan-out event.

    `texts` is every finding text of the fan-out, whole: the trace line's
    own list when it was not cut (`texts_source` `trace`), else the list of `record` - the ledger's
    fan-out record, `_ledger_fan_out` - with `texts_source` the file it came from (`source`); `None`
    with the reason under `not_applicable.texts` when the line was cut and the run directory holds
    no record, and without a fan-out event.

    The three lists the trace line caps are completed from the same
    `record` when the line cut them: the fan-out's entries of `standing` (rebuilt from the record's
    `findings`), `claimed_files` and `claimed_paths`, each with its `standing_source`,
    `claimed_files_source`, `claimed_paths_source` - `trace` for the line's own list (cut or not),
    else `source`; `None` beside a list the event does not carry. A list that was cut and that the
    record does not hold stays what the line kept and is named under `capped` with the reason;
    `capped` is empty otherwise.

    No list keeps the trace line's cut mark - `cut` maps each list named
    under `capped` to the number of entries its line dropped (for `standing` the findings dropped,
    claims or not), `{}` otherwise; `record` is the last fan-out's, so with several fan-out events
    it completes the last one only and an earlier event whose line was cut keeps what the line kept
    (`capped.standing` then says so, `EARLIER_FAN_OUT_CUT`); `path_match` counts the entries of
    `claimed_files` matched to a recorded landing path by the match used (`exact`, `trailing`, and
    `repository`) - the event's `finding_counts.path_match` when it carries one, else
    a recount of the whole list, `None` with the reason under `not_applicable.path_match` when the
    list is absent or capped. An event that carries a shape version (`shape`) and no
    `finding_counts.path_match` reads zero for every match - the record omits the count at zero -
    and only an event without a version is recounted or not applicable."""
    standing: list[Json] = []
    sources: dict[str, str | None] = {
        "standing": TEXTS_FROM_TRACE,
        "claimed_files": None,
        "claimed_paths": None,
    }
    capped: dict[str, str] = {}
    cut: dict[str, int] = {}
    fan_outs = [e for e in events or [] if _is(e, "developer", "fanout")]
    texts: list[str] | None = None
    texts_source: str | None = None
    texts_cut = False
    counts: Any = None
    counts_exact: bool | None = None
    claimed: Any = None
    files: Any = None
    fanned_out = False
    # The event's own counts, when it carries them: its lists are capped on the trace line.
    counted: dict[str, int] = {}
    for e in events or []:
        node, phase = str(e.get("node")), e.get("phase")
        if phase == "verbosity" and isinstance(e.get("findings"), int) and e["findings"] > 0:
            n = e["findings"]
            text = f"{n} {'field over its budget' if n == 1 else 'fields over their budget'}"
            standing.append({"node": node, "kind": "verbosity", "text": text})
        elif phase == "overview_oversize":
            standing.append(
                {"node": node, "kind": "overview_oversize", "text": f"{e.get('chars')} chars"}
            )
        elif _is(e, "task_gate", "shape"):
            for finding in e.get("task_findings") or []:
                kind, _, text = str(finding).partition(": ")
                standing.append({"node": node, "kind": kind, "text": text or str(finding)})
        elif _is(e, "design_gate", "design_checks"):
            for check in e.get("findings") or []:
                if isinstance(check, dict) and check.get("kind"):
                    standing.append(
                        {"node": node, "kind": str(check["kind"]), "text": str(check.get("text"))}
                    )
        elif _is(e, "developer", "fanout"):
            fanned_out = True
            # the record is the last fan-out's - it completes that event only.
            is_last = e is fan_outs[-1]
            record_here = record if is_last else None
            counts, counts_exact = _fan_out_counts(e)
            if isinstance(e.get("claimed_files"), list):
                whole = _whole_list(e, "claimed_files", record_here, source, sources, capped, cut)
                files = [f for f in whole if isinstance(f, dict)]
                for key in ("path_claimed_twice", "path_edited_in_order"):
                    if isinstance(e.get(key), int) and not isinstance(e.get(key), bool):
                        counted[key] = e[key]
            if isinstance(e.get("claimed_paths"), list):
                claimed = _whole_list(e, "claimed_paths", record_here, source, sources, capped, cut)
            listed: list[Any] = e["findings"] if isinstance(e.get("findings"), list) else []
            mark = _CUT_MARK.match(listed[-1]) if listed and isinstance(listed[-1], str) else None
            texts_cut = mark is not None
            if mark is None:
                texts, texts_source = [str(f) for f in listed], TEXTS_FROM_TRACE
            elif record_here is not None and isinstance(record_here.get("findings"), list):
                texts, texts_source = [str(f) for f in record_here["findings"]], source
            else:
                texts, texts_source = None, None
            # the fan-out's standing entries from every text when the line cut them.
            if mark is not None and texts is not None:
                sources["standing"] = source
            elif mark is not None:
                capped["standing"] = LIST_CUT_NO_RECORD if is_last else EARLIER_FAN_OUT_CUT
                cut["standing"] = cut.get("standing", 0) + int(mark[1])
            for finding in texts if texts_cut and texts is not None else listed:
                if isinstance(finding, str) and " is claimed by " in finding:
                    standing.append(
                        {
                            "node": node,
                            "kind": "path_claimed_twice",
                            "text": finding.split(";", 1)[0],
                        }
                    )
    kinds: Counter[str] = Counter(str(f["kind"]) for f in standing)
    # the event's own count of the claims left standing, not a recount of its capped list.
    if "path_claimed_twice" in counted and (
        counted["path_claimed_twice"] or "path_claimed_twice" in kinds
    ):
        kinds["path_claimed_twice"] = counted["path_claimed_twice"]
    notes: dict[str, str] = {}
    if files is None:
        reason = NO_CLAIMED_FILES if fanned_out else NO_FAN_OUT_EVENT
        notes = {"claimed_files": reason, "path_edited_in_order": reason}
    if not fanned_out:
        notes["counts"] = NO_FAN_OUT_EVENT
    elif counts_exact is False:
        notes["counts"] = COUNTS_FROM_CAPPED_LISTS
    if texts is None:
        notes["texts"] = TEXTS_CUT_NO_RECORD if fanned_out and texts_cut else NO_FAN_OUT_EVENT
    # how the claims were matched to a recorded landing path - the record's own counts,
    # else a recount of a whole list.
    path_match: Any = None
    own_match = counts.get("path_match") if isinstance(counts, dict) else None
    if isinstance(own_match, dict):
        path_match = dict(own_match)
    elif isinstance(counts, dict) and _shape_of(fan_outs[-1]) >= 1 and files is not None:
        # a versioned record omits the count at zero - no claim met a landing path.
        path_match = dict.fromkeys(_PATH_MATCHES, 0)
    elif files is None:
        notes["path_match"] = NO_CLAIMED_FILES if fanned_out else NO_FAN_OUT_EVENT
    elif "claimed_files" in capped:
        notes["path_match"] = PATH_MATCH_FROM_CAPPED
    else:
        path_match = dict.fromkeys(_PATH_MATCHES, 0) | Counter(
            str(f["path_match"]) for f in files if isinstance(f.get("path_match"), str)
        )
    return {
        "standing": standing,
        "kinds": {kind: n for kind, n in kinds.items() if n},
        "counts": counts,
        "counts_exact": counts_exact,
        "texts": texts,
        "texts_source": texts_source,
        "standing_source": sources["standing"],
        "claimed_paths": claimed,
        "claimed_paths_source": sources["claimed_paths"],
        "claimed_files": files,
        "claimed_files_source": sources["claimed_files"],
        "capped": capped,
        "cut": cut,
        "path_match": path_match,
        "path_claimed_twice": counted.get("path_claimed_twice", kinds.get("path_claimed_twice", 0)),
        "path_edited_in_order": (
            None
            if files is None
            else counted.get(
                "path_edited_in_order", sum(1 for f in files if f.get("ordered") is True)
            )
        ),
        "not_applicable": notes,
    }


def _shape_of(event: Json) -> int:
    """The shape version of a fan-out event (`dev_pool.RECORD_SHAPE`); 0 when it carries
    none."""
    shape = event.get("shape")
    return shape if isinstance(shape, int) and not isinstance(shape, bool) and shape > 0 else 0


def _whole_list(
    event: Json,
    key: str,
    record: Json | None,
    source: str | None,
    sources: dict[str, str | None],
    capped: dict[str, str],
    cut: dict[str, int],
) -> list[Any]:
    """One list of the fan-out event, whole: the trace line's own when it was not cut,
    else the record's; what the line kept - noted under `capped`, without the line's cut mark and
    with the number it dropped under `cut` (one shape for every list) - when the record
    holds none. `sources[key]` says which."""
    own: list[Any] = event[key]
    sources[key] = TEXTS_FROM_TRACE
    capped.pop(key, None)
    cut.pop(key, None)
    mark = _CUT_MARK.match(own[-1]) if own and isinstance(own[-1], str) else None
    if mark is None:
        return own
    if record is not None and isinstance(record.get(key), list):
        sources[key] = source
        return list(record[key])
    capped[key] = LIST_CUT_NO_RECORD
    cut[key] = int(mark[1])
    return own[:-1]


#: The matches `x.findings.path_match` always counts (`dev_pool.path_match`).
_PATH_MATCHES = ("exact", "repository", "trailing")
#: Why `x.findings` has no `claimed_files` / `path_edited_in_order`.
NO_CLAIMED_FILES = (
    "the fan-out event carries no claimed_files: recorded before AA-705 (11/11/2026), or the merge "
    "produced no plan; every claimed path it has was written as a finding"
)
NO_FAN_OUT_EVENT = "the trace holds no fan-out event"
#: Why `x.findings.counts` is not exact.
COUNTS_FROM_CAPPED_LISTS = (
    "the fan-out event carries no finding_counts (recorded before AA-711, 11/11/2026) and a list of "
    "its trace line is capped: each length adds the cut's own figure, the per-claim counts cover the "
    "listed entries only; ledger.json's developer_fan_out holds every entry"
)
#: The last entry of a list the fan-out trace line cut: how many entries it dropped.
_CUT_MARK = re.compile(r"^«(\d+) more»$")


def _fan_out_counts(event: Json) -> tuple[Json, bool]:
    """`x.findings.counts` of one fan-out event and whether it is exact: the event's own
    `finding_counts` when it carries them, else a recount of its lists - exact unless one was cut.
    """
    own = event.get("finding_counts")
    if isinstance(own, dict):
        return dict(own), True
    exact = True

    def length(key: str) -> int | None:
        nonlocal exact
        value = event.get(key)
        if not isinstance(value, list):
            return None
        cut = _CUT_MARK.match(value[-1]) if value and isinstance(value[-1], str) else None
        if cut is None:
            return len(value)
        exact = False
        return len(value) - 1 + int(cut[1])

    files = [f for f in event.get("claimed_files") or [] if isinstance(f, dict)]
    ordered = [f for f in files if f.get("ordered") is True]
    unordered = [f for f in files if f.get("ordered") is not True]
    claims = sum(
        1 for f in event.get("findings") or [] if isinstance(f, str) and " is claimed by " in f
    )
    return {
        "findings": length("findings") or 0,
        "claimed_files": length("claimed_files"),
        "claimed_paths": length("claimed_paths"),
        "path_claimed_twice": _own_count(event, "path_claimed_twice", claims),
        "path_edited_in_order": (
            _own_count(event, "path_edited_in_order", len(ordered))
            if isinstance(event.get("claimed_files"), list)
            else None
        ),
        "ordered_by": dict(Counter(str(f.get("by")) for f in ordered)),
        "unordered_by": dict(Counter(str(f.get("reason") or "not recorded") for f in unordered)),
    }, exact


def _own_count(event: Json, key: str, recount: int) -> int:
    value = event.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else recount


def _budget(events: Sequence[Json] | None) -> list[Json]:
    """`x.budget`: every `budget`/`phase` event in order (`[]` on a run without one)."""
    if not events:
        return []
    return [{key: e.get(key) for key in _BUDGET_KEYS} for e in events if _is(e, "budget", "phase")]


def _note_waited_for(stories: list[Json] | None, events: Sequence[Json] | None) -> None:
    """Each story's `waited_for` — the FLOW's *Arm X — children* "waited for" column: the trace
    `fanout` event's `held_by` reasons joined (`""` = never held), `None` when the event carries no
    `held_by` or there is no `fanout` event. The stories' own records do not
    carry it. A story the concurrency cap held reads `cap`.
    """
    if not stories:
        return
    fanout = next((e for e in events or [] if _is(e, "developer", "fanout")), None)
    held = fanout.get("held_by") if fanout is not None else None
    for story in stories:
        if not isinstance(held, dict):
            story["waited_for"] = None
            continue
        reasons = held.get(str(story.get("id")))
        story["waited_for"] = (
            ", ".join(str(r) for r in reasons) if isinstance(reasons, list) else ""
        )


NO_REACH_REASK = "recorded before AA-871: a finished design was not looked at once more"


def _reach_reask_facts(events: Sequence[Json]) -> Json:
    """The one look at the finished design as the dump keeps it: the
    `architect_design`/`reach_reask` event - whether it asked, the parts it named (`named`, the
    bound's `cut`, the order), per part what was answered (`story`, `component`, `not_needed`,
    `none`), the `resolved` split, `open`, the stories it added or refused, `dropped_stories`,
    `retried`, and what the lookup and the call took. `not_applicable` on a trace without the
    event."""
    event = next(
        (
            e
            for e in reversed(events)
            if _is(e, "architect_design", "reach_reask") and e.get("asked")
        ),
        None,
    ) or next((e for e in reversed(events) if _is(e, "architect_design", "reach_reask")), None)
    if event is None:
        return {"not_applicable": NO_REACH_REASK}
    facts: dict[str, Any] = {
        key: event.get(key)
        for key in (
            "asked",
            "taken",
            "skipped",
            "named",
            "cut",
            "ordered_by",
            "resolved",
            "open",
            "added_stories",
            "refused_stories",
            "dropped_stories",
            "retried",
            "lookup_calls",
            "lookup_s",
            "call_s",
        )
        if key in event
    }
    facts["parts"] = [
        str(i.get("part")) for i in event.get("issues") or [] if isinstance(i, Mapping)
    ]
    facts["answers"] = [
        {"part": a.get("part"), "answered": a.get("answered")}
        for a in event.get("answers") or []
        if isinstance(a, Mapping)
    ]
    # the whole `error` text, the keys the event gained, the gate's reading.
    facts.update(reach_extras(event, events))
    return facts


if __name__ == "__main__":
    sys.exit(main())
