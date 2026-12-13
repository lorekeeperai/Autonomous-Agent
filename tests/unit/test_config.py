"""Configuration, and `autonomous_agent.example.toml` as the normative statement of it.

`implement_code` is the one setting that changes what a run
*is*: with it off the deliverable is three documents and the Developer is built with no write tool at
all. It is off by default, resolves highest-wins from
`AA_IMPLEMENT_CODE` then the config file, and a value nobody can parse raises rather than falling
through — a run that looks configured to write code and silently does not is worse than an error.

The three sandbox keys are asserted here too: `autonomous_agent.example.toml` says
`tests/unit/test_config.py` treats the file as normative.
`tests/unit/test_sandbox_lifecycle.py` covers the *container*
these settings produce and touches their resolution in passing; what lives here is the resolution
itself — the spelling of each variable, env-over-file for each, absent meaning absent, the
container-beats-image ordering, and the cache mount's
configuration-time refusal.
"""

import re
from pathlib import Path

import pytest
from strands.models import CacheConfig

from autonomous_agent import config
from autonomous_agent.config import (
    AUTHORING_ROLES,
    CONFIG_FILENAME,
    DEFAULT_DEVELOPER_RETRIES,
    DEFAULT_DISTRIBUTED_RESEARCH,
    DEFAULT_FAN_OUT_DEVELOPERS,
    DEFAULT_IMPLEMENT_CODE,
    DEFAULT_MAX_CONCURRENT_DEVELOPERS,
    DEFAULT_MAX_CONCURRENT_RESEARCHERS,
    DEFAULT_MAX_SOFT_REFUSALS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TOKENS_BY_ROLE,
    DEFAULT_MODEL_RETRY_ATTEMPTS,
    DEFAULT_READ_TIMEOUT_BY_ROLE,
    DEFAULT_READ_TIMEOUT_S,
    DEFAULT_RESEARCH_RETRIES,
    DEFAULT_RESEARCH_TIMEOUT_S,
    DEFAULT_SEGMENT_WIDTH,
    DEFAULT_SKETCH_MAX_TOKENS,
    DEFAULT_THINKING_DISPLAY,
    DEVELOPER_RETRIES_ENV,
    DISTRIBUTED_RESEARCH_ENV,
    FAN_OUT_DEVELOPERS_ENV,
    IMPLEMENT_CODE_ENV,
    MAX_CONCURRENT_DEVELOPERS_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    MAX_SOFT_REFUSALS_ENV,
    MIN_MODEL_RETRY_ATTEMPTS,
    MIN_OUTPUT_TOKENS_PER_S,
    READ_TIMEOUT_PREFILL_HEADROOM_S,
    RESEARCH_RETRIES_ENV,
    RESEARCH_TIMEOUT_ENV,
    ROLE_EFFORT_DEFAULTS,
    ROLE_MODEL_DEFAULTS,
    ROLE_TIERS,
    SANDBOX_CACHE_MOUNT_ENV,
    SANDBOX_CONTAINER_ENV,
    SANDBOX_IMAGE_ENV,
    SEGMENT_AUTHORING_ENV,
    SEGMENT_BATCH_ENV,
    SEGMENT_WIDTH_ENV,
    SEGMENTED_ROLES,
    THINKING_DISPLAY_ENV,
    THINKING_DISPLAYS,
    Settings,
    adaptive_thinking_capable,
    resolve_models,
    role_family,
    role_label,
    role_slice,
    thinking_read_timeout_floor,
)

#: The template `test_the_example_config_documents_every_top_level_key` reads. It is normative: an
#: operator copies it to `autonomous_agent.toml`, so a key renamed in the code without the file
#: following is a documented setting that silently does nothing.
EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml"


def test_the_mode_defaults_to_autonomous() -> None:
    s = Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py"})
    assert s.mode == "autonomous"


def test_env_overrides_are_typed() -> None:
    s = Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py", "AA_MODE": "interactive"})
    assert s.mode == "interactive"
    assert isinstance(s.runs_dir, Path)


def test_missing_lorekeeper_python_is_a_config_error(tmp_path: Path) -> None:
    """Neither source set is the error case, so the test has to pin *both* sources to absent.

    `AA_CONFIG` is passed at a path that does not exist because `config_path` resolves
    `autonomous_agent.toml` relative to the **current working directory**: with a real config file
    in the checkout root, a bare `from_env({})` reads it and this test would pass or fail depending
    on whose machine it ran on. Pinning it is what makes the assertion about the code rather than
    about the developer's filesystem.
    """
    with pytest.raises(ValueError, match="LOREKEEPER_PYTHON"):
        Settings.from_env({"AA_CONFIG": str(tmp_path / "no-such.toml")})


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="AA_MODE"):
        Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py", "AA_MODE": "yolo"})


def test_temperature_can_be_omitted_entirely() -> None:
    """An empty AA_TEMPERATURE means send no temperature, which some models require.

    Some models (us.anthropic.claude-opus-4-7) return
    `ValidationException: temperature is deprecated for this model`, so a hardcoded
    value would make them unusable by this pipeline.
    """
    s = Settings.from_env(
        {"LOREKEEPER_PYTHON": "/x", "AA_TEMPERATURE": "", "AA_MODEL_BUSINESS": "m"}
    )
    assert s.model_for("business").temperature is None
    assert "temperature" not in s.model_for("business").kwargs("us-east-1")


def test_temperature_defaults_to_absent_and_zero_is_not_absent() -> None:
    base = {"LOREKEEPER_PYTHON": "/x", "AA_MODEL_BUSINESS": "m"}
    # Absent by default: a default temperature fails the call on every current-generation
    # model.
    assert Settings.from_env(base).model_for("business").temperature is None
    # Zero is a real temperature; it must not collapse into "omit".
    zero = Settings.from_env({**base, "AA_TEMPERATURE": "0"}).model_for("business")
    assert zero.temperature == 0.0
    assert zero.kwargs("us-east-1")["temperature"] == 0.0


def test_every_role_defaults_to_the_session_model() -> None:
    """With nothing configured, every role runs on its `ROLE_MODEL_DEFAULTS` entry.

    `ROLE_MODEL_DEFAULTS` sits above the session model for every
    role in the table, so the session model reaches none of them.
    """
    s = Settings.from_env(
        {"LOREKEEPER_PYTHON": "/x", "ANTHROPIC_DEFAULT_OPUS_MODEL": "session-model"}
    )
    assert {r: m.id for r, m in s.models.items()} == ROLE_MODEL_DEFAULTS


def test_per_role_config_file_overrides_the_default(tmp_path: Path) -> None:
    cfg = tmp_path / "aa.toml"
    cfg.write_text(
        '[models]\ndefault = "file-default"\ntemperature = 0.5\n'
        '[models.developer]\nid = "cheap-implementer"\ntemperature = 0.0\n'
    )
    s = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(cfg),
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "session",
        }
    )
    assert s.model_for("business").id == "file-default", "file default beats the session model"
    assert s.model_for("business").temperature == 0.5
    assert s.model_for("developer").id == "cheap-implementer", "per-role beats the file default"
    assert s.model_for("developer").temperature == 0.0


def test_per_role_env_var_wins_over_everything(tmp_path: Path) -> None:
    cfg = tmp_path / "aa.toml"
    cfg.write_text('[models]\ndefault = "file-default"\n')
    s = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(cfg),
            "AA_AUTHORITY_MODEL": "tier",
            "AA_MODEL_ARCHITECT_DESIGN": "per-role",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "session",
        }
    )
    assert s.model_for("architect_design").id == "per-role"
    assert s.model_for("business").id == "tier", "the tier variable still works"
    assert s.model_for("developer").id == "file-default", "implementer tier unset"


def test_an_obsolete_architect_review_table_resolves_no_model() -> None:
    """`resolve_models` iterates `ROLE_TIERS`, so a leftover table is unread rather than honoured.

    A config file carrying `[models.architect_review]` parses, and the table costs nothing but
    confusion.
    `model_for` on the role raises, which is the honest answer — there is no such role.
    """
    file_config = {
        "models": {"default": "m", "architect_review": {"id": "expensive-reviewer"}},
    }
    resolved = resolve_models({}, file_config)
    assert "architect_review" not in resolved
    assert set(resolved) == set(ROLE_TIERS)
    assert "expensive-reviewer" not in {model.id for model in resolved.values()}


def test_the_role_tiers_are_the_four_roles_that_survive_the_refactor() -> None:
    """Four roles, two tiers — and `architect_review` is not one of them.

    The tier only decides which legacy `AA_<TIER>_MODEL` variable applies; it is asserted here because
    a role added to this mapping without a node in the graph would resolve a model nothing invokes,
    and a role removed from it would silently fall back to the session model at `build_roles`.
    """
    assert ROLE_TIERS == {
        "business": "authority",
        "architect_design": "authority",
        "developer": "implementer",
    }


def test_the_authoring_roles_are_the_three_that_write_a_document() -> None:
    """In the order they run, and the same set as `ROLE_TIERS`: every role authors a document.

    Two other modules read this list and neither should own it — `graph.py` wires one node per entry
    and the run report renders one guidance row per entry — so a disagreement between it and
    `grounding.guidance.ROLE_GUIDANCE` would show up as a run report with a missing row rather than as
    an error. `tests/unit/test_guidance.py` asserts the other side of that pairing.
    """
    assert AUTHORING_ROLES == ("business", "architect_design", "developer")
    # Equal sets: the integration pass is the Developer's, so every role of `ROLE_TIERS` authors a
    # document.
    assert set(AUTHORING_ROLES) == set(ROLE_TIERS)
    assert "executer" not in AUTHORING_ROLES and "executer" not in ROLE_TIERS


#
# The role label — `developer[S1]`, the name one *instance* of a role records under.
#
# Every per-role record in this product is keyed on the role string, which is
# exact while one Agent runs per role and collapses silently the moment two share a name: five
# peers under `developer` would record one peer's tokens, and which one depends on their order.
# See `config.role_label`.
#


def test_a_label_composes_the_role_and_the_slice_it_ran() -> None:
    assert role_label("developer", "S1") == "developer[S1]"
    assert role_label("developer", "S1") != "developer", "or nothing would be summable"


def test_every_role_and_a_realistic_story_id_round_trips_through_the_pair() -> None:
    """Compose then parse, over every role the product has, so the two halves cannot drift apart.

    Driven from `ROLE_TIERS` rather than from a list here: a fifth role added to the product is a
    fifth role something may one day fan out, and a hand-written list would not notice it.
    """
    for role in ROLE_TIERS:
        for slice_id in ("S1", "S12", "story-3", "US_4", "1.2"):
            label = role_label(role, slice_id)
            assert role_family(label) == role
            assert role_slice(label) == slice_id


def test_an_unlabelled_role_is_its_own_family_and_names_no_slice() -> None:
    """The shape of every record of a role that runs as one instance, so it passes through untouched.

    `None` and not `""` for the slice: "this record is one role's whole run" and "this record is a
    slice whose id was empty" are different findings, and a caller cannot separate them by truthiness.
    """
    assert role_family("developer") == "developer"
    assert role_slice("developer") is None
    assert role_slice("developer[]") == "", "an empty slice id is not the same as no slice at all"


def test_a_slice_id_containing_a_bracket_is_recovered_whole() -> None:
    """The outermost pair, on `ledger.prompt_from_document`'s precedent: recovering the value whole is
    the outcome that loses nothing, and a story id is model-authored so a bracket in one is possible.
    """
    assert role_family("developer[a[b]c]") == "developer"
    assert role_slice("developer[a[b]c]") == "a[b]c"
    assert role_label("developer", "a[b]c") == "developer[a[b]c]", "and it round-trips"


@pytest.mark.parametrize(
    "text",
    [
        "developer",  # no bracket at all
        "developer[S1",  # opened and never closed — a truncated write
        "weird]",  # a closing bracket that opens nothing
        "[S1]",  # no role before the bracket
        "",
    ],
)
def test_anything_not_shaped_like_a_label_is_returned_unchanged(text: str) -> None:
    """The rule rather than a list of cases, and the direction is deliberate: `role_family` is
    **liberal** because the cost of declining a real label is a peer's spend dropped from its role's
    total — the defect the convention exists to remove — while the cost of folding one string too many
    is two records added together that `usage_by_role` still shows separately."""
    assert role_family(text) == text
    assert role_slice(text) is None


def test_composing_refuses_the_shapes_that_would_not_parse_back() -> None:
    """Strict where the parser is liberal, and it is safe to raise here: composing happens at *build*
    time, before any model call, so a refusal costs a run that has not started — the same trade
    `guidance.read_repo_file` and `ledger.write_spec_artifact` make."""
    for role, slice_id in (("", "S1"), ("developer", ""), ("dev[x]", "S1"), ("dev]", "S1")):
        with pytest.raises(ValueError):
            role_label(role, slice_id)


def test_the_family_of_a_label_is_a_role_the_product_can_resolve_a_model_for() -> None:
    """The property pricing depends on, asserted here rather than in the harness: folding a
    label has to land on a key `Settings.models` actually carries, or
    `accounting.attribute_to_configured_model` drops the child's tokens from the priced view."""
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "ANTHROPIC_DEFAULT_OPUS_MODEL": "m"})
    for role in ROLE_TIERS:
        assert role_family(role_label(role, "S1")) in settings.models


def test_malformed_config_file_is_refused_not_ignored(tmp_path: Path) -> None:
    """Silently ignoring it would run the pipeline on models nobody chose."""
    cfg = tmp_path / "aa.toml"
    cfg.write_text("[models\nnot toml")
    with pytest.raises(ValueError, match="not valid TOML"):
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": str(cfg)})


def test_temperature_is_absent_unless_someone_configures_it() -> None:
    """Every current-generation model rejects `temperature` outright.

    On Bedrock with `temperature=0.2`: opus-4-5 and sonnet-4-6 accept it;
    opus-4-7, opus-4-8, sonnet-5 and opus-5 all fail with `ValidationException:
    'temperature' is deprecated for this model`. A hardcoded 0.2 default would therefore break
    the pipeline on every model an operator would actually choose.
    """
    models = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "us.anthropic.claude-opus-5"}, {})
    for role, model in models.items():
        assert model.temperature is None, role
        assert "temperature" not in model.kwargs("us-east-1"), role


def test_deleting_the_config_line_really_sends_nothing() -> None:
    """`autonomous_agent.example.toml` documents 'delete the line - send NO temperature'.

    A deleted line does not fall through to a hardcoded value: the documented way
    to express absence sends nothing.
    """
    models = resolve_models({}, {"models": {"default": "us.anthropic.claude-opus-5"}})
    assert models["business"].temperature is None


def test_an_explicit_temperature_is_still_honoured() -> None:
    """Absent is the default, not the only option: a model that accepts it can have it."""
    file_config = {"models": {"default": "us.anthropic.claude-opus-4-5", "temperature": 0.2}}
    assert resolve_models({}, file_config)["business"].temperature == 0.2
    env = {"ANTHROPIC_DEFAULT_OPUS_MODEL": "x", "AA_TEMPERATURE_DEVELOPER": "0.7"}
    assert resolve_models(env, {})["developer"].temperature == 0.7


def test_max_tokens_is_configured_and_generous_by_default() -> None:
    """`max_tokens` is always set, and generously.

    On a model where thinking is *on by default*, `max_tokens` bounds thinking plus response text
    together, so under the SDK default the budget can be consumed before any structured artifact
    is emitted (`MaxTokensReachedException`).
    """
    model = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "us.anthropic.claude-opus-5"}, {})[
        "architect_design"
    ]
    assert model.max_tokens >= 16000
    assert model.kwargs("us-east-1")["max_tokens"] == model.max_tokens


def test_max_tokens_is_overridable_per_role() -> None:
    env = {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MAX_TOKENS_DEVELOPER": "64000"}
    assert resolve_models(env, {})["developer"].max_tokens == 64000
    file_config = {"models": {"default": "m", "max_tokens": 20000}}
    assert resolve_models({}, file_config)["business"].max_tokens == 20000


def test_prompt_caching_is_on_by_default_and_uses_the_non_deprecated_keys() -> None:
    """Reading no cached tokens is the top cost line of a run, so on is the default.

    A cache read is billed at a fraction of an ordinary input token,
    and this pipeline re-sends a large static prefix (tool specs plus a role prompt) on every one
    of the several calls each role makes.

    `cache_prompt` would cache too, and is the spelling `BedrockModel.format_request` warns about
    ("use SystemContentBlock with cachePoint instead"). Asserting its absence is what keeps a path
    that works today from being a silent breakage when the deprecation lands.
    """
    model = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "us.anthropic.claude-opus-5"}, {})[
        "architect_design"
    ]
    assert model.prompt_cache is True
    kwargs = model.kwargs("us-east-1")
    assert kwargs["cache_config"] == CacheConfig(strategy="auto")
    assert kwargs["cache_tools"] == "default"
    assert "cache_prompt" not in kwargs


def test_prompt_caching_off_sends_no_cache_argument_at_all() -> None:
    """Off is *absent*, not `cache_config=None`, which is the discipline `temperature` set here.

    A `None` reaching `BedrockModel`'s config is still a configured value the provider reads; the
    point of the flag is that a run with caching off builds a request with no cache argument at
    all, so turning it off can never be the thing that breaks a call.
    """
    model = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_PROMPT_CACHE": "false"}, {})[
        "business"
    ]
    assert model.prompt_cache is False
    assert [key for key in model.kwargs("us-east-1") if "cache" in key] == []


def test_prompt_caching_resolves_from_the_file_and_the_environment_wins(tmp_path: Path) -> None:
    """Highest-wins, the same precedence every other setting in this module follows."""
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\n[models]\ndefault = "m"\ncache = false\n'
        "[models.developer]\ncache = true\n"
    )
    base = {"AA_CONFIG": str(cfg)}
    s = Settings.from_env(base)
    assert s.model_for("business").prompt_cache is False, "the file default turns it off"
    assert s.model_for("developer").prompt_cache is True, "per-role beats the file default"

    env_wins = Settings.from_env({**base, "AA_PROMPT_CACHE": "1"})
    assert env_wins.model_for("business").prompt_cache is True, "the global variable beats the file"

    per_role_env = Settings.from_env({**base, "AA_PROMPT_CACHE_DEVELOPER": "off"})
    assert per_role_env.model_for("developer").prompt_cache is False, "per-role env beats them all"


def test_an_unparsable_cache_flag_is_refused_not_ignored() -> None:
    """`AA_PROMPT_CACHE=flase` read as "off" would silently go on paying the uncached price.

    That is the whole failure this setting exists to remove, so a value nobody can parse has to be
    louder than the default it would otherwise impersonate - and the error has to name the source,
    because there are four of them.
    """
    with pytest.raises(ValueError, match="AA_PROMPT_CACHE"):
        resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_PROMPT_CACHE": "flase"}, {})
    with pytest.raises(ValueError, match=r"\[models\] cache"):
        resolve_models({}, {"models": {"default": "m", "cache": "yes please"}})


def test_no_ttl_is_sent_on_either_cache_point() -> None:
    """The two cache points must not carry TTLs that could disagree, and this is why.

    Bedrock reads cache points in the order toolConfig, system, messages and **rejects a longer
    TTL that follows a shorter one** - see `BedrockModel._honor_placed_cache_point`, whose
    docstring records it verified against the API (tools at 5m with a 1h point on the message is
    rejected; the same shape at 5m is accepted). With two independently settable TTLs, one of the
    orderings builds a rejected request rather than weaker caching. Equal by construction - both
    left at Bedrock's default 5 minutes - satisfies the non-increasing rule without any caller
    having to know the rule exists.
    """
    kwargs = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {})["developer"].kwargs("us-e-1")
    assert kwargs["cache_config"].ttl is None
    # A bare string, not a CacheToolsConfig: `_build_tools_cache_point` emits `{"type": ...}` with
    # no `ttl` key for a string, which is the only shape that cannot carry a conflicting TTL.
    assert kwargs["cache_tools"] == "default"


def test_lorekeeper_python_can_come_from_the_config_file(tmp_path: Path) -> None:
    """The file is the documented home for it, because `.env` cannot hold it.

    `LOREKEEPER_PYTHON` is this project's variable in Lorekeeper's namespace: Lorekeeper's own
    config model sets `env_prefix = "LOREKEEPER_"` and forbids extras, so putting it in `.env`
    fails every Lorekeeper command rather than just this one. A `lorekeeper_python` key the file
    carried and the code ignored would be configured-looking
    and inert, which is worse than the error.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/from/file/python"\n')
    s = Settings.from_env({"AA_CONFIG": str(cfg)})
    assert s.lorekeeper_python == Path("/from/file/python")


def test_the_environment_wins_over_the_config_file(tmp_path: Path) -> None:
    """Highest-wins, the same precedence every other setting here follows."""
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/from/file/python"\n')
    s = Settings.from_env({"AA_CONFIG": str(cfg), "LOREKEEPER_PYTHON": "/from/env/python"})
    assert s.lorekeeper_python == Path("/from/env/python")


def test_neither_source_is_an_error_that_names_both(tmp_path: Path) -> None:
    """Required, with no default: a guessed path would launch an interpreter that cannot import
    `lorekeeper` and fail at the first MCP call instead of at configuration time."""
    with pytest.raises(ValueError, match="LOREKEEPER_PYTHON") as caught:
        Settings.from_env({"AA_CONFIG": str(tmp_path / "absent.toml")})
    assert "autonomous_agent.toml" in str(caught.value), "the error must name the other source"


def test_a_non_string_in_the_file_is_refused_at_config_time(tmp_path: Path) -> None:
    """A TOML array would otherwise reach `Path()` and fail far from the file that caused it.

    The `match` names the key. `artifacts_dir` raises the same sentence about a different
    setting, so a bare "must be a string" would pass on either error and this test would not
    distinguish the one it is about.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text("lorekeeper_python = [1, 2]\n")
    with pytest.raises(ValueError, match="lorekeeper_python in the config file must be a string"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


@pytest.mark.real_artifacts_default
def test_artifacts_dir_has_no_default_and_is_refused_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A must-have: the project file holds no artifacts directory, so an unset one is refused.

    Marked to opt out of `conftest`'s autouse redirection, which patches the very alias this test
    is about; the suite's session value (root `conftest.py`) is removed here for the same reason.
    The alias names the project file's key, and an explicit value - the `AA_ARTIFACTS_DIR`
    variable or the operator file's key - is taken as written.
    """
    from autonomous_agent import project_config

    assert project_config.default("artifacts_dir") == ""
    monkeypatch.setattr(config, "AA_ARTIFACTS_DIR", project_config.default("artifacts_dir"))
    monkeypatch.delenv("AA_ARTIFACTS_DIR", raising=False)
    env = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    with pytest.raises(ValueError, match="artifacts_dir") as refused:
        Settings.from_env(env)
    assert "AA_ARTIFACTS_DIR" in str(refused.value)
    assert "no-such.toml" in str(refused.value)
    s = Settings.from_env({**env, "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts")})
    assert s.artifacts_dir == tmp_path / "artifacts"
    assert s.artifacts_dir.is_absolute()


def test_artifacts_dir_can_come_from_the_config_file(tmp_path: Path) -> None:
    """A top-level key, like `lorekeeper_python`, and for the same reason: it must be persistable.

    An operator who wants every run's artifacts on a big disk should not have to re-export a
    variable in every shell, and `autonomous_agent.example.toml` documents the key - so a file
    value that was read for `[models]` and ignored here would be configured-looking and inert.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nartifacts_dir = "/data/aa-artifacts"\n')
    s = Settings.from_env({"AA_CONFIG": str(cfg)})
    assert s.artifacts_dir == Path("/data/aa-artifacts")


def test_the_environment_wins_over_the_config_file_for_artifacts_dir(tmp_path: Path) -> None:
    """Highest-wins, the same precedence every other setting in this module follows.

    It matters more here than for most: the test suite and the benchmark harness both override this
    per invocation to keep output out of the checkout, and a config file that beat the environment
    would defeat both from a developer's machine only.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nartifacts_dir = "/from/file"\n')
    s = Settings.from_env({"AA_CONFIG": str(cfg), "AA_ARTIFACTS_DIR": "/from/env"})
    assert s.artifacts_dir == Path("/from/env")


def test_the_environment_variable_is_named_by_its_literal_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins the variable's *name*, because nothing else does.

    `config.AA_ARTIFACTS_DIR` holds the fallback path and its identifier doubles as the variable's
    name, so the lookup in `from_env` spells `"AA_ARTIFACTS_DIR"` as a string literal rather than
    referencing a constant. A typo there is therefore not a `NameError` and not a failure of any
    kind: the lookup simply never matches, the override is silently ignored, and a run that looks
    configured writes its artifacts to the machine-wide default instead. **This test is the only
    thing between that typo and that outcome** - every other test here either passes an explicit
    env dict keyed by the same literal (which a typo'd lookup would fail too, but only by luck of
    the key matching) or asserts the default, so delete this and the name is unpinned.

    Driven through the real `os.environ` rather than an explicit mapping, because that is the path
    an operator's `export` takes. `AA_CONFIG` is set to a file that carries the losing value, so
    all three sources are populated and the assertion distinguishes the winner from both others.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nartifacts_dir = "/from/file"\n')
    monkeypatch.setenv("AA_CONFIG", str(cfg))
    # Overrides `conftest`'s autouse value for this test; it is set there for the same reason.
    monkeypatch.setenv("AA_ARTIFACTS_DIR", "/from/the/real/environment")
    s = Settings.from_env()
    assert s.artifacts_dir == Path("/from/the/real/environment")
    assert s.artifacts_dir != Path("/from/file"), "the config file must not beat the environment"
    assert s.artifacts_dir != Path(config.AA_ARTIFACTS_DIR), "nor must the in-code fallback"


def test_a_non_string_artifacts_dir_in_the_file_is_refused_at_config_time(tmp_path: Path) -> None:
    """Refused with a message that names the key, so the file that caused it is findable.

    Without the check a TOML array reaches `Path(artifacts)` and raises `TypeError` - and
    `TypeError` is not what this module's callers catch, so a malformed config file would escape as
    an unhandled exception from a line that mentions neither the file nor the key. The `match`
    names the key because `lorekeeper_python` raises the same sentence about itself.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nartifacts_dir = ["a", "b"]\n')
    with pytest.raises(ValueError, match="artifacts_dir in the config file must be a string"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


# --- implement_code: the setting that changes what a run is ------------------------------------


def test_implementing_code_is_off_by_default(tmp_path: Path) -> None:
    """**Off is the default.** A run's deliverable is three documents.

    Both sources are pinned, because the subject of the test is the value you get when neither is set
    and `config_path` resolves `autonomous_agent.toml` against the working directory — this checkout
    carries one, so a bare `from_env({...})` would read whatever the developer's machine says and this
    assertion would be about their filesystem. The same reasoning as
    `test_missing_lorekeeper_python_is_a_config_error`.

    Off is also the cheaper and safer shape by construction rather than by promise: `roles.factory`
    gives the Developer no write tool at all, so a plan-only run *cannot* touch a file, and `graph.py`
    leaves the Executer out of the graph, so such a run needs no sandbox container either.
    """
    s = Settings.from_env(
        {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    )
    assert s.implement_code is False
    assert DEFAULT_IMPLEMENT_CODE is False
    assert Settings(lorekeeper_python=Path("/x")).implement_code is False


def test_the_config_file_can_turn_implementing_code_on(tmp_path: Path) -> None:
    """A top-level key, like `lorekeeper_python` and `artifacts_dir`, and for the same reason.

    An operator whose project always wants code written should not have to re-export a variable in
    every shell — and `autonomous_agent.example.toml` documents the key, so a file value that was read
    for `[models]` and ignored here would be configured-looking and inert.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nimplement_code = true\n')
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).implement_code is True


def test_the_environment_wins_over_the_config_file_for_implementing_code(tmp_path: Path) -> None:
    """Highest-wins, the same precedence every other setting in this module follows.

    It matters more here than for most: this is the flag an operator flips for **one** run, and a
    config file that beat the environment would make `AA_IMPLEMENT_CODE=0` a no-op on exactly the
    machine that had configured it on.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nimplement_code = true\n')
    base = {"AA_CONFIG": str(cfg)}
    assert Settings.from_env({**base, IMPLEMENT_CODE_ENV: "0"}).implement_code is False
    cfg.write_text('lorekeeper_python = "/x"\nimplement_code = false\n')
    assert Settings.from_env({**base, IMPLEMENT_CODE_ENV: "1"}).implement_code is True


def test_an_unparsable_implement_code_flag_is_refused_not_ignored(tmp_path: Path) -> None:
    """`AA_IMPLEMENT_CODE=treu` falling through to the default is the failure mode that matters.

    It would produce a plan-only run for an operator who asked for code — a run that looks configured
    and is not, which this module already decided (for `AA_PROMPT_CACHE`) is worse than an error. The
    message names the source because there are two of them, and the second is a file the operator may
    have forgotten they wrote.
    """
    with pytest.raises(ValueError, match=IMPLEMENT_CODE_ENV):
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", IMPLEMENT_CODE_ENV: "treu"})

    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nimplement_code = "yes please"\n')
    with pytest.raises(ValueError, match="implement_code in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


# --- fan_out_developers: the setting that changes how many agents a run creates -----------------


def test_fanning_out_developers_is_on_by_default(tmp_path: Path) -> None:
    """**Off means absent, not dormant**, and the default is on.

    With this off, `graph.py` puts the single Developer `Agent` at the `developer` node and no
    `nodes/dev_pool.DevPool` is constructed at all — so a run that did not ask for a fan-out has no
    dispatcher in its graph, rather than one that decided not to fan out.
    `AA_FAN_OUT_DEVELOPERS=0` is the way to the single Developer, so the off shape stays reachable.

    Both sources are pinned for `test_implementing_code_is_off_by_default`'s reason: this checkout
    carries an `autonomous_agent.toml`, so a bare `from_env` would assert about the developer's
    filesystem.
    """
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    s = Settings.from_env(base)
    assert s.fan_out_developers is True
    assert DEFAULT_FAN_OUT_DEVELOPERS is True
    assert Settings(lorekeeper_python=Path("/x")).fan_out_developers is True
    assert Settings.from_env({**base, FAN_OUT_DEVELOPERS_ENV: "0"}).fan_out_developers is False


def test_the_config_file_can_turn_the_developer_fan_out_on(tmp_path: Path) -> None:
    """A top-level key, like `implement_code`, and documented in the template for the same reason."""
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nfan_out_developers = true\n')
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).fan_out_developers is True


def test_the_environment_wins_over_the_config_file_for_the_developer_fan_out(
    tmp_path: Path,
) -> None:
    """Highest-wins, and it matters here for `implement_code`'s reason: this is a per-run flip.

    A config file that beat the environment would make `AA_FAN_OUT_DEVELOPERS=0` a no-op on exactly
    the machine that had configured the fan-out on — and that is the machine an operator would use it
    on, since a fan-out costs more than the single Developer rather than less.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nfan_out_developers = true\n')
    base = {"AA_CONFIG": str(cfg)}
    assert Settings.from_env({**base, FAN_OUT_DEVELOPERS_ENV: "0"}).fan_out_developers is False
    cfg.write_text('lorekeeper_python = "/x"\nfan_out_developers = false\n')
    assert Settings.from_env({**base, FAN_OUT_DEVELOPERS_ENV: "1"}).fan_out_developers is True


def test_an_unparsable_fan_out_flag_is_refused_not_ignored(tmp_path: Path) -> None:
    """`AA_FAN_OUT_DEVELOPERS=treu` falling through would run the shape the operator did not ask for.

    Silently, and in the expensive direction is not the point — either direction is wrong. A run that
    looks configured and is not is what `_flag` exists for, and the message names the source because
    there are two and the second is a file the operator may have forgotten they wrote.
    """
    with pytest.raises(ValueError, match=FAN_OUT_DEVELOPERS_ENV):
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", FAN_OUT_DEVELOPERS_ENV: "treu"})

    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nfan_out_developers = "sure"\n')
    with pytest.raises(ValueError, match="fan_out_developers in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


def test_the_two_shape_settings_are_independent(tmp_path: Path) -> None:
    """Four combinations, all reachable, because they answer different questions.

    `implement_code` decides whether the run writes code; `fan_out_developers` decides how many agents
    write the plan. A run can fan out a plan-only design, and a single Developer can implement — and
    the graph reads them at the same `build_graph` call, so a reader could reasonably wonder whether
    one implies the other. Neither does.
    """
    cfg = tmp_path / "c.toml"
    for implement in (True, False):
        for fan_out in (True, False):
            cfg.write_text(
                f'lorekeeper_python = "/x"\nimplement_code = {str(implement).lower()}\n'
                f"fan_out_developers = {str(fan_out).lower()}\n"
            )
            s = Settings.from_env({"AA_CONFIG": str(cfg)})
            assert s.implement_code is implement, f"{implement=} {fan_out=}"
            assert s.fan_out_developers is fan_out, f"{implement=} {fan_out=}"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("off", False),
        ("", False),
    ],
)
def test_the_documented_word_forms_of_the_flag_are_accepted(
    tmp_path: Path, word: str, expected: bool
) -> None:
    """`autonomous_agent.example.toml` promises "`true`/`false`, or the words 1/0/yes/no/on/off".

    Case-insensitively, because an operator typing `TRUE` in a shell has not made a mistake. The empty
    string is the one value that means *unset* rather than false: `_flag` returns None for it so the
    next source in the precedence list still gets a turn, which for these two sources means the
    default — hence `False` here, arrived at by a different route than `"off"` is.
    """
    s = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            IMPLEMENT_CODE_ENV: word,
        }
    )
    assert s.implement_code is expected


# --- the sandbox: three top-level keys, one of which can be malformed --------------------------


def _sandbox_env(tmp_path: Path, **overrides: str) -> dict[str, str]:
    """An environment with no config file, so "absent" means absent.

    Pinning `AA_CONFIG` at a path that does not exist is the same precaution
    `test_missing_lorekeeper_python_is_a_config_error` takes and for the same reason: `config_path`
    resolves `autonomous_agent.toml` against the **working directory**, this checkout carries one,
    and all three sandbox settings have a file source — so without this every assertion below about
    an environment value or an absent one would be an assertion about the developer's filesystem.
    """
    return {
        "LOREKEEPER_PYTHON": "/x",
        "AA_CONFIG": str(tmp_path / "no-such.toml"),
        **overrides,
    }


def test_the_sandbox_environment_variables_are_spelled_as_documented() -> None:
    """Pins the three names as *strings*, because everything else here reads them via the constant.

    A test that only ever spells a variable as `SANDBOX_IMAGE_ENV` proves the code is
    self-consistent, not that it reads the variable an operator exports: rename the constant's value
    to `AA_SANDBOX_IMG` and every such test still passes while every existing deployment silently
    stops configuring an image. This is the same hole
    `test_the_environment_variable_is_named_by_its_literal_string` closes for `AA_ARTIFACTS_DIR`,
    and these three need it more, not less — `roles/sandbox.py` interpolates all three constants
    into the messages an operator is told to act on, so a drifted name produces advice that cannot
    work.
    """
    assert SANDBOX_CONTAINER_ENV == "AA_SANDBOX_CONTAINER"
    assert SANDBOX_IMAGE_ENV == "AA_SANDBOX_IMAGE"
    assert SANDBOX_CACHE_MOUNT_ENV == "AA_SANDBOX_CACHE_MOUNT"


def test_each_sandbox_key_resolves_from_its_environment_variable(tmp_path: Path) -> None:
    """One `Settings.from_env`, all three set, each landing on its own field.

    Asserted together and cross-checked against each other because the three go through one helper
    (`config._text_setting`) with the key names as arguments: a swapped pair of arguments would
    resolve every value and put two of them on the wrong field, which no single-field assertion can
    see.
    """
    s = Settings.from_env(
        _sandbox_env(
            tmp_path,
            **{
                SANDBOX_CONTAINER_ENV: "agent-workspace",
                SANDBOX_IMAGE_ENV: "maven:3.9.9-amazoncorretto-21",
                SANDBOX_CACHE_MOUNT_ENV: "/home/you/.m2:/root/.m2",
            },
        )
    )
    assert s.sandbox_container == "agent-workspace"
    assert s.sandbox_image == "maven:3.9.9-amazoncorretto-21"
    assert s.sandbox_cache_mount == "/home/you/.m2:/root/.m2"


def test_each_sandbox_key_resolves_from_the_config_file(tmp_path: Path) -> None:
    """Top-level keys in `autonomous_agent.toml`, exactly as the example file spells them.

    A top-level key the file carried and the code did not look up would parse, resolve nothing and
    leave a setting that looked
    configured and was inert. The *documented spelling* is what the code looks up — hence
    the literal key names in the TOML below rather than an interpolated constant.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\n'
        'sandbox_container = "container-from-file"\n'
        'sandbox_image = "image-from-file"\n'
        'sandbox_cache_mount = "/host/cache:/root/.m2"\n'
    )
    s = Settings.from_env({"AA_CONFIG": str(cfg)})
    assert s.sandbox_container == "container-from-file"
    assert s.sandbox_image == "image-from-file"
    assert s.sandbox_cache_mount == "/host/cache:/root/.m2"


def test_the_environment_wins_over_the_config_file_for_every_sandbox_key(tmp_path: Path) -> None:
    """Highest-wins, the precedence the example file documents for all six of its keys.

    Every assertion is paired with its negation, because a helper that returned the *file* value
    would satisfy "the setting resolved" while inverting the documented order — and for these three
    that inversion is expensive in a specific way: the container is the thing model-authored build
    commands run inside, so an operator who exports `AA_SANDBOX_IMAGE` for one run and gets the
    file's long-lived container instead has had a mount set chosen for them.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\n'
        'sandbox_container = "container-from-file"\n'
        'sandbox_image = "image-from-file"\n'
        'sandbox_cache_mount = "/from/file:/root/.m2"\n'
    )
    s = Settings.from_env(
        {
            "AA_CONFIG": str(cfg),
            SANDBOX_CONTAINER_ENV: "container-from-env",
            SANDBOX_IMAGE_ENV: "image-from-env",
            SANDBOX_CACHE_MOUNT_ENV: "/from/env:/root/.m2",
        }
    )
    assert s.sandbox_container == "container-from-env"
    assert s.sandbox_container != "container-from-file"
    assert s.sandbox_image == "image-from-env"
    assert s.sandbox_image != "image-from-file"
    assert s.sandbox_cache_mount == "/from/env:/root/.m2"
    assert s.sandbox_cache_mount != "/from/file:/root/.m2"


def test_no_sandbox_configured_leaves_all_three_absent(tmp_path: Path) -> None:
    """Absent is a real state and the default one: a plan-only run reads none of these keys.

    Both sources are pinned (see `_sandbox_env`), and the dataclass default is asserted beside the
    resolved one because `roles/sandbox.py` branches on falsiness three times — `if
    settings.sandbox_container`, `if not settings.sandbox_image`, `if settings.sandbox_cache_mount`.
    An empty string would satisfy every one of those the same way `None` does, so this pins the
    value rather than the truthiness, and `Settings(...)` pins that a caller who builds settings
    directly (`tests/`, `autonomous_agent/harness/abx_harness.py`) gets the same three absences.
    """
    s = Settings.from_env(_sandbox_env(tmp_path))
    assert s.sandbox_container is None
    assert s.sandbox_image is None
    assert s.sandbox_cache_mount is None

    direct = Settings(lorekeeper_python=Path("/x"))
    assert (direct.sandbox_container, direct.sandbox_image, direct.sandbox_cache_mount) == (
        None,
        None,
        None,
    )


def test_an_empty_value_reads_as_absent_from_either_source(tmp_path: Path) -> None:
    """`AA_SANDBOX_IMAGE=` in a shell profile must not configure an image named `""`.

    The documented behaviour, and the reason it matters is `roles/sandbox.py`: an empty string is
    falsy, so it would *not* select the attach path — it would reach `docker run` as the image name
    and fail the whole `run`, which is a configuration error arriving as a container error. Worse for
    `sandbox_cache_mount`, where `""` is not absent but *malformed*: it would reach `_cache_mount`,
    fail the shape check and refuse the run outright.

    Both sources are asserted because the two are absent by different mechanisms, and only one of
    them is the check that looks like it. An empty **environment** value never reaches the type
    check at all — `_text_setting` reads `env.get(...) or file_config.get(...)`, and `""` is falsy,
    so the `or` has already moved on. What the explicit `value == ""` guard exists for is an empty
    value in the **file** (`sandbox_image = ""`), which is the source that can hold one and still be
    the last word.

    That same `or` is the boundary this test states rather than assumes: with a value in the config
    file, an empty environment variable does not unset the setting, it *defers* to the file. The
    example file's "an empty value reads as absent, so `AA_SANDBOX_IMAGE=` in a shell profile unsets
    it" is true of the value `""` and true of unsetting the key on a machine with no file value — it
    is not a way to override a file that names an image. `_flag` behaves the same way for
    `AA_IMPLEMENT_CODE=""` (see `test_the_documented_word_forms_of_the_flag_are_accepted`, where the
    empty string means *unset* rather than `false`), so this is the module's convention and not a
    quirk of these three.
    """
    empty_env = Settings.from_env(
        _sandbox_env(
            tmp_path,
            **{SANDBOX_CONTAINER_ENV: "", SANDBOX_IMAGE_ENV: "", SANDBOX_CACHE_MOUNT_ENV: ""},
        )
    )
    assert empty_env.sandbox_container is None
    assert empty_env.sandbox_image is None
    assert empty_env.sandbox_cache_mount is None

    empty_file = tmp_path / "empty.toml"
    empty_file.write_text(
        'lorekeeper_python = "/x"\n'
        'sandbox_container = ""\n'
        'sandbox_image = ""\n'
        'sandbox_cache_mount = ""\n'
    )
    from_file = Settings.from_env({"AA_CONFIG": str(empty_file)})
    assert from_file.sandbox_container is None
    assert from_file.sandbox_image is None
    assert from_file.sandbox_cache_mount is None, "and not a malformed mount that refuses the run"

    named = tmp_path / "named.toml"
    named.write_text('lorekeeper_python = "/x"\nsandbox_image = "image-from-file"\n')
    deferred = Settings.from_env({"AA_CONFIG": str(named), SANDBOX_IMAGE_ENV: ""})
    assert deferred.sandbox_image == "image-from-file", "empty means unset, so the file gets a turn"


def test_a_running_container_wins_over_an_image_when_both_are_set(tmp_path: Path) -> None:
    """A named running container wins over an image.

    A deployment that names a running container attaches to it, and the
    create-a-container path is reached only by one that names an image alone. Two halves, and both are
    needed:

    - *Configuration keeps both values.* The precedence is decided at the point of use, not by
      dropping a field, so a `Settings` that silently blanked `sandbox_image` would satisfy the
      behaviour today and lose the value the moment anything else read it.
    - *The point of use honours it.* Asserted through `roles.sandbox.build_sandbox` because that is
      where the branch lives, and because the losing branch is not a different container but an
      exception: with the checks the other way round this configuration raises
      `SandboxUnavailable` and an implementing run dies at role construction. Hermetic — attaching
      constructs a `DockerSandbox` handle and runs no command, so no daemon is involved.

    The file source is used here rather than the environment because that is the deployment shape at
    risk: a long-lived `autonomous_agent.toml` naming a container, on a machine where someone later
    exports an image.
    """
    from autonomous_agent.roles.sandbox import build_sandbox

    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\n'
        'sandbox_container = "agent-workspace"\n'
        'sandbox_image = "maven:3.9.9-amazoncorretto-21"\n'
    )
    s = Settings.from_env({"AA_CONFIG": str(cfg)})
    assert s.sandbox_container == "agent-workspace"
    assert (
        s.sandbox_image == "maven:3.9.9-amazoncorretto-21"
    ), "the loser is still carried, not blanked"

    sandbox = build_sandbox(s, required=True)
    assert sandbox is not None
    assert (
        sandbox.container == "agent-workspace"
    ), "the named container, not one made from the image"

    # ...and the same ordering when the image is the value an operator exported for one run.
    mixed = Settings.from_env({"AA_CONFIG": str(cfg), SANDBOX_IMAGE_ENV: "image-from-env"})
    assert mixed.sandbox_image == "image-from-env"
    attached = build_sandbox(mixed, required=True)
    assert attached is not None
    assert attached.container == "agent-workspace"


@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param("/home/you/.m2", id="one-sided-no-colon"),
        pytest.param(".m2:/root/.m2", id="relative-host"),
        pytest.param("~/.m2:/root/.m2", id="unexpanded-tilde-host"),
        pytest.param("/home/you/.m2:root/.m2", id="relative-container"),
        pytest.param(":/root/.m2", id="empty-host"),
        pytest.param("/home/you/.m2:", id="empty-container"),
    ],
)
def test_a_malformed_cache_mount_raises_at_configuration_time(
    tmp_path: Path, malformed: str
) -> None:
    """The one sandbox value whose *shape* can be wrong, so the one that is parsed rather than taken.

    A container runtime handed a relative or one-sided `-v` argument either fails the whole `run` or
    creates an **anonymous volume** — a mount that exists, is empty, is not the operator's cache and
    reports nothing. That is the failure mode this module refuses everywhere it appears
    (`AA_PROMPT_CACHE=flase`, `AA_IMPLEMENT_CODE=treu`): a value that impersonates a working
    configuration is worse than an error. Raised at configuration time rather than in
    `roles/sandbox.py` so it arrives before three authoring roles have been paid for.

    The tilde case is here because it is the one an operator actually types: `~/.m2` is expanded by a
    shell and *not* by `docker`, `Path` or this parser, so an unquoted value works and a quoted one
    would have mounted a relative directory called `~`.
    """
    with pytest.raises(ValueError):
        Settings.from_env(_sandbox_env(tmp_path, **{SANDBOX_CACHE_MOUNT_ENV: malformed}))


def test_the_malformed_cache_mount_error_is_actionable(tmp_path: Path) -> None:
    """Both sources named, the required shape shown, and the rejected value quoted back.

    A message naming only the environment variable would strand the operator whose value came from
    the file — and the file is the source they may have forgotten they wrote — so both are named
    from one string. The value is echoed because the interesting malformations are invisible in
    prose: a relative segment and a missing colon both read as "a path".
    """
    with pytest.raises(ValueError) as caught:
        Settings.from_env(_sandbox_env(tmp_path, **{SANDBOX_CACHE_MOUNT_ENV: "bad-value"}))
    message = str(caught.value)
    assert SANDBOX_CACHE_MOUNT_ENV in message, "the variable an operator would unset"
    assert "sandbox_cache_mount" in message, "the file key, for the operator who used the file"
    assert CONFIG_FILENAME in message, "and which file it is"
    assert "HOST_PATH:CONTAINER_PATH" in message, "the required shape"
    assert "absolute" in message, "the constraint that is not obvious from the shape"
    assert "/home/you/.m2:/root/.m2" in message, "a worked example"
    assert "'bad-value'" in message, "the value that was rejected"


def test_a_malformed_cache_mount_in_the_config_file_is_refused_too(tmp_path: Path) -> None:
    """The file is validated by the same parser, because a bad value keeps arriving from it.

    `_cache_mount` wraps `_text_setting`, so validation happens after resolution rather than per
    source — this is what pins that arrangement. `ValueError`, not `TypeError` or a container
    failure, because `cli.main` and `autonomous_agent/harness/abx_harness.py` both catch `ValueError` as a configuration
    error; anything else escapes as a traceback from a line that names neither the file nor the key.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nsandbox_cache_mount = "cache:/root/.m2"\n')
    with pytest.raises(ValueError, match="sandbox_cache_mount"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


def test_only_the_last_colon_separates_a_cache_mount(tmp_path: Path) -> None:
    """A host path may contain a colon; the parser splits with `rpartition`, not `split`.

    A colon is legal in a POSIX directory name and mandatory in a Windows drive path, and neither is
    this parser's business — but `split(":")` on such a value yields three parts and rejects a mount
    that a runtime accepts, turning a working configuration into a refusal at config time. Pinned
    because the check exists to refuse the malformed, and a check that also refuses the merely
    unusual has a second behaviour nobody chose.
    """
    s = Settings.from_env(
        _sandbox_env(tmp_path, **{SANDBOX_CACHE_MOUNT_ENV: "/host/odd:name/.m2:/root/.m2"})
    )
    assert s.sandbox_cache_mount == "/host/odd:name/.m2:/root/.m2", "kept verbatim, not re-joined"


def test_a_non_string_sandbox_value_in_the_file_is_refused_at_config_time(tmp_path: Path) -> None:
    """A TOML array or table under one of these keys is a malformed *file*, so it raises ValueError.

    The same discipline `lorekeeper_python` and `artifacts_dir` each have a test for, and it is not
    redundant with theirs: those two write the check inline while the three sandbox keys share
    `_text_setting`, so this is the only assertion that the shared helper kept it. Without the check
    a list reaches `roles/sandbox.py` and becomes an argv element, i.e. a container error far from
    the file that caused it — and `TypeError` is not what this module's callers catch.
    """
    for key in ("sandbox_container", "sandbox_image", "sandbox_cache_mount"):
        cfg = tmp_path / f"{key}.toml"
        cfg.write_text(f'lorekeeper_python = "/x"\n{key} = ["a", "b"]\n')
        with pytest.raises(ValueError, match=f"{key} in the config file must be a string"):
            Settings.from_env({"AA_CONFIG": str(cfg)})


def test_the_example_config_documents_every_top_level_key() -> None:
    """The template is normative, and this is what makes it so rather than merely aspirational.

    An operator copies `autonomous_agent.example.toml` to `autonomous_agent.toml`, so a key renamed or
    moved in the code without the file following is a documented setting that silently does nothing.
    The top-level keys are asserted together because they
    share one mechanism (`Settings.from_env` reading `file_config.get(...)`) and the file states, in
    prose, that this test holds it to that.

    `implement_code` is the one that changes what a run produces, and it is documented as
    off by default, so the file must say `false`.

    Each sandbox key is
    asserted twice over, as the file key the code looks up and as the environment variable that beats
    it, and the variables are spelled from the constants so that a rename on either side is a failure
    here rather than a documented variable nothing reads.

    `fan_out_developers` is held to the same two-sided
    assertion: it changes how
    many agents a run creates and what keys its ledger grows, so an operator who uncomments a key that
    resolves nothing would get the shape they did not ask for with nothing saying so. Its documented
    default reads `true`, and `max_concurrent_developers` and `developer_retries` are its counts.

    `segment_authoring`, `segment_batch` and `segment_width` decide how
    many model calls a role makes, how big each response is and how many detail segments the
    Architect authors at once; `distributed_research`,
    `max_concurrent_researchers`, `research_retries` and `research_timeout` decide how many paid
    conversations a design
    costs and whether a stalled Lorekeeper trace ends a job or the run's patience. The
    documented defaults are built here from the
    constants rather than retyped, so the template cannot say one number while the code says
    another.

    `test_preflight`
    (the baseline test run before the Developer, documented `true` like its constant) and
    `maven_cache_dir` (the host Maven repository the building containers mount, absent by default)
    have their two-sided assertion in `tests/unit/test_test_preflight.py`; `toolchain`
    (documented `"maven"`, the constant's default) and `npm_cache_dir` (the host npm cache the building
    containers mount under `node`, absent by default) have theirs in the toolchain block
    below. The file's count sentence says how it counts, and the count is derived here.
    """
    text = EXAMPLE_CONFIG.read_text()
    for key in (
        "lorekeeper_python",
        "artifacts_dir",
        "implement_code",
        "fan_out_developers",
        "sandbox_container",
        "sandbox_image",
        "sandbox_cache_mount",
        "segment_authoring",
        "segment_batch",
        "max_concurrent_developers",
        "developer_retries",
        "distributed_research",
        "max_concurrent_researchers",
        "research_retries",
        "research_timeout",
        "segment_width",
        "test_preflight",
        "maven_cache_dir",
        "toolchain",
        "npm_cache_dir",
        "estate_source",
    ):
        assert key in text, f"{key} is a top-level setting and must be documented"
    assert (
        f'#   toolchain = "{config.DEFAULT_TOOLCHAIN}"' in text
    ), "the documented default must match DEFAULT_TOOLCHAIN (maven, 02/11/2026)"
    assert config.TOOLCHAIN_ENV in text, "the environment variable that wins over the file"
    assert "#   npm_cache_dir = " in text, "with a worked path to copy, like maven_cache_dir"
    assert config.NPM_CACHE_DIR_ENV in text, "the environment variable that wins over the file"
    assert (
        "implement_code = false" in text
    ), "the documented default must match DEFAULT_IMPLEMENT_CODE"
    assert IMPLEMENT_CODE_ENV in text, "the environment variable that wins over the file"
    assert (
        "fan_out_developers = true" in text
    ), "the documented default must match DEFAULT_FAN_OUT_DEVELOPERS (True since 22/09/2026)"
    # The key line, in the template's `#   key = value` shape — its prose may still *name* the off
    # value as the way to one Developer, which is not the same as documenting it as the default.
    assert (
        "#   fan_out_developers = false" not in text
    ), "the pre-22/09/2026 default must not linger"
    assert FAN_OUT_DEVELOPERS_ENV in text, "the environment variable that wins over the file"
    assert (
        "segment_authoring = true" in text
    ), "the documented default must match DEFAULT_SEGMENT_AUTHORING"
    assert SEGMENT_AUTHORING_ENV in text, "the environment variable that wins over the file"
    assert "segment_batch = 3" in text, "the documented default must match DEFAULT_SEGMENT_BATCH"
    assert SEGMENT_BATCH_ENV in text, "the environment variable that wins over the file"
    assert (
        f"segment_width = {DEFAULT_SEGMENT_WIDTH}" in text
    ), "the documented default must match DEFAULT_SEGMENT_WIDTH (the fan-out cap, 28/09/2026)"
    assert SEGMENT_WIDTH_ENV in text, "the environment variable that wins over the file"
    assert (
        f"max_concurrent_developers = {DEFAULT_MAX_CONCURRENT_DEVELOPERS}" in text
    ), "the documented default must match DEFAULT_MAX_CONCURRENT_DEVELOPERS"
    assert MAX_CONCURRENT_DEVELOPERS_ENV in text, "the environment variable that wins over the file"
    assert (
        f"developer_retries = {DEFAULT_DEVELOPER_RETRIES}" in text
    ), "the documented default must match DEFAULT_DEVELOPER_RETRIES"
    assert DEVELOPER_RETRIES_ENV in text, "the environment variable that wins over the file"
    assert (
        f"distributed_research = {str(DEFAULT_DISTRIBUTED_RESEARCH).lower()}" in text
    ), "the documented default must match DEFAULT_DISTRIBUTED_RESEARCH (True, 23/09/2026)"
    assert DISTRIBUTED_RESEARCH_ENV in text, "the environment variable that wins over the file"
    assert (
        f"max_concurrent_researchers = {DEFAULT_MAX_CONCURRENT_RESEARCHERS}" in text
    ), "the documented default must match DEFAULT_MAX_CONCURRENT_RESEARCHERS"
    assert (
        MAX_CONCURRENT_RESEARCHERS_ENV in text
    ), "the environment variable that wins over the file"
    assert (
        f"research_retries = {DEFAULT_RESEARCH_RETRIES}" in text
    ), "the documented default must match DEFAULT_RESEARCH_RETRIES"
    assert RESEARCH_RETRIES_ENV in text, "the environment variable that wins over the file"
    assert (
        f"research_timeout = {DEFAULT_RESEARCH_TIMEOUT_S}" in text
    ), "the documented default must match DEFAULT_RESEARCH_TIMEOUT_S"
    assert RESEARCH_TIMEOUT_ENV in text, "the environment variable that wins over the file"
    assert (
        f"max_soft_refusals = {DEFAULT_MAX_SOFT_REFUSALS}" in text
    ), "the documented default must match DEFAULT_MAX_SOFT_REFUSALS (3, 01/10/2026, AA-293)"
    assert MAX_SOFT_REFUSALS_ENV in text, "the environment variable that wins over the file"
    assert "All forty-one keys above are top level" in text, (
        "the file's own count of its top-level keys is part of what this test holds normative; a "
        "new key with a sentence still saying the old number is the drift this test exists to catch"
    )
    assert (
        "All nineteen keys above are top level" not in text
    ), "the pre-02/11/2026 count must not linger"
    assert (
        "All twenty-four keys above are top level" not in text
    ), "the count before AA-415 (estate_source, 02/11/2026) must not linger"
    assert (
        "All twenty-five keys above are top level" not in text
    ), "the count before AA-452 (the two child-context keys, 05/11/2026) must not linger"
    assert (
        "All twenty-seven keys above are top level" not in text
    ), "the count before AA-504 (emits_lookup_max, 06/11/2026) must not linger"
    assert (
        "All twenty-eight keys above are top level" not in text
    ), "the count before AA-507 (blast_radius_prefetch_max, 06/11/2026) must not linger"
    assert (
        "All twenty-nine keys above are top level" not in text
    ), "the count before AA-637 (emits_lookup_design_max, 10/11/2026) must not linger"
    assert (
        "All thirty keys above are top level" not in text
    ), "the count before AA-639 (estate_names_file, 10/11/2026) must not linger"
    assert (
        "All thirty-one keys above are top level" not in text
    ), "the count before orchestrator_runtime_arn must not linger"
    assert (
        "All thirty-two keys above are top level" not in text
    ), "the count before the eight document and flow settings must not linger"
    assert (
        "All forty keys above are top level" not in text
    ), "the count before held_request_seconds must not linger"
    # The count is derived, not asserted from memory: every documented key is a `#   <key> = <value>`
    # line, and the sentence says it counts those.
    assert len(re.findall(r"^#   [a-z_]+ = ", text, re.MULTILINE)) == 41
    for env_var in (SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV, SANDBOX_CACHE_MOUNT_ENV):
        assert env_var in text, f"{env_var} wins over the file and must be documented"
    # The keys are documented as commented-out *examples*, not as a table, so the shape an operator
    # uncomments has to be the top-level one the code reads. `[sandbox]` would parse and resolve
    # nothing.
    assert "[sandbox]" not in text, "the sandbox keys are top level, not a table"
    assert "sandbox_cache_mount = " in text, "with a worked HOST:CONTAINER value to copy"
    # The roles the file lists must be the roles that exist, or an operator writes a table nothing
    # reads. `architect_review` may be *mentioned* in the file's prose, but not as
    # one of the roles on offer.
    assert "Roles: business, architect_design, developer." in text
    for role in ROLE_TIERS:
        assert f"[models.{role}]" in text, role


def test_a_fresh_ledger_records_a_model_for_exactly_the_roles_that_exist(tmp_path: Path) -> None:
    """`models_by_role` is the run's own record of what it ran on, so it must match `ROLE_TIERS`.

    Recorded rather than re-derived because Strands stores no model id on any result or metrics object,
    so configuration is the only source for it — and configuration is mutable. A cost figure computed
    later by re-reading `autonomous_agent.toml` prices the run against whatever the file says *then*.

    Asserted here rather than in `test_ledger.py` because the failure it catches is a *config* change:
    a fifth key in this map is a role resolving a model that no graph node invokes, and four keys where
    the graph has five would leave a role priced at nothing.
    """
    from autonomous_agent.ledger import new_run

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "session-model",
        }
    )
    ledger = new_run(settings, "run-1")
    # The role defaults, not the session model.
    assert ledger["models_by_role"] == ROLE_MODEL_DEFAULTS
    assert set(ledger["models_by_role"]) == set(ROLE_TIERS)
    assert "architect_review" not in ledger["models_by_role"]


def test_the_read_timeout_is_set_explicitly_and_is_generous() -> None:
    """The read timeout is stated explicitly, and it is generous.

    The architect is the heaviest call the
    pipeline makes: a large system prompt, the whole requirements document, the Lorekeeper
    tool schemas, and `max_tokens` bounding thinking *plus* response text; a short read timeout
    loses that call to consecutive `ReadTimeoutError`s.

    `BedrockModel` applies its own `read_timeout=120` only when it builds its botocore config from
    scratch, and **merges** a caller-supplied one instead - so passing a config for any other reason
    silently drops the timeout to botocore's 60 s. Stating it here means the value cannot depend on
    which branch of that merge ran.
    """
    model = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {})["architect_design"]
    # This role's default is `DEFAULT_READ_TIMEOUT_BY_ROLE`'s 900 and
    # `DEFAULT_READ_TIMEOUT_S` (600) is every other role's; the role's default 80,000-token ceiling
    # floors the 900 to 1,454 s. The value is stated, generous, and reaches the botocore config
    # rather than the SDK's merge.
    assert model.read_timeout == 1454
    assert model.kwargs("us-east-1")["boto_client_config"].read_timeout == 1454


def test_the_read_timeout_leaves_the_retry_layer_alone() -> None:
    """Only `read_timeout` is set, deliberately.

    This pipeline already owns model-call retries (`roles.retry.build_model_retry`, 6 attempts with
    backoff) where each attempt is traced and attributed to a role. A botocore retry policy
    underneath would make one logged attempt mean an unknown number of paid calls - the same
    accounting failure `GuardrailViolation.usage` exists for, one layer down.
    """
    config = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {})["business"].kwargs(
        "us-east-1"
    )
    assert config["boto_client_config"].retries is None


def test_the_read_timeout_is_overridable_per_role_and_globally() -> None:
    """Same highest-wins precedence as every other model setting, and no absent case: the parameter
    is always sent, so there is no third state to express.

    Every value here clears `thinking_read_timeout_floor` (654 s at the
    32,000-token ceiling), because the floor applies after the ladder to every role and a
    value below it would make this test measure the floor rather than the precedence.
    """
    env = {
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
        # The 32,000 ceiling these values are chosen against (the
        # role default is 80,000, whose 1,454 s floor would mask the precedence).
        "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS),
        "AA_READ_TIMEOUT": "800",
        # Not "900": that is the Architect's code default, and would not
        # tell the per-role variable apart from the default it overrides.
        "AA_READ_TIMEOUT_ARCHITECT_DESIGN": "1200",
    }
    resolved = resolve_models(env, {})
    assert resolved["architect_design"].read_timeout == 1200
    assert resolved["developer"].read_timeout == 800

    file_config = {
        "models": {"default": "m", "read_timeout": 720, "developer": {"read_timeout": 1100}}
    }
    from_file = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS)}, file_config
    )
    assert from_file["business"].read_timeout == 720
    assert from_file["developer"].read_timeout == 1100


def test_the_read_timeout_stays_well_inside_the_graphs_own_budget() -> None:
    """A genuinely hung call must fail inside the run rather than consuming it: the graph's budget is
    3,600 s and one stalled read must not be able to spend the whole of it."""
    settings = Settings.from_env(
        {"LOREKEEPER_PYTHON": "/usr/bin/python3", "ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}
    )
    assert settings.model_for("architect_design").read_timeout < settings.execution_timeout_seconds


def test_architect_read_timeout_defaults_to_900_and_other_roles_to_the_floor(
    tmp_path: Path,
) -> None:
    """The one role whose default differs, and the difference is code rather than an env line.

    The Solutions-Architect's design call carries the largest context and the longest silent
    thinking gap, so `DEFAULT_READ_TIMEOUT_BY_ROLE` names exactly that one
    role, and every other role keeps `DEFAULT_READ_TIMEOUT_S`, which is 600. A default in code is
    one the suite can see; a line in an untracked env file is not.

    `DEFAULT_READ_TIMEOUT_S` is what the ladder resolves, and
    `thinking_read_timeout_floor` raises it to 654 s:
    32,000 tokens at 60 tokens/s plus the prefill headroom. The Architect's 900 is
    above the floor at 32,000 tokens; at an 80,000-token
    ceiling the Architect's floor is 1,454 s.
    """
    assert DEFAULT_READ_TIMEOUT_BY_ROLE == {"architect_design": 900}
    assert DEFAULT_READ_TIMEOUT_S == 600

    # At the role defaults' 80,000-token ceiling every role reads the 1,454 s
    # floor, the Architect's 900 included; the 900 and the 654 below hold at the 32,000 ceiling.
    defaults = resolve_models({}, {})
    for role in ROLE_TIERS:
        # No role default is clamped below it, so every role reads the 80,000 floor.
        assert defaults[role].read_timeout == thinking_read_timeout_floor(80000), role
    resolved = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS)}, {}
    )
    assert resolved["architect_design"].read_timeout == 900
    floored = thinking_read_timeout_floor(DEFAULT_MAX_TOKENS)
    assert floored == 654
    for role in ROLE_TIERS:
        if role != "architect_design":
            assert (
                resolved[role].read_timeout == floored
            ), f"{role}: DEFAULT_READ_TIMEOUT_S, raised to the floor"
    # The value reaches the wire, and the `Settings` path resolves through
    # the same function - `AA_CONFIG` points at no file so the machine's toml cannot interfere.
    architect = resolved["architect_design"].kwargs("us-east-1")["boto_client_config"]
    assert architect.read_timeout == 900
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/usr/bin/python3",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
            "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS),
            "AA_CONFIG": str(tmp_path / "no-such.toml"),
        }
    )
    assert settings.model_for("architect_design").read_timeout == 900
    assert settings.model_for("developer").read_timeout == floored


def test_env_and_toml_still_win_over_the_per_role_default() -> None:
    """Where the per-role code default sits in the ladder, one level at a time.

    After `AA_READ_TIMEOUT_<ROLE>`, the `[models.<role>]` table and `AA_READ_TIMEOUT`;
    before `[models] read_timeout` and `DEFAULT_READ_TIMEOUT_S`. Every value below is neither 600
    nor 900, so a pass cannot be one default wearing another source's name, and
    every value clears the 654 s floor, for the reason in
    `test_the_read_timeout_is_overridable_per_role_and_globally`. The fourth case is the
    ordering's one consequence worth stating: a file-wide `[models] read_timeout` sets the roles that
    have no code default and leaves the Architect at its 900 — an operator who wants the Architect
    at the file's value names the role, as the second case does.
    """
    # Pinned to the 32,000 ceiling the values are chosen against.
    base = {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS)}

    # 1. The per-role variable wins (`AA_READ_TIMEOUT_ARCHITECT_DESIGN=1200`).
    per_role_env = resolve_models({**base, "AA_READ_TIMEOUT_ARCHITECT_DESIGN": "1200"}, {})
    assert per_role_env["architect_design"].read_timeout == 1200

    # 2. The per-role table wins.
    per_role_file = resolve_models(base, {"models": {"architect_design": {"read_timeout": 1450}}})
    assert per_role_file["architect_design"].read_timeout == 1450

    # 3. The global variable wins: `AA_READ_TIMEOUT` is "every role", the Architect included.
    global_env = resolve_models({**base, "AA_READ_TIMEOUT": "800"}, {})
    assert global_env["architect_design"].read_timeout == 800
    assert global_env["developer"].read_timeout == 800

    # 4. The file-wide default does not: it applies to the roles below the per-role default.
    file_default = resolve_models(base, {"models": {"read_timeout": 720}})
    assert file_default["architect_design"].read_timeout == 900
    assert file_default["developer"].read_timeout == 720
    assert file_default["business"].read_timeout == 720


# --- `thinking_display`: thinking that is visible is not silence. ---


def test_thinking_is_summarised_on_the_wire_for_every_role_by_default() -> None:
    """Thinking is summarised on the wire, so a read timeout bounds real silence.

    With **no** `thinking` field a model puts nothing at all on the socket while it thinks, then
    delivers the whole reasoning block in one event: the largest inter-event gap is the entire
    thinking phase, which turns a read timeout into a cap on how long a role may think. With
    `"summarized"` summary deltas flow throughout the call.

    Every role, not just the Architect: a long thought is possible in any of them.
    """
    assert DEFAULT_THINKING_DISPLAY == "summarized"
    resolved = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {})
    for role in ROLE_TIERS:
        if not adaptive_thinking_capable(resolved[role].id):
            # A model that refuses adaptive thinking (Haiku): the display is
            # dropped, noted, and no `additional_request_fields` at all.
            assert resolved[role].thinking_display == "", role
            assert resolved[role].thinking_note == "thinking_unsupported: haiku", role
            assert "additional_request_fields" not in resolved[role].kwargs("us-east-1"), role
            continue
        assert resolved[role].thinking_display == "summarized", role
        fields = resolved[role].kwargs("us-east-1")["additional_request_fields"]
        # `type: "adaptive"` is what these models already do with the field absent, and the only
        # shape they accept - `budget_tokens` is refused. So this request adds
        # the `display` and changes nothing else about how the role thinks. A
        # role with a default effort carries its `output_config` beside it.
        expected: dict[str, object] = {"thinking": {"type": "adaptive", "display": "summarized"}}
        if role in ROLE_EFFORT_DEFAULTS:
            expected["output_config"] = {"effort": ROLE_EFFORT_DEFAULTS[role]}
        assert fields == expected, role


def test_the_thinking_display_is_overridable_per_role_and_globally() -> None:
    """The same four-source, highest-wins ladder as prompt caching, for the same reason: a deployment
    tunes the heaviest role without moving every role. Each case asserts a *second* role too, so a
    pass cannot be one source wearing another's name."""
    per_role_env = resolve_models(
        {
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
            f"{THINKING_DISPLAY_ENV}_ARCHITECT_DESIGN": "omitted",
        },
        {},
    )
    assert per_role_env["architect_design"].thinking_display == "omitted"
    assert per_role_env["developer"].thinking_display == "summarized"

    per_role_file = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"},
        {"models": {"architect_design": {"thinking_display": "omitted"}}},
    )
    assert per_role_file["architect_design"].thinking_display == "omitted"
    assert per_role_file["developer"].thinking_display == "summarized"
    # Business has no table of its own and reads the default display.
    assert per_role_file["business"].thinking_display == "summarized"

    global_env = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", THINKING_DISPLAY_ENV: "omitted"}, {}
    )
    assert all(
        model.thinking_display == ("omitted" if adaptive_thinking_capable(model.id) else "")
        for model in global_env.values()
    )

    # The per-role variable wins over the global one, which is the only ordering in this ladder
    # an operator can get wrong in a single command line.
    both = resolve_models(
        {
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
            THINKING_DISPLAY_ENV: "omitted",
            f"{THINKING_DISPLAY_ENV}_DEVELOPER": "summarized",
        },
        {},
    )
    assert both["developer"].thinking_display == "summarized"
    assert both["architect_design"].thinking_display == "omitted"


def test_the_thinking_field_can_be_turned_off_entirely() -> None:
    """`none` (or `off`) sends **no** `thinking` key at all - the
    escape hatch for a model or a gateway that rejects the key. Absent has to be
    expressible, the discipline `temperature=None` and `prompt_cache=False` already follow: off means
    a request without the key, not a null setting the provider still reads.
    """
    for word in ("none", "off", " NONE "):
        resolved = resolve_models(
            {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", THINKING_DISPLAY_ENV: word}, {}
        )
        model = resolved["business"]
        assert model.thinking_display == ""
        # Business's role-default effort (`medium`) is the only field left; no
        # `thinking` key is sent.
        assert model.kwargs("us-east-1")["additional_request_fields"] == {
            "output_config": {"effort": "medium"}
        }

    from_file = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {"models": {"thinking_display": "none"}}
    )
    assert from_file["developer"].thinking_display == ""


def test_an_unreadable_thinking_display_raises_rather_than_defaulting() -> None:
    """`_flag`'s argument, sharpened by what this setting does. A typo that fell through to the
    default would be harmless in one direction and would silently send no thinking display in the
    other, and the two are indistinguishable from inside `resolve_models` - so both raise. An
    *empty* value is unset rather than off, the reading every `or` chain in this module already gives
    an empty environment variable.
    """
    assert THINKING_DISPLAYS == {"summarized", "omitted"}
    for bad in ("summarised", "ommitted", "streaming", "true"):
        with pytest.raises(ValueError, match="must be one of"):
            resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", THINKING_DISPLAY_ENV: bad}, {})
    # "streaming" above is not an invented typo: Bedrock itself refuses it, naming the two values it
    # takes, so the allowlist is the provider's rather than this repo's taste.
    with pytest.raises(ValueError, match=r"\[models\] thinking_display must be a string"):
        resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {"models": {"thinking_display": 3}})

    unset = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", THINKING_DISPLAY_ENV: "  "}, {})
    assert unset["developer"].thinking_display == "summarized"


def test_every_read_timeout_covers_the_output_ceiling_whatever_the_display() -> None:
    """The read timeout covers the output ceiling, whatever the display.

    `max_tokens` bounds thinking *plus* response text, so a role may send nothing for as long as its
    whole output ceiling takes to generate: the ceiling and the timeout are one setting in two halves.
    80,000 tokens at 70
    tokens/s is 1,143 s, so under a 900 s timeout that call could not finish inside its own timeout.
    The floor reconciles the halves: the timeout is
    **raised** to cover the ceiling, never lowered, and an explicit value above the floor is left
    alone - `MIN_MODEL_RETRY_ATTEMPTS`'s argument, that this function resolves configuration and does
    not end runs.

    **Whatever the display**: summarising shortens the gaps between socket reads without
    bounding them - a summary is far shorter than the thinking behind it - so the ceiling is the only
    bound that holds either way.
    """
    assert thinking_read_timeout_floor(80_000) == 1_454
    assert thinking_read_timeout_floor(80_000) > 900, "the halted runs' pair, now impossible"
    assert (
        thinking_read_timeout_floor(0) == READ_TIMEOUT_PREFILL_HEADROOM_S
    ), "the ceiling buys the silence; the headroom is for the prefill, which a rate does not cover"
    assert thinking_read_timeout_floor(MIN_OUTPUT_TOKENS_PER_S + 1) == (
        2 + READ_TIMEOUT_PREFILL_HEADROOM_S
    ), "rounded up: a timeout one second short of the budget is the failure being removed"

    env = {
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
        "AA_MAX_TOKENS": "80000",
        "AA_READ_TIMEOUT_ARCHITECT_DESIGN": "900",
    }
    # An 80,000-token ceiling with a 900 s timeout is impossible on every display - including the
    # default.
    for display in (None, "summarized", "omitted", "none"):
        resolved = resolve_models(
            env if display is None else {**env, THINKING_DISPLAY_ENV: display}, {}
        )
        assert resolved["architect_design"].read_timeout == 1_454, display
        assert resolved["developer"].read_timeout == 1_454, display
        # And it reaches the wire, not just the dataclass.
        config_out = resolved["architect_design"].kwargs("us-east-1")["boto_client_config"]
        assert config_out.read_timeout == 1_454, display

    # Raised, never lowered: an operator who already allowed more than the ceiling keeps it.
    # The Architect is floored here, because `AA_READ_TIMEOUT_ARCHITECT_DESIGN=900` above wins
    # over the global 3,000 for that role - the floor applies to whatever the ladder resolved, per
    # role, and does not reach across roles.
    generous = resolve_models({**env, "AA_READ_TIMEOUT": "3000"}, {})
    assert generous["developer"].read_timeout == 3_000
    assert generous["architect_design"].read_timeout == 1_454

    # And the default ceiling raises the roles that take `DEFAULT_READ_TIMEOUT_S`: same arithmetic,
    # 32,000 tokens at 60 tokens/s plus the prefill headroom, which 600 s did not cover.
    plain = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MAX_TOKENS": "32000"}, {})
    assert plain["developer"].read_timeout == 654
    assert plain["architect_design"].read_timeout == 900, "already above the floor at 32,000"
    # The role defaults' 80,000-token ceiling floors every role at 1,454 s.
    role_defaults = resolve_models({}, {})
    assert role_defaults["developer"].read_timeout == 1_454
    assert role_defaults["architect_design"].read_timeout == 1_454


# --- `retry_attempts` ---


def test_the_retry_bound_defaults_to_one_call_retried_once() -> None:
    """Default 2: one call, retried once.

    The bound is a knob rather than a hard-coded constant: a deployment that loses calls to
    consecutive `ReadTimeoutError`s
    (`test_the_read_timeout_is_set_explicitly_and_is_generous`, above) raises it, and 2 is the cheap
    default.
    """
    resolved = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"}, {})
    assert DEFAULT_MODEL_RETRY_ATTEMPTS == 2
    assert all(model.retry_attempts == 2 for model in resolved.values())


def test_the_retry_bound_is_overridable_per_role_and_globally() -> None:
    """Same five-level precedence as `max_tokens`, and for the same reason: a
    deployment tunes the heaviest role without moving every role."""
    env = {
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
        "AA_MODEL_RETRY_ATTEMPTS": "4",
        "AA_MODEL_RETRY_ATTEMPTS_ARCHITECT_DESIGN": "8",
    }
    resolved = resolve_models(env, {})
    assert resolved["architect_design"].retry_attempts == 8, "the per-role variable wins"
    assert resolved["developer"].retry_attempts == 4, "and the global one covers the rest"

    # The second argument is the whole `file_config`, so the table nests under `models` — the shape
    # `autonomous_agent.toml` actually has, `[models]` and `[models.architect_design]`.
    from_file = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m"},
        {"models": {"retry_attempts": 3, "architect_design": {"retry_attempts": 7}}},
    )
    assert from_file["architect_design"].retry_attempts == 7
    assert from_file["business"].retry_attempts == 3


def test_a_retry_bound_below_one_is_corrected_rather_than_obeyed() -> None:
    """`0` would mean "never call the model", which is not a retry policy — it would fail every run at
    its first call, silently and for every role at once. A misconfiguration must cost a retry, never the
    run, so it is clamped to the floor rather than refused: unlike the sandbox keys, an out-of-range
    attempt count has an obviously correct nearest meaning.
    """
    for raw in ("0", "-5"):
        resolved = resolve_models(
            {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MODEL_RETRY_ATTEMPTS": raw}, {}
        )
        assert resolved["business"].retry_attempts == MIN_MODEL_RETRY_ATTEMPTS == 1


def test_an_unreadable_retry_bound_falls_back_to_the_default() -> None:
    """`resolve_models` resolves configuration and does not end runs, so a non-numeric value is the
    default rather than a raise — the same call `read_timeout` and `max_tokens` make."""
    resolved = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MODEL_RETRY_ATTEMPTS": "loads"}, {}
    )
    assert resolved["business"].retry_attempts == DEFAULT_MODEL_RETRY_ATTEMPTS


def test_the_retry_bound_is_not_sent_to_the_bedrock_client() -> None:
    """It configures this pipeline's retry hook, not the model client. `RoleModel.kwargs` must not
    grow it: botocore has its own `retries` key and setting that is a different decision, deliberately
    left to botocore (`test_the_read_timeout_leaves_the_retry_layer_alone`)."""
    model = resolve_models(
        {"ANTHROPIC_DEFAULT_OPUS_MODEL": "m", "AA_MODEL_RETRY_ATTEMPTS": "9"}, {}
    )["business"]
    assert model.retry_attempts == 9
    assert "retry_attempts" not in model.kwargs("us-east-1")


# --- bound_context: the switch on the ContextBounder hook ---------------------------------------------


def test_bound_context_defaults_on_reads_env_and_toml_and_refuses_a_misspelling(
    tmp_path: Path,
) -> None:
    """On by default, both sources, highest wins, misspelling refused — `implement_code`'s shape.

    The switch exists so the harness can measure the hook's effect on one trial, so the failure that
    matters is the mirror of `implement_code`'s: `AA_BOUND_CONTEXT=flase` falling through to the
    default would run the bounded shape for an operator who asked for the unbounded one, and the two
    trials would then differ in nothing while claiming to differ in this.
    """
    from autonomous_agent.config import BOUND_CONTEXT_ENV, DEFAULT_BOUND_CONTEXT

    assert DEFAULT_BOUND_CONTEXT is True
    assert BOUND_CONTEXT_ENV == "AA_BOUND_CONTEXT"
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert Settings.from_env(base).bound_context is True
    assert Settings(lorekeeper_python=Path("/x")).bound_context is True
    assert Settings.from_env({**base, BOUND_CONTEXT_ENV: "0"}).bound_context is False
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nbound_context = false\n')
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).bound_context is False
    assert Settings.from_env({"AA_CONFIG": str(cfg), BOUND_CONTEXT_ENV: "1"}).bound_context is True
    with pytest.raises(ValueError, match=BOUND_CONTEXT_ENV):
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", BOUND_CONTEXT_ENV: "flase"})
    cfg.write_text('lorekeeper_python = "/x"\nbound_context = "nope"\n')
    with pytest.raises(ValueError, match="bound_context in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


# --- segment_authoring: the switch on segmented authoring, its batch size and its per-segment
# --- output ceiling -----------------------------------------------------------------------------------


def test_segment_authoring_defaults_on_and_is_a_strict_boolean(tmp_path: Path) -> None:
    """On by default, both sources, highest wins, misspelling refused — `bound_context`'s shape.

    This is the same
    two-source, highest-wins, `_flag`-parsed boolean, and the failure it has to refuse is the same
    one sharpened by what this setting decides. With it on, a role emits its artifact as a sketch
    call plus one detail call per batch; with it off, it emits the whole artifact in one response. So
    `AA_SEGMENT_AUTHORING=flase` falling through to the default would run the segmented path for an
    operator measuring the single-response one, and the two trials would differ in nothing while
    claiming to differ in this.
    """
    from autonomous_agent.config import DEFAULT_SEGMENT_AUTHORING, SEGMENT_AUTHORING_ENV

    assert DEFAULT_SEGMENT_AUTHORING is True
    assert SEGMENT_AUTHORING_ENV == "AA_SEGMENT_AUTHORING"
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert Settings.from_env(base).segment_authoring is True
    assert Settings(lorekeeper_python=Path("/x")).segment_authoring is True
    assert Settings.from_env({**base, SEGMENT_AUTHORING_ENV: "0"}).segment_authoring is False
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nsegment_authoring = false\n')
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).segment_authoring is False
    assert (
        Settings.from_env({"AA_CONFIG": str(cfg), SEGMENT_AUTHORING_ENV: "1"}).segment_authoring
        is True
    )
    with pytest.raises(ValueError, match=SEGMENT_AUTHORING_ENV):
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", SEGMENT_AUTHORING_ENV: "flase"})
    cfg.write_text('lorekeeper_python = "/x"\nsegment_authoring = "nope"\n')
    with pytest.raises(ValueError, match="segment_authoring in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


def test_segment_batch_defaults_to_three_and_rejects_zero(tmp_path: Path) -> None:
    """Three items per detail call, both sources, highest wins — and 0 raises rather than resolving.

    Zero is not a smaller batch, it is no batch: an engine that emits the items three at a time
    would emit none of them, so a `Design` assembled from the batches would be missing every story
    while every call reported success. That is the one value here that turns a configuration mistake
    into an artifact nobody can see is wrong, so it is refused at configuration time and named with
    its source, the way `sandbox_cache_mount` refuses a malformed mount. A non-numeric value raises
    for the same reason; an *empty* value is unset, as everywhere else in this module.
    """
    from autonomous_agent.config import DEFAULT_SEGMENT_BATCH, SEGMENT_BATCH_ENV

    assert DEFAULT_SEGMENT_BATCH == 3
    assert SEGMENT_BATCH_ENV == "AA_SEGMENT_BATCH"
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert Settings.from_env(base).segment_batch == 3
    assert Settings(lorekeeper_python=Path("/x")).segment_batch == 3
    assert Settings.from_env({**base, SEGMENT_BATCH_ENV: "5"}).segment_batch == 5
    assert Settings.from_env({**base, SEGMENT_BATCH_ENV: ""}).segment_batch == 3
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nsegment_batch = 4\n')
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).segment_batch == 4
    assert Settings.from_env({"AA_CONFIG": str(cfg), SEGMENT_BATCH_ENV: "2"}).segment_batch == 2
    for raw in ("0", "-1"):
        with pytest.raises(ValueError, match=SEGMENT_BATCH_ENV):
            Settings.from_env({**base, SEGMENT_BATCH_ENV: raw})
    with pytest.raises(ValueError, match=SEGMENT_BATCH_ENV):
        Settings.from_env({**base, SEGMENT_BATCH_ENV: "three"})
    cfg.write_text('lorekeeper_python = "/x"\nsegment_batch = 0\n')
    with pytest.raises(ValueError, match="segment_batch in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\nsegment_batch = true\n')
    with pytest.raises(ValueError, match="segment_batch in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


def test_segment_width_defaults_to_the_fan_out_cap_and_refuses_zero_and_bool(
    tmp_path: Path,
) -> None:
    """How many of the design's detail segments the Architect authors at once.

    The default is the fan-out's own cap, `DEFAULT_MAX_CONCURRENT_DEVELOPERS`, so a decoupled design
    fans out fully unless the operator says otherwise; both sources are read, the environment wins, an
    empty value is unset. Zero is refused for `segment_batch`'s reason - a width of zero is not a
    narrower pool but no pool, an engine that starts no detail call while the sketch reports success -
    and a `bool` is refused because `segment_width = true` in a file would otherwise read as a width of
    one.
    """
    from autonomous_agent.config import DEFAULT_SEGMENT_WIDTH, SEGMENT_WIDTH_ENV

    assert DEFAULT_SEGMENT_WIDTH == DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10
    assert SEGMENT_WIDTH_ENV == "AA_SEGMENT_WIDTH"
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert Settings.from_env(base).segment_width == 10
    assert Settings(lorekeeper_python=Path("/x")).segment_width == 10
    assert Settings.from_env({**base, SEGMENT_WIDTH_ENV: "3"}).segment_width == 3
    assert Settings.from_env({**base, SEGMENT_WIDTH_ENV: ""}).segment_width == 10
    cfg = tmp_path / "c.toml"
    cfg.write_text('lorekeeper_python = "/x"\nsegment_width = 2\n')
    assert Settings.from_env({"AA_CONFIG": str(cfg)}).segment_width == 2
    assert Settings.from_env({"AA_CONFIG": str(cfg), SEGMENT_WIDTH_ENV: "4"}).segment_width == 4
    for raw in ("0", "-1", "two"):
        with pytest.raises(ValueError, match=SEGMENT_WIDTH_ENV):
            Settings.from_env({**base, SEGMENT_WIDTH_ENV: raw})
    cfg.write_text('lorekeeper_python = "/x"\nsegment_width = true\n')
    with pytest.raises(ValueError, match="segment_width in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\nsegment_width = 0\n')
    with pytest.raises(ValueError, match="segment_width in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})


def test_a_segment_model_drops_max_tokens_and_the_read_timeout_floor_with_it(
    tmp_path: Path,
) -> None:
    """A segment's ceiling is the segment's, not the artifact's — and the floor follows it down.

    At a role's 80,000-token ceiling `thinking_read_timeout_floor` resolves to 1,454 s. A segment
    emits one batch of stories, so its ceiling is `DEFAULT_SEGMENT_MAX_TOKENS` and the timeout that
    covers it follows from the same formula.

    Everything else about the role is kept: the model id, the temperature, the prompt-cache and
    thinking-display settings and the retry bound are the role's own, because a segment is the same
    role making a smaller call and not a different model. The role's own `RoleModel` is untouched —
    it is frozen, and the single-response path (`segment_authoring` off) resolves it.
    """
    from autonomous_agent.config import DEFAULT_SEGMENT_MAX_TOKENS

    assert DEFAULT_SEGMENT_MAX_TOKENS == 64_000
    base = {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "no-such.toml"),
        # The tier variables, not the session model (the role defaults sit
        # above it), and the 32,000 ceiling the figures below hold at.
        "AA_AUTHORITY_MODEL": "m",
        "AA_IMPLEMENTER_MODEL": "m",
        "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS),
        "AA_TEMPERATURE": "0.2",
        "AA_PROMPT_CACHE": "false",
        "AA_MODEL_RETRY_ATTEMPTS": "4",
    }
    settings = Settings.from_env(base)
    floor = thinking_read_timeout_floor(DEFAULT_SEGMENT_MAX_TOKENS)
    assert floor == 1187
    # At the default the role's own 32,000 (`DEFAULT_MAX_TOKENS`) clamps the 64,000
    # constant, so a default segment reads 32,000 and the 654 s that ceiling implies.
    # The segment's ceiling and the floor that follows it are the two fields that move,
    # and nothing else does; the figures are the clamp's (`segment_response_tokens`).
    effective = min(DEFAULT_MAX_TOKENS, DEFAULT_SEGMENT_MAX_TOKENS)
    effective_floor = thinking_read_timeout_floor(effective)
    assert (effective, effective_floor) == (32_000, 654)
    for role in ROLE_TIERS:
        role_model = settings.model_for(role)
        segment = settings.segment_model(role)
        assert segment.max_tokens == effective, role
        assert segment.read_timeout == effective_floor, role
        assert effective_floor <= segment.read_timeout <= role_model.read_timeout, role
        # Only the two fields move.
        assert segment.id == role_model.id == "m", role
        assert segment.temperature == role_model.temperature == 0.2, role
        assert segment.prompt_cache is role_model.prompt_cache is False, role
        assert segment.thinking_display == role_model.thinking_display, role
        assert segment.retry_attempts == role_model.retry_attempts == 4, role
        assert segment.unset_reason == role_model.unset_reason, role
        # The role's own model is unchanged, so the single-response path resolves it.
        assert settings.model_for(role).max_tokens == DEFAULT_MAX_TOKENS, role
        assert segment.kwargs("us-east-1")["max_tokens"] == effective, role

    # A role with a bigger ceiling: 80,000 tokens floors the
    # role's timeout at 1,454 s, and its segments read 1,187 s - the role is
    # above the 64,000 constant, so its segments read the constant and the floor it implies.
    raised = Settings.from_env({**base, "AA_MAX_TOKENS_ARCHITECT_DESIGN": "80000"})
    assert raised.model_for("architect_design").read_timeout == 1454
    assert raised.segment_model("architect_design").read_timeout == floor

    # A role configured *below* the segment floor keeps its own timeout: this resolves a ceiling and
    # does not raise a value an operator set, and `resolve_models` has already applied its own floor.
    lowered = Settings(
        lorekeeper_python=Path("/x"),
        models={"business": config.RoleModel(id="m", read_timeout=120)},
    )
    assert lowered.segment_model("business").read_timeout == 120


def test_the_built_model_carries_the_floor_the_roles_largest_actual_call_implies(
    tmp_path: Path,
) -> None:
    """`segment_model`'s other half, resolved per role rather than by the setting alone.

    `read_timeout` is constructor-only on `BedrockConfig`, so `nodes/segments.py` can apply the
    per-segment `max_tokens` and nothing else; the timeout has to be right when the `BedrockModel` is
    *built*. Building is once per run, and a segmented role does not only make segment calls — so the
    figure the floor is computed from is `largest_response_tokens`, the largest single response that
    role can still be asked for on *this* run, and the two branches that matter are asserted here:
    every Architect call is a segment call, and an implementing Developer writes code in one
    un-segmented call at the role's own ceiling. Lowering the Developer to the segment floor there
    would put `read_timeout` below `max_tokens / 60 tok/s` — a pair that times itself out.

    `max_tokens` is deliberately *not* lowered at construction: the code phase needs the role's own
    ceiling, and the segment ceiling is applied per call by `segments._size_for_one_batch`.
    """
    from autonomous_agent.config import DEFAULT_SEGMENT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS

    base = {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "no-such.toml"),
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
        # The 32,000 ceiling the figures below hold at.
        "AA_MAX_TOKENS": str(DEFAULT_MAX_TOKENS),
    }
    segment_floor = thinking_read_timeout_floor(DEFAULT_SEGMENT_MAX_TOKENS)
    own_floor = thinking_read_timeout_floor(DEFAULT_MAX_TOKENS)
    # The *effective* sketch ceiling at the default: the role's own 32,000 clamps the constant, which is
    # 80,000 - its own floor reads 1,454 s.
    sketch_floor = thinking_read_timeout_floor(min(DEFAULT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS))
    # The segment floor reads 1,187 s at the 64,000 constant.
    assert (segment_floor, sketch_floor, own_floor) == (1187, 654, 654)
    assert thinking_read_timeout_floor(DEFAULT_SKETCH_MAX_TOKENS) == 1454

    plan_only = Settings.from_env({**base, SEGMENT_AUTHORING_ENV: "1", IMPLEMENT_CODE_ENV: "0"})
    # The segmented Architect's largest call is its sketch: the whole design minus
    # its stories.
    assert plan_only.largest_response_tokens("architect_design") == min(
        DEFAULT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS
    )
    # At the default 32,000 ceiling the sketch ceiling *is* the role's, so the role is built unchanged
    # (its own read timeout, at or above the sketch floor); the lowering shows where the role is
    # configured above 32,000 - the `raised` case below.
    assert plan_only.built_model("architect_design") == plan_only.model_for("architect_design")
    assert plan_only.built_model("architect_design").read_timeout >= sketch_floor
    # A plan-only Developer's only artifact is the plan, and the plan is segmented.
    assert plan_only.largest_response_tokens("developer") == min(
        DEFAULT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS
    )
    assert plan_only.built_model("developer") == plan_only.model_for("developer")
    assert plan_only.built_model("developer").read_timeout >= sketch_floor
    # The one role that never segments does not move, on any run.
    for role in ("business",):
        assert plan_only.largest_response_tokens(role) == DEFAULT_MAX_TOKENS, role
        assert plan_only.built_model(role) == plan_only.model_for(role), role
    # The ceiling is untouched at construction, for every role: only the timeout moves here.
    for role in ROLE_TIERS:
        assert plan_only.built_model(role).max_tokens == DEFAULT_MAX_TOKENS, role

    # The trap: with `implement_code` on, the code phase is not segmented and keeps the role's own
    # ceiling, so the Developer keeps the timeout that ceiling implies.
    implementing = Settings.from_env({**base, SEGMENT_AUTHORING_ENV: "1", IMPLEMENT_CODE_ENV: "1"})
    assert implementing.largest_response_tokens("developer") == DEFAULT_MAX_TOKENS
    assert implementing.built_model("developer") == implementing.model_for("developer")
    assert implementing.built_model("developer").read_timeout == own_floor
    # The Architect does not gain a code phase, so it is unaffected by that setting - and at the
    # default 32,000 ceiling its sketch ceiling equals its own, so it is built unchanged.
    assert implementing.built_model("architect_design") == implementing.model_for(
        "architect_design"
    )
    assert implementing.built_model("architect_design").read_timeout >= sketch_floor

    # `segment_authoring` off resolves the role's own model, for every role.
    off = Settings.from_env({**base, SEGMENT_AUTHORING_ENV: "0"})
    for role in ROLE_TIERS:
        assert off.largest_response_tokens(role) == off.model_for(role).max_tokens, role
        assert off.built_model(role) == off.model_for(role), role
    assert off.built_model("architect_design").read_timeout == 900

    # `min` semantics carry over from `segment_model`: a role configured *below* the segment floor
    # keeps its own value, because this resolves a ceiling and does not overrule an operator.
    lowered = Settings(
        lorekeeper_python=Path("/x"),
        models={"developer": config.RoleModel(id="m", read_timeout=120)},
    )
    assert lowered.built_model("developer").read_timeout == 120

    # A role above the default ceiling is built with the floor of its largest call: the largest
    # call is the sketch, whose constant is 80,000 - so the sketch of an 80,000 role is the role's
    # own ceiling and the role is built
    # unchanged, 1,454 s; a 128,000 role is lowered to the same 1,454 s.
    raised = Settings.from_env({**base, "AA_MAX_TOKENS_ARCHITECT_DESIGN": "80000"})
    assert raised.model_for("architect_design").read_timeout == 1454
    assert raised.built_model("architect_design").read_timeout == thinking_read_timeout_floor(
        DEFAULT_SKETCH_MAX_TOKENS
    )
    assert raised.built_model("architect_design").read_timeout == 1454
    assert raised.built_model("architect_design") == raised.model_for("architect_design")
    assert raised.built_model("architect_design").max_tokens == 80_000
    wide = Settings.from_env({**base, "AA_MAX_TOKENS_ARCHITECT_DESIGN": "128000"})
    assert wide.model_for("architect_design").read_timeout == 2254
    assert wide.built_model("architect_design").read_timeout == 1454


def test_a_segment_never_asks_for_more_than_the_role_was_configured_for(tmp_path: Path) -> None:
    """The per-segment ceiling only ever *lowers*, on both halves.

    `segment_model` takes `min` because it "resolves a ceiling and does
    not overrule an operator": a role configured *below* `DEFAULT_SEGMENT_MAX_TOKENS` keeps its own
    ceiling, and `largest_response_tokens` reports that ceiling. `built_model` short-circuits on
    `largest >= model.max_tokens` and hands back the role's own model, so the role's call runs under
    the timeout `resolve_models` computed for its own ceiling. `read_timeout` below
    `max_tokens / MIN_OUTPUT_TOKENS_PER_S` would be a
    pair that times itself out.

    Nothing on a default run moves: every role's own ceiling is at or above the segment ceiling.
    """
    from autonomous_agent.config import DEFAULT_SEGMENT_MAX_TOKENS

    base = {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "no-such.toml"),
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
        SEGMENT_AUTHORING_ENV: "1",
        IMPLEMENT_CODE_ENV: "0",
    }

    # A role configured below the segment ceiling keeps its own ceiling, on both methods.
    low = Settings.from_env({**base, "AA_MAX_TOKENS_ARCHITECT_DESIGN": "8000"})
    assert low.model_for("architect_design").max_tokens == 8_000
    assert low.segment_model("architect_design").max_tokens == 8_000
    assert low.largest_response_tokens("architect_design") == 8_000
    # And so the short-circuit is correct: the model it hands
    # back is built with a timeout that covers the largest call the role can make.
    built = low.built_model("architect_design")
    assert built == low.model_for("architect_design")
    assert built.read_timeout >= thinking_read_timeout_floor(
        low.largest_response_tokens("architect_design")
    )

    # The role's *own* floor, 254 s, is all this role gets, and
    # with the clamp that is the floor its largest call needs.
    mean = Settings.from_env(
        {
            **base,
            "AA_MAX_TOKENS_ARCHITECT_DESIGN": "8000",
            "AA_READ_TIMEOUT_ARCHITECT_DESIGN": "100",
        }
    )
    own = mean.model_for("architect_design")
    assert (own.max_tokens, own.read_timeout) == (8_000, 254)
    assert mean.segment_model("architect_design").read_timeout == 254
    assert mean.built_model("architect_design").read_timeout == 254
    assert thinking_read_timeout_floor(mean.largest_response_tokens("architect_design")) == 254

    # Exactly at the ceiling: `min` returns it, and the role is returned unchanged.
    at = Settings.from_env({**base, "AA_MAX_TOKENS_DEVELOPER": str(DEFAULT_SEGMENT_MAX_TOKENS)})
    assert at.largest_response_tokens("developer") == DEFAULT_SEGMENT_MAX_TOKENS
    assert at.built_model("developer") == at.model_for("developer")

    # Above it — every default — the largest call is the sketch, whose ceiling equals the
    # default role ceiling, so the role is returned unchanged with its own floor.
    default = Settings.from_env(base)
    for role in SEGMENTED_ROLES:
        # The role's default ceiling is `DEFAULT_MAX_TOKENS_BY_ROLE` (80,000).
        role_default = DEFAULT_MAX_TOKENS_BY_ROLE[role]
        assert default.model_for(role).max_tokens == role_default, role
        # the role's own ceiling clamps the 64,000 constant
        assert default.segment_model(role).max_tokens == min(
            role_default, DEFAULT_SEGMENT_MAX_TOKENS
        ), role
        # the effective sketch ceiling: the role's own ceiling clamps the 80,000 constant
        assert default.largest_response_tokens(role) == default.sketch_response_tokens(role), role
        assert default.sketch_response_tokens(role) == min(role_default, DEFAULT_SKETCH_MAX_TOKENS)
        assert default.built_model(role) == default.model_for(role), role
        assert default.built_model(role).read_timeout >= thinking_read_timeout_floor(
            default.sketch_response_tokens(role)  # the effective sketch ceiling
        ), role


# ---------------------------------------------------------------------------------------------------
# Observability detail
# ---------------------------------------------------------------------------------------------------


def test_observability_detail_default_and_sources(tmp_path: Path) -> None:
    from autonomous_agent.agent_protocol import container_settings

    base = {"LOREKEEPER_PYTHON": "/tmp/py"}
    assert config.OBSERVABILITY_DETAIL_ENV == "AA_OBSERVABILITY_DETAIL"
    assert config.DEFAULT_OBSERVABILITY_DETAIL == "detailed"
    assert config.OBSERVABILITY_DETAILS == ("off", "summary", "detailed")
    assert Settings(lorekeeper_python=Path("/tmp/py")).observability_detail == "detailed"
    assert Settings.from_env(base).observability_detail == "detailed", "unset is the default"
    assert Settings.from_env({**base, "AA_OBSERVABILITY_DETAIL": ""}).observability_detail == (
        "detailed"
    )
    assert Settings.from_env(
        {**base, "AA_OBSERVABILITY_DETAIL": " Summary "}
    ).observability_detail == ("summary")
    cfg = tmp_path / "autonomous_agent.toml"
    cfg.write_text('observability_detail = "off"\n')
    assert Settings.from_env({**base, "AA_CONFIG": str(cfg)}).observability_detail == "off"
    # The environment wins over the file, as for every two-source setting.
    assert (
        Settings.from_env(
            {**base, "AA_CONFIG": str(cfg), "AA_OBSERVABILITY_DETAIL": "detailed"}
        ).observability_detail
        == "detailed"
    )
    with pytest.raises(ValueError, match="AA_OBSERVABILITY_DETAIL"):
        Settings.from_env({**base, "AA_OBSERVABILITY_DETAIL": "verbose"})
    cfg.write_text('observability_detail = "loud"\n')
    with pytest.raises(ValueError, match="observability_detail in the config file"):
        Settings.from_env({**base, "AA_CONFIG": str(cfg)})
    cfg.write_text("observability_detail = 3\n")
    with pytest.raises(ValueError, match="must be a string"):
        Settings.from_env({**base, "AA_CONFIG": str(cfg)})
    # The container runs at the host's detail: `container_settings` rewrites nothing here.
    host = Settings.from_env({**base, "AA_OBSERVABILITY_DETAIL": "summary"})
    assert container_settings(host).observability_detail == "summary"


def test_observability_detail_round_trips_settings_json() -> None:
    from autonomous_agent.agent_protocol import settings_from_json, settings_to_json

    for word in ("off", "summary", "detailed"):
        settings = Settings(lorekeeper_python=Path("/tmp/py"), observability_detail=word)
        data = settings_to_json(settings)
        assert data["observability_detail"] == word
        assert settings_from_json(data).observability_detail == word


def test_example_toml_documents_observability_detail() -> None:
    text = (Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml").read_text(
        encoding="utf-8"
    )
    assert '#   observability_detail = "detailed"' in text
    assert "AA_OBSERVABILITY_DETAIL" in text
    for word in ("off", "summary", "detailed"):
        assert word in text


# --- the product's toolchain ---------------------------------------------------------------------
#
# `Settings.toolchain` follows `agent_backend`'s shape exactly - `AA_TOOLCHAIN`, then the top-level
# key `toolchain`, parsed strictly by `_toolchain`, default `maven` - and `Settings.npm_cache_dir`
# follows `maven_cache_dir`'s (`AA_NPM_CACHE_DIR` / `npm_cache_dir`, an optional path).


def test_toolchain_defaults_to_maven_and_parses_both_sources(tmp_path: Path) -> None:
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "absent.toml")}
    assert config.TOOLCHAIN_ENV == "AA_TOOLCHAIN"
    assert config.DEFAULT_TOOLCHAIN == "maven"
    assert config.TOOLCHAIN_NAMES == ("maven", "node")
    assert Settings(lorekeeper_python=Path("/tmp/py")).toolchain == "maven"
    assert Settings.from_env(base).toolchain == "maven", "unset is the default"
    assert Settings.from_env({**base, "AA_TOOLCHAIN": "node"}).toolchain == "node"
    # The word is read like `AA_AGENT_BACKEND`: case and surrounding space do not matter.
    assert Settings.from_env({**base, "AA_TOOLCHAIN": " Node "}).toolchain == "node"
    # An empty variable is unset, the repository's convention.
    assert Settings.from_env({**base, "AA_TOOLCHAIN": ""}).toolchain == "maven"
    cfg = tmp_path / "autonomous_agent.toml"
    cfg.write_text('toolchain = "node"\n', encoding="utf-8")
    assert Settings.from_env({**base, "AA_CONFIG": str(cfg)}).toolchain == "node"
    # The environment wins over the file, as for every two-source setting.
    assert (
        Settings.from_env({**base, "AA_CONFIG": str(cfg), "AA_TOOLCHAIN": "maven"}).toolchain
        == "maven"
    )
    # The Maven settings beside it are untouched by the word.
    maven_run = Settings.from_env(base)
    assert maven_run.maven_cache_dir is None and maven_run.npm_cache_dir is None
    assert maven_run.test_preflight is True and maven_run.agent_backend == "docker"


def test_an_unknown_toolchain_is_refused_naming_its_source(tmp_path: Path) -> None:
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "absent.toml")}
    with pytest.raises(ValueError, match="AA_TOOLCHAIN must be one of maven, node"):
        Settings.from_env({**base, "AA_TOOLCHAIN": "gradle"})
    cfg = tmp_path / "autonomous_agent.toml"
    cfg.write_text('toolchain = "gradle"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="toolchain in the config file must be one of maven, node"):
        Settings.from_env({**base, "AA_CONFIG": str(cfg)})
    cfg.write_text("toolchain = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="toolchain in the config file must be a string"):
        Settings.from_env({**base, "AA_CONFIG": str(cfg)})
    # A refused word in the file is not rescued by a valid environment word's absence: the file is
    # read when the variable is empty, and it raises.
    cfg.write_text('toolchain = "bazel"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="toolchain in the config file"):
        Settings.from_env({**base, "AA_CONFIG": str(cfg), "AA_TOOLCHAIN": ""})


def test_npm_cache_dir_is_an_optional_path_from_either_source_and_round_trips(
    tmp_path: Path,
) -> None:
    import json

    from autonomous_agent.agent_protocol import settings_from_json, settings_to_json

    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "absent.toml")}
    assert config.NPM_CACHE_DIR_ENV == "AA_NPM_CACHE_DIR"
    assert Settings(lorekeeper_python=Path("/tmp/py")).npm_cache_dir is None
    assert Settings.from_env(base).npm_cache_dir is None
    assert Settings.from_env({**base, "AA_NPM_CACHE_DIR": "/x/npm"}).npm_cache_dir == Path("/x/npm")
    cfg = tmp_path / "autonomous_agent.toml"
    cfg.write_text('npm_cache_dir = "/srv/cache/npm"\n', encoding="utf-8")
    assert Settings.from_env({**base, "AA_CONFIG": str(cfg)}).npm_cache_dir == Path(
        "/srv/cache/npm"
    )
    # Environment over file.
    assert Settings.from_env(
        {**base, "AA_CONFIG": str(cfg), "AA_NPM_CACHE_DIR": "/x/npm"}
    ).npm_cache_dir == Path("/x/npm")
    # An empty value is absent, not a directory named "".
    assert Settings.from_env({**base, "AA_NPM_CACHE_DIR": ""}).npm_cache_dir is None
    cfg.write_text("npm_cache_dir = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="npm_cache_dir in the config file must be a string"):
        Settings.from_env({**base, "AA_CONFIG": str(cfg)})
    # The two Maven settings are independent of the two Node ones.
    both = Settings.from_env({**base, "AA_MAVEN_CACHE_DIR": "/x/m2", "AA_NPM_CACHE_DIR": "/x/npm"})
    assert both.maven_cache_dir == Path("/x/m2") and both.npm_cache_dir == Path("/x/npm")
    # `settings_to_json` / `settings_from_json` carry both: in process the path stays a `Path`; over
    # the wire (`write_agent_input`'s `default=str`) it arrives as a string, as `maven_cache_dir` does.
    settings = Settings.from_env({**base, "AA_TOOLCHAIN": "node", "AA_NPM_CACHE_DIR": "/x/npm"})
    data = settings_to_json(settings)
    assert data["toolchain"] == "node" and str(data["npm_cache_dir"]) == "/x/npm"
    assert settings_from_json(data) == settings
    wire = settings_from_json(json.loads(json.dumps(data, default=str)))
    assert wire.toolchain == "node" and Path(wire.npm_cache_dir or "") == Path("/x/npm")
    assert settings_to_json(Settings.from_env(base))["toolchain"] == "maven"
    assert settings_to_json(Settings.from_env(base))["npm_cache_dir"] is None


def test_agent_env_admits_the_toolchain_variables_and_the_schema_names_both_settings() -> None:
    import json

    from autonomous_agent.containers import CONTAINER_HOME, CONTAINER_M2, CONTAINER_NPM, agent_env

    env = agent_env(region="us-east-1", extra={"AA_TOOLCHAIN": "node", "AA_NPM_CACHE_DIR": "/x"})
    assert env["AA_TOOLCHAIN"] == "node" and env["AA_NPM_CACHE_DIR"] == "/x"
    assert env["HOME"] == CONTAINER_HOME
    # The second mountable cache sits beside the first, under the agent's home.
    assert CONTAINER_NPM == f"{CONTAINER_HOME}/.npm" == "/home/agent/.npm"
    assert CONTAINER_NPM != CONTAINER_M2 == f"{CONTAINER_HOME}/.m2"
    # A foreign key raises: the allow-list is the point, and npm's own variable is not an
    # `AA_*` key - the dispatcher derives it inside from `AA_NPM_CACHE_DIR`.
    with pytest.raises(ValueError, match="AA_"):
        agent_env(region="r", extra={"npm_config_cache": "/x"})
    with pytest.raises(ValueError, match="AA_"):
        agent_env(region="r", extra={"AA_TOOLCHAIN": "node", "NPM_CONFIG_CACHE": "/x"})
    # The committed schema names both settings, in the shape `json_type` renders for a `Literal` and
    # for `Path | None`.
    schema_path = (
        Path(__file__).resolve().parents[2] / "extensions" / "agentcore" / "overrides.schema.json"
    )
    props = json.loads(schema_path.read_text(encoding="utf-8"))["properties"]["settings"][
        "properties"
    ]
    assert props["toolchain"] == {"enum": ["maven", "node"], "default": "maven"}
    assert props["npm_cache_dir"] == {"type": ["string", "null"], "default": None}
    # Beside their Maven neighbours.
    assert props["maven_cache_dir"] == {"type": ["string", "null"], "default": None}
    assert props["agent_backend"] == {"type": "string", "default": "docker"}


def test_child_context_settings_default_off_read_env_and_toml_and_refuse_a_misspelling(
    tmp_path: Path,
) -> None:
    """`child_context_clear_at` 0 (off) and `child_context_keep_turns` 8 by default; both sources,
    env first, through `_count`: a threshold below 0 or a `keep_turns` below 1 raises, and
    so does a value that is not a whole number, naming the variable or the config key."""
    from autonomous_agent.config import (
        CHILD_CONTEXT_CLEAR_AT_ENV,
        CHILD_CONTEXT_KEEP_TURNS_ENV,
        DEFAULT_CHILD_CONTEXT_CLEAR_AT,
        DEFAULT_CHILD_CONTEXT_KEEP_TURNS,
    )

    assert CHILD_CONTEXT_CLEAR_AT_ENV == "AA_CHILD_CONTEXT_CLEAR_AT"
    assert CHILD_CONTEXT_KEEP_TURNS_ENV == "AA_CHILD_CONTEXT_KEEP_TURNS"
    assert (DEFAULT_CHILD_CONTEXT_CLEAR_AT, DEFAULT_CHILD_CONTEXT_KEEP_TURNS) == (0, 8)
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    default = Settings.from_env(base)
    assert (default.child_context_clear_at, default.child_context_keep_turns) == (0, 8)
    bare = Settings(lorekeeper_python=Path("/x"))
    assert (bare.child_context_clear_at, bare.child_context_keep_turns) == (0, 8)
    on = Settings.from_env(
        {**base, CHILD_CONTEXT_CLEAR_AT_ENV: "100000", CHILD_CONTEXT_KEEP_TURNS_ENV: "4"}
    )
    assert (on.child_context_clear_at, on.child_context_keep_turns) == (100_000, 4)
    assert Settings.from_env({**base, CHILD_CONTEXT_CLEAR_AT_ENV: "0"}).child_context_clear_at == 0
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'lorekeeper_python = "/x"\nchild_context_clear_at = 120000\nchild_context_keep_turns = 3\n'
    )
    from_file = Settings.from_env({"AA_CONFIG": str(cfg)})
    assert (from_file.child_context_clear_at, from_file.child_context_keep_turns) == (120_000, 3)
    env_wins = Settings.from_env({"AA_CONFIG": str(cfg), CHILD_CONTEXT_CLEAR_AT_ENV: "90000"})
    assert (env_wins.child_context_clear_at, env_wins.child_context_keep_turns) == (90_000, 3)
    for raw in ("-1", "many", "1.5", ""):
        if raw == "":
            assert (
                Settings.from_env({**base, CHILD_CONTEXT_CLEAR_AT_ENV: raw}).child_context_clear_at
                == 0
            )
            continue
        with pytest.raises(ValueError, match=CHILD_CONTEXT_CLEAR_AT_ENV):
            Settings.from_env({**base, CHILD_CONTEXT_CLEAR_AT_ENV: raw})
    for raw in ("0", "-2", "eight"):
        with pytest.raises(ValueError, match=CHILD_CONTEXT_KEEP_TURNS_ENV):
            Settings.from_env({**base, CHILD_CONTEXT_KEEP_TURNS_ENV: raw})
    cfg.write_text('lorekeeper_python = "/x"\nchild_context_clear_at = true\n')
    with pytest.raises(ValueError, match="child_context_clear_at in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    cfg.write_text('lorekeeper_python = "/x"\nchild_context_keep_turns = 0\n')
    with pytest.raises(ValueError, match="child_context_keep_turns in the config file"):
        Settings.from_env({"AA_CONFIG": str(cfg)})
    text = (Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml").read_text()
    assert f"child_context_clear_at = {DEFAULT_CHILD_CONTEXT_CLEAR_AT}" in text
    assert f"child_context_keep_turns = {DEFAULT_CHILD_CONTEXT_KEEP_TURNS}" in text
    assert CHILD_CONTEXT_CLEAR_AT_ENV in text and CHILD_CONTEXT_KEEP_TURNS_ENV in text
