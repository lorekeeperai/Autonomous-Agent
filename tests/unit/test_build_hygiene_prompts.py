"""The two briefs' build-hygiene sentences and the base image's process tools.

What these sentences forbid or shape: a whole-tree `mvn -Dmaven.repo.local=<the gate's repository>
-DskipTests -T 2 install` into the gate's shared repository, a Surefire read module by module in a loop
that hits the tool timeout, `-pl <module> -am` builds whose closure includes `ts-common` (each waits
behind every other on the build lock), and `pgrep`/`ps`/`free` probes that print `command not found`.
The sentences are pinned verbatim here because the Guardrail's `install` rule refuses the command
*after* the model has spent the turn on it - the brief is what removes the motive - and because
`tests/unit/test_roles.py::test_the_integration_brief_stays_short` caps the brief's words: the
sentences fit, and this test says so beside them.

The session's **hard** open-files limit on AgentCore is 1024, so a soft-to-hard raise is a no-op
there. The whole-tree run is `mvn -o -fae test` - no `-T` on 2 vCPU with 1,024 descriptors - and
`test_exit_criteria_session_open_files_limit` pins the sentence and the documented measured fact.
"""

from __future__ import annotations

import re
from pathlib import Path

from autonomous_agent.roles.factory import _developer_run_section, integration_brief

ROOT = Path(__file__).resolve().parents[2]
BASE_DOCKERFILE = ROOT / "autonomous_agent" / "images" / "base.Dockerfile"

#: The integration brief: the two sentences, after the repair sentence.
INSTALL_SENTENCE = (
    "Never `mvn install` or `deploy`, never `-Dmaven.repo.local=…`: this session resolves from the "
    "run's Maven snapshot and installs nothing into any repository — the gate's is not yours; both "
    "are refused before they run."
)
#: `mvn -o -fae test`, no `-T` - the session's hard open-files limit is 1024.
#: The scoped run `-pl <changed modules> -amd` first; the full reactor only by the
#: rule; a second whole-tree run justified in `build_scope`; one bounded Surefire read.
ONE_RUN_SENTENCE = (
    "Run `mvn -o -fae -pl <changed modules> -amd test` (the list is in your input; 2 vCPU, 1,024 open "
    "files); the full reactor (`mvn -o -fae test`) only when `-amd` reaches more than half of it or the "
    "root `pom.xml` / a shared module changed, and a second whole-tree run must be justified in "
    "`build_scope`; read Surefire with one bounded command (`grep -l -E '<(failure|error)' "
    "*/target/surefire-reports/*.xml`), never a per-module loop."
)
#: The story children's run section (the shell branch), after the `-pl … -am test` sentence.
AM_RULE = (
    "Add `-am` only when your story changes a module other modules depend on (`ts-common`) or "
    "depends on a sibling story's change to one; otherwise build without `-am` — upstream modules "
    "resolve from the run's snapshot at their baseline, and every `-am` build waits behind every "
    "other."
)
#: The literal `tests/unit/test_roles.py` pins in the children's section.
PINNED_COMMAND = "mvn -o -q -pl <module> -am test"
#: `test_the_integration_brief_stays_short`'s cap (strict `<`).
BRIEF_CAP_WORDS = 640
#: The documents that state the measured hard limit beside its date, and the test whose group 7
#: follows the sentence.
GOTCHAS = ROOT / "docs" / "gotchas.md"
BUILD_PERFORMANCE_TEST = (
    ROOT / "tests" / "unit" / "test_exit_criteria_agentcore_build_performance.py"
)
MEASURED_DATE = "30/10/2026"
#: `hard 1024` as the `limits` event prints it, or `1,024` as prose counts descriptors.
LIMIT_WORDS = re.compile(r"hard 1024|1,024")


def test_the_integration_brief_forbids_install_and_names_one_whole_tree_run() -> None:
    """The brief says never `install`/`deploy`, never `-Dmaven.repo.local=…` (the run's snapshot
    is the repository, the gate's is not yours, both refused), names the scoped run
    `mvn -o -fae -pl <changed modules> -amd test` (2 vCPU, 1,024 open files, no `-T`), the
    full reactor `mvn -o -fae test` only by its rule, and one bounded Surefire read - after the
    repair sentence, before the durability sentence - and stays under the word cap (`BRIEF_CAP_WORDS`).
    """
    for bound in (2, 3, 10):
        brief = integration_brief(bound)
        assert INSTALL_SENTENCE in brief, bound
        assert ONE_RUN_SENTENCE in brief, bound
        repair = brief.index("`repaired_tests`")
        install = brief.index(INSTALL_SENTENCE)
        one_run = brief.index(ONE_RUN_SENTENCE)
        durability = brief.index("Write anything a human")
        assert repair < install < one_run < durability, "after the repair sentence, in this order"
        assert len(brief.split()) < BRIEF_CAP_WORDS, (
            f"{len(brief.split())} words at max_soft_refusals={bound}: the brief's size is "
            "load-bearing (test_roles.py::test_the_integration_brief_stays_short)"
        )
    brief = integration_brief()
    assert brief.count(INSTALL_SENTENCE) == 1 and brief.count(ONE_RUN_SENTENCE) == 1


def test_the_children_hear_when_am_is_needed() -> None:
    """The shell branch of the implementing run section carries the `-am` rule right after the
    pinned `mvn -o -q -pl <module> -am test` sentence - for a story child and for the whole-run
    Developer; the no-shell branch promises no build and carries no `-am`; the plan-only section
    names no Maven at all."""
    for story in ("S-3", None):
        # `shell` is a keyword of the prompt builder; no process starts.
        shell = _developer_run_section(Path("/w"), True, shell=True, story=story)  # nosec B604
        assert PINNED_COMMAND in shell, story
        assert AM_RULE in shell, story
        assert shell.index(PINNED_COMMAND) < shell.index(AM_RULE), "the rule follows the command"
        assert shell.count(AM_RULE) == 1, story
    no_shell = _developer_run_section(Path("/w"), True, shell=False, story="S-3")
    assert "no shell" in no_shell and AM_RULE not in no_shell
    assert "-am" not in no_shell and PINNED_COMMAND not in no_shell
    plan_only = _developer_run_section(None, False)
    assert "mvn" not in plan_only and "-am" not in plan_only


def _uncommented(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def test_the_base_image_installs_procps() -> None:
    """`procps-ng` (`ps`, `pgrep`, `free`) is in `base.Dockerfile`'s one `dnf -y install` layer, so
    every role image has it: without it a process probe prints `command not found`.
    """
    body = _uncommented(BASE_DOCKERFILE.read_text(encoding="utf-8"))
    layers = re.findall(r"(?ms)^RUN dnf -y install\b(.*?)&& dnf clean all", body)
    assert len(layers) == 1, "one dnf install layer, every package named once"
    packages = set(layers[0].replace("\\", " ").split())
    assert "procps-ng" in packages, sorted(packages)
    assert {"git", "python3.12", "tar"} <= packages, "the same layer the other packages are in"
    assert body.count("dnf -y install") == 1, "no second install layer"


def states_the_limit_beside_the_date(text: str, window: int = 3) -> bool:
    """A line carrying `hard 1024` or `1,024` within `window` lines of one carrying `MEASURED_DATE` - the
    runbook wraps a bullet over several lines, the gotchas file writes one bullet per line."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if LIMIT_WORDS.search(line):
            nearby = lines[max(0, index - window) : index + window + 1]
            if any(MEASURED_DATE in near for near in nearby):
                return True
    return False


def test_exit_criteria_session_open_files_limit() -> None:
    """The session open-files limit: the brief names the
    whole-tree run as `mvn -o -fae test` and carries no `-T` (2 vCPU, 1,024 descriptors - the
    session's hard limit), under the word
    cap; `docs/gotchas.md` states `hard 1024` (or `1,024`);
    and group 7 of the *AgentCore build performance* test asserts the `mvn -o -fae test` sentence, not
    a `-T 2` one."""
    for bound in (2, 3, 10):
        brief = integration_brief(bound)
        assert "`mvn -o -fae test`" in brief, bound
        assert "-T" not in brief, f"no Maven thread count at max_soft_refusals={bound}"
        assert len(brief.split()) < BRIEF_CAP_WORDS, len(brief.split())
    assert LIMIT_WORDS.search(GOTCHAS.read_text(encoding="utf-8")), GOTCHAS.name
    group_seven = BUILD_PERFORMANCE_TEST.read_text(encoding="utf-8")
    assert '"`mvn -o -fae test`" in brief' in group_seven, "group 7 asserts the new sentence"
    assert '"`mvn -o -fae -T 2 test`" in brief' not in group_seven, "group 7 dropped the AA-361 one"
