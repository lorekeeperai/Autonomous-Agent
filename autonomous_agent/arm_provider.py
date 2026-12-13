"""The provider routing both agent arms and arm X share: the default model id and the three
environment keys.

This module is a leaf: the harness imports these names from here, so an agent process never imports
the harness package.

`DEFAULT_MODEL_ID`: the Bedrock inference profile both agent arms and arm X run on.
`ARM_PROVIDER_ENV`: the provider routing of the agent arms, with the project file's values as the
fallback; the harness reads the process environment first, so an operator who moves region or model
moves both arms with it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from autonomous_agent import project_config

#: The model id both arms run on. The harness's `ARM_SETTINGS` and every role's `AA_MODEL_<ROLE>`
#: (`export_role_models`) follow it; the product's own resolution (`config.resolve_models`) is
#: untouched.
DEFAULT_MODEL_ID: str = project_config.default("models.default")

#: The oldest Claude Code CLI that accepts `DEFAULT_MODEL_ID`: an older one refuses the model and
#: an agent arm ends at $0 before its first turn. It moves together with the model id;
#: `autonomous_agent/harness/arm_image/Dockerfile` pins a CLI at or above it.
MIN_CLI_FOR_DEFAULT_MODEL: str = project_config.default("arm_provider.min_cli_version")

#: The provider environment of the agent arms: Bedrock on, the region, the model. Read through the
#: process environment where set (`abx_harness.arm_settings_document`), these values otherwise.
#: The region here is the project file's, which holds none - it is a must-have
#: (`project_config.MUST_HAVE_KEYS`). No reader takes this entry directly: `provider_region` does,
#: after the variable and the operator's file, and refuses an empty one.
ARM_PROVIDER_ENV: Mapping[str, str] = {
    "CLAUDE_CODE_USE_BEDROCK": project_config.default("arm_provider.use_bedrock"),
    "AWS_REGION": project_config.default("aws_region"),
    "ANTHROPIC_DEFAULT_FABLE_MODEL": DEFAULT_MODEL_ID,
}

REGION_KEY = "aws_region"
REGION_ENV = "AWS_REGION"


def provider_region(env: Mapping[str, str] | None = None) -> str:
    """The region a provider call, an arm's environment or a probe uses: `AWS_REGION`, else the
    operator's `aws_region`, else this module's entry - and a `ValueError` naming the must-have
    when all three are empty (no reader sends an empty region, and none invents one)."""
    return project_config.must_have(REGION_KEY, env, fallback=ARM_PROVIDER_ENV[REGION_ENV])


def provider_region_or_empty(env: Mapping[str, str] | None = None) -> str:
    """`provider_region` for a caller that must not raise (a document rendered at import): the
    empty string where the must-have is unset - the launch's own refusal is what stops a run."""
    try:
        return provider_region(env)
    except ValueError:
        return ""


#: Whether a place that reports no CLI version is refused instead of `arm cli: not judged`. An arm
#: runtime that does not answer the `preflight` action reports no version, so with True every
#: launch against such a runtime is refused.
ARM_CLI_NOT_JUDGED_REFUSES = bool(project_config.default("arm_provider.cli_not_judged_refuses"))

#: The version a `claude --version` line starts with (`2.1.322 (Claude Code)`).
_CLI_VERSION = re.compile(r"^\s*(\d+(?:\.\d+)+)")


def parse_cli_version(text: str | None) -> tuple[int, ...] | None:
    """The version at the head of a `claude --version` line as a tuple, else None - an empty
    answer, a shell's `not found`, anything that does not start with one."""
    match = _CLI_VERSION.match(text or "")
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


def _not_judged_refuses(not_judged_refuses: bool | None) -> bool:
    """The caller's choice, else `ARM_CLI_NOT_JUDGED_REFUSES`."""
    return ARM_CLI_NOT_JUDGED_REFUSES if not_judged_refuses is None else bool(not_judged_refuses)


def cli_refusal(
    text: str | None, *, where: str, not_judged_refuses: bool | None = None
) -> str | None:
    """Three lines when the CLI `text` reports is older than `MIN_CLI_FOR_DEFAULT_MODEL`, else
    `None` - at or above it, and an answer that names no version (not judged, `cli_line` says so).
    `where` names what was asked: the arm image, the arm runtime.

    With `not_judged_refuses` (default: `ARM_CLI_NOT_JUDGED_REFUSES`) an
    answer that names no version is refused too, in three lines of its own."""
    version = parse_cli_version(text)
    minimum = parse_cli_version(MIN_CLI_FOR_DEFAULT_MODEL)
    if version is None and _not_judged_refuses(not_judged_refuses):
        return (
            f"arm cli: REFUSED - {where} reported no Claude Code version\n"
            f"  the check against the minimum {MIN_CLI_FOR_DEFAULT_MODEL} could not be made: an arm "
            "below it ends at $0 before its first turn\n"
            "  rebuild the arm image and redeploy the arm runtime so that it answers the "
            "`preflight` action, then relaunch (switch: arm_provider.ARM_CLI_NOT_JUDGED_REFUSES)"
        )
    if version is None or minimum is None or version >= minimum:
        return None
    found = ".".join(str(part) for part in version)
    headline = (
        f"arm cli: REFUSED - {where} carries Claude Code {found}, "
        f"older than {MIN_CLI_FOR_DEFAULT_MODEL}"
    )
    cause = (
        f"  {DEFAULT_MODEL_ID} is refused by a CLI below {MIN_CLI_FOR_DEFAULT_MODEL}: "
        "both agent arms would end at $0 before their first turn"
    )
    remedy = (
        "  rebuild the arm image with CLAUDE_CODE_VERSION at or above "
        f"{MIN_CLI_FOR_DEFAULT_MODEL} (and redeploy the arm runtime), then relaunch"
    )
    return f"{headline}\n{cause}\n{remedy}"


def cli_line(text: str | None, *, where: str, not_judged_refuses: bool | None = None) -> str:
    """The one launch line of the check: ok with the version, REFUSED, or not judged (refused
    under `not_judged_refuses`)."""
    version = parse_cli_version(text)
    if version is None:
        if _not_judged_refuses(not_judged_refuses):
            return f"arm cli: REFUSED - {where} reported no version"
        return f"arm cli: not judged - {where} reported no version; recorded, not refused"
    found = ".".join(str(part) for part in version)
    if cli_refusal(text, where=where) is not None:
        return f"arm cli: REFUSED - Claude Code {found} in {where}"
    return f"arm cli: ok - Claude Code {found} in {where} (minimum {MIN_CLI_FOR_DEFAULT_MODEL})"


def cli_record(
    text: str | None, *, source: str, not_judged_refuses: bool | None = None
) -> dict[str, str | None]:
    """The check as the run record keeps it: `version` (dotted, `None` when
    the answer names none), `minimum`, `verdict` (`ok`, `refused`, `not_judged`) and `source` -
    where the version was read. The verdict is `cli_line`'s."""
    version = parse_cli_version(text)
    if version is None:
        verdict = "refused" if _not_judged_refuses(not_judged_refuses) else "not_judged"
    else:
        verdict = "refused" if cli_refusal(text, where=source) is not None else "ok"
    return {
        "version": ".".join(str(part) for part in version) if version is not None else None,
        "minimum": MIN_CLI_FOR_DEFAULT_MODEL,
        "verdict": verdict,
        "source": source,
    }
