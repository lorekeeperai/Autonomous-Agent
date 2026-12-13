"""The AWS profile the operator-box tools run under: `AWS_PROFILE` in the environment first, else
the top-level `aws_profile` of `autonomous_agent.toml`, else the default credential chain - every
deployment and operation runs under the profile the toml defines unless the environment says otherwise.

`python -m extensions.agentcore.deploy` and `python -m extensions.agentcore.client` call
`resolve_aws_profile` once and hand the name to `boto3.Session(profile_name=)`. Nothing in a session or a
container reads this module: a profile name resolves only against the host's `~/.aws`, which is why
`Settings` has no such field (`containers.py` drops `LOREKEEPER_AWS_PROFILE` for the same reason).

The toml is read through `autonomous_agent.config.load_config_file`, so `AA_CONFIG` names the file as it
does for every other setting, and a missing file is the normal case rather than an error.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from autonomous_agent.config import CONFIG_FILENAME, config_path, load_config_file

#: The environment variable boto3 itself honours; set before the command runs, it wins.
PROFILE_ENV = "AWS_PROFILE"
#: The top-level key of `autonomous_agent.toml`.
TOML_KEY = "aws_profile"
#: Where the choice came from, as the two tools print it.
SOURCE_ENV = PROFILE_ENV
SOURCE_TOML = CONFIG_FILENAME
SOURCE_DEFAULT = "default credential chain"
#: The one sentence both toml files carry as a comment.
OVERRIDE_SENTENCE = (
    "The AWS_PROFILE environment variable, when set before the command runs, overrides this value."
)

Loader = Callable[[Mapping[str, str]], Mapping[str, Any]]


@dataclass(frozen=True)
class ProfileChoice:
    """The profile name (`None` = boto3's default chain) and which source decided it."""

    profile: str | None
    source: str

    def line(self) -> str:
        """One line for the operator: `aws profile: <name> (<source>)`, the override rule appended
        when the toml decided, or `aws profile: default credential chain`."""
        if self.profile is None:
            return f"aws profile: {SOURCE_DEFAULT}"
        if self.source == SOURCE_TOML:
            return f"aws profile: {self.profile} ({SOURCE_TOML}; {PROFILE_ENV} in the environment overrides it)"
        return f"aws profile: {self.profile} ({self.source})"


def resolve_aws_profile(
    env: Mapping[str, str], *, load: Loader = load_config_file
) -> ProfileChoice:
    """`AWS_PROFILE` in `env` (non-blank), else the toml's `aws_profile` (non-blank string), else none.

    A non-string `aws_profile` raises `ValueError` naming the key and the file, the way
    `lorekeeper_python` is refused; a blank value, in either place, counts as unset.
    """
    from_env = (env.get(PROFILE_ENV) or "").strip()
    if from_env:
        return ProfileChoice(from_env, SOURCE_ENV)
    value = load(env).get(TOML_KEY)
    if value is None:
        return ProfileChoice(None, SOURCE_DEFAULT)
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed config data, not a bad argument
            f"{TOML_KEY} in {config_path(env)} must be a string, got {type(value).__name__}"
        )
    from_toml = value.strip()
    if not from_toml:
        return ProfileChoice(None, SOURCE_DEFAULT)
    return ProfileChoice(from_toml, SOURCE_TOML)


__all__ = [
    "OVERRIDE_SENTENCE",
    "PROFILE_ENV",
    "SOURCE_DEFAULT",
    "SOURCE_ENV",
    "SOURCE_TOML",
    "TOML_KEY",
    "ProfileChoice",
    "resolve_aws_profile",
]
