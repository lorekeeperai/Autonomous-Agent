"""A temp estate for the corpus-registration tests: local bare repositories standing
for remotes, a scripted hyperspace reading and store listing. No network: the store's
`https://git.example/anycompany/<repo>` URLs are rewritten to the bare repositories by git's own
`url.<base>.insteadOf`, set through the process environment."""

from __future__ import annotations

import io
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.corpus_registry import commands, registry

BASE = "https://git.example/anycompany/"

TREES: dict[str, dict[str, str]] = {
    "web": {"package.json": '{"name": "web", "scripts": {"test": "jest"}}'},
    "ledger": {"pom.xml": "<project/>"},
    "billing": {"pom.xml": "<project/>", "package.json": "{}"},
    "docs": {"README.md": "docs"},
    "cart": {"package.json": "{}"},
}


def git(*args: str, cwd: Path) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@dataclass
class Estate:
    root: Path
    env: dict[str, str]
    shas: dict[str, str] = field(default_factory=dict)
    spaces: list[dict[str, Any]] = field(default_factory=list)
    hyperspaces: list[dict[str, Any]] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)

    @property
    def registry(self) -> Path:
        return Path(self.env[registry.REGISTRY_DIR_ENV])

    @property
    def cache(self) -> Path:
        return Path(self.env["AA_CORPUS_CACHE"])

    def add_repository(self, name: str, files: dict[str, str], branch: str = "main") -> str:
        work = self.root / "work" / name
        work.mkdir(parents=True)
        git("init", "-q", "-b", branch, cwd=work)
        for path, text in files.items():
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_text(text + "\n", encoding="utf-8")
        git("add", "-A", cwd=work)
        git("commit", "-q", "-m", "first", cwd=work)
        git(
            "clone",
            "-q",
            "--bare",
            str(work),
            str(self.root / "remotes" / f"{name}.git"),
            cwd=self.root,
        )
        self.shas[name] = git("rev-parse", "HEAD", cwd=work)
        self.spaces.append(
            {
                "space_id": f"{name}@{branch}",
                "space_kind": "service",
                "repo_url": f"{BASE}{name}",
                "last_commit_sha": self.shas[name],
            }
        )
        return self.shas[name]

    def commit(self, name: str, path: str = "CHANGE.md", text: str = "moved") -> str:
        """A new commit pushed to the remote and recorded as the store's commit of the space."""
        work = self.root / "work" / name
        (work / path).write_text(text + "\n", encoding="utf-8")
        git("add", "-A", cwd=work)
        git("commit", "-q", "-m", "next", cwd=work)
        git("push", "-q", str(self.root / "remotes" / f"{name}.git"), "HEAD", cwd=work)
        self.shas[name] = git("rev-parse", "HEAD", cwd=work)
        for row in self.spaces:
            if row["space_id"].split("@")[0] == name:
                row["last_commit_sha"] = self.shas[name]
        return self.shas[name]

    def seams(self) -> commands.Seams:
        def read_hyperspaces() -> list[dict[str, Any]]:
            self.reads.append("hyperspaces")
            return [dict(row) for row in self.hyperspaces]

        def list_spaces() -> list[dict[str, Any]]:
            self.reads.append("spaces")
            return [dict(row) for row in self.spaces]

        return commands.Seams(
            read_hyperspaces=read_hyperspaces,
            list_spaces=list_spaces,
            now=lambda: "2026-11-20T14:00:00Z",
            lorekeeper_python=lambda: "/lk/.venv/bin/python",
        )

    def run(self, *argv: str) -> tuple[int, str, str]:
        """One corpus subcommand through the product parser: `(exit code, stdout, stderr)`."""
        import argparse

        parser = argparse.ArgumentParser(prog="autonomous-agent")
        commands.register(parser.add_subparsers(dest="command", required=True))
        out, err = io.StringIO(), io.StringIO()
        code = commands.dispatch(
            parser.parse_args(list(argv)), self.env, seams=self.seams(), out=out, err=err
        )
        return code, out.getvalue(), err.getvalue()

    def files(self) -> list[str]:
        return sorted(p.name for p in self.registry.glob("*")) if self.registry.exists() else []


def make_estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    root = tmp_path / "estate"
    (root / "remotes").mkdir(parents=True)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.file://{root}/remotes/.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", BASE)
    estate = Estate(
        root=root,
        env={
            registry.REGISTRY_DIR_ENV: str(tmp_path / "registry"),
            "AA_CORPUS_CACHE": str(tmp_path / "cache"),
        },
    )
    for name, files in TREES.items():
        estate.add_repository(name, files, branch="develop" if name == "cart" else "main")
    estate.hyperspaces = [
        {
            "id": "Payments",
            "name": "Payments",
            "space_ids": ["ledger@main", "billing@main", "docs@main"],
        },
        {"id": "Logistics", "name": "Logistics", "space_ids": ["cart@develop", "ledger@main"]},
        {"id": "Front", "name": "Front", "space_ids": ["web@main", "cart@develop"]},
        {"id": "Empty", "name": "Empty", "space_ids": []},
    ]
    return estate
