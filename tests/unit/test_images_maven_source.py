"""The developer and arm images download Maven from Maven Central first and the
Apache archive second, checksum-verified either way.

`dlcdn.apache.org` redirects a superseded release back to the
archive, while Central (`repo.maven.apache.org`) serves every `apache-maven-<v>-bin.tar.gz` with its
`.sha512`, so a build does not depend on `archive.apache.org` answering. A Dockerfile-scan test,
like `test_images_node24.py`: no docker here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILES = (
    ROOT / "autonomous_agent" / "images" / "developer.Dockerfile",
    ROOT / "autonomous_agent" / "harness" / "arm_image" / "Dockerfile",
)
CENTRAL = (
    "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/${MAVEN_VERSION}/"
    "apache-maven-${MAVEN_VERSION}-bin.tar.gz"
)
ARCHIVE = (
    "https://archive.apache.org/dist/maven/maven-3/${MAVEN_VERSION}/binaries/"
    "apache-maven-${MAVEN_VERSION}-bin.tar.gz"
)


def _maven_step(text: str) -> str:
    """The one RUN block that fetches Maven (the first `RUN` whose body names `maven.tar.gz`)."""
    blocks = re.split(r"(?m)^(?=RUN |FROM |COPY |ENV |ARG |USER |WORKDIR )", text)
    steps = [b for b in blocks if b.startswith("RUN ") and "maven.tar.gz" in b]
    assert len(steps) == 1, f"expected one Maven RUN step, found {len(steps)}"
    return steps[0]


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.parent.name)
def test_both_dockerfiles_fetch_maven_from_central_then_the_archive_with_a_checksum(
    dockerfile: Path,
) -> None:
    text = dockerfile.read_text(encoding="utf-8")
    assert "ARG MAVEN_VERSION=3.9.9" in text, "the Maven version stays 3.9.9 (AA-492 out of scope)"
    step = _maven_step(text)
    # Central first, the archive as the fallback — for the tarball and for its checksum.
    assert step.index(CENTRAL) < step.index(ARCHIVE), "Central must be tried before the archive"
    assert (
        step.count(CENTRAL) >= 2 and step.count(ARCHIVE) >= 2
    ), "both the tarball and the .sha512 need the two sources"
    assert "||" in step, "the archive is a fallback (`|| curl …`), not a second download"
    # The checksum is verified whichever host answered.
    assert 'echo "$(cat /tmp/maven.sha512)  /tmp/maven.tar.gz" | sha512sum -c -' in step
    assert "/opt/maven/bin/mvn -v" in step
