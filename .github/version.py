"""Select the next stable patch version, reusing a tag on retries."""

import os
import re
import subprocess
import tomllib
from pathlib import Path


def versions(*options: str) -> set[tuple[int, ...]]:
    tags = subprocess.check_output(["git", "tag", *options], text=True)
    return {
        tuple(map(int, tag[1:].split(".")))
        for tag in tags.splitlines()
        if re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag)
    }


base = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]["version"]
highest = max({tuple(map(int, base.split(".")))} | versions())
major, minor, patch = highest
current = versions("--points-at", "HEAD")
selected = max(current) if current else (major, minor, patch + 1)
version = ".".join(map(str, selected))

if os.environ.get("EXPECTED_VERSION", version) != version:
    raise SystemExit("Another commit took this version. Re-run all jobs to build the next patch.")

if current:
    releases = subprocess.check_output(
        ["gh", "api", "--paginate", "repos/{owner}/{repo}/releases?per_page=100", "--jq", ".[].tag_name"],
        text=True,
    )
    if f"v{version}" in releases.splitlines():
        print("released=true")
    print("tagged=true")

# A delayed retry of an old commit must not move the rolling tags backwards.
latest = selected >= highest and not (versions("--contains", "HEAD") - current)
print(f"latest={str(latest).lower()}")
print(f"version={version}")
