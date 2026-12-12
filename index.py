"""A fork release's staging index as static pages on GitHub Pages (row 16072): public/staging/<version>/<digest>/simple/,
PEP 503 pages whose every file is a GitHub release asset, or an upstream release's PyPI file, linked at its own sha256.
No storage service but GitHub's releases and Pages; nothing here writes anywhere but public/staging/.

    python3 index.py stage VERSION ASSETS --release TAG... [--upstream flax==0.12.10 ...]

ASSETS is a JSON-lines inventory of GitHub release assets ({"tag", "name", "digest": "sha256:<hex>", "url"}),
written by `gh api` (`assets.sh`).

The pages are laid out as patch-stack's `staging` job lays out a release's (dew/patch_stack.py `staged`): the fork's
staged projects (STAGED), each with every file public/simple/ lists of it and each wheel of the given releases, linked
at GitHub's sha256 with its PEP 658 core metadata where the release holds FILE.metadata beside it; plus each project
the releases hold beyond STAGED (flax), its released wheels and sdists, and each `--upstream` release's PyPI files at
PyPI's own sha256, so a lock resolving that project from the staging index alone still finds the upstream release
earlier locks pin. Every other project resolves from the index a lock names beside it. `<digest>` names the pages'
content, so a page is never rewritten under a path a lock names (one there with other bytes is refused)."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent / "public"
STAGED = ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")
"""patch_stack.py's STAGED: the projects a fork release stages before an index lists them."""
PAGE = ('<!DOCTYPE html>\n<html><head><meta name="pypi:repository-version" content="1.1">'
        "<title>{title}</title></head>\n<body><h1>{title}</h1>\n{body}</body></html>\n")
"""patch_stack.py's PAGE: PEP 503's simple API at PEP 629's repository version 1.1."""


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def link(url: str, digest: str, name: str, requires: str | None = None, metadata: str | None = None) -> str:
    return (f'<a href="{url}#sha256={digest}"'
            + (f' data-requires-python="{html.escape(requires)}"' if requires else "")
            + (f' data-dist-info-metadata="sha256={metadata}" data-core-metadata="sha256={metadata}"'
               if metadata else "")
            + f">{name}</a><br>\n")


def upstream(requirement: str) -> tuple[str, list[str]]:
    """PyPI's files of `requirement` (NAME==VERSION), each at PyPI's own URL and sha256."""
    name, _, version = requirement.partition("==")
    request = urllib.request.Request(f"https://pypi.org/pypi/{name}/{version}/json",
                                     headers={"User-Agent": "dew-wheel-index/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        release = json.load(response)
    if not release["urls"]:
        raise SystemExit(f"PyPI holds no file of {requirement}")
    return canonical(name), [link(each["url"], each["digests"]["sha256"], each["filename"], each.get("requires_python"))
                             for each in sorted(release["urls"], key=lambda each: each["filename"])]


def released(chosen: list[dict]) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """The releases' wheels (and, beyond STAGED, sdists) by project, each linked at GitHub's sha256."""
    beside = {asset["name"].removesuffix(".metadata"): asset for asset in chosen if asset["name"].endswith(".metadata")}
    pages: dict[str, list[str]] = {}
    names: dict[str, set[str]] = {}
    for asset in sorted(chosen, key=lambda found: found["name"]):
        name = asset["name"]
        sdist = re.fullmatch(r"([A-Za-z0-9_.]+)-\d[A-Za-z0-9_.!+]*\.tar\.gz", name)
        project = canonical(name.split("-", 1)[0] if name.endswith(".whl") else sdist.group(1) if sdist else name)
        # Wheels, and sdists of a project beyond STAGED; a release's other files (its debug archives) are no package.
        if not (name.endswith(".whl") or (sdist and project not in STAGED)):
            continue
        if not (asset.get("digest") or "").startswith("sha256:"):
            raise SystemExit(f"{name}: GitHub states no sha256 of it, so no page can name its digest")
        metadata = beside.get(name)
        pages.setdefault(project, []).append(link(
            asset["url"], asset["digest"].removeprefix("sha256:"), name,
            metadata=metadata["digest"].removeprefix("sha256:")
            if metadata and metadata["url"] == asset["url"] + ".metadata" else None))
        names.setdefault(project, set()).add(name)
    return pages, names


def stage(version: str, assets: Path, releases: list[str], upstreams: list[str]) -> int:
    inventory = [json.loads(line) for line in assets.read_text().splitlines()]
    chosen = [asset for asset in inventory if asset["tag"] in releases]
    if missing := set(releases) - {asset["tag"] for asset in chosen}:
        raise SystemExit(f"no asset of {sorted(missing)} in {assets}")
    if any("/releases/download/untagged-" in asset["url"] for asset in chosen):
        raise SystemExit("a draft release's assets have no public URL: publish it first")
    pages, names = released(chosen)
    # Each staged project's files as public/simple/ lists them, but the releases' own.
    for project in STAGED:
        listed = PUBLIC / "simple" / project / "index.html"
        if listed.is_file():
            pages.setdefault(project, [])[:0] = [
                found.group(0) for found in re.finditer(r"<a [^>]*>([^<]+)</a>[^\n]*\n", listed.read_text())
                if found.group(1) not in names.get(project, set())]
    for requirement in upstreams:
        project, links = upstream(requirement)
        pages.setdefault(project, [])[:0] = links
    rendered = {project: PAGE.format(title=f"Links for {project}", body="".join(links))
                for project, links in sorted(pages.items())}
    rendered[""] = PAGE.format(title="Simple index",
                               body="".join(f'<a href="{name}/">{name}</a><br>\n' for name in sorted(pages)))
    digest = hashlib.sha256("".join(f"{name}\0{page}\0" for name, page in sorted(rendered.items())).encode())
    prefix = f"staging/{version}/{digest.hexdigest()[:16]}/simple/"
    for project, page in rendered.items():
        target = PUBLIC / prefix / project / "index.html"
        if target.is_file() and target.read_text() != page:
            raise SystemExit(f"{target}: held with other bytes; a staging page is never rewritten")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page)
    print(prefix)
    return 0


def pins(locks: list[str]) -> dict[str, set[str]]:
    """What `uv pip compile --generate-hashes` locks pin, by project: each pinned file's sha256."""
    found: dict[str, set[str]] = {}
    project = None
    for line in "\n".join(locks).splitlines():
        if pinned := re.match(r"([A-Za-z0-9_.-]+)==\S+", line):
            project = canonical(pinned.group(1))
        elif not line.startswith(" "):
            project = None
        if project and (hashed := re.search(r"--hash=sha256:([0-9a-f]{64})", line)):
            found.setdefault(project, set()).add(hashed.group(1))
    return found


def pinned(assets: Path, locks: list[Path]) -> int:
    """Each file of the fork's projects (STAGED) Dew's `locks` pin that public/simple/ does not list yet, listed
    there at its GitHub release asset and sha256, with its core metadata where the release holds it beside it; a
    project new to the index given its page and the root's link. Nothing is ever removed. Exit 1 naming each pinned
    file no published release holds at its sha256."""
    # A draft release's assets have no public URL: none is listed.
    inventory = [asset for asset in map(json.loads, assets.read_text().splitlines())
                 if "/releases/download/untagged-" not in asset["url"]]
    by_digest = {asset["digest"].removeprefix("sha256:"): asset for asset in inventory
                 if (asset.get("digest") or "").startswith("sha256:")}
    problems, added = [], 0
    for project, digests in sorted(pins([lock.read_text() for lock in locks]).items()):
        # The fork's projects alone: any other resolves from where it always has, which this index never shadows.
        if project not in STAGED:
            continue
        page = PUBLIC / "simple" / project / "index.html"
        text = page.read_text() if page.is_file() else PAGE.format(title=f"Links for {project}", body="")
        new = []
        for digest in sorted(digests):
            if f"#sha256={digest}" in text:
                continue
            asset = by_digest.get(digest)
            if asset is None:
                problems.append(f"{project}: no release holds its pinned file of sha256 {digest}")
                continue
            metadata = next((each for each in inventory if each["url"] == asset["url"] + ".metadata"), None)
            new.append(link(asset["url"], digest, asset["name"],
                            metadata=metadata["digest"].removeprefix("sha256:") if metadata and (
                                metadata.get("digest") or "").startswith("sha256:") else None))
        if new:
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(text.replace("</body>", "".join(new) + "</body>", 1))
            added += len(new)
            root = PUBLIC / "simple" / "index.html"
            if f'<a href="{project}/">' not in root.read_text():
                listed = sorted({*re.findall(r'<a href="([^"/]+)/">', root.read_text()), project})
                root.write_text(PAGE.format(title="Simple index",
                                            body="".join(f'<a href="{name}/">{name}</a><br>\n' for name in listed)))
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{added} pinned file(s) listed")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="index.py", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    staging.add_argument("version")
    staging.add_argument("assets", type=Path)
    staging.add_argument("--release", action="append", required=True)
    staging.add_argument("--upstream", action="append", default=[])
    pinning = commands.add_parser("pinned")
    pinning.add_argument("assets", type=Path)
    pinning.add_argument("locks", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "pinned":
        return pinned(args.assets, args.locks)
    return stage(args.version, args.assets, args.release, args.upstream)


if __name__ == "__main__":
    sys.exit(main())
