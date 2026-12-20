"""Dew's package index as static pages on GitHub Pages (rows 15572, 16072): PEP 503 pages whose every file is a
published GitHub release asset, or an upstream release's PyPI file, linked at its own sha256. No storage service but
GitHub's releases and Pages; nothing here writes anywhere but public/.

    python3 index.py stage VERSION ASSETS --locks LOCK... --release TAG... [--upstream flax==0.12.10 ...]
    python3 index.py pinned ASSETS LOCK...

ASSETS is a JSON-lines inventory of GitHub release assets ({"tag", "name", "digest": "sha256:<hex>", "url"}),
written by `gh api` (`assets.sh`); a draft's assets, which have no public URL, are never linked. The index serves
the projects Dew builds a file of alone (`MANAGED`: the JAX fork's six, `STAGED`, and every other project a file of
which Dew's locks pin and PyPI does not hold), each page holding every file a project's page needs for first-index
resolution: Dew's locks resolve each MANAGED project from the first index
that lists it, and every other project from where they always have, which this index never lists.

A pinned file is found by what its lock says of it, whole (`pinned_files`): its project and version, as the file's own
name states them, and its sha256, at a published release asset of that project; an upstream file of Flax's at PyPI's
own record of that version. A pin no such file holds is named and refused, and so is a pinned version with no hash.

`stage` writes release VERSION's staging index, as patch-stack's `staging` job laid one out, at
public/staging/<version>/<digest>/simple/: each MANAGED project with every file the given locks pin of it (every
platform's, so a lock of the new release still resolves each platform the release does not build yet) and each wheel
(and, beyond STAGED, sdist) of the given releases, and each `--upstream` release's PyPI files. `<digest>` names the
pages' content, so a page is never rewritten under a path a lock names. `pinned` lists in public/simple/ each file
Dew's main's locks pin of a MANAGED project that its page lacks; nothing is ever removed."""

from __future__ import annotations

import argparse
import functools
import hashlib
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent / "public"
STAGED = ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")
"""patch_stack.py's STAGED: the JAX fork's projects."""
MANAGED = (*STAGED, "dew-cutlass-cu12", "dew-cutlass-cu13", "egglog", "fasttext-numpy2-wheel", "flax", "qwix", "rime", "tokamax")
"""Every project this index serves: the JAX fork's, and each other one a file of which Dew's locks pin that PyPI does
not hold, or did (a fork's build: AshishKumar4/flax's flax, AshishKumar4/egglog-python's egglog; Dew's own:
dew-cutlass's earlier releases; or a build of a released version for a platform PyPI has none of:
fasttext-numpy2-wheel's), with upstream's files of it that Dew's locks pin. A project PyPI holds every file of
(dew-flash-attn) is not listed: Dew's locks resolve it from PyPI."""
PAGE = ('<!DOCTYPE html>\n<html><head><meta name="pypi:repository-version" content="1.1">'
        "<title>{title}</title></head>\n<body><h1>{title}</h1>\n{body}</body></html>\n")
"""patch_stack.py's PAGE: PEP 503's simple API at PEP 629's repository version 1.1."""
SDIST = re.compile(r"([A-Za-z0-9_.]+)-(\d[A-Za-z0-9_.!+]*)\.tar\.gz")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def named(filename: str) -> tuple[str, str] | None:
    """The project and version a distribution's file name states (a wheel's or an sdist's), PEP 503-normalized."""
    if filename.endswith(".whl"):
        project, version, *_ = filename.split("-")
        return canonical(project), version
    if found := SDIST.fullmatch(filename):
        return canonical(found.group(1)), found.group(2)
    return None


def link(url: str, digest: str, name: str, requires: str | None = None, metadata: str | None = None) -> str:
    return (f'<a href="{url}#sha256={digest}"'
            + (f' data-requires-python="{html.escape(requires)}"' if requires else "")
            + (f' data-dist-info-metadata="sha256={metadata}" data-core-metadata="sha256={metadata}"'
               if metadata else "")
            + f">{name}</a><br>\n")


@functools.cache
def pypi(project: str, version: str) -> tuple[dict, ...]:
    """PyPI's files of `project` `version`, each {filename, url, digests, requires_python}."""
    request = urllib.request.Request(f"https://pypi.org/pypi/{project}/{version}/json",
                                     headers={"User-Agent": "dew-wheel-index/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return tuple(json.load(response)["urls"])


def published(assets: Path) -> list[dict]:
    """The inventory's assets of published releases (a draft's have no public URL), hashed or not: a selected file
    GitHub states no sha256 of is refused where it is selected, never dropped unseen."""
    return [asset for asset in map(json.loads, assets.read_text().splitlines())
            if "/releases/download/untagged-" not in asset["url"]]


def hashed(asset: dict) -> str | None:
    """The sha256 GitHub states of `asset`, if any."""
    digest = asset.get("digest") or ""
    return digest.removeprefix("sha256:") if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) else None


def placed(files: dict[str, dict[str, tuple[str, str]]], project: str, name: str, digest: str, anchor: str) -> None:
    """`anchor`, file `name` of `project` at `digest`, on its page: the one owner of a page's files, which refuses one
    name at two digests (a stale link never survives beside its file's true sha256)."""
    held = files.setdefault(project, {}).get(name)
    if held is not None and held[0] != digest:
        raise SystemExit(f"{project}: {name} at two sha256s, {held[0]} and {digest}")
    files[project][name] = (digest, anchor)


def asset_link(asset: dict, inventory: list[dict]) -> str:
    """`asset` linked at GitHub's sha256, with its core metadata where its release holds FILE.metadata beside it."""
    beside = next((each for each in inventory if each["url"] == asset["url"] + ".metadata"), None)
    return link(asset["url"], hashed(asset), asset["name"], metadata=hashed(beside) if beside else None)


def pins(locks: list[str]) -> dict[tuple[str, str], set[str]]:
    """What `uv pip compile --generate-hashes` locks pin: each project and version with every file's sha256."""
    found: dict[tuple[str, str], set[str]] = {}
    key = None
    for line in "\n".join(locks).splitlines():
        if pinned := re.match(r"([A-Za-z0-9_.-]+)==([^\s;\\]+)", line):
            key = (canonical(pinned.group(1)), pinned.group(2))
            found.setdefault(key, set())
        elif not line.startswith(" "):
            key = None
        if key and (hashed := re.search(r"--hash=sha256:([0-9a-f]{64})", line)):
            found[key].add(hashed.group(1))
    return found


def pinned_files(locks: list[str], inventory: list[dict]) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Each file the locks pin of a MANAGED project, by project and file name, its link; and why a pin is held by no
    file: one whose sha256 no published release asset of that project and version holds (nor, for an upstream file of
    a project beyond STAGED, PyPI's record of that version), and a pinned version with no hash."""
    by_digest: dict[str, list[dict]] = {}
    for asset in inventory:
        if (digest := hashed(asset)) is not None:
            by_digest.setdefault(digest, []).append(asset)
    files: dict[str, dict[str, tuple[str, str]]] = {}
    problems = []
    for (project, version), digests in sorted(pins(locks).items()):
        if project not in MANAGED:
            continue
        if not digests:
            problems.append(f"{project}=={version}: pinned with no hash")
        for digest in sorted(digests):
            asset = next((each for each in by_digest.get(digest, []) if named(each["name"]) == (project, version)),
                         None)
            if asset is not None:
                placed(files, project, asset["name"], digest, asset_link(asset, inventory))
                continue
            upstream = next((each for each in (pypi(project, version) if project not in STAGED else ())
                             if each["digests"]["sha256"] == digest), None)
            if upstream is not None:
                placed(files, project, upstream["filename"], digest,
                       link(upstream["url"], digest, upstream["filename"], upstream.get("requires_python")))
                continue
            problems.append(f"{project}=={version}: no published release holds its pinned file {digest}")
    return files, problems


def stage(version: str, assets: Path, locks: list[Path], releases: list[str], upstreams: list[str]) -> int:
    inventory = published(assets)
    chosen = [asset for asset in inventory if asset["tag"] in releases]
    if missing := set(releases) - {asset["tag"] for asset in chosen}:
        raise SystemExit(f"no published asset of {sorted(missing)} in {assets}")
    files, problems = pinned_files([lock.read_text() for lock in locks], inventory)
    for asset in chosen:
        found = named(asset["name"])
        if found and found[0] in MANAGED and (asset["name"].endswith(".whl") or found[0] not in STAGED):
            if hashed(asset) is None:
                problems.append(f"{asset['tag']}: GitHub states no sha256 of {asset['name']}")
                continue
            placed(files, found[0], asset["name"], hashed(asset), asset_link(asset, inventory))
    for requirement in upstreams:
        project, _, wanted = requirement.partition("==")
        for each in pypi(canonical(project), wanted):
            placed(files, canonical(project), each["filename"], each["digests"]["sha256"],
                   link(each["url"], each["digests"]["sha256"], each["filename"], each.get("requires_python")))
    if problems:
        raise SystemExit("\n".join(problems))
    rendered = {project: PAGE.format(title=f"Links for {project}", body="".join(links[name][1] for name in sorted(links)))
                for project, links in sorted(files.items())}
    rendered[""] = PAGE.format(title="Simple index",
                               body="".join(f'<a href="{name}/">{name}</a><br>\n' for name in sorted(files)))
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


def pinned(assets: Path, locks: list[Path]) -> int:
    inventory = published(assets)
    files, problems = pinned_files([lock.read_text() for lock in locks], inventory)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    added = 0
    for project, links in sorted(files.items()):
        page = PUBLIC / "simple" / project / "index.html"
        text = page.read_text() if page.is_file() else PAGE.format(title=f"Links for {project}", body="")
        listed_at = dict((name, digest) for digest, name in re.findall(r'#sha256=([0-9a-f]{64})"[^>]*>([^<]+)</a>', text))
        if clash := [name for name, (digest, _) in links.items() if listed_at.get(name, digest) != digest]:
            print(f"{project}: {', '.join(clash)} listed at another sha256 than its pin", file=sys.stderr)
            return 1
        new = [anchor for name, (_, anchor) in sorted(links.items()) if name not in listed_at]
        if not new:
            continue
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text.replace("</body>", "".join(new) + "</body>", 1))
        added += len(new)
        root = PUBLIC / "simple" / "index.html"
        listed = set(re.findall(r'<a href="([^"/]+)/">', root.read_text()))
        if project not in listed:
            root.write_text(PAGE.format(title="Simple index", body="".join(
                f'<a href="{name}/">{name}</a><br>\n' for name in sorted({*listed, project}))))
    print(f"{added} pinned file(s) listed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="index.py", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    staging.add_argument("version")
    staging.add_argument("assets", type=Path)
    staging.add_argument("--locks", type=Path, nargs="+", required=True)
    staging.add_argument("--release", action="append", required=True)
    staging.add_argument("--upstream", action="append", default=[])
    pinning = commands.add_parser("pinned")
    pinning.add_argument("assets", type=Path)
    pinning.add_argument("locks", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "pinned":
        return pinned(args.assets, args.locks)
    return stage(args.version, args.assets, args.locks, args.release, args.upstream)


if __name__ == "__main__":
    sys.exit(main())
