#!/usr/bin/env python3
"""Check the conversion ledger against the code (port plan §10).

    python3 -I -B scripts/upstream_ledger.py [--check]

The ledger is docs/development/issues/README.md: gaps in the toolchain or a library bodh builds on, each with its id
(`L1`, `L3b`, …; `—` for a measured cost with no stand-in), bodh's addendum, the owning issue
(`<repo>:docs/development/issues/<file>.md`) and bodh's stand-in. A gap is open, and its row is in the "Open" table with
its addendum in that folder, until the pinned toolchain carries the fix; then the stand-in goes, and the row moves to
the "Retired" table with its addendum in `archived/`. An open gap's stand-in in `src/` carries a note,
`# UPSTREAM(Ln): <repo>:<path>`, followed by what retires it and a `parity:` line. This checks:

1. every `UPSTREAM(Ln)` note names an open row, and the owning issue that row names, and says `parity:` within its
   next two lines;
2. every open row with an id has at least one note in `src/` naming its owning issue, so temporary code is always
   marked (a gap split across two repositories is marked once for each);
3. every addendum the ledger links exists where its table says: in docs/development/issues/ for an open row, in its
   `archived/` for a retired one; and every addendum in either folder has its row;
4. every open row's owning issue exists at `<parent>/<repo>/<path>` and holds bodh's filed addendum (a heading naming
   bodh). The upstream repos are siblings of this one; where one isn't checked out, as on CI, its issues are reported
   as unverified, not failed;
5. an open row whose issue the owner has closed (moved to `archived/`) is listed in the README's "Closed upstream, not
   in the pin" table with the release that closed it and the version the cyrius pin carries, and the pin still has that
   version, older than the fix: the stand-in stays until the pin moves. Once the pin carries the fix, the row fails
   until the stand-in is retired. A listed issue that is still open upstream fails too;
6. a retired row's fix is in the pin (`lib/<repo>.cyr`'s `# Version:`, or cyrius.cyml's own pin for cyrius, is at least
   the release the row names), no `UPSTREAM` note is left for its id and issue, and the owning issue is archived
   upstream (unverified without the sibling), so a gap that comes back is noticed.

It prints the ledger's state either way; with `--check` (the gate) it exits 1 on any failure. Stdlib only.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOS = ROOT.parent
ISSUES = ROOT / "docs" / "development" / "issues"
LEDGER = ISSUES / "README.md"
NOTE = re.compile(r"UPSTREAM\((L\d+[a-z]?)\):\s*([a-z0-9_-]+:docs/\S+\.md)")
ROW = re.compile(r"^\| (L\d+[a-z]?|—)(?: \([^)]*\))? \| \[[^\]]+\]\(([^)/]+)\) \| `([a-z0-9_-]+:docs/[^`]+\.md)` \|")
CLOSED = re.compile(r"^\| (L\d+[a-z]?|—)(?: \([^)]*\))? \| ([a-z0-9_-]+) (\d+\.\d+\.\d+) \| \2 (\d+\.\d+\.\d+) \|")
RETIRED = re.compile(r"^\| (L\d+[a-z]?|—)(?: \([^)]*\))? \| \[[^\]]+\]\(archived/([^)]+)\) \| "
                     r"`([a-z0-9_-]+):(docs/[^`]+\.md)` \| \3 (\d+\.\d+\.\d+) \|")
LIB_VERSION = re.compile(r"^# Version: (\d+\.\d+\.\d+)", re.M)
PIN = re.compile(r'^cyrius = "(\d+\.\d+\.\d+)"', re.M)


def ledger():
    """[(id, addendum file, owning issue)] from the README's "Open" table."""
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if m:
            rows.append(m.groups())
    return rows


def closed_rows():
    """{(id, repo): (closed in, the pin's version)} from the README's "Closed upstream, not in the pin" table."""
    out = {}
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        m = CLOSED.match(line)
        if m:
            out[(m.group(1), m.group(2))] = (m.group(3), m.group(4))
    return out


def retired_rows():
    """[(id, addendum file, repo, the owning issue's archived path, fixed in)] from the README's "Retired" table."""
    return [m.groups() for m in map(RETIRED.match, LEDGER.read_text(encoding="utf-8").splitlines()) if m]


def pinned_version(repo):
    """The version of repo that bodh's pin carries: cyrius.cyml's pin for cyrius itself, else the `# Version:` of the
    pin's copy, lib/<repo>.cyr; None when there is none."""
    path, pat = (ROOT / "cyrius.cyml", PIN) if repo == "cyrius" else (ROOT / "lib" / f"{repo}.cyr", LIB_VERSION)
    m = pat.search(path.read_text(encoding="utf-8")) if path.is_file() else None
    return m.group(1) if m else None


def ver(v):
    return tuple(int(p) for p in v.split("."))


def holds_bodh(target):
    text = target.read_text(encoding="utf-8")
    return re.search(r"^#+ .*\bbodh\b", text, re.M | re.I) or "**bodh 2.0.0**" in text


def notes():
    """[(file, line, id, issue, has a parity line)] for every UPSTREAM note in src/."""
    out = []
    for path in sorted((ROOT / "src").glob("*.cyr")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for k, line in enumerate(lines):
            m = NOTE.search(line)
            if m:
                parity = any("parity:" in l for l in lines[k:k + 3])
                out.append((path.relative_to(ROOT), k + 1, m.group(1), m.group(2), parity))
    return out


def check_notes(rows, found, fails):
    issues_of = {}
    for rid, _, issue in rows:
        issues_of.setdefault(rid, set()).add(issue)
    for path, line, rid, issue, parity in found:
        if rid not in issues_of:
            fails.append(f"{path}:{line}: UPSTREAM({rid}) names no open ledger row")
        elif issue not in issues_of[rid]:
            fails.append(f"{path}:{line}: UPSTREAM({rid}) names {issue}, not the ledger's {sorted(issues_of[rid])}")
        if not parity:
            fails.append(f"{path}:{line}: UPSTREAM({rid}) has no `parity:` line")
    marked = {(rid, issue) for _, _, rid, issue, _ in found}
    for rid, _, issue in rows:
        if rid != "—" and (rid, issue) not in marked:
            fails.append(f"{rid}: no UPSTREAM({rid}) note in src/ names {issue}")


def check_open(rows, closed, fails, unverified, waiting):
    for rid, addendum, issue in rows:
        if not (ISSUES / addendum).is_file():
            fails.append(f"{rid}: the addendum {addendum} is missing from {ISSUES.relative_to(ROOT)}")
        repo, rel = issue.split(":", 1)
        if not (REPOS / repo).is_dir():
            unverified.append(issue)
            continue
        target = REPOS / repo / rel
        archived = REPOS / repo / Path(rel).parent / "archived" / Path(rel).name
        if target.is_file():
            if (rid, repo) in closed:
                fails.append(f"{rid}: the ledger lists {issue} as closed upstream, but it is open there")
            if not holds_bodh(target):
                fails.append(f"{rid}: {issue} holds no bodh addendum (file {addendum})")
        elif not archived.is_file():
            fails.append(f"{rid}: {issue} is missing upstream")
        elif (rid, repo) not in closed:
            fails.append(f"{rid}: {issue} is archived upstream: list it under \"Closed upstream, not in the pin\", or "
                         "retire the stand-in")
        else:
            fixed, says = closed[(rid, repo)]
            pinned = pinned_version(repo)
            if not pinned:
                fails.append(f"{rid}: no version of {repo} in the pin to hold against {repo} {fixed}")
            elif pinned != says:
                fails.append(f"{rid}: the ledger says the pin carries {repo} {says}, it carries {pinned}")
            elif ver(pinned) >= ver(fixed):
                fails.append(f"{rid}: the pin carries {repo} {pinned}, which has {repo} {fixed}'s fix: retire the "
                             "stand-in")
            else:
                waiting.append(f"{rid}: closed in {repo} {fixed}; the pin carries {pinned}, so the stand-in stays")
            if not holds_bodh(archived):
                fails.append(f"{rid}: {issue} (archived) holds no bodh addendum (file {addendum})")


def check_retired(retired, found, fails, unverified):
    for rid, addendum, repo, rel, fixed in retired:
        if not (ISSUES / "archived" / addendum).is_file():
            fails.append(f"{rid}: the retired addendum {addendum} is missing from "
                         f"{(ISSUES / 'archived').relative_to(ROOT)}")
        pinned = pinned_version(repo)
        if not pinned:
            fails.append(f"{rid}: retired, but no version of {repo} in the pin to hold against {repo} {fixed}")
        elif ver(pinned) < ver(fixed):
            fails.append(f"{rid}: retired, but the pin carries {repo} {pinned}, older than {repo} {fixed}'s fix")
        name = Path(rel).name
        for path, line, nid, issue, _ in found:
            if nid == rid and issue.startswith(f"{repo}:") and issue.endswith(name):
                fails.append(f"{path}:{line}: UPSTREAM({nid}) is left for a retired row")
        if not (REPOS / repo).is_dir():
            unverified.append(f"{repo}:{rel}")
        elif not (REPOS / repo / rel).is_file():
            fails.append(f"{rid}: retired, but {repo}:{rel} is not there: is the issue open again?")


def main(argv):
    check = "--check" in argv
    rows, retired = ledger(), retired_rows()
    found = notes()
    closed = closed_rows()
    fails, unverified, waiting = [], [], []
    if not rows and not retired:
        fails.append(f"{LEDGER.relative_to(ROOT)} has no ledger rows")
    check_notes(rows, found, fails)
    check_open(rows, closed, fails, unverified, waiting)
    check_retired(retired, found, fails, unverified)
    for folder, listed in ((ISSUES, {a for _, a, _ in rows}), (ISSUES / "archived", {r[1] for r in retired})):
        for path in sorted(folder.glob("*.addendum.md")):
            if path.name not in listed:
                fails.append(f"{path.relative_to(ROOT)} has no row in its table")
    for rid, addendum, issue in rows:
        n = sum(1 for _, _, r, i, _ in found if r == rid and i == issue)
        print(f"  open     {rid:4s} {n} note(s)  {issue}")
    for rid, _, repo, rel, fixed in retired:
        print(f"  retired  {rid:4s} fixed in {repo} {fixed}, the pin carries {pinned_version(repo)}  {repo}:{rel}")
    for issue in sorted(set(unverified)):
        print(f"unverified (sibling not checked out): {issue}")
    for msg in waiting:
        print("closed upstream, not in the pin:", msg)
    for msg in fails:
        print("FAILED:", msg)
    print(f"upstream ledger: {len(rows)} open rows, {len(retired)} retired, {len(found)} UPSTREAM notes in src/, "
          f"{len(waiting)} closed upstream but not in the pin, {len(set(unverified))} unverified, {len(fails)} "
          "failures")
    return 1 if check and fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
