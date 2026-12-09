#!/usr/bin/env python3
"""Check the conversion ledger against the code (port plan §10).

    python3 -I -B scripts/upstream_ledger.py [--check]

The ledger is the table in docs/development/issues/README.md: one row per gap in the toolchain or a library bodh
builds on, with its id (`L1`, `L3b`, …; `—` for a measured cost with no stand-in), bodh's addendum (a file in that
folder), the owning issue (`<repo>:docs/development/issues/<file>.md`) and bodh's stand-in. Each stand-in in `src/`
carries a note, `# UPSTREAM(Ln): <repo>:<path>`, followed by what retires it and a `parity:` line. This checks:

1. every `UPSTREAM(Ln)` note names a ledger row, and the owning issue that row names, and says `parity:` within its
   next two lines;
2. every ledger row with an id has at least one note in `src/` naming its owning issue, so temporary code is always
   marked (a gap split across two repositories, as L3b, is marked once for each);
3. every addendum the ledger links exists in docs/development/issues/;
4. every owning issue exists at `<parent>/<repo>/<path>` and holds bodh's filed addendum (a heading naming bodh).
   The upstream repos are siblings of this one; where one isn't checked out, as on CI, its issues are reported as
   unverified, not failed;
5. an issue the owner has closed (moved to `archived/`) is listed in the README's "Closed upstream, not in the pin"
   table with the release that closed it and the version the cyrius pin carries, and `lib/<repo>.cyr` (the pin's
   copy) still has that version, older than the fix: the stand-in stays until the pin moves. Once `lib/` carries the
   fix, the row fails until the stand-in is retired. A listed issue that is still open upstream fails too.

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
ROW = re.compile(r"^\| (L\d+[a-z]?|—)(?: \([^)]*\))? \| \[[^\]]+\]\(([^)]+)\) \| `([a-z0-9_-]+:docs/[^`]+\.md)` \|")
CLOSED = re.compile(r"^\| (L\d+[a-z]?|—)(?: \([^)]*\))? \| ([a-z0-9_-]+) (\d+\.\d+\.\d+) \| \2 (\d+\.\d+\.\d+) \|")
LIB_VERSION = re.compile(r"^# Version: (\d+\.\d+\.\d+)", re.M)


def ledger():
    """[(id, addendum file, owning issue)] from the README's table."""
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


def main(argv):
    check = "--check" in argv
    rows = ledger()
    found = notes()
    closed = closed_rows()
    fails = []
    unverified = []
    waiting = []
    if not rows:
        fails.append(f"{LEDGER.relative_to(ROOT)} has no ledger rows")
    issues_of = {}
    for rid, _, issue in rows:
        issues_of.setdefault(rid, set()).add(issue)
    for path, line, rid, issue, parity in found:
        if rid not in issues_of:
            fails.append(f"{path}:{line}: UPSTREAM({rid}) names no ledger row")
        elif issue not in issues_of[rid]:
            fails.append(f"{path}:{line}: UPSTREAM({rid}) names {issue}, not the ledger's {sorted(issues_of[rid])}")
        if not parity:
            fails.append(f"{path}:{line}: UPSTREAM({rid}) has no `parity:` line")
    marked = {(rid, issue) for _, _, rid, issue, _ in found}
    for rid, _, issue in rows:
        if rid != "—" and (rid, issue) not in marked:
            fails.append(f"{rid}: no UPSTREAM({rid}) note in src/ names {issue}")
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
            fixed, pinned = closed[(rid, repo)]
            lib = ROOT / "lib" / f"{repo}.cyr"
            m = LIB_VERSION.search(lib.read_text(encoding="utf-8")) if lib.is_file() else None
            if not m:
                fails.append(f"{rid}: no `# Version:` in lib/{repo}.cyr to hold against {repo} {fixed}")
            elif m.group(1) != pinned:
                fails.append(f"{rid}: the ledger says the pin carries {repo} {pinned}, lib/{repo}.cyr is {m.group(1)}")
            elif ver(pinned) >= ver(fixed):
                fails.append(f"{rid}: the pin carries {repo} {pinned}, which has {repo} {fixed}'s fix: retire the "
                             "stand-in")
            else:
                waiting.append(f"{rid}: closed in {repo} {fixed}; the pin carries {pinned}, so the stand-in stays")
            if not holds_bodh(archived):
                fails.append(f"{rid}: {issue} (archived) holds no bodh addendum (file {addendum})")
    for rid, addendum, issue in rows:
        n = sum(1 for _, _, r, i, _ in found if r == rid and i == issue)
        print(f"  {rid:4s} {n} note(s)  {issue}")
    for issue in sorted(set(unverified)):
        print(f"unverified (sibling not checked out): {issue}")
    for msg in waiting:
        print("closed upstream, not in the pin:", msg)
    for msg in fails:
        print("FAILED:", msg)
    print(f"upstream ledger: {len(rows)} rows, {len(found)} UPSTREAM notes in src/, {len(waiting)} closed upstream but "
          f"not in the pin, {len(set(unverified))} unverified, {len(fails)} failures")
    return 1 if check and fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
