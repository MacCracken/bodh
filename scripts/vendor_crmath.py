"""Vendors the correctly rounded f64 primitives bodh needs into src/crmath_data.cyr and src/crmath.cyr (ADR 0003, port
plan §8.1, ledger L1).

bodh 1.1.0 calls exp, ln, ln_1p, log2, powf, tanh and atan2 (sqrt is the correctly rounded builtin). Every one already
exists, correctly rounded, in a finished sibling port, all from kimiya's two-phase (Ziv) method on MPFR-generated
tables, using only + − × ÷, `f64_sqrt` and integer bit operations:
- exp, ln, pow, atan2: kimiya 2.0.2's src/mathx.cyr (the originals);
- log1p, log2: pramana 2.0.2's src/crmath_ext.cyr, built on kimiya's ln core and triple-double helpers;
- tanh: ushma 2.0.1's src/mathx.cyr, built on kimiya's exp core and helpers.

After pramana's scripts/vendor_crmath.py: this copies the dependency closure (functions with their doc comments, the
tables and constants they read) from each sibling's **git tag**, never a working tree, and renames every prefix to
bodh's (`_km_`, `_pmn_km_`, `_pmn_`, `_us_` → `_bdh_`; `_KM_`, `_PMN_KM_`, `_PMN_`, `_US_` → `_BDH_`). Where ushma's
or pramana's code calls one of kimiya's helpers or reads one of its tables through its own copy, the script asserts the
copy is kimiya's, text for text (after renaming), and then uses kimiya's once. The output order is kimiya's closure in
kimiya's order, then pramana's functions, then ushma's.

From kimiya 2.0.2 on, kimiya's tables are `const` string literals (its docs/architecture/001-vendored-mathx.md): the
script gathers `const` items with the `var`s and copies each line byte for byte, renaming only its name, so a program
that holds several vendors' copies stores the bytes once. A const has no storage and cyrius refuses `&` on one, so the
three tags move together: the script refuses any copied read `&T` of a const table T, and any ushma copy of a kimiya
helper or table that differs from kimiya's text, rather than patching a sibling's code (bodh carries no downstream
workaround; a fix goes to the sibling's tag). Where a table's words agree but its form differs, it says so.

    python3 -I -B scripts/vendor_crmath.py .            # write src/crmath_data.cyr and src/crmath.cyr
    python3 -I -B scripts/vendor_crmath.py . --check    # exit 1 when either differs from what the tags give

Without the sibling checkouts beside this one (CI checks out bodh alone), `--check` reports "unverified" and exits 0:
scripts/golden/cr_verify.py, which needs only MPFR, is the proof that matters. Stdlib only.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ".")
CHECK = "--check" in sys.argv
REPOS = os.path.dirname(ROOT)
KIMIYA = ("kimiya", "2.0.2")
PRAMANA = ("pramana", "2.0.2")
USHMA = ("ushma", "2.0.1")

K_ROOTS = [
    "_km_cr_exp", "_km_cr_exp_fast", "_km_cr_exp_acc",
    "_km_cr_ln", "_km_cr_ln_fast", "_km_cr_ln_acc",
    "_km_cr_pow", "_km_cr_pow_fast", "_km_cr_pow_acc",
    "_km_cr_atan2", "_km_cr_atan2_fast", "_km_cr_atan2_acc",
]
P_FNS = ["_pmn_log1p_special", "_pmn_log1p_small_core", "_pmn_cr_log1p_fast", "_pmn_log1p_td", "_pmn_cr_log1p_acc",
         "_pmn_cr_log1p", "_pmn_log2_split", "_pmn_cr_log2_fast", "_pmn_cr_log2_acc", "_pmn_cr_log2"]
U_FNS = ["_us_expm1_dd", "_us_expm1_td", "_us_cr_tanh", "_us_cr_tanh_fast", "_us_cr_tanh_acc"]

OUT_DATA = os.path.join(ROOT, "src", "crmath_data.cyr")
OUT_FNS = os.path.join(ROOT, "src", "crmath.cyr")


def items(text, kind):
    """{name: (start, end)} of the top-level `fn`, `var` or `const` items of text, each starting at its doc comment."""
    out = {}
    lines = text.split("\n")
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln) + 1)
    pat = re.compile({"fn": r"^fn (\w+)\(", "var": r"^var (\w+)", "const": r"^const (\w+)"}[kind])
    for i, ln in enumerate(lines):
        m = pat.match(ln)
        if not m:
            continue
        j = i
        while j > 0 and lines[j - 1].startswith("#"):
            j -= 1
        k = i
        if kind == "fn":
            while lines[k] != "}":
                k += 1
        elif "{" in ln and "}" not in ln:
            while not lines[k].startswith("}"):
                k += 1
        out[m.group(1)] = (offs[j], offs[k + 1])
    return out


def bare(text, start, end):
    """An item without its doc comment: from its `fn`/`var`/`const` line on (copies of the same function in two repos
    carry different comments)."""
    body = text[start:end]
    m = re.search(r"^(fn|var|const) ", body, re.M)
    return body[m.start():] if m else body


def words(text, start, end):
    """The 64-bit words a data item holds: a `const` literal's little-endian bytes, an array's initializer, a scalar."""
    body = bare(text, start, end)
    lit = re.match(r'const \w+ = "((?:\\x[0-9A-Fa-f]{2})*)";', body)
    if lit:
        b = bytes(int(h, 16) for h in re.findall(r"\\x([0-9A-Fa-f]{2})", lit.group(1)))
        assert len(b) % 8 == 0, "a table literal is not whole 64-bit words"
        return [int.from_bytes(b[i:i + 8], "little") for i in range(0, len(b), 8)]
    init = body[body.index("=") + 1:body.rindex(";")]
    return [int(v, 0) & (2 ** 64 - 1) for v in re.findall(r"-?0[xX][0-9A-Fa-f]+|-?\d+", init)]


def git_show(repo, path):
    name, tag = repo
    return subprocess.run(["git", "-C", os.path.join(REPOS, name), "show", f"{tag}:{path}"], capture_output=True,
                          text=True, check=True).stdout


def git_commit(repo):
    name, tag = repo
    return subprocess.run(["git", "-C", os.path.join(REPOS, name), "rev-parse", "--short", tag], capture_output=True,
                          text=True, check=True).stdout.strip()


def to_bdh(text):
    """Every sibling prefix to bodh's. Longest first: `_pmn_km_` before `_pmn_`."""
    for a, b in (("_pmn_km_", "_bdh_"), ("_PMN_KM_", "_BDH_"), ("_pmn_", "_bdh_"), ("_PMN_", "_BDH_"),
                 ("_km_", "_bdh_"), ("_KM_", "_BDH_"), ("_us_", "_bdh_"), ("_US_", "_BDH_")):
        text = re.sub(r"\b" + a, b, text)
    return text


def wrap(text):
    """A comment line the rename pushed past 120 columns is wrapped at its last space before them (lint's limit)."""
    out = []
    for line in text.split("\n"):
        stripped = line.lstrip()
        if len(line) <= 120 or not stripped.startswith("#"):
            out.append(line)
            continue
        lead = line[: len(line) - len(stripped)] + "# "
        cut = line.rfind(" ", 0, 121)
        out.append(line[:cut])
        out.append(lead + line[cut + 1:])
    return "\n".join(out)


def closure(src, fns, roots, prefix_re, dvars, consts):
    """The functions reachable from roots in src (names matching prefix_re), and the data vars and consts they read."""
    seen, need, cneed, stack = set(), set(), set(), list(roots)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        a, b = fns[name]
        body = src[src.index("fn " + name + "(", a):b]
        for ref in re.findall(prefix_re, body):
            if ref in fns and ref not in seen:
                stack.append(ref)
            elif ref in dvars:
                need.add(ref)
            elif ref in consts:
                cneed.add(ref)
    return seen, need, cneed


def generate():
    k_src = git_show(KIMIYA, "src/mathx.cyr")
    k_data = git_show(KIMIYA, "src/mathx_data.cyr")
    p_src = git_show(PRAMANA, "src/crmath_ext.cyr")
    u_src = git_show(USHMA, "src/mathx.cyr")
    u_data = git_show(USHMA, "src/mathx_data.cyr")
    # The data items: scalars are vars; from kimiya 2.0.2 on, the tables are consts.
    k_tables = items(k_data, "const")
    k_fns, k_vars, k_consts = items(k_src, "fn"), {**items(k_data, "var"), **k_tables}, items(k_src, "const")
    p_fns, p_vars, p_consts = items(p_src, "fn"), items(p_src, "var"), items(p_src, "const")
    u_fns, u_vars = items(u_src, "fn"), {**items(u_data, "var"), **items(u_data, "const")}
    for name in K_ROOTS:
        assert name in k_fns, f"kimiya {KIMIYA[1]} has no {name}"
    for name in P_FNS:
        assert name in p_fns, f"pramana {PRAMANA[1]} has no {name}"
    for name in U_FNS:
        assert name in u_fns, f"ushma {USHMA[1]} has no {name}"

    # pramana's log1p and log2: what they call of kimiya's (through `_pmn_km_`), and their own vars.
    k_extra, p_own_vars, p_own_consts = set(), set(), set()
    for name in P_FNS:
        a, b = p_fns[name]
        for ref in re.findall(r"\b(_(?:pmn|PMN)_\w+)\b", p_src[a:b]):
            if ref.startswith(("_pmn_km_", "_PMN_KM_")):
                km = "_km_" + ref[len("_pmn_km_"):] if ref.startswith("_pmn_km_") else "_KM_" + ref[len("_PMN_KM_"):]
                assert km in k_fns or km in k_vars or km in k_consts, f"pramana's {ref} has no kimiya {km}"
                k_extra.add(km)
            elif ref in p_fns:
                assert ref in P_FNS, f"pramana's log1p/log2 call {ref}, which is not vendored"
            elif ref in p_vars:
                p_own_vars.add(ref)
            elif ref in p_consts:
                p_own_consts.add(ref)
            else:
                raise AssertionError(f"pramana's {ref}: not found")

    # ushma's tanh: what it calls or reads of kimiya's (through its own copies), asserted to be kimiya's text.
    u_own_vars = set()
    for name in U_FNS:
        a, b = u_fns[name]
        for ref in re.findall(r"\b(_(?:us|US)_\w+)\b", u_src[a:b]):
            if ref in U_FNS:
                continue
            if ref.startswith("_us_"):
                km = "_km_" + ref[len("_us_"):]
                assert km in k_fns, f"ushma's {ref} has no kimiya {km}"
                assert to_bdh(bare(u_src, *u_fns[ref])) == to_bdh(bare(k_src, *k_fns[km])), \
                    f"ushma {USHMA[1]}'s {ref} differs from kimiya {KIMIYA[1]}'s {km}"
                k_extra.add(km)
            elif ref in u_vars:
                km = "_KM_" + ref[len("_US_"):]
                if km in k_vars:
                    if to_bdh(bare(u_data, *u_vars[ref])) != to_bdh(bare(k_data, *k_vars[km])):
                        same = words(u_data, *u_vars[ref]) == words(k_data, *k_vars[km])
                        raise AssertionError(f"ushma {USHMA[1]}'s {ref} differs from kimiya {KIMIYA[1]}'s {km}"
                                             + (" in form only: the same words" if same else ""))
                    k_extra.add(km)
                else:
                    u_own_vars.add(ref)
            else:
                raise AssertionError(f"ushma's {ref}: not found")

    k_roots = K_ROOTS + sorted(n for n in k_extra if n in k_fns)
    seen, need, cneed = closure(k_src, k_fns, k_roots, r"\b(_[kK][mM]_\w+)\b", k_vars, k_consts)
    need |= {n for n in k_extra if n in k_vars}
    cneed |= {n for n in k_extra if n in k_consts}
    order_fns = sorted(seen, key=lambda n: k_fns[n][0])
    order_vars = sorted(need, key=lambda n: k_vars[n][0])
    tables_used = [n for n in order_vars if n in k_tables]
    consts_head = [] if not tables_used else [
        "#",
        f"# The {len(tables_used)} tables are `const` string literals, as kimiya {KIMIYA[1]} writes them: each "
        "table's 64-bit words",
        "# little-endian, word i = load64(NAME + 8·i). A const has no storage, so it is read without `&` "
        "(the compiler",
        "# refuses one), nothing writes it, and it counts as no static data. Each line is kimiya's byte for byte "
        "but its",
        "# name, so the compiler stores identical literals once: a program that also holds another library's copy of",
        "# kimiya's tables stores the bytes once (kimiya docs/architecture/001-vendored-mathx.md). The scalars are i64",
        "# globals holding binary64 bit patterns.",
    ]
    order_consts = sorted(cneed, key=lambda n: k_consts[n][0])

    # Every vendored name, after renaming, must be distinct.
    names = [to_bdh(n) for n in order_fns + P_FNS + U_FNS + order_vars + order_consts
             + sorted(p_own_vars) + sorted(p_own_consts) + sorted(u_own_vars)]
    dup = sorted({n for n in names if names.count(n) > 1})
    assert not dup, f"names collide after renaming: {dup}"

    origins = {r[0]: f"{r[0]} {r[1]} (tag {r[1]}, {git_commit(r)})" for r in (KIMIYA, PRAMANA, USHMA)}
    common = [
        "# UPSTREAM(L1): ganita:docs/development/issues/2026-11-09-correctly-rounded-exp-sin-cos-hypot.md",
        "#   ganita 1.3.0 closed it with its correctly rounded tier, which the cyrius 6.7.18 pin (ganita 1.2.15) "
        "lacks;",
        "#   replace with that tier when the pin carries it. parity: every class C row at 0 ulp",
    ]
    data_head = [
        "# crmath_data.cyr — the tables of bodh's correctly rounded primitives (ADR 0003), vendored from",
        f"# {origins['kimiya']} src/mathx_data.cyr (generated there from MPFR 4.2.2),",
        f"# with {origins['ushma']}'s tanh threshold.",
        "# GENERATED by scripts/vendor_crmath.py: do not edit. Regenerate: python3 -I -B scripts/vendor_crmath.py .",
        "#",
        f"# The {len(order_vars) + len(u_own_vars)} tables and constants src/crmath.cyr reads, renamed to `_BDH_`. "
        "kimiya "
        "and ushma are GPL-3.0-only, as bodh is.",
        *consts_head,
        *common, "", "",
    ]
    fns_head = [
        "# crmath.cyr — bodh's correctly rounded f64 primitives (ADR 0003, port plan §8.1).",
        "# GENERATED by scripts/vendor_crmath.py from three sibling ports' tags: do not edit. Regenerate:",
        "# python3 -I -B scripts/vendor_crmath.py .   (--check verifies it against the tags)",
        "#",
        f"# - exp, ln, pow, atan2: {origins['kimiya']} src/mathx.cyr (`_km_` → `_bdh_`);",
        f"# - log1p, log2: {origins['pramana']} src/crmath_ext.cyr (`_pmn_` → `_bdh_`);",
        f"# - tanh: {origins['ushma']} src/mathx.cyr (`_us_` → `_bdh_`).",
        "# Each is two-phase (Ziv): `_bdh_cr_<f>_fast` with a proven error bound and a rounding test, then the",
        "# triple-double accurate path `_bdh_cr_<f>_acc`; `_bdh_cr_<f>` is the function. Where ushma's or pramana's code",
        "# calls kimiya's helpers through its own copy, the script checked the copy is kimiya's and kept one.",
        f"# {len(order_fns) + len(P_FNS) + len(U_FNS)} functions; the ADR, section and file names in the comments below "
        "are their origins'.",
        "# scripts/golden/cr_verify.py checks every function against MPFR on x86_64 ELF, PE and aarch64.",
        *common, "", "",
    ]
    k_part = "".join(k_src[k_consts[n][0]:k_consts[n][1]] + "\n" for n in order_consts) + \
        "".join(k_src[k_fns[n][0]:k_fns[n][1]] + "\n" for n in order_fns)
    p_part = "".join(p_src[p_consts[n][0]:p_consts[n][1]] + "\n" for n in sorted(p_own_consts, key=lambda n: p_consts[n][0])) + \
        "".join(p_src[p_vars[n][0]:p_vars[n][1]] + "\n" for n in sorted(p_own_vars, key=lambda n: p_vars[n][0])) + \
        "".join(p_src[p_fns[n][0]:p_fns[n][1]] + "\n" for n in P_FNS)
    u_part = "".join(u_src[u_fns[n][0]:u_fns[n][1]] + "\n" for n in U_FNS)
    # No copied code may take the address of a const table: cyrius refuses it, and the fix belongs in that sibling's
    # tag, not here.
    for who, part in ((f"kimiya {KIMIYA[1]}", k_part), (f"pramana {PRAMANA[1]}", p_part), (f"ushma {USHMA[1]}", u_part)):
        for t in k_tables:
            bad = re.findall(r"&" + to_bdh(t) + r"\b", to_bdh(part))
            assert not bad, (f"{who}'s code reads kimiya {KIMIYA[1]}'s const table {t} through `&` ({len(bad)} reads): "
                             f"its tag predates kimiya's const tables, so wait for one that doesn't")
    data_part = "".join(k_data[k_vars[n][0]:k_vars[n][1]] + "\n" for n in order_vars) + \
        "".join(u_data[u_vars[n][0]:u_vars[n][1]] + "\n" for n in sorted(u_own_vars, key=lambda n: u_vars[n][0]))
    fns_text = "\n".join(fns_head) + wrap(to_bdh(
        f"# ── from {origins['kimiya']} ──\n\n" + k_part
        + f"\n# ── from {origins['pramana']}: log1p and log2 ──\n\n" + p_part
        + f"\n# ── from {origins['ushma']}: tanh ──\n\n" + u_part))
    data_text = "\n".join(data_head) + wrap(to_bdh(data_part))
    # One blank line between items, at the section joins too (lint: no consecutive blank lines).
    data_text = re.sub(r"\n{3,}", "\n\n", data_text)
    fns_text = re.sub(r"\n{3,}", "\n\n", fns_text)
    return (data_text.rstrip("\n") + "\n", fns_text.rstrip("\n") + "\n",
            (len(order_fns), len(P_FNS), len(U_FNS), len(order_vars) + len(u_own_vars)))


def main():
    missing = [r for r, _ in (KIMIYA, PRAMANA, USHMA) if not os.path.isdir(os.path.join(REPOS, r, ".git"))]
    if missing:
        if CHECK:
            print(f"vendor_crmath: unverified ({', '.join(missing)} not checked out beside bodh)")
            return 0
        print(f"vendor_crmath: {', '.join(missing)} not found beside bodh", file=sys.stderr)
        return 1
    try:
        data_text, fns_text, counts = generate()
    except (OSError, subprocess.CalledProcessError, AssertionError) as e:
        print(f"vendor_crmath: {e}", file=sys.stderr)
        return 1
    summary = f"{sum(counts[:3])} functions (kimiya {counts[0]}, pramana {counts[1]}, ushma {counts[2]}), {counts[3]} tables"
    if CHECK:
        stale = []
        for path, text in ((OUT_DATA, data_text), (OUT_FNS, fns_text)):
            try:
                with open(path, encoding="utf-8") as f:
                    if f.read() != text:
                        stale.append(os.path.relpath(path, ROOT))
            except FileNotFoundError:
                stale.append(os.path.relpath(path, ROOT))
        if stale:
            print(f"vendor_crmath: {', '.join(stale)} stale (regenerate: python3 -I -B scripts/vendor_crmath.py .)")
            return 1
        print(f"vendor_crmath: ok ({summary})")
        return 0
    for path, text in ((OUT_DATA, data_text), (OUT_FNS, fns_text)):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {os.path.relpath(path, ROOT)}: {text.count(chr(10))} lines")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
