"""Writes the golden corpus, tests/golden/<module>.tsv, from Python transcriptions of bodh 1.1.0 (rust-old/src, read as
text) with every transcendental correctly rounded by MPFR (ADR 0001). No Rust is built or run.

    python3 -I -B scripts/golden/gen.py .                    # write tests/golden/ and the generated Cyrius sources
    python3 -I -B scripts/golden/gen.py . --only math        # some modules
    python3 -I -B scripts/golden/gen.py . --check            # regenerate in memory; every file must be byte-identical
    python3 -I -B scripts/golden/gen.py . --digests          # tests/golden/ against scripts/golden/digests.txt
    python3 -I -B scripts/golden/gen.py . --write-digests    # record them

The corpus is generated, never committed (port plan D12): tests/golden/ is in .gitignore, and
scripts/golden/digests.txt, one sha256 per file, is committed instead. The reference is MPFR's correctly rounded
value, never a libm's bits, so any host with Python 3 and MPFR 4.x writes the same bytes.

An emitter with a `sources()` function also generates Cyrius files from rust-old/src's text: `constants` writes
src/constants.cyr and tests/constants_rows.cyr, and a science module with fieldless enums writes src/<module>_data.cyr
(emit/datafile.py). An extra (EXTRAS) has only `sources()`: `example` writes docs/examples/basic.expected, the output of
rust-old/examples/basic.rs. Extras run when every module does."""
import hashlib
import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODULES = ["constants", "math", "error", "json", "psychophysics", "learning", "decision", "irt", "bridge", "cognition",
           "memory", "attention", "bayesian", "perception", "psychometrics", "emotion", "stress", "motivation", "social", "development"]
EXTRAS = ["example"]


def emitter(name):
    return importlib.import_module(f"emit.m_{name}")


def modules_txt():
    return ("# bodh golden corpus: one module per line; tests/parity.tcyr replays each\n"
            + "".join(f"{n}\n" for n in MODULES))


def digests(root):
    """The sha256 of every file in tests/golden/, sorted by name."""
    out = root / "tests" / "golden"
    return [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in sorted(out.iterdir(), key=lambda p: p.name) if p.is_file()]


DIGEST_HEAD = ("# sha256 of every file gen.py writes to tests/golden/ (port plan D12). The corpus is never committed;\n"
               "# these digests are. Regenerate the corpus, then: python3 -I -B scripts/golden/gen.py . --write-digests\n")


def check_digests(root, write):
    path = HERE / "digests.txt"
    got = digests(root)
    if write:
        path.write_text(DIGEST_HEAD + "".join(got), encoding="utf-8")
        print(f"wrote scripts/golden/digests.txt ({len(got)} files)")
        return 0
    want = [l for l in path.read_text(encoding="utf-8").splitlines(keepends=True) if not l.startswith("#")]
    if got == want:
        print(f"tests/golden/: {len(got)} files, every digest as recorded")
        return 0
    names = {l.split()[1]: l for l in want}
    for l in got:
        if names.pop(l.split()[1], None) != l:
            print("differs or unrecorded:", l.split()[1])
    for n in names:
        print("missing:", n)
    return 1


def main(argv):
    root = Path(argv[1] if len(argv) > 1 and not argv[1].startswith("--") else ".").resolve()
    if "--digests" in argv or "--write-digests" in argv:
        return check_digests(root, "--write-digests" in argv)
    only = MODULES
    if "--only" in argv:
        only = argv[argv.index("--only") + 1].split(",")
        unknown = [n for n in only if n not in MODULES]
        if unknown:
            raise SystemExit(f"gen.py: unknown module(s): {', '.join(unknown)}")
    check = "--check" in argv
    out = root / "tests" / "golden"
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    files = [(f"{name}.tsv", name) for name in only]
    for fname, name in files:
        t0 = time.time()
        m = emitter(name).emit()
        text = m.render()
        target = out / fname
        if check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                bad += 1
                print(f"{fname}: differs from a fresh generation ({len(m.rows)} rows)")
            else:
                print(f"{fname}: {len(m.rows)} rows, current ({time.time() - t0:.1f} s)")
        else:
            target.write_text(text, encoding="utf-8")
            print(f"wrote tests/golden/{fname} ({len(m.rows)} rows, {time.time() - t0:.1f} s)")
    mods = [emitter(name) for name in only]
    if only == MODULES:
        mods += [importlib.import_module(f"emit.{name}") for name in EXTRAS]
    for mod in mods:
        if not hasattr(mod, "sources"):
            continue
        for rel, text in mod.sources():
            target = root / rel
            if check:
                if not target.exists() or target.read_text(encoding="utf-8") != text:
                    bad += 1
                    print(f"{rel}: differs from a fresh generation")
                else:
                    print(f"{rel}: current")
            else:
                target.write_text(text, encoding="utf-8")
                print(f"wrote {rel}")
    if only == MODULES:
        target = out / "modules.txt"
        if check:
            if not target.exists() or target.read_text(encoding="utf-8") != modules_txt():
                bad += 1
                print("modules.txt: differs from a fresh generation")
        else:
            target.write_text(modules_txt(), encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
