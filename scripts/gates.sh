#!/usr/bin/env bash
# bodh — the full gate run (port plan §7): the oracle side, the build and bundle, the parity corpus on three targets,
# benchmarks, hygiene, the lock and the audit. Adapted from rasayan's scripts/gates.sh (ushma's, kimiya's
# handoff/gates/gates.sh originally). A step whose tooling doesn't exist yet is reported as SKIP with the milestone that
# brings it, never silently passed.
#
#   bash scripts/gates.sh                                   # logs in build/gates/ (gitignored)
#   bash scripts/gates.sh > build/gates/gates.log 2>&1      # the whole run in one file
#
# Rules (CLAUDE.md, port plan §5 step 8):
# - everything is written under the repo (build/ is gitignored), never /tmp;
# - steps run one at a time: never two wine or qemu processes at once;
# - a wine run can be truncated under load and still exit 0, so every test log must carry its summary lines, and the
#   parity summary must be the same line on every target;
# - no Rust is built or run (ADR 0001): the oracle is Python with MPFR;
# - nothing is staged: the maintainer does all git.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/build/gates}"
case "$OUT" in
    /*) ;;
    *) OUT="$ROOT/$OUT" ;;
esac
case "$OUT" in
    "$ROOT"/*) ;;
    *) echo "gates.sh: OUT must be under the repo ($ROOT), not $OUT"; exit 2 ;;
esac
mkdir -p "$OUT"
cd "$ROOT" || exit 2

# Diagnostics that come from vendored lib/ (none at the pin so far). Anything else is bodh's and fails the count.
KNOWN='^warning:lib/'

# Every step that exits nonzero is named at the end, and the run then exits 1. Each step prints its wall time.
FAILED=()
TIMES=()
T0=$(date +%s)
now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", b - a }'; }
run() { # PAT=<grep -E> [TAILN=n] run <cmd...>
    echo "=== $*"
    local s e rc
    s=$(now)
    "$@" > "$OUT/step.out" 2>&1
    rc=$?
    e=$(now)
    grep -v '^note:' "$OUT/step.out" | grep -iE "${PAT:-.}" | tail -"${TAILN:-4}"
    echo "--- exit $rc ($(elapsed "$s" "$e") s)"
    TIMES+=("$(elapsed "$s" "$e") s  $*")
    [ "$rc" -eq 0 ] || FAILED+=("$* (exit $rc)")
}
skip() { echo "=== SKIP: $*"; }

# ── 1. The oracle: the corpus, its digests, the second model, the vendored primitives (Python + MPFR, no Rust) ──────
PAT='wrote|current|differs|error|Traceback' TAILN=6 run python3 -I -B scripts/golden/gen.py .
PAT='digest|differs|missing' run python3 -I -B scripts/golden/gen.py . --digests
PAT='constants|math|example:|validate:|FAIL|error|Traceback' TAILN=6 run python3 -I -B scripts/golden/validate.py .
PAT='self-checks|FAIL' run python3 -I -B scripts/golden/mpfr_ref.py
PAT='vendor_crmath' run python3 -I -B scripts/vendor_crmath.py . --check
PAT='vendor_fmtf' run python3 -I -B scripts/vendor_fmtf.py . --check
PAT='MISMATCH|DIFFER|cr_verify:|thresholds' TAILN=8 run python3 -I -B scripts/golden/cr_verify.py --quick --targets elf,aarch64,pe

# ── 2. Build and bundle ──────────────────────────────────────────────────────────────────────────────────────────
PAT='OK|error|warn|FAIL' run cyrius build src/main.cyr build/bodh
bw=$(grep -i warning "$OUT/step.out" | grep -viE "$KNOWN" | wc -l)
echo "bodh warning lines (build): $bw"
[ "$bw" -eq 0 ] || FAILED+=("cyrius build ($bw warning lines)")
# --check is read-only (dist/ is committed and must be current).
PAT='current|stale|differ|error|checked' TAILN=6 run cyrius distlib --check
# The test files include the library through tests/lib.cyr, which must list [lib]'s modules in [lib]'s order.
lib_list() { awk '/^\[lib\]/{f=1; next} /^\[/{f=0} f' cyrius.cyml | grep -oE '"src/[^"]+"' | tr -d '"'; }
if diff <(lib_list) <(grep -oE '^include "src/[^"]+"' tests/lib.cyr | grep -oE 'src/[^"]+') > "$OUT/lib.diff"; then
    echo "=== tests/lib.cyr lists [lib]'s $(lib_list | wc -l) modules in order"
else
    echo "=== tests/lib.cyr differs from [lib]:"; cat "$OUT/lib.diff"; FAILED+=("tests/lib.cyr out of step with [lib]")
fi
# The example (M6 part 2): docs/examples/basic.cyr (rust-old/examples/basic.rs) on dist/bodh.cyr, as a consumer
# builds it, on each target one at a time: built with no warning line, its output byte-identical to
# docs/examples/basic.expected (written by gen.py from the oracle's transcription of the same calls, and re-derived by
# validate.py).
if [ -f docs/examples/basic.cyr ]; then
    mkdir -p build/examples
    example() { # example <target>: elf, win or aarch64
        local flag="" bin="build/examples/basic" runner=""
        case "$1" in
            win) flag="--win"; bin="build/examples/basic.exe"; runner="wine" ;;
            aarch64) flag="--aarch64"; bin="build/examples/basic.arm"; runner="qemu-aarch64" ;;
        esac
        cyrius build $flag docs/examples/basic.cyr "$bin" || return 1
        timeout 300 $runner "$bin" > "build/examples/basic.$1.out" || return 1
        cmp "build/examples/basic.$1.out" docs/examples/basic.expected && echo "basic.expected ($1): identical"
    }
    for t in elf win aarch64; do
        PAT='OK|warn|error|identical|differ' run example "$t"
        ew=$(grep -i warning "$OUT/step.out" | grep -viE "$KNOWN" | wc -l)
        [ "$ew" -eq 0 ] || FAILED+=("docs/examples/basic.cyr on $t ($ew warning lines)")
    done
else
    skip "docs/examples/basic.cyr (M6)"
fi

# ── 3. The parity corpus on every target, one at a time: ELF, ELF --bounds, PE (wine), aarch64 (qemu) ─────────────
for t in '' --bounds --win --aarch64; do
    log="$OUT/test${t:-_elf}.log"
    echo "=== cyrius test $t"
    s=$(now)
    cyrius test $t > "$log" 2>&1
    rc=$?
    e=$(now)
    echo "--- exit $rc ($(elapsed "$s" "$e") s)"
    TIMES+=("$(elapsed "$s" "$e") s  cyrius test $t")
    grep -E 'parity summary' "$log"
    grep -E '^[0-9]+ passed, [0-9]+ failed' "$log" | tail -1
    warns=$(grep -i warning "$log" | grep -viE "$KNOWN" | wc -l)
    echo "bodh warning lines: $warns"
    [ "$rc" -eq 0 ] || FAILED+=("cyrius test $t (exit $rc)")
    grep -qE 'parity summary: .* 0 failing' "$log" || FAILED+=("cyrius test $t (no clean parity summary)")
    grep -qE '^[1-9][0-9]* passed, 0 failed$' "$log" || FAILED+=("cyrius test $t (no clean file summary)")
    [ "$warns" -eq 0 ] || FAILED+=("cyrius test $t ($warns bodh warning lines)")
done
# The same corpus result on every target: one summary line, and the same per-function lines apart from the ungated
# shadow lines of the stdlib functions that sit on the builtins (x87 on x86_64, the polyfills on aarch64): f64_exp,
# f64_ln and f64_log2 themselves, and ganita's atan2, which calls the f64_atan builtin (port-parity.md §0.2).
echo "=== three targets: parity summaries and per-function lines"
sums=$(for t in _elf --bounds --win --aarch64; do grep -E 'parity summary' "$OUT/test$t.log"; done | sort -u | wc -l)
echo "distinct parity summary lines across ELF, --bounds, PE, aarch64: $sums"
[ "$sums" -eq 1 ] || FAILED+=("parity summaries differ across targets ($sums distinct)")
# tests/pool_threads.tcyr's info line counts overflow claims, which depend on how the threads are scheduled; its checks
# are the gated lines.
gated() { grep -vE '^note:|^ +note: CYRIUS_TARGET_WIN|^warning:lib/|~ f64_(exp|ln|log2) builtin|~ ganita_f64_atan2|^  words checked: [0-9]+, overflow claims:' "$1"; }
for t in --bounds --win --aarch64; do
    if ! diff <(gated "$OUT/test_elf.log") <(gated "$OUT/test$t.log") > "$OUT/diff$t.out"; then
        echo "test $t differs from ELF beyond the builtin shadow lines:"
        head -10 "$OUT/diff$t.out"
        FAILED+=("cyrius test $t output differs from ELF")
    fi
done

# ── 4. Benchmarks, fuzzing, coverage, hygiene, lock, audit ───────────────────────────────────────────────────────
PAT='passed|failed|ns avg' TAILN=14 run cyrius bench
grep -qE '^=== [1-9][0-9]* passed, 0 failed ===$' "$OUT/step.out" || FAILED+=("cyrius bench (no clean summary)")
PAT='passed|failed|FAIL|fuzz:' run cyrius fuzz --poison --bounds
if grep -qE '^fn bdh_' src/*.cyr; then
    PAT='Functions executed|failed|below' run cyrius coverage --exec --min 80
else
    skip "cyrius coverage --exec --min 80 (no public bdh_ fn in src/ until M1: nothing to measure)"
fi
echo "=== fmt/lint/doc per file"
s=$(now)
fails=0
for f in src/*.cyr tests/*.tcyr tests/*.bcyr tests/*.fcyr tests/*.cyr scripts/probes/*.cyr docs/examples/*.cyr; do
    [ -f "$f" ] || continue
    cyrius fmt --check "$f" > /dev/null 2>&1 || { echo "fmt FAIL $f"; fails=$((fails + 1)); }
    cyrius lint "$f" 2>&1 | grep -E '^[1-9][0-9]* warnings?$|: warning' && { echo "  ^ lint $f"; fails=$((fails + 1)); }
done
for f in src/*.cyr docs/examples/*.cyr; do
    [ -f "$f" ] || continue
    cyrius doc --check "$f" 2>&1 | grep -E '[1-9][0-9]* undocumented' && { echo "  ^ doc $f"; fails=$((fails + 1)); }
done
e=$(now)
echo "--- fmt/lint/doc failures $fails ($(elapsed "$s" "$e") s)"
TIMES+=("$(elapsed "$s" "$e") s  fmt/lint/doc per file")
[ "$fails" -eq 0 ] || FAILED+=("fmt/lint/doc ($fails)")
PAT='.' run cyrius vet src/main.cyr
PAT='.' TAILN=2 run cyrius deps --locked
# Read by its own exit status: never piped (a pipe would report the last command's status).
PAT='ok:|FAIL|error|passed|failed' TAILN=8 run cyrius audit

# ── 5. The probes (M0 step 9): each builds warning-free and agrees with its Python model on every target ──────────
if [ -x scripts/probes/run.sh ]; then
    PAT='probe|FAIL|ok' TAILN=30 run bash scripts/probes/run.sh
else
    skip "scripts/probes/run.sh (M0 part 3)"
fi

# ── 6. Parity bookkeeping (from M1: every Rust public item has its Cyrius name; M6: every Rust test is ported) ────
if [ -f scripts/surface_parity.py ]; then
    PAT='MISSING|STALE|UNMAPPED|FAILED|surface parity' run python3 -I -B scripts/surface_parity.py . --check
else
    skip "scripts/surface_parity.py (M1, with the first public fn)"
fi
# Every UPSTREAM(Ln) note in src/ against the conversion ledger, docs/development/issues/README.md (2.0.1).
PAT='FAILED|unverified|upstream ledger' TAILN=8 run python3 -I -B scripts/upstream_ledger.py --check
if [ -f scripts/rust_test_ledger.py ]; then
    PAT='LEDGER|STALE|rust-test ledger' run python3 -I -B scripts/rust_test_ledger.py . --check
else
    skip "scripts/rust_test_ledger.py (M1)"
fi

echo "=== staged (must be empty: the maintainer does all git)"
git diff --cached --name-only
[ -z "$(git diff --cached --name-only)" ] || FAILED+=("staged files (the maintainer does all git)")

echo "=== step times"
printf '  %s\n' "${TIMES[@]}"
echo "=== total $(( $(date +%s) - T0 )) s"
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "=== FAILED: ${#FAILED[@]} step(s)"
    printf '  %s\n' "${FAILED[@]}"
    exit 1
fi
echo "=== all steps exited 0"
