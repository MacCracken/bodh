#!/usr/bin/env bash
# The M0 probes (port plan §5 step 9), every target, one at a time (never two wine or qemu processes at once). Written
# up in docs/development/port-parity.md §3. P4 (Rust's f64 semantics) is the parity harness's math module and P5 (the
# correctly rounded primitives) is scripts/golden/cr_verify.py; both run from scripts/gates.sh. P6 (JSON) moves to M1
# with the printer. P7 (the probit's accuracy, and from M2 each closed form's) is a five-minute measurement, run with
# --all.
#
#   bash scripts/probes/run.sh            # P1, the small-struct Result repro, P2, P3, P8
#   bash scripts/probes/run.sh --all      # and P7
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
W="$ROOT/build/probes"
mkdir -p "$W"
cd "$ROOT" || exit 2
fails=0

# P1: the result shapes, self-checking, on every target.
for t in elf pe aarch64; do
    case "$t" in
        elf) flag=""; run=""; sfx="" ;;
        pe) flag="--win"; run="wine"; sfx=".exe" ;;
        aarch64) flag="--aarch64"; run="qemu-aarch64"; sfx="-aarch64" ;;
    esac
    out=$(cyrius build $flag scripts/probes/p1_shapes.cyr "$W/p1$sfx" 2>&1)
    if [ $? -ne 0 ] || echo "$out" | grep -v '^warning:lib/' | grep -qi 'warning'; then
        echo "$out"; echo "probe p1: build FAIL on $t"; fails=$((fails + 1)); continue
    fi
    res=$($run "$W/p1$sfx" 2>&1)
    rc=$?
    if [ "$rc" -eq 0 ] && echo "$res" | grep -q '^p1: ok$'; then
        echo "probe p1 $t: ok ($(echo "$res" | grep -c '^  ok') shapes)"
    else
        echo "$res" | grep -E 'FAIL'; echo "probe p1 $t: FAIL (exit $rc)"; fails=$((fails + 1))
    fi
done

# What the out-pointer shapes avoid: a small struct in a Result was read back as an address through cyrius 6.7.20, and
# 6.7.21 refuses one at compile time. A repro that builds and runs would mean a struct can be a Result's payload
# (informational: bodh never puts one there).
REPRO=../cyrius/docs/development/issues/repros/2026-11-08-small-struct-result-payload-read-as-address.cyr
if [ -f "$REPRO" ]; then
    rm -f "$W/srp"
    out=$(cyrius build "$REPRO" "$W/srp" 2>&1)
    { (ulimit -c 0; cd "$W" && exec ./srp) > /dev/null 2>&1; } 2> /dev/null   # no core file, no crash message
    rc=$?
    if echo "$out" | grep -q "a struct value cannot be a variant's payload"; then
        echo "probe small-struct Result: refused at compile time, so the out-pointer shapes stay"
    elif [ "$rc" -ne 0 ]; then
        echo "probe small-struct Result: miscompiled at the pin (the repro exits $rc), so the out-pointer shapes stay"
    else
        echo "probe small-struct Result: the repro now passes; ADR 0002 rows 2-3 may be revisited"
    fi
else
    echo "probe small-struct Result: SKIP (../cyrius not checked out)"
fi

# P2: f32 against binary32 (10^6 pairs) and the f32 layouts; P3: the stable sort (10^5 arrays).
for p in p2_f32 p3_sort; do
    res=$(python3 -I -B "scripts/probes/$p.py" 2>&1)
    rc=$?
    echo "$res" | grep -E '^(p2|p3) |MISMATCH|FAIL'
    if [ "$rc" -eq 0 ] && echo "$res" | grep -qE '^p[23]: ok$'; then echo "probe $p: ok"; else echo "probe $p: FAIL"; fails=$((fails + 1)); fi
done

# P8: dead-code elimination for a consumer of dist/bodh.cyr.
res=$(bash scripts/probes/p8_dce.sh 2>&1)
rc=$?
echo "$res" | grep -E '^p8 '
if [ "$rc" -eq 0 ]; then echo "probe p8: ok"; else echo "$res" | tail -3; echo "probe p8: FAIL"; fails=$((fails + 1)); fi

# P7: the probit's accuracy against Φ⁻¹ at 256 bits, and each M2 closed form's against its formula (measurements; they
# never fail the run). p7_closed_forms.py reads tests/golden/, so generate the corpus first.
if [ "${1:-}" = "--all" ]; then
    python3 -I -B scripts/probes/p7_probit.py | sed 's/^/probe p7: /'
    python3 -I -B scripts/probes/p7_closed_forms.py | sed 's/^/probe p7: /'
fi

if [ "$fails" -eq 0 ]; then echo "probes: ok"; else echo "probes: FAIL ($fails)"; fi
exit "$fails"
