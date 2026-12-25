#!/usr/bin/env bash
# Probe P8 (port plan §5 step 9, D13): dead-code elimination for a consumer of the bundle. Two consumers include
# dist/bodh.cyr (as a dependent's vendored copy would) with [build] dce on: one calls a single function, on one
# correctly rounded primitive (exp), the other eight, on all eight primitives the library uses. Both must build from the
# bundle alone and run on every target; on x86_64 ELF the one-call consumer must also be smaller, carrying only its own
# call's closure (elsewhere dead code is NOPed in place). Prints `p8: ok` when every check holds.
#
#   bash scripts/probes/p8_dce.sh [elf,pe,aarch64]
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
W="$ROOT/build/probes/p8"
mkdir -p "$W"
cd "$ROOT" || exit 2
TARGETS="${1:-elf,pe,aarch64}"

cat > "$W/one.cyr" <<'EOF'
include "dist/bodh.cyr"
# One function: the Rasch probability at ability = difficulty, exactly 1/2.
fn main(): i64 {
    alloc_init();
    var t, v = bdh_rasch_probability(0.75, 0.75);
    if (is_ok(t) == 1 && v == 0x3FE0000000000000) { return 0; }
    return 1;
}
var r = main();
sys_exit_group(r);
EOF
cat > "$W/all.cyr" <<'EOF'
include "dist/bodh.cyr"
# Eight functions, on exp, expm1, pow, log2, ln, log1p, tanh and atan2.
fn main(): i64 {
    alloc_init();
    var t1, v1 = bdh_rasch_probability(1.0, 0.5);
    var t2, v2 = bdh_burnout_risk(0.7, 5.0, 1.0);
    var t3, v3 = bdh_power_law_of_practice(10, 2.0, 0.4);
    var t4, v4 = bdh_hicks_law(8, 0.15);
    var t5, v5 = bdh_d_prime(0.8, 0.2);
    var s6: f64 = bdh_smoothing_alpha_to_stability(0.25);
    var s7: f64 = bdh_z_score_to_valence(1.5);
    var a: BdhAffect = BdhAffect { 0.5, 0.5 };
    var s8: f64 = BdhAffect_angle(&a);
    if (is_ok(t1) + is_ok(t2) + is_ok(t3) + is_ok(t4) + is_ok(t5) != 5) { return 1; }
    var s: f64 = s6 + s7 + s8;
    if (s > 0.0 && (v1 & v2 & v3 & v4 & v5) != 0) { return 0; }
    return 2;
}
var r = main();
sys_exit_group(r);
EOF

fails=0
for t in ${TARGETS//,/ }; do
    case "$t" in
        elf) flag=""; run=""; sfx="" ;;
        pe) flag="--win"; run="wine"; sfx=".exe" ;;
        aarch64) flag="--aarch64"; run="qemu-aarch64"; sfx="-aarch64" ;;
        *) echo "p8: unknown target $t"; exit 2 ;;
    esac
    for p in one all; do
        out=$(CYRIUS_DCE=1 cyrius build $flag "$W/$p.cyr" "$W/$p$sfx" 2>&1)
        if [ $? -ne 0 ] || echo "$out" | grep -v '^warning:lib/' | grep -qi 'warning'; then
            echo "$out"; echo "p8: $p did not build cleanly for $t"; fails=$((fails + 1)); continue
        fi
        echo "$out" | grep -oE 'unreachable fns \([0-9]+ bytes[^)]*\)' | sed "s/^/  $t $p: /"
    done
    one_size=$(stat -c %s "$W/one$sfx" 2>/dev/null || echo 0)
    all_size=$(stat -c %s "$W/all$sfx" 2>/dev/null || echo 0)
    (cd "$W" && $run "./one$sfx" > /dev/null 2>&1)
    rc=$?
    (cd "$W" && $run "./all$sfx" > /dev/null 2>&1)
    arc=$?
    echo "p8 $t: one function $one_size bytes, eight $all_size bytes; runs exit $rc and $arc"
    [ "$rc" -eq 0 ] && [ "$arc" -eq 0 ] || fails=$((fails + 1))
    # Dead code is removed (compacted) on x86_64 ELF only; PE and aarch64 NOP it in place, a cyrius limitation the
    # build reports ("compaction declined"), so there the binaries stay the same size (pramana's probe P8 found the same).
    if [ "$t" = elf ]; then
        [ "$one_size" -gt 0 ] && [ "$one_size" -lt "$all_size" ] || { echo "p8: $t one-call binary is not smaller"; fails=$((fails + 1)); }
    fi
done
if [ "$fails" -eq 0 ]; then echo "p8: ok"; else echo "p8: FAIL ($fails)"; fi
exit "$fails"
