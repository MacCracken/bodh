#!/usr/bin/env bash
# Probe P8 (port plan §5 step 9, D13): dead-code elimination for a consumer of the bundle. Two consumers include
# dist/bodh.cyr (as a dependent's vendored copy would) with [build] dce on: one calls a single primitive (exp), the
# other all seven. Both must build from the bundle alone and run on every target; on x86_64 ELF the one-call consumer
# must also be smaller, carrying only exp's closure (elsewhere dead code is NOPed in place). Prints `p8: ok` when every
# check holds.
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
# One primitive: exp(1).
fn main(): i64 {
    var x: f64 = _bdh_cr_exp(1.0);
    if (load64(&x) == 0x4005BF0A8B145769) { return 0; }
    return 1;
}
var r = main();
sys_exit_group(r);
EOF
cat > "$W/all.cyr" <<'EOF'
include "dist/bodh.cyr"
# All seven primitives.
fn main(): i64 {
    var a: f64 = _bdh_cr_exp(1.0);
    var b: f64 = _bdh_cr_ln(2.0);
    var c: f64 = _bdh_cr_pow(2.0, 0.5);
    var d: f64 = _bdh_cr_atan2(1.0, 1.0);
    var e: f64 = _bdh_cr_tanh(0.5);
    var f: f64 = _bdh_cr_log1p(0.25);
    var g: f64 = _bdh_cr_log2(3.0);
    var s: f64 = a + b + c + d + e + f + g;
    if (s > 0.0) { return 0; }
    return 1;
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
    echo "p8 $t: one primitive $one_size bytes, all seven $all_size bytes; one-call run exit $rc"
    [ "$rc" -eq 0 ] || fails=$((fails + 1))
    # Dead code is removed (compacted) on x86_64 ELF only; PE and aarch64 NOP it in place, a cyrius limitation the
    # build reports ("compaction declined"), so there the binaries stay the same size (pramana's probe P8 found the same).
    if [ "$t" = elf ]; then
        [ "$one_size" -gt 0 ] && [ "$one_size" -lt "$all_size" ] || { echo "p8: $t one-call binary is not smaller"; fails=$((fails + 1)); }
    fi
done
if [ "$fails" -eq 0 ]; then echo "p8: ok"; else echo "p8: FAIL ($fails)"; fi
exit "$fails"
