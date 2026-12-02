"""The probes' shared runner (from scripts/golden/cr_verify.py's): build a Cyrius probe for a target, run it on a job file
of u64 words, and read back its result words. Probes run one target at a time, never two wine or qemu processes at once
(scripts/gates.sh's rule)."""
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "build" / "probes"
TARGETS = {
    "elf": ([], "", []),
    "pe": (["--win"], ".exe", ["wine"]),
    "aarch64": (["--aarch64"], "-aarch64", ["qemu-aarch64"]),
}
KNOWN = ("large static data", "refusing to overwrite stdlib leaf", "warning:lib/")


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def fb(w):
    return struct.unpack("<d", struct.pack("<Q", w & 0xFFFFFFFFFFFFFFFF))[0]


def build(name, source, targets):
    """Write the probe source (under build/probes/) and build it for each target; any bodh warning fails the build."""
    WORK.mkdir(parents=True, exist_ok=True)
    src = WORK / f"{name}.cyr"
    src.write_text(source)
    for t in targets:
        flags, suffix, _ = TARGETS[t]
        r = subprocess.run(["cyrius", "build", *flags, str(src), str(WORK / (name + suffix))], cwd=ROOT,
                           capture_output=True, text=True)
        log = r.stdout + r.stderr
        bad = [ln for ln in log.splitlines() if "warning" in ln and not any(k in ln for k in KNOWN)]
        if r.returncode != 0 or bad:
            print(log)
            print(f"{name}: build failed for {t}")
            sys.exit(2)


def run(name, target, words, n_out):
    """Run the probe on job.bin (the u64 words) in build/probes/<name>-run-<target>/; returns n_out result words."""
    flags, suffix, runner = TARGETS[target]
    cwd = WORK / f"{name}-run-{target}"
    cwd.mkdir(parents=True, exist_ok=True)
    (cwd / "job.bin").write_bytes(struct.pack(f"<{len(words)}Q", *words))
    res = cwd / "res.bin"
    for _attempt in range(2):            # wine has been seen to exit 0 without writing the file, once (ushma)
        if res.exists():
            res.unlink()
        r = subprocess.run([*runner, str(WORK / (name + suffix))], cwd=cwd, capture_output=True)
        if r.returncode == 0 and res.exists():
            break
    if r.returncode != 0 or not res.exists():
        print(r.stdout.decode(errors="replace")[-2000:], r.stderr.decode(errors="replace")[-2000:])
        print(f"{name}: failed on {target} (exit {r.returncode})")
        sys.exit(2)
    data = res.read_bytes()
    if len(data) != 8 * n_out:
        print(f"{name}: {len(data)} result bytes on {target}, expected {8 * n_out}")
        sys.exit(2)
    return list(struct.unpack(f"<{n_out}Q", data))


def targets_of(argv):
    return argv[argv.index("--targets") + 1].split(",") if "--targets" in argv else ["elf", "pe", "aarch64"]
