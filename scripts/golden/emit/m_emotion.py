"""`emotion.tsv` (M5 part 1): Rust 1.1.0's src/emotion.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and the correctly rounded atan2. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `emotion::Affect::new` f:valence f:arousal → the two fields, or E: (A: two validators and a clamp);
- `emotion::Affect::distance` (self's two fields, other's) and `::intensity` → f: (B: the IEEE sqrt);
- `emotion::Affect::angle` → f: (C: the correctly rounded atan2(arousal, valence));
- `emotion::Affect::blend` self's fields, other's, f:t → the two fields, or E: (B);
- `emotion::BasicEmotion::canonical_affect` e: → the two fields (A, the generated table);
- `emotion::classify_emotion` f:valence f:arousal → e:BasicEmotion (A);
- `emotion::appraise` the five dimensions → the two fields, or E: (B);
- `emotion::RegulationStrategy::effectiveness` e: → f: (A, the generated table);
- `emotion::regulate` the affect's fields, e:RegulationStrategy, f:effort → the two fields, or E: (B);
- `emotion::yerkes_dodson` f:arousal f:optimal f:spread → f: or E: (B);
- `emotion::mood_congruent_bias` f:base, current's fields, memory's fields, f:weight → f: or E: (B);
- `emotion::Affect` and `::AppraisalDimensions` `to_json` / `from_json` (A, emit/structrows.py), and
  `emotion::BasicEmotion` and `::RegulationStrategy` `to_json` / `from_json` (A, emit/enumrows.py).
The grid: 1.1.0's own test cases and bench inputs; the 16 edges per argument where the arguments are few; the clamps at
±1 from both sides; classify_emotion on a dense grid of the circumplex, across every boundary between two canonical
emotions (each found exactly, with rationals, then six ulps either way in each coordinate) and at the corners where
three meet, past f64::MAX's distance and at NaN; blend's 0 · ∞; mood_congruent_bias's 2√2 cap from both sides and every
check in its order. And bhava's calls (port plan §2 item 8; 2.0.0's, unchanged in 2.1.0, the version bhava 3.0
ports), each row noted `bhava: <its fn>`: its f32 moods
widened and clamped into Affect::new, classify_emotion and mood_congruent_bias (weight 0.5, a memory at arousal 0); its
OCC appraisals into appraise (coping 0.5 or −0.2); and yerkes_dodson on f32 arguments."""
import math
from fractions import Fraction
from pathlib import Path

import mpfr_ref
import rustsrc
from . import datafile, enumrows, structrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .model import EDGES, Refusal, div, nxt, prv, validate_finite, validate_positive
from .tsv import Module, e, err, f, from_bits, wire_list

MOD = "emotion"
ENUMS = [("BasicEmotion", [], [("canonical_affect", "Affect")]), ("RegulationStrategy", ["effectiveness"])]
ROOT = Path(__file__).resolve().parents[3]
EMOTIONS = rustsrc.enum_variants(ROOT, MOD, "BasicEmotion")
CANON = rustsrc.method_struct_table(ROOT, MOD, "BasicEmotion", "canonical_affect", "Affect")
STRATEGIES = rustsrc.enum_variants(ROOT, MOD, "RegulationStrategy")
EFFECT = rustsrc.method_table(ROOT, MOD, "RegulationStrategy", "effectiveness")
SQRT_2 = 1.4142135623730951                     # core::f64::consts::SQRT_2


# ── 1.1.0's emotion.rs ──

def affect_new(valence, arousal):
    validate_finite(valence)
    validate_finite(arousal)
    return S.rust_clamp(valence, -1.0, 1.0), S.rust_clamp(arousal, -1.0, 1.0)


def distance(sv, sa, ov, oa):
    dv = sv - ov
    da = sa - oa
    return math.sqrt(dv * dv + da * da)


def intensity(v, a):
    return math.sqrt(v * v + a * a)


def angle(v, a):
    return mpfr_ref.cr2("atan2", a, v)            # math::atan2(self.arousal, self.valence)


def blend(sv, sa, ov, oa, t):
    validate_finite(t)
    t = S.rust_clamp(t, 0.0, 1.0)
    return sv + t * (ov - sv), sa + t * (oa - sa)


def canonical_affect(emotion):
    c = CANON[emotion]
    return c["valence"], c["arousal"]


def classify_emotion(v, a):
    best = "Happiness"
    best_dist = MAXF
    for name in ["Happiness", "Sadness", "Anger", "Fear", "Disgust", "Surprise"]:
        cv, ca = canonical_affect(name)
        d = distance(v, a, cv, ca)
        if d < best_dist:
            best_dist = d
            best = name
    return best


def appraise(novelty, pleasantness, goal, coping, norm):
    for x in (novelty, pleasantness, goal, coping, norm):
        validate_finite(x)
    valence = S.rust_clamp(0.5 * pleasantness + 0.5 * goal, -1.0, 1.0)
    arousal = S.rust_clamp(0.6 * novelty - 0.4 * coping, -1.0, 1.0)
    return valence, arousal


def regulate(v, a, strategy, effort):
    validate_finite(effort)
    effort = S.rust_clamp(effort, 0.0, 1.0)
    reduction = EFFECT[strategy] * effort
    return v * (1.0 - reduction), a * (1.0 - reduction)


def yerkes_dodson(arousal, optimal, spread):
    validate_finite(arousal)
    validate_finite(optimal)
    validate_positive(spread)
    deviation = arousal - optimal
    perf = 1.0 - div(deviation * deviation, spread * spread)
    return S.rust_max(perf, 0.0)


def mood_congruent_bias(base, cv, ca, mv, ma, weight):
    validate_finite(base)
    validate_finite(weight)
    for x in (cv, ca, mv, ma):
        validate_finite(x)
    if weight < 0.0:
        raise Refusal("InvalidParameter")
    max_dist = SQRT_2 * 2.0
    dist = distance(cv, ca, mv, ma)
    similarity = 1.0 - S.rust_min(dist / max_dist, 1.0)
    biased = base * (1.0 + weight * similarity)
    return S.rust_clamp(biased, 0.0, 1.0)


# ── grids ──

def steps(x, k):
    """x moved by −k … k ulps."""
    out = [x]
    lo = hi = x
    for _ in range(k):
        lo, hi = prv(lo) if lo != 0.0 else -TINY, nxt(hi) if hi != 0.0 else TINY
        out += [lo, hi]
    return out


UNIT = [-1.0, -0.5, -0.0, 0.0, 0.5, 1.0, prv(1.0), nxt(1.0), prv(-1.0), nxt(-1.0), 2.0, -2.0, 0.3, -0.7]


def new_grid(r):
    g = [(a, b) for a in EDGES for b in EDGES] + [(a, b) for a in UNIT for b in UNIT]
    g += [(2.0, -3.0), (0.5, 0.5), (1.0, 1.0), (-1.0, -1.0), (0.0, 0.0), (1.0, 0.0), (-0.5, 0.3), (0.8, -0.2)]
    for _ in range(200):
        g.append((r.uniform(-2.0, 2.0), r.uniform(-2.0, 2.0)))
    return g


def pair_grid(r):
    """(self's fields, other's fields) for distance."""
    g = [(0.5, 0.5, 0.5, 0.5), (1.0, 1.0, -1.0, -1.0), (0.0, 0.0, 0.0, 0.0)]
    for x in EDGES:
        g += [(x, 0.5, 0.2, -0.3), (0.5, x, 0.2, -0.3), (0.5, 0.2, x, -0.3), (0.5, 0.2, -0.3, x), (x, x, -x, x)]
    for big in (1e154, 1.3407807929942596e154, 1e200, MAXF):
        g += [(big, 0.0, -big, 0.0), (big, big, 0.0, 0.0), (-big, 0.5, big, -0.5)]
    for _ in range(300):
        g.append(tuple(r.uniform(-1.0, 1.0) for _ in range(4)))
    for _ in range(100):
        g.append(tuple(r.signed_log_uniform(-200.0, 200.0) for _ in range(4)))
    return g


def plane_grid(r):
    """(valence, arousal) for intensity and angle."""
    g = [(a, b) for a in EDGES for b in EDGES] + [(a, b) for a in UNIT for b in UNIT]
    g += [(0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0), (0.0, 0.0), (-0.0, -1.0), (-1.0, -0.0),
          (1e154, 1e154)]                                   # model 2's gap: two finite squares summing past MAX
    g += [canonical_affect(n) for n in EMOTIONS]
    for _ in range(400):
        g.append((r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0)))
    for _ in range(150):
        g.append((r.signed_log_uniform(-300.0, 300.0), r.signed_log_uniform(-300.0, 300.0)))
    return g


def blend_grid(r):
    ts = [NAN, INF, -INF, -0.0, 0.0, TINY, 0.25, 0.5, 1.0, prv(1.0), nxt(1.0), 2.0, -1.0, -TINY]
    pairs = [(0.0, 0.0, 1.0, 1.0), (-0.5, 0.3, 0.8, -0.2), (1.0, -1.0, -1.0, 1.0), (0.3, 0.3, 0.3, 0.3),
             (-MAXF, 0.0, MAXF, 0.0), (NAN, 0.5, 0.2, 0.1), (0.5, INF, 0.2, 0.1), (-0.0, -0.0, 0.0, 0.0)]
    g = [p + (t,) for p in pairs for t in ts]
    for _ in range(300):
        g.append(tuple(r.uniform(-1.0, 1.0) for _ in range(4)) + (r.uniform(-0.5, 1.5),))
    return g


def nearest_two(v, a):
    """The two canonical emotions nearest (v, a) exactly, by squared distance in rationals."""
    pv, pa = Fraction(v), Fraction(a)
    ds = sorted(((Fraction(CANON[n]["valence"]) - pv) ** 2 + (Fraction(CANON[n]["arousal"]) - pa) ** 2, k)
                for k, n in enumerate(EMOTIONS))
    return ds


def boundary_points():
    """Points on each boundary between two canonical emotions (where those two are the nearest, exactly), each with
    its coordinates moved six ulps either way; and the corners where three meet."""
    pts = []
    names = EMOTIONS
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            xi, yi = canonical_affect(names[i])
            xj, yj = canonical_affect(names[j])
            mx, my = (Fraction(xi) + Fraction(xj)) / 2, (Fraction(yi) + Fraction(yj)) / 2
            dx, dy = -(Fraction(yj) - Fraction(yi)), Fraction(xj) - Fraction(xi)
            for k in range(-40, 41):
                s = Fraction(k, 20)
                px, py = mx + s * dx, my + s * dy                   # exactly on the bisector
                if not (-1.3 <= px <= 1.3 and -1.3 <= py <= 1.3):
                    continue
                ds = nearest_two(float(px), float(py))
                if {ds[0][1], ds[1][1]} != {i, j} or (len(ds) > 2 and ds[2][0] == ds[1][0]):
                    continue
                fx, fy = float(px), float(py)
                for x in steps(fx, 6):
                    pts.append((x, fy))
                for y in steps(fy, 6):
                    pts.append((fx, y))
    # the corners: the circumcentre of each three whose nearest they are
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for k in range(j + 1, len(names)):
                (ax, ay), (bx, by), (cx, cy) = [tuple(Fraction(c) for c in canonical_affect(names[n]))
                                                for n in (i, j, k)]
                d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                if d == 0:
                    continue
                a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
                ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
                uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
                if not (-2 <= ux <= 2 and -2 <= uy <= 2):
                    continue
                ds = nearest_two(float(ux), float(uy))
                if {ds[0][1], ds[1][1], ds[2][1]} != {i, j, k}:
                    continue
                for x in steps(float(ux), 3):
                    for y in steps(float(uy), 3):
                        pts.append((x, y))
    return pts


def classify_grid(r):
    g = [(0.9, 0.2), (-0.6, -0.6), (-0.5, 0.6), (0.0, 0.0), (-0.6, 0.7)] + [canonical_affect(n) for n in EMOTIONS]
    g += [(a, b) for a in EDGES for b in EDGES]
    g += [(-1.2 + 0.05 * i, -1.2 + 0.05 * j) for i in range(49) for j in range(49)]
    g += boundary_points()
    # model 2's gap: at arousal +0.0 the f64 Happiness|Disgust boundary sits 31 ulps below the exact bisector, outside
    # the six-ulp sweep; both sides of it
    g += [(x, 0.0) for x in steps(from_bits(0x3F8FFFFFFFFFFFDF), 3)]
    for big in (1e154, 1.3407807929942596e154, 1.4e154, 1e200):
        g += [(big, 0.0), (-big, 0.0), (0.0, big), (big, big)]
    for _ in range(300):
        g.append((r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0)))
    return g


def appraise_grid(r):
    g = [(0.8, 0.9, 0.7, 0.3, 0.5), (0.0,) * 5, (0.0, 0.0, 0.0, 1.0, 0.0), (1.0, -1.0, -1.0, -1.0, 0.0),
         (0.8, 0.6, 0.4, 0.3, 0.5)]
    for pos in range(5):
        for x in EDGES:
            d = [0.2, -0.4, 0.6, 0.1, -0.3]
            d[pos] = x
            g.append(tuple(d))
    for pos in range(5):                            # check order: a bad value here and at every later position
        d = [0.1] * 5
        d[pos] = NAN
        for later in range(pos + 1, 5):
            d2 = list(d)
            d2[later] = INF
            g.append(tuple(d2))
    for p in (1.0, prv(1.0), nxt(1.0), 2.0, -1.0, nxt(-1.0), prv(-1.0)):
        g.append((0.0, p, p, 0.0, 0.0))
        g.append((p, 0.0, 0.0, -p, 0.0))
    # model 2's gaps: arousal one ulp inside ±1, and −0.0 valence and arousal
    g += [(1.6666666666666665, 0.0, 0.0, 0.0, 0.0), (-1.6666666666666665, 0.0, 0.0, 0.0, 0.0),
          (-0.0, -0.0, -0.0, 0.0, 0.0)]
    # subnormal halves: 0.5 · x rounds (ties to even) where x's last bit is set, so 0.5p + 0.5g is not 0.5 · (p + g)
    sub = [TINY, 3.0 * TINY, -TINY, -3.0 * TINY, 2.0 * TINY, MIN_POSITIVE - TINY]
    for p in sub:
        for q in sub:
            g.append((0.0, p, q, 0.0, 0.0))
            g.append((p, 0.0, 0.0, q, 0.0))
    for _ in range(400):
        g.append(tuple(r.uniform(-1.0, 1.0) for _ in range(5)))
    for _ in range(100):
        g.append(tuple(r.uniform(-3.0, 3.0) for _ in range(5)))
    for _ in range(60):
        g.append(tuple(r.signed_log_uniform(-300.0, 308.0) for _ in range(5)))
    return g


def regulate_grid(r):
    efforts = [NAN, INF, -INF, -0.0, 0.0, 0.5, 1.0, prv(1.0), nxt(1.0), 2.0, -1.0, TINY]
    affects = [(-0.8, 0.7), (0.5, 0.5), (0.0, -0.0), (NAN, 0.1), (INF, -0.5), (1.0, -1.0)]
    g = [(v, a, s, x) for v, a in affects for s in STRATEGIES for x in efforts]
    # model 2's gaps: effort one ulp below 0, and a product that underflows to a subnormal
    g += [(0.5, 0.5, "CognitiveChange", -TINY), (1e-308, -1e-308, "CognitiveChange", 1.0)]
    for _ in range(300):
        g.append((r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0), STRATEGIES[r.int(0, len(STRATEGIES) - 1)],
                  r.uniform(-0.5, 1.5)))
    return g


def yerkes_grid(r):
    g = [(a, b, c) for a in EDGES for b in EDGES for c in EDGES]
    g += [(0.25, 0.5, 0.5), (0.5, 0.5, 1.0), (0.5, 0.5, 0.5), (0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (10.0, 0.5, 0.5),
          (0.7, 0.5, 0.4)]
    for sp in (0.5, 0.3, 1.0, 0.25):                # deviation = spread: 0 exactly, and an ulp either way
        for a in steps(0.5 + sp, 3):
            g.append((a, 0.5, sp))
    g += [(MAXF, -MAXF, 1.0), (1e200, 0.0, 1e200), (1e300, 0.0, 1e-10)]
    for _ in range(300):
        g.append((r.uniform(-1.0, 2.0), r.uniform(0.0, 1.0), r.uniform(0.05, 1.0)))
    return g


def bias_grid(r):
    g = [(0.5, 0.3, 0.3, 0.3, 0.3, 0.5), (0.5, NAN, 0.0, 0.1, 0.1, 0.5), (0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
         (0.5, 0.8, 0.8, -0.8, -0.8, 0.5), (0.3, 0.5, 0.5, -0.5, -0.5, 0.0)]
    for pos in range(6):                            # check order: each argument bad, with a negative weight too
        for bad in (NAN, INF, -INF):
            d = [0.5, 0.2, 0.1, -0.3, 0.4, 0.5]
            d[pos] = bad
            g.append(tuple(d))
            d2 = list(d)
            if pos != 5:
                d2[5] = -1.0
                g.append(tuple(d2))
    g += [(0.5, 0.2, 0.1, -0.3, 0.4, -0.0), (0.5, 0.2, 0.1, -0.3, 0.4, -TINY), (0.5, 0.2, 0.1, -0.3, 0.4, 0.0)]
    # model 2's gaps: three check orders; the −0.0 base the clamp keeps; an infinite distance capped; the final clamp
    # at and one ulp either side of 0 and 1; an overflow to −∞ clamped
    same = (0.3, 0.3, 0.3, 0.3)
    g += [(NAN, 0.0, 0.0, 0.0, 0.0, NAN), (0.5, 0.0, 0.0, 0.0, NAN, INF), (0.5, NAN, 0.0, 0.0, INF, 0.5),
          (-0.0, 0.3, 0.3, -0.2, 0.1, 0.5), (0.5, 1e200, 0.0, 0.0, 0.0, 0.5), (0.5,) + same + (1.0,),
          (-TINY,) + same + (0.0,), (nxt(1.0),) + same + (0.0,), (TINY,) + same + (0.0,), (prv(1.0),) + same + (0.0,),
          (-MAXF,) + same + (MAXF,)]
    for c in steps(1.0, 3):                         # the corners 2√2 apart: dist / max_dist at 1 from both sides
        g.append((0.5, c, c, -1.0, -1.0, 0.5))
    g += [(0.5, 3.0, 3.0, -3.0, -3.0, 0.5), (2.0, 0.1, 0.1, 0.1, 0.1, 0.5), (-1.0, 0.1, 0.1, 0.1, 0.1, 0.5),
          (0.5, 0.0, 0.0, 0.0, 0.0, MAXF), (0.0, 0.0, 0.0, 0.0, 0.0, MAXF), (MAXF, 0.0, 0.0, 0.0, 0.0, MAXF)]
    for _ in range(300):
        g.append((r.unit(), r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0),
                  r.uniform(0.0, 2.0)))
    return g


# ── bhava's calls (port plan §2 item 8; 2.0.0's, unchanged in 2.1.0) ──

def f32(x):
    return S.to_f32(x)


def bhava_moods(r):
    """(joy, frustration, trust, arousal) f32 moods: a grid of quarters and seeded values in [-1, 1]."""
    q = [f32(k / 4.0) for k in range(-4, 5)]
    out = [(0.8, 0.1, 0.5, 0.6), (0.9, 0.0, 0.5, 0.3), (0.8, 0.0, 0.5, 0.3), (0.0, 0.9, 0.0, -0.5)]
    out = [tuple(f32(x) for x in m) for m in out]
    out += [(q[a], q[b], q[c], q[d]) for a in (0, 4, 8) for b in (0, 4, 8) for c in (0, 4, 8) for d in (0, 2, 6, 8)]
    for _ in range(300):
        out.append(tuple(f32(r.uniform(-1.0, 1.0)) for _ in range(4)))
    return out


def bhava_affect(joy, frustration, trust, arousal):
    """bhava's affect_from_mood inputs: `f64::from((joy − frustration + trust) / 3.0).clamp(−1, 1)` (f32 arithmetic)
    and `f64::from(arousal).clamp(−1, 1)`."""
    v32 = f32(S.f32_add(S.f32_sub(joy, frustration), trust) / 3.0)
    return S.rust_clamp(v32, -1.0, 1.0), S.rust_clamp(arousal, -1.0, 1.0)


def bhava_rows(r):
    """{fn: [(args, note)]}: bhava's call shapes."""
    rows = {"new": [], "classify": [], "appraise": [], "yerkes": [], "bias": []}
    moods = bhava_moods(r)
    for m in moods:
        v, a = bhava_affect(*m)
        rows["new"].append(((v, a), "bhava: affect_from_mood"))
        rows["classify"].append(((v, a), "bhava: classify_mood"))
    for k, m in enumerate(moods[:200]):
        v, a = bhava_affect(*m)
        mv = S.rust_clamp(f32(r.uniform(-1.2, 1.2)), -1.0, 1.0)
        base = [0.5, 0.3, 0.9, r.unit()][k % 4]
        rows["bias"].append(((base, v, a, mv, 0.0, 0.5), "bhava: mood_congruent_bias"))
    for _ in range(200):
        likelihood, desirability, praise = f32(r.unit()), f32(r.uniform(-1.0, 1.0)), f32(r.uniform(-1.0, 1.0))
        is_self = r.int(0, 1)
        novelty = S.rust_clamp(S.f32_sub(1.0, likelihood), -1.0, 1.0)
        pd = S.rust_clamp(desirability, -1.0, 1.0)
        dims = (novelty, pd, pd, 0.5 if is_self else -0.2, S.rust_clamp(praise, -1.0, 1.0))
        rows["appraise"].append((dims, "bhava: affect_from_appraisal"))
    for args in ((0.5, 0.5, 0.3), (0.0, 0.5, 0.3), (1.0, 0.5, 0.3), (0.7, 0.4, 0.2), (0.5, 0.5, 0.0)):
        rows["yerkes"].append((tuple(f32(x) for x in args), "bhava: yerkes_dodson_performance"))
    for _ in range(150):
        rows["yerkes"].append(((f32(r.uniform(-1.0, 1.0)), f32(r.unit()), f32(r.uniform(0.0, 1.0))),
                               "bhava: yerkes_dodson_performance"))
    return rows


def json_affect_grid(r):
    g = [(0.5, -0.3), (0.0, -0.0), (NAN, INF), (-INF, 1.0), (TINY, MIN_POSITIVE), (MAXF, -MAXF), (0.1, 1e-7)]
    for _ in range(80):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def json_dims_grid(r):
    g = [(0.5, -0.3, 0.2, 0.8, 0.1), (0.0, -0.0, NAN, INF, -INF), (TINY, MIN_POSITIVE, MAXF, -MAXF, 1e-7)]
    for _ in range(60):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(5)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0501)
    bh = bhava_rows(r)

    def rows(fn, cls, fun, grid, ins_of, outs_of, noted=()):
        seen = set()
        for args, note in list(noted) + [(a, None) for a in grid]:
            ins = ins_of(args)
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = outs_of(fun(*args))
            except Refusal as x:
                outs = [err(x.variant)]
            m.row(fn, cls, ins, outs, note)

    fl = lambda a: [f(x) for x in a]                                       # noqa: E731
    one = lambda y: [f(y)]                                                 # noqa: E731
    two = lambda y: [f(y[0]), f(y[1])]                                     # noqa: E731
    rows("emotion::Affect::new", "A", affect_new, new_grid(r), fl, two, bh["new"])
    rows("emotion::Affect::distance", "B", distance, pair_grid(r), fl, one)
    pg = plane_grid(r)
    rows("emotion::Affect::intensity", "B", intensity, pg, fl, one)
    rows("emotion::Affect::angle", "C", angle, pg, fl, one)
    rows("emotion::Affect::blend", "B", blend, blend_grid(r), fl, two)
    for n in EMOTIONS:
        m.row("emotion::BasicEmotion::canonical_affect", "A", [e("BasicEmotion", n)], two(canonical_affect(n)))
    rows("emotion::classify_emotion", "A", classify_emotion, classify_grid(r), fl,
         lambda y: [e("BasicEmotion", y)], bh["classify"])
    rows("emotion::appraise", "B", appraise, appraise_grid(r), fl, two, bh["appraise"])
    enumrows.table_rows(m, MOD, "RegulationStrategy", "effectiveness")
    rows("emotion::regulate", "B", regulate, regulate_grid(r),
         lambda a: [f(a[0]), f(a[1]), e("RegulationStrategy", a[2]), f(a[3])], two)
    rows("emotion::yerkes_dodson", "B", yerkes_dodson, yerkes_grid(r), fl, one, bh["yerkes"])
    rows("emotion::mood_congruent_bias", "B", mood_congruent_bias, bias_grid(r), fl, one, bh["bias"])
    structrows.to_json_rows(m, MOD, "Affect", json_affect_grid(r))
    structrows.from_json_rows(m, MOD, "Affect", r)
    structrows.to_json_rows(m, MOD, "AppraisalDimensions", json_dims_grid(r))
    structrows.from_json_rows(m, MOD, "AppraisalDimensions", r)
    enumrows.json_rows(m, MOD, "BasicEmotion")
    enumrows.json_rows(m, MOD, "RegulationStrategy")
    return m


def sources():
    return [("src/emotion_data.cyr", datafile.source(MOD, ENUMS))]
