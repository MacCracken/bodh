"""docs/examples/basic.expected (M6 part 2): the output of rust-old/examples/basic.rs, from model 1's transcriptions
(the m_* emitters' functions, transcendentals correctly rounded by MPFR). gen.py writes it with the generated sources;
validate.py re-derives it from basic.rs's text and the golden rows; scripts/gates.sh compares the output of
docs/examples/basic.cyr with it byte for byte on three targets.

Rust's `{x:.p}` is the double's exact value rounded half to even at p decimals, and Python's `f` format rounds the
same way. The port prints with the stdlib's `fmt_float_buf`, which rounds the once-rounded product (x − ⌊x⌋) · 10^p
half away from zero: the same digits whenever the exact value is clear of a rounding tie. `fixed` refuses a value
within MARGIN of one, so every value the example prints is one where the two printers agree."""
from fractions import Fraction
from pathlib import Path

from . import m_decision, m_development, m_learning, m_perception, m_psychophysics

ROOT = Path(__file__).resolve().parents[3]

# basic.rs's statements this transcription models, whitespace aside: gen.py stops if the source no longer holds one.
BASIC_TEXT = (
    'let id = bodh::psychophysics::fitts_law(256.0, 4.0).unwrap();',
    'println!("Fitts\' law ID (D=256, W=4): {id:.1} bits");',
    'let rt = bodh::psychophysics::hicks_law_full(8, 0.2, 0.1).unwrap();',
    'println!("Hick\'s law RT (8 choices): {rt:.3} s");',
    'let r = bodh::learning::ebbinghaus_forgetting(1.0, 2.0).unwrap();',
    'println!("Ebbinghaus retention at t=1, S=2: {r:.3}");',
    'let gain = bodh::decision::prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25).unwrap();',
    'let loss = bodh::decision::prospect_theory_value(0.0, 100.0, 0.88, 0.88, 2.25).unwrap();',
    'println!("Prospect theory: gain of 100 = {gain:.2}, loss of 100 = {loss:.2}");',
    'let d = bodh::perception::d_prime(0.9, 0.1).unwrap();',
    'println!("d\' (hit=0.9, FA=0.1): {d:.2}");',
    'let stage = bodh::development::PiagetStage::from_age(5.0);',
    'println!("Piaget stage at age 5: {stage:?}");',
)

# The least distance, in units of the last printed digit, between a printed value and a rounding tie.
MARGIN = Fraction(1, 10**6)


def fixed(x, p):
    """Rust's `{x:.p}`, refusing a value within MARGIN of a tie at p decimals."""
    scaled = abs(Fraction(x)) * 10**p
    if abs(scaled - scaled.__floor__() - Fraction(1, 2)) < MARGIN:
        raise SystemExit(f"gen: example: {x!r} at {p} decimals is within {MARGIN} of a rounding tie")
    return f"{x:.{p}f}"


def debug_option(variant):
    """Rust's `{:?}` of an `Option` of a unit variant."""
    return "None" if variant is None else f"Some({variant})"


def basic():
    squashed = "".join((ROOT / "rust-old/examples/basic.rs").read_text(encoding="utf-8").split())
    for line in BASIC_TEXT:
        if "".join(line.split()) not in squashed:
            raise SystemExit(f"gen: examples/basic.rs no longer holds the modelled line {line!r}")
    id_ = m_psychophysics.fitts_law(256.0, 4.0)
    rt = m_psychophysics.hicks_law_full(8, 0.2, 0.1)
    r = m_learning.ebbinghaus_forgetting(1.0, 2.0)
    gain = m_decision.prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25)
    loss = m_decision.prospect_theory_value(0.0, 100.0, 0.88, 0.88, 2.25)
    d = m_perception.d_prime(0.9, 0.1)
    stage = m_development.piaget_from_age(5.0)
    out = [f"Fitts' law ID (D=256, W=4): {fixed(id_, 1)} bits",
           f"Hick's law RT (8 choices): {fixed(rt, 3)} s",
           f"Ebbinghaus retention at t=1, S=2: {fixed(r, 3)}",
           f"Prospect theory: gain of 100 = {fixed(gain, 2)}, loss of 100 = {fixed(loss, 2)}",
           f"d' (hit=0.9, FA=0.1): {fixed(d, 2)}",
           f"Piaget stage at age 5: {debug_option(stage)}"]
    return "\n".join(out) + "\n"


def sources():
    return [("docs/examples/basic.expected", basic())]
