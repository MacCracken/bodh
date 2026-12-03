# Contributing to bodh

Thank you for considering a contribution! This document covers the development workflow, the coding standards and
the review process. [`CLAUDE.md`](CLAUDE.md) holds the full rules; this is the short form.

## Development Setup

You need the Cyrius toolchain at the version `cyrius.cyml` pins (`[package].cyrius`), and Python 3 with libmpfr
(MPFR 4.x) for the oracle. The gates also run the PE build under wine and the aarch64 build under qemu-aarch64.

```sh
git clone https://github.com/MacCracken/bodh.git
cd bodh
cyrius deps                                   # vendors lib/ and writes cyrius.lock
python3 -I -B scripts/golden/gen.py .         # the golden corpus, tests/golden/ (never committed)
cyrius test
```

## Pull Request Process

1. **Fork and branch** from `main`.
2. **Keep commits focused**: one logical change per commit.
3. **Write tests**: a new function needs tests and golden rows from both oracle models; a bug fix needs a regression
   test.
4. **Run the gates** before pushing: `bash scripts/gates.sh` must exit 0 on all three targets.
5. **Open a PR** against `main` with a clear description, and a `CHANGELOG.md` entry for any change in behaviour.
6. **Address review feedback**.

## Code Style

- `cyrius fmt --check` and `cyrius lint` clean, and `cyrius doc --check`: every public function documented.
- `cyrius test` warning-free. Each f64 or f32 type warning is a bug.
- `#must_use` on every pure function, and `#pure` where it applies.
- No aborts in library code: errors return a `BDH_ERR_*` code.
- Names: `bdh_*` functions, `Bdh*` types, `BDH_*` constants and members, `_bdh_*` private helpers. Enums are
  append-only, with explicit values.
- Every transcendental goes through the correctly rounded `_bdh_cr_*` primitives (ADR 0003).
- Generated and vendored files (`src/*_data.cyr`, `src/constants.cyr`, `src/crmath*.cyr`, `src/fmtf*.cyr`, `lib/`) are
  never edited by hand.

## Testing

```sh
cyrius test                                   # tests/*.tcyr, with the corpus replayed by tests/parity.tcyr
cyrius bench                                  # tests/*.bcyr
cyrius coverage --exec                        # target ≥ 80 %
python3 -I -B scripts/golden/validate.py .    # every golden row against the second model
bash scripts/gates.sh                         # all of the above and more, on x86_64 ELF, PE and aarch64
```

## License

By contributing, you agree that your contributions will be licensed under GPL-3.0 (see [LICENSE](LICENSE)).
