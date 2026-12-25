# bodh Rust → Cyrius port plan

> **Plan of record (draft, 2026-12-02)** for porting bodh to Cyrius. Rust **1.1.0** is the final Rust release; the
> Cyrius port ships as **2.0.0**.
>
> Two rules frame everything below:
> - **Rust is the functional spec.** 1.1.0 says *what* bodh does: every function, constant, default, refusal and the
>   order its checks run in. It moves to `rust-old/`, is read as text, and is never built, run or edited.
> - **Accuracy is the reference.** Every expected value comes from an oracle written in **Python with MPFR**: the
>   1.1.0 formula, in its operation order, with every transcendental correctly rounded. No Rust runs anywhere in the
>   tooling, so the port adds no Rust dependency, not even a dev one.
>
> The method is the one the sibling ports converged on, in its latest form:
> [rasayan ADR 0005](../../../rasayan/docs/adr/0005-accuracy-is-the-reference.md) and
> [pramana ADR 010](../../../pramana/docs/decisions/010-python-proof-rust-tooling-removed.md) (Python and MPFR as the
> proof, no Rust tooling); [kimiya ADR 0006](../../../kimiya/docs/adr/0006-correct-rounding-is-the-accuracy-target.md)
> (correct rounding); [pramana's plan](../../../pramana/docs/development/pramana-port-plan.md) and
> [rasayan's plan](../../../rasayan/docs/development/rasayan-port-plan.md) (structure, parity classes, gates). Where
> this plan says "as pramana" or "as rasayan", follow that document.
>
> **Read it as the record of 2.0.0's port.** Since 2.1.0 (2026-12-24, cyrius 6.7.24) every stand-in it names is retired
> (§10): the primitives are ganita's, the JSON printers bayan's, and `src/crmath*.cyr`, `src/fmtf*.cyr` and the scripts
> that vendored them are gone. What holds now is in [`state.md`](state.md) and the ADRs.
>
> ✅ **Status:** planned 2026-12-02, complete 2026-12-03. The maintainer **accepted D1–D13** (§0.2) the same day
> ("Accept all"), and [ADR 0001](../adr/0001-cyrius-port-with-python-oracle.md) records them, with ADRs 0002–0004. **M0
> part 1 is done** (steps 0–2: the Rust benchmark column, the `cyrius port` scaffold, the repairs), and **part 2**
> (steps 3–7: the manifest, the Python/MPFR oracle with its 21,363-row corpus, the generated constants, the parity
> harness and the math check, [`port-parity.md`](port-parity.md) §0–2), and **part 3** (steps 8–10: `scripts/gates.sh`
> on three targets, the correctly rounded primitives vendored and verified, the probes, the upstream drafts). **M0 is
> complete.** **M1 is complete** (parts 1, 2, 3a and 3b: the error codes and validators, the Rust f64 surface, the
> work-table pool, and serde_json's JSON written and read, [`state.md`](state.md)). **M2 is complete** (psychophysics,
> learning, decision, irt and bridge, [`port-parity.md`](port-parity.md) §5). **M3 is complete** (cognition, memory and
> attention, §6). **M4 is complete** (bayesian, perception and psychometrics, §7). **M5 is complete** (emotion, stress,
> motivation, social and development, §8). **M6 is complete** (the integration and doc tests and the surface-parity
> map, §9a; the example and its gate, §9b; the migration guide and the documents, §9c; the CI, the version and the
> release changelog, §9d): **the port is bodh 2.0.0**, its tag the maintainer's to push.

| Thing | Value | Source |
|---|---|---|
| Rust source (the functional spec) | bodh **1.1.0**, the P(-1) audit release of 2026-12-01, tagged `1.1.0` at `522b448` (`release.yml` runs `cargo publish` on any tag; the crates.io upload is not confirmed here). **2,394** code lines in `src/` (no tests, comments or blanks): 16 science modules plus `error.rs` and `math.rs`. **124** public functions and methods, **13** structs, **20** enums (counting `BodhError`), **5** public consts, serde on all **33** types | `grep` of `src/`; `CHANGELOG.md` 1.1.0 |
| Rust tests, benches, example | **390** unit + **31** integration + **1** doc test. **48** criterion benches. One example, `examples/basic.rs` | `src/`, `tests/integration.rs`, `benches/benchmarks.rs` |
| Rust health, 2026-12-01, rustc 1.100.0 | `cargo fmt --check`; clippy `-D warnings` (all features, no default features, thumbv7em); rustdoc `-D warnings`; `cargo audit`; `cargo deny`. Tests pass on the std and libm paths and on the 1.100 toolchain | the 1.1.0 session |
| Rust's math | Through `src/math.rs`: std intrinsics (glibc) by default, `libm` without `std`. **exp** 14 call sites, **ln** 12, **powf** 11, **sqrt** 10, **powi** 5 (four are `powi(x, 2)`), **log2** 3, **tanh** 1, **ln_1p** 1, **atan2** 1. Rust f64 semantics that matter: `clamp` 24, `is_finite` 17, `max` 7, `abs` 6, `is_nan` 5, `sum` 4, `is_normal` 4, `min` 3, `clamp01` 2, `as f64` 31, `saturating_add` 2, one stable `sort_by`. **f32 arithmetic** in `psychometrics` and an f32 field in `cognition` | `grep` of non-test `src/` |
| Cyrius toolchain | **6.7.18** (installed, current) | `cyrius --version` |
| Correctly rounded primitives already written | exp, ln, pow, atan2: kimiya's two-phase set, also in pramana `src/crmath.cyr` and ushma `src/mathx.cyr`. log1p, log2: pramana `src/crmath_ext.cyr`. tanh: ushma `src/mathx.cyr`. sqrt: the builtin `f64_sqrt`, correctly rounded by IEEE 754. ganita 1.2.15 has no correctly rounded tier (open issue, six consumers) | sibling repos |
| Dependents | **bhava 2.0.0**, Rust: `bodh = { version = "1", optional = true, default-features = false }`; it names 16 bodh items, 8 of them in `emotion`. **agnosai 2.6.1** is Cyrius but does not depend on bodh today. kiran and joshua have no local repo. No Cyrius consumer when this plan was written; since 2.0.1, **bhava 3.0** (Cyrius, the port of bhava 2.1.0) pins bodh under its feature `psychology` (`state.md`) | `~/Repos/*/Cargo.toml`, `cyrius.cyml` |
| Target | bodh **2.0.0**, Cyrius | this document |

---

## 0. Decisions

### 0.1 Carried from the sibling ports (not reopened)

- **The Rust crate is frozen as the functional spec.** 1.1.0 moves to `rust-old/`. It is read as text (by the Python
  models, the surface-parity check and the Rust-test ledger), never built, run or edited. There is no Rust 1.x
  follow-up: when the spec is wrong, the port does it right and an ADR 0002 row maps it. The maintainer deletes
  `rust-old/` after 2.0.x (rasayan).
- **No Rust in the tooling.** No generator crate, no `oracle` hooks, no Rust probes or bench twins, no cargo job in
  CI. The oracle is Python 3 (standard library only, run as `python3 -I -B`) with MPFR through `ctypes`. The Rust
  column of the benchmark record is 1.1.0's criterion numbers, recorded once at the freeze.
- **Accuracy is the reference.** A golden row's outputs are its function evaluated in binary64, in 1.1.0's operation
  order, with every transcendental correctly rounded (MPFR). They are never glibc's bits or Rust's printed values.
  The port's transcendentals are correctly rounded and give the same bits on every target ("better than glibc", the
  maintainer, 2026-11-09).
- **A class is never widened to make a row pass.** A failing row is a port defect, an upstream defect (file it), or
  a spec defect (the port does it right, with an ADR 0002 row).
- **No deferral without a language check.** A Rust feature leaves the 2.0 scope only for a reason written against
  §1.2: a missing capability, a measured cost, or nothing to test against.
- **Names carry a written prefix.** Cyrius has one global namespace, and the last duplicate definition wins (D9).
- **Upstream requests never block the port.** Each gap gets a request in the owning repo, a local stand-in marked
  `UPSTREAM(Ln)`, and a row in the conversion ledger (§10;
  [pramana ADR 008](../../../pramana/docs/decisions/008-local-stand-ins-for-library-gaps.md)).
- **Three targets at every milestone:** x86_64 ELF, x86_64 PE (wine) and aarch64 (qemu), run one at a time.
- **The range-edge sweep happens inside each milestone**, not as an audit afterwards (rasayan P3).
- **Performance is measured, not gated.** Every Rust bench gets a Cyrius twin; a slow row is a finding to file.
- **The maintainer does all git.** Each verified part ends with a summary and a request to commit before the next
  part starts.

### 0.2 Accepted 2026-12-02 (maintainer: "Accept all"; ADR 0001)

Each row gives the decision taken (the recommendation, accepted as written) and the main alternative not chosen.

| # | Question | Decision | Not chosen |
|---|---|---|---|
| D1 | **Freeze point** | **1.1.0 as tagged** (`522b448`), published to crates.io so bhava keeps building. The roadmap's known model limitations (Asch's curve, `classify_emotion`'s missing neutral, suppression in `regulate`, `nback_accuracy`'s chance floor, NaN in the public-field classifiers) become Cyrius 2.1.x work, after parity. | A Rust 1.2.0 batch of those fixes first (rasayan did this). It means more Rust work, on the language the port leaves. |
| D2 | **Scope** | **Everything ports**: all 16 science modules, every public function and method (but D3), both `Default`s, the 5 consts, JSON for all 33 types, every unit, integration and doc test (through the ledger), all 48 benches, and the example. Not carried: the Cargo features (`std`, `full` and the no-op `logging`, `hisab`, `pramana`), the `no_std`/`libm` split (Cyrius has none, and the correctly rounded primitives replace both paths), `#[cold]`, and `#[inline]` site by site (§4.2). | Port the science only and drop JSON. That breaks a CLAUDE.md principle. |
| D3 | **`bridge::correlation_to_determination`**, deprecated in 1.1.0 because it returned r² twice | **Not carried.** An ADR 0002 row and the migration guide point to `bdh_correlation_effect_size`. 2.0 is the release where a removal is allowed. | Carry it, deprecated, for exact surface parity. |
| D4 | **How far accuracy goes** | **T0 everywhere**: 1.1.0's operation order on correctly rounded primitives, gated at 0 ulp. No algorithm is replaced in 2.0. Probe P7 measures each composite function against its true value (MPFR at 256 bits) and records the table in `port-parity.md`; anything worse than a few ulp is filed as a 2.1 candidate. The 1.1.0 audit already replaced bodh's one weak special function (the probit is now AS241, about 1e-16 relative). | pramana's T1: fixed bounds against the true value for chosen functions. Only worth it if P7 finds a large error. |
| D5 | **`powi`** | `powi(x, 2)` (four sites) is `x * x`, identical in every model. The general site, `spaced_repetition_interval`'s `ease^(rep − 1)`, uses the **correctly rounded `pow`** with an ADR 0002 row (class C). Square-and-multiply's error grows with n; the accuracy rule treats `math::powi` as a primitive. | pramana's `_pmn_powi`: compiler-rt's `__powidf2` order, class B. It keeps Rust's bits and the ecosystem's precedent. |
| D6 | **Errors** | `BDH_ERR_*` codes in Rust's variant order: `INVALID_PARAMETER` 1, `MODEL_FAILED` 2, `MEASUREMENT_ERROR` 3, `COMPUTATION_ERROR` 4. Cyrius-only codes follow: `BUFFER_TOO_SMALL`, `OUT_OF_MEMORY` (a work table the pool can't supply) and `DESERIALIZE`. No message strings; `bdh_err_name` and `bdh_err_message` give the variant and thiserror's text up to its field. Tests that compare message text become variant checks, named in the ledger. | A thread-local "last error detail" string. No sibling did this. |
| D7 | **Shapes and memory** | Nothing returns an allocation: struct results fill a caller's `out` and return a code (the small-struct `Result` miscompile is open at 6.7.18), as do tuples. `Option` returns are one word, −1 for `None`. `attention_bottleneck` fills `(out, cap)` and returns a count. `ChunkHistory` is a borrowed `(ages, n)` view. Scratch comes from a work-table pool ([kimiya ADR 0007](../../../kimiya/docs/adr/0007-shared-work-table-pool.md)). Details in §8.3. | Returning `alloc`'d pointers. The bump heap never frees them, so a call in a loop leaks. |
| D8 | **The psychometrics item matrix** (`&[Vec<f32>]`) | A flat row-major **f32** array of k items × n respondents, plus `(k, n)`. The ragged-length refusal becomes unrepresentable, so it gets an ADR 0002 row. The element type stays **f32**: `max_score + 1 − score` is f32 arithmetic in 1.1.0, and Cyrius has f32 storage and arithmetic (probe P2). | k row pointers plus k lengths, which keeps the ragged check. Or f64 inputs, which reverse-key more accurately but diverge on non-integer scores. |
| D9 | **Names** | The prefix **`bdh`**: `bdh_*` functions, `BDH_*` consts, enum members and error codes, `_bdh_*` private helpers, `Bdh*` types. `bd_` is taken (35 definitions under `~/Repos`). Neither `bdh` nor `bodh` appears in any Cyrius source there or in the 6.7.18 stdlib. Collapsing Rust's module namespaces needs the rule in §8.4. | `bodh_`, which is longer and equally free. |
| D10 | **JSON** | **serde_json's text byte for byte**, through a vendored `fmtf.cyr`. Readers run on bayan's value tree with serde's derive rules. A `BodhError` document is `{"Variant":""}` ([pramana ADR 007](../../../pramana/docs/decisions/007-port-api-divergences.md) row 8). The serde_json text model is Python (the siblings' emitters); no serde_json is run. | `#derive(Serialize)`, compared by parsed value. It lacks serde's semantics and has open defects. |
| D11 | **`Debug`** | **Not carried.** Enum names come from `bdh_<enum>_name(v)`, which JSON needs anyway, and the example prints those. | pramana's D12: `debug(sb, alternate)` writers on fmtf's Debug form. That is about a part's work, mostly text plumbing. |
| D12 | **The golden corpus** | **Generated, never committed**, as pramana's. `scripts/golden/gen.py` writes `tests/golden/`, CI regenerates it before `cyrius test`, and `scripts/golden/digests.txt` (one sha256 per file) is committed. With MPFR as the reference there are no glibc bits, so the corpus is the same on any host with Python 3 and libmpfr. | Commit the TSVs, as rasayan does. bodh's would be small (estimate < 10 MB), but each regeneration stores another copy in git. |
| D13 | **Bundles and version** | One `[lib]` bundle (`dist/bodh.cyr`) with `[build] dce = true`, and no profiles, since bodh has no optional integration. `VERSION` stays 1.1.0 through M5 and becomes **2.0.0** at M6. | — |

---

## 1. References and the language

- **Sibling ports** (method and code to vendor):
  - **pramana 2.0.1**: the closest model. A statistics crate, Python-proven since its ADR 010. Copy `scripts/golden/`
    (`gen.py`, `emit/`, `validate.py`, `mpfr_ref.py`), `tests/parity.tcyr`,
    `tests/parity_core.cyr`, `tests/ulp.cyr`, `scripts/surface_parity.py`, `scripts/rust_test_ledger.py`,
    `scripts/upstream_ledger.py`, `src/crmath*.cyr` (log1p, log2), `src/mathx.cyr` (the Rust f64 surface),
    `src/pool.cyr`, `src/json.cyr` and `src/fmtf.cyr`.
  - **rasayan 2.0.1**: the accuracy-as-reference rules (ADR 0005), `scripts/oracle/cr_verify.py` (the MPFR sweep of
    the primitives), `scripts/gates.sh` (every gate on each target, one at a time), and the compact plan structure.
  - **ushma 2.0**: the correctly rounded `tanh` and `atan2` in `src/mathx.cyr`.
  - **kimiya 2.0.1**: where the primitives came from (`src/mathx.cyr`, `mathx_tables.py`), ADR 0006 and ADR 0007,
    and the batch loop in `handoff/`. In that loop an agent ports while another independently writes the Python model,
    and the two are compared bit for bit; in kimiya "all but one [difference] were model mistakes".
- **Language** (`/home/macro/Repos/cyrius`): `docs/guides/cyrius-guide.md` (the reference; *Types*, *Structs*,
  *Results*, *Serialization*, *Modules*, *Tooling*), `docs/guides/tutorial.md`, `docs/guides/faq.md`,
  `docs/stdlib-reference.md`, ADR 002 (everything is i64) and ADR 007 (traits, method mangling), and the open issues
  in `docs/development/issues/`. vidya's curated notes (`/home/macro/Repos/vidya/content/cyrius/language/` and
  `field_notes/language/`, `field_notes/compiler/gotchas.cyml`) hold the worked examples and the traps.
  `docs/development/ecosystem-migration.md` is about moving a project's cyrius pin, not about porting from Rust.

### 1.1 What the siblings measured

| Crate | Rust code lines | Golden rows | Bench: median Cyrius/Rust time |
|---|---|---|---|
| kimiya 2.0.1 | 6,824 | 342,485 ok, 810 improved over glibc | 7.7× |
| pramana 2.0.1 | 4,454 | 329,431 (Python-generated since ADR 010) | recorded per milestone |
| rasayan 2.0.1 | 6,754 | ~125k (committed) | 6.2× (48 twins) |

bodh is the smallest port yet, at 2,394 code lines. Unlike its siblings it has no simulation state, no RNG, no linear
algebra, no iteration with tolerances and no network client. Its work is concentrated in shapes (D7, D8), Rust's f64
semantics (§2), JSON, and making the Python oracle independent of the port.

### 1.2 Language review: Cyrius 6.7.18 against bodh's Rust surface

Read from the 6.7.18 guide and stdlib, the open issues, and pramana's own review of 2026-11-15 (its §1.2), which
covered the same surface. Every verdict is "port".

| Rust in bodh | Cyrius 6.7.18 | Verdict |
|---|---|---|
| f64 arithmetic | An f64 is its bit pattern in an i64 word. Operators are typed by the **left** operand, so `0 - x` and `2 * x` are integer operations. Builtin results are untyped, so bind them to a `: f64` local. Literals are correctly rounded but have **no exponent form**; `1e-15`, `1e-9` and `1e-6` are written out or generated, and `f64_parse` drops exponent digits past six (open issue) | port; constants generated (M0 step 6) |
| f32 arithmetic (`psychometrics`, `WorkingMemory`) | `f32` locals, fields (4 bytes since 6.7.10) and packed `f32[N]` arrays. An f64 written into an f32 rounds to nearest, ties to even, since 6.7.6. **Trap:** an f32 left operand reads the right operand's low 32 bits, so write `x + f32_from(1.0)`, never `x + 1.0` (guide, *Types*) | port; probe P2 |
| std f64 methods | No public `is_nan`, `is_finite`, `is_normal`, `EPSILON`, `MIN_POSITIVE`, `INFINITY` or `NAN`. `f64_min` / `f64_max` ignore a NaN only as the first operand (open issue 2026-11-11), unlike Rust's | Rust-semantics helpers in `src/mathx.cyr`, vendored from pramana |
| `exp`, `ln`, `ln_1p`, `log2`, `powf`, `tanh`, `atan2` | The stdlib's `f64_exp` / `f64_ln` use x87 on x86 and a polyfill on aarch64: not correctly rounded, different bits per target. No public `log1p`, `log2` or `tanh` at the right accuracy | vendor the siblings' correctly rounded set (§8.1) |
| `sqrt` | builtin `f64_sqrt`, correctly rounded | port as is |
| structs with pub fields, `impl` blocks, `Default` | packed structs with typed fields (no padding). `impl T { fn m(self) }` mangles to `T_m` (ADR 007). A struct up to 16 bytes returns by value in registers, larger ones through a hidden pointer; a `q: *T` parameter works on the caller's struct | port; `Default` becomes `BdhT_default(out)` (rasayan) |
| `Result<f64, BodhError>`, `?` | value-form `Result` with a **one-word payload**, and `?`. A small struct payload was miscompiled at 6.7.18 (issue 2026-11-08; refused at compile time since 6.7.21). `f()?` on a `#must_use` fn warned "discarded" there (issue 2026-11-16; it does not at 6.7.24), so the port writes the propagation out | codes plus out-pointers (D6, D7) |
| fieldless `#[non_exhaustive]` enums, some `Ord` | plain integer enums, append-only by convention; their order is the declaration order. Variant names are global (a bare name shared by two enums is last-definition-wins), so every member is prefixed. A `match` without `_ =>` warns when it misses a member | port; `Ord` compares the integers |
| `Option<usize>`, `Option<Self>` | no generic one-word Option for every case; `tagged` has a value form | −1 sentinel (D7) |
| `Vec<usize>` return, `Vec<f64>` scratch | `vec` holds words, **aborts** on an out-of-bounds `vec_get`, and never frees an outgrown buffer | caller buffers and the work-table pool (D7) |
| `&[f64]`, `&[(f64, f64)]`, `&[usize]`, `&[Vec<f32>]` | no slice parameters: a slice is refused as a parameter, return type or field. `(p: *f64, n)` with `p[i]` a typed element (bounds-checked only under `--bounds`); records are interleaved by hand | §8.3 |
| `sort_by(partial_cmp)`, stable (`attention_bottleneck`) | `vec_sort_by` is introsort (unstable) on a `Vec` only; there is no stable sort | a stable sort on `(index, salience)` pairs in a pool table; probe P3 |
| serde on 33 types | `#derive(Serialize)` through bayan: an enum gets a name-string codec in serde's unit-variant form, but a struct's `T_from_json_str` returns a newly allocated `T` and leaves a missing key's field 0 where serde refuses the document. No validation hook, open defects. bayan's float text (Grisu2) is round-trip but not always shortest, so it differs from serde_json's on some doubles | hand codecs on vendored `fmtf.cyr` (D10); probe P6 |
| `thiserror` messages | integer codes, in the stdlib's style | D6 |
| `#[must_use]`, `#[inline]`, `#[cold]` | `#must_use` (warns on a discarded result) and `#pure`. `#inline` is a real directive and nothing inlines without it, but it declines a helper with more than 2 parameters, a pointer parameter, or a body with control flow or a `var` (so the validators are single expressions; corrected at M2 part 2). No `#cold`. Never put an attribute before a `var` or `const` (open issue: it attaches to the next fn) | `#must_use` everywhere it applies; `#inline` on a hot helper where a bench shows the win; drop `#[cold]` |
| Cargo features | `[features]` switch optional dependencies only; `[lib.X]` profiles; `[build] dce = true` | one bundle (D13) |
| criterion, `#[test]`, doc tests | `cyrius bench` (`.bcyr`), `cyrius test` (`.tcyr`), `cyrius fuzz` (`.fcyr`), `cyrius doctest`. Asserts are integer-only, so f64 checks go through `tests/ulp.cyr` | twins for all |

**Language traps to design around**, from the guide and vidya's field notes. Each has bitten a sibling:
1. **Left-operand typing.** `0 - x`, `2 * x` and `1 / x` are integer operations on the bits; write `0.0 - x`, `-x`,
   `2.0 * x`.
2. **Untyped float holders** do integer arithmetic and comparison on the bits until copied into a `: f64` local: a
   builtin's result, a `Result` payload, `vec_get`, a derived accessor, an `F64_*` global.
3. **A builtin's result compares as an integer** under `<` and `==`; bind it first or use `f64_lt` and its siblings.
4. **An integer constant into an f64 slot keeps its bits**: `f(3)` passes 5e-324 (it warns). Write `3.0`, or
   `f64_from(n)` for a runtime count.
5. **`return res;` on an error path** returns the payload alone, which reads as success. Bind both halves
   (`var t, v = f();`) and return `Err(v)`.
6. **A `var buf[N]` in a function lives in its frame** (per call and per thread since Cyrius 6.3.15) and is not
   zeroed. Past the frame budget (about 120 KB) it becomes static storage shared by every call and thread, with a
   compiler warning. Scratch whose size depends on the input comes from the work-table pool (D7). *Corrected at M1
   part 3b: this item said every such array was static, which was true only before 6.3.15.*
7. **One global namespace.** The last duplicate wins, with only a warning, and that reaches the stdlib's own callers.
   Function names ending `_str`, `_int` or `_cstr` are reserved: calls get rewritten to them.
8. **Precedence is not C's**: `& | ^` share a tier with `+ -`, and `>>` is a logical shift (`>>>` arithmetic).
   It matters in the vendored bit tests.

---

## 2. What the port has to handle

1. **Rust's f64 semantics are load-bearing.**
   - `clamp` propagates NaN (24 sites), while `max` and `min` ignore a NaN operand (10 sites).
   - `math::clamp01` maps NaN to 0 on purpose.
   - `sum` folds from **−0.0** (checked on rustc 1.100.0), so a sum of nothing or of −0.0 is −0.0.
   - `usize as f64` rounds unsigned to nearest; `saturating_add` saturates at `usize::MAX`.
   - Each needs a `_bdh_` helper with Rust's exact behavior and golden rows over NaN, ±∞ and ±0.
2. **Branch points that depend on float results.** Each needs golden rows at, one ulp below, and one ulp above:
   - `sequential_update`'s switch from odds to log-odds (`ratio.is_normal() && odds.is_normal()`);
   - `base_level_activation`'s fallback to log-sum-exp (`sum.is_finite() && sum >= MIN_POSITIVE`);
   - `log_likelihood_ratio` and `weber_fechner`'s normal-ratio tests;
   - the AS241 probit's splits at |q| = 0.425 and r = 5;
   - `smoothing_alpha_to_stability` at 0 and 1; the TK92 γ floor at 0.28; the `expected_utility` sum at 1 + 1e-9;
   - the half-open age ranges of `PiagetStage` and `EriksonStage`;
   - `EffectSize` at |r| = 0.1, 0.3 and 0.5;
   - `classify_emotion`'s boundaries between canonical emotions, and the thresholds of `classify_flow_channel`,
     `predict_motivation` and `kelley_attribution`;
   - psychometrics' scale-aware zero-variance test (`var ≤ (4·ε·max|x|)²`).
3. **Check order is part of the spec.** Which variant a call returns, and which check fires first when several
   fail, is class A. The validators run in 1.1.0's order: `validate_finite` before the sign test, and inputs before
   results (`finite_result`).
4. **f32 in two places.** `score_dimension` reverse-keys in f32 (`(max_score + 1.0 − score) as f64`), and the
   psychometrics inputs, `ItemResponse` and `WorkingMemory::central_executive_load` are f32. serde_json prints an
   f32 with f32's shortest digits (`0.1`, not `0.10000000149011612`), so the JSON writer needs an f32 form (probe P6).
5. **Shapes Cyrius can't return directly**: seven struct results, four tuple results, three `Option`s, one `Vec` and
   one struct that owns a `Vec` (D7, §8.3).
6. **A stable sort.** `attention_bottleneck` sorts `(index, salience)` by descending salience with Rust's stable
   `sort_by`, so ties (−0.0 and +0.0 among them) keep index order. NaN is refused before the sort.
7. **Reference tests that pin exact bits.** Some 1.1.0 tests compare exact f64s that were computed with glibc's
   `log` and `sqrt`; the AS241 values cross-checked against CPython's `NormalDist.inv_cdf` are an example. Under
   correctly rounded primitives such a value can move by an ulp. Each one is re-derived from the Python model (and
   checked against its published source within that source's precision), never copied blindly.
8. **Consumers' call shapes.** bhava names 16 bodh items (`Affect`, `classify_emotion`, `appraise`,
   `mood_congruent_bias`, `yerkes_dodson`, `kelley_attribution`, `cronbachs_alpha`, `base_level_activation`,
   `retrieval_probability`, `cognitive_load` and their types). Its call patterns get dedicated golden rows, so
   bhava's eventual port meets known values. *Done:* the emotion and social calls at M5 (`bhava: <call>` rows), the
   memory, cognition and psychometrics calls at 2.0.2 (`base_level_activation`, `retrieval_probability`,
   `cognitive_load`, `trait_reliability` → `cronbachs_alpha`), each required by `validate.py`. bhava 3.0, the port, pins
   bodh 2.0.x.

---

## 3. The oracle: Python and MPFR, no Rust

The oracle is what makes the port verifiable. It is also where the user's two rules meet: Rust 1.1.0 defines
*what* each function computes, and the oracle defines the *right answer*.

### 3.1 What a golden value is

For each row, `scripts/golden/` evaluates the function from a **Python transcription of `rust-old/src`**, statement
for statement, in binary64:
- `+ − × ÷` are Python float operations: binary64, round to nearest even, the same as Cyrius.
- `sqrt` is `math.sqrt`, correctly rounded under IEEE 754.
- exp, ln, log1p, log2, pow, tanh and atan2 come from **MPFR** through `ctypes` (`libmpfr.so.6`): 53-bit precision,
  `MPFR_RNDN`, with `mpfr_subnormalize` and the binary64 exponent range, so subnormal results round as hardware does.
- f32 operations are the binary64 operation rounded to binary32 (`struct.pack('f', …)`). This is exact for
  `+ − × ÷ √`, because 53 ≥ 2·24 + 2 rules out double-rounding error.
- Rust's f64 semantics (§2 item 1) are modeled explicitly.

The result is the value a correct implementation of 1.1.0's algorithm gives, and the port must reach it.

### 3.2 Two readings, checked against each other and against published values

With no Rust run, a misreading of the Rust source shared by the model and the port would pass. Three guards stand
against it:
1. **Two independent Python models.** `gen.py`'s emitters (`emit/m_<module>.py`) write the rows. `validate.py`
   re-derives every row from its own reading of the source, written separately (kimiya's batch loop: a different
   agent from the one porting). `mpfr_ref.py` holds the MPFR binding and a third check of every class-C row.
2. **The 1.1.0 unit tests**, all 390 carried into the `.tcyr` suites with their published reference values (§3.4).
3. **Class R references** (§3.4), checked against sources that never saw bodh's code.

### 3.3 Tooling (`scripts/golden/`, from pramana's)

| File | Role |
|---|---|
| `gen.py` | Writes `tests/golden/<module>.tsv` and the generated Cyrius sources (`src/constants.cyr`, `tests/constants_rows.cyr`, from the science milestones `src/<module>_data.cyr`). `--only`, `--check`, `--digests`, `--write-digests` |
| `rustsrc.py` | The first reading of `rust-old/src`: library code without tests or comments, every `const`, every std constant named |
| `emit/m_<module>.py` | One per module: its input grid and its outputs from the model |
| `emit/semantics.py`, `emit/tsv.py`, `emit/grids.py` | The first model of Rust's f64 semantics, the TSV format-1 codec, and the edge sets and seeded grids |
| `validate.py` | The second reading and model of every row, written apart with other methods (a brace-tracking token scanner, exact rational arithmetic); refuses a correction overlay |
| `mpfr_ref.py` | The MPFR binding (`ctypes`), its self-checks, and the class-C cross-check |
| `cr_verify.py` | The vendored primitives against MPFR: ≥ 1M arguments per function, per target (rasayan's) |
| `digests.txt` | One sha256 per corpus file (D12) |
| `../surface_parity.py`, `../rust_test_ledger.py`, `../upstream_ledger.py` | Every Rust `pub fn` has a counterpart; every Rust test is carried or folded into rows; every stand-in has a ledger row |

**Rules** (pramana's, adapted):
- **`rust-old/` is read, never built or edited.** A model is transcribed from its text, in its operation order.
- **Deterministic output.** Two runs give byte-identical files. Grids use only `+ − × ÷`, `sqrt`, `floor`, decimal
  parsing, bit construction and a seeded xorshift64*; never a transcendental, a timestamp or a hash order.
- **Provenance in every header:** `bodh 1.1.0 (rust-old/src), models in Python, MPFR <version>`.
- **No dependency beyond Python 3's standard library and libmpfr**: no pip packages, no mpmath, no numpy. Both are
  already on every build host and CI runner.
- **TSV format 1**, shared with every sibling harness: `fn  class  inputs  outputs  note`, an f64 as `f:<16 hex>`,
  an integer as `i:`, an error as `E:<Variant>`. An f32 travels as the f64 it widens to, exactly (`f:`), as rasayan's
  sharira rows did, so the format needs no new token (decided at M0 step 5).

### 3.4 Reference values (class R)

Each bound is written down before the first comparison, and the reference's own uncertainty must be at most a tenth of
the bound (tanmatra's rule). These are the 1.1.0 tests' sources, carried and widened:

| Reference | Functions |
|---|---|
| Tversky & Kahneman (1992): the weighting table and v(±100) | `probability_weighting`, `prospect_theory_value` |
| Lord (1980): 3PL information and its maximum | `irt::*` |
| Stevens (1975): the exponent table | `StevensExponent::value`, `stevens_power_law` |
| Exact rationals (`fractions.Fraction`): Cronbach's α = 38/41, split-half, Bayes cases (1/6), Rescorla-Wagner's closed form | `psychometrics`, `bayesian`, `learning` |
| MPFR at 256 bits: the true value of each composite function | every function with a transcendental (probe P7; D4) |
| CPython's `statistics.NormalDist.inv_cdf` (the same AS241) | `d_prime`, `criterion_c`, within CPython's own libm error |

---

## 4. Scope

### 4.1 Everything, by milestone

| Milestone | Rust module | Code lines | Public fns | Unit tests | Math | Cyrius module(s) |
|---|---|---|---|---|---|---|
| M0 | *(correctly rounded primitives, P5)* | — | — | — | — | `src/crmath.cyr`, `src/crmath_data.cyr` (vendored by `scripts/vendor_crmath.py`) ✅ |
| M1 | *(the Rust f64 surface)* | — | — | — | — | `src/mathx.cyr` (the `_bdh_*` helpers, from `tests/parity_math.cyr`) |
| M1 | *(JSON, work tables)* | — | — | — | — | `src/fmtf.cyr` (vendored), `src/json.cyr`, `src/pool.cyr` |
| M1 | `error.rs` | 68 | — | 8 | — | `src/error.cyr`, `src/validate.cyr` |
| M1 | `math.rs` | 66 | (private) | 4 | all | folded into `src/mathx.cyr` |
| M1 | `lib.rs` + the 5 public consts | 22 | (consts) | — | — | `src/constants.cyr` (generated) |
| M2 | `psychophysics.rs` | 106 | 10 | 24 | ln, log2, powf | `src/psychophysics_data.cyr` (generated), `src/psychophysics.cyr` ✅ |
| M2 | `learning.rs` | 76 | 6 | 18 | exp, powf, powi | `src/learning_data.cyr` (generated), `src/learning.cyr` ✅ |
| M2 | `decision.rs` | 95 | 6 | 24 | powf | `src/decision.cyr` ✅ |
| M2 | `irt.rs` | 107 | 9 | 23 | exp, sqrt | `src/irt.cyr` ✅ |
| M2 | `bridge.rs` | 128 | 11 (D3) | 20 | exp, ln_1p, sqrt, tanh | `src/bridge_data.cyr` (generated), `src/bridge.cyr` ✅ |
| M3 | `cognition.rs` | 129 | 8 | 27 | exp | `src/cognition_data.cyr` (generated), `src/cognition.cyr` ✅ |
| M3 | `memory.rs` | 175 | 10 | 33 | exp, ln, powf | `src/memory_data.cyr` (generated), `src/memory.cyr` ✅ |
| M3 | `attention.rs` | 138 | 7 | 26 | exp, powi(·, 2) | `src/attention.cyr` |
| M4 | `bayesian.rs` | 193 | 8 | 29 | exp, ln | `src/bayesian.cyr` |
| M4 | `perception.rs` | 156 | 4 | 13 | ln, sqrt (AS241) | `src/perception_data.cyr` (generated), `src/perception.cyr` |
| M4 | `psychometrics.rs` | 243 | 7 | 25 | sqrt, powi(·, 2), f32 | `src/psychometrics.cyr` |
| M5 | `emotion.rs` | 194 | 12 | 30 | atan2, sqrt | `src/emotion_data.cyr` (generated), `src/emotion.cyr` |
| M5 | `stress.rs` | 121 | 6 | 24 | exp, powi(·, 2) | `src/stress.cyr` |
| M5 | `motivation.rs` | 148 | 9 | 28 | — | `src/motivation.cyr` |
| M5 | `social.rs` | 140 | 6 | 23 | exp, powf | `src/social.cyr` |
| M5 | `development.rs` | 89 | 4 | 11 | — | `src/development_data.cyr` (generated), `src/development.cyr` |

**Totals:** 123 of 124 public functions and methods (D3), 390 unit tests, 31 integration tests, 1 doc test, 48
benchmarks, 1 example. Every float literal table (the AS241 coefficients, the enum-to-value maps: Stevens exponents,
regulation effectiveness, canonical affects, age ranges, coping peaks) is generated from `rust-old/src`'s text into
a `*_data.cyr` file and never retyped. Each module's JSON codecs land in that module's milestone.

### 4.2 Not carried

Rust mechanics only: `#[cold]`, `#[non_exhaustive]` (append-only enums instead), `Clone`/`Copy` (struct copies),
`PartialEq` (the tests compare fields), the `std`/`libm` dispatch, and the Cargo features. `#[inline]` is not carried
site by site: `#inline` goes where a bench shows it pays (§1.2). Also
`correlation_to_determination` (D3) and `Debug` (D11). Nothing else observable is dropped.

### 4.3 API changes in the Cyrius version (seed for ADR 0002)

| # | Rust 1.1.0 | Cyrius 2.0.0 | Compared as |
|---|---|---|---|
| 1 | `Result<T, BodhError(String)>` | value-form `Result` with a `BDH_ERR_*` code; no message (D6) | A on the variant |
| 2 | struct and tuple returns | caller's `out`, elements in order, plus a code (D7) | A on the code, then each field by its class |
| 3 | `Option<usize>`, `Option<PiagetStage>`, `Option<EriksonStage>` | one word, −1 for `None` | A |
| 4 | `Result<Vec<usize>>` | `(out, cap)` and a count; `BDH_ERR_BUFFER_TOO_SMALL` | A per element |
| 5 | `&[Vec<f32>]` items, ragged lengths refused | flat k × n f32 matrix; ragged input is unrepresentable (D8) | A/B on the result; the ragged rows are unit tests of the shape |
| 6 | `ChunkHistory { Vec<f64> }` | a borrowed `(ages, n)` view; its JSON reader fills a caller buffer | per element |
| 7 | `usize` / `u32` parameters | i64 words. A negative count, or one at or past 2⁶³, is refused with `BDH_ERR_INVALID_PARAMETER` before any work; a `u32` parameter outside [0, 2³²) likewise ([pramana ADR 007](../../../pramana/docs/decisions/007-port-api-divergences.md) row 18) | A on the code |
| 8 | `BodhError` JSON with a message | the code only; written as `{"Variant":""}` | A on the variant and the text |
| 9 | bits depend on the host glibc (or libm) | correctly rounded, identical on every target | 0 ulp, three targets |
| 10 | `spaced_repetition_interval`'s `powi` | correctly rounded `pow` (D5) | C |
| 11 | `correlation_to_determination` | removed (D3) | — |
| 12 | Cargo features `std`, `full`, `logging`, `hisab`, `pramana` | one bundle (D13) | — |

New rows are appended, never renumbered.

---

## 5. M0: freeze, scaffold, oracle, probes

0. **Freeze the spec.** *Maintainer: git only.*
   - ✅ The 1.1.0 work is committed (`522b448`) and tagged `1.1.0`. Confirm the crates.io upload, so bhava keeps
     building from it.
   - Run `./scripts/bench-history.sh` on the tag. `bench-history.csv`'s last run is labelled `a3192c6-dirty`
     (the same code before it was committed), so this gives a clean `522b448` row. That row is the Rust column of
     `docs/benchmarks-rust-v-cyrius.md`, and the last time anything Rust runs.
   - Check crates.io reverse dependencies and record them in the header table.
1. **Scaffold.**
   - `cyrius port --dry-run .`, then `cyrius port .`. It moves `Cargo.toml`, `src/`, `tests/`, `benches/`,
     `examples/`, `Makefile`, `deny.toml`, `codecov.yml`, `rust-toolchain.toml` and `target/` into `rust-old/`, and
     translates nothing.
   - By hand, move into `rust-old/`: `scripts/bench-history.sh`, `bench-history.csv`,
     `docs/architecture/overview.md`, and the Rust workflows. Add `rust-old/LINES_OF_SOURCE.txt`.
2. **Repair what the scaffold overwrites.** `cyrius port` clobbers `CLAUDE.md`, the roadmap and `state.md`, writes
   `version = "0.1.0"` instead of reading `VERSION`, and leaves `bench` out of `[test] stdlib` (open issue
   2026-11-08).
   - Restore `CLAUDE.md`, merging the Rust process with the Cyrius translations of its rules (§8.5), as the siblings'
     did. Also restore the roadmap, `CHANGELOG.md`, the workflows and `.gitignore`.
   - Set `VERSION` back to 1.1.0 until M6.
   - ADR 0001 (the port: frozen spec, accuracy as reference, no Rust in the tooling, D1–D13) is already accepted. Write 0002 (API
     divergences, §4.3), 0003 (correct rounding, D4–D5) and 0004 (JSON, D10).
3. **`cyrius.cyml`**: `version = "${file:VERSION}"`, `cyrius = "6.7.18"`; `[deps] stdlib` (every module the code
   calls, at least `syscalls`, `string`, `alloc`, `str`, `fmt`, `vec`, `math`, `result`, `atomic`, `bayan`);
   `[lib] modules` in dependency order (no `src/` file includes another); `[build] dce = true`;
   `[test] stdlib = ["assert", "bench"]`.
4. **Math check** (Python model against a Cyrius probe): Rust's `min`, `max`, `clamp` and `clamp01` NaN semantics,
   `is_finite`, `is_nan`, `is_normal`, the −0.0 `sum` seed, `usize as f64` past 2⁵³, `saturating_add`, f32 rounding
   and widening, and signed zeros.
5. **The oracle** (§3): `scripts/golden/` from pramana's, cut to bodh. In M0 it covers the constants and a math
   sweep, every primitive over bodh's argument ranges and the special values, and `validate.py`'s readers of
   `rust-old/src`. ✅ Done in part 2: `constants.tsv` 60 rows, `math.tsv` 21,303.
6. **Constants and tables**: `src/constants.cyr`, generated, covering every `const` item of the library code (the 5
   public TK92 consts, each under its Rust doc comment, the 48 AS241 coefficients, the 7 std constants), which two
   independent readings of the source agree on. The generated `tests/constants_rows.cyr` lets the harness read each
   value back through the compiler, which replaces pramana's `probe_tables.py`. The literal tables inside `match` arms
   (Stevens exponents, regulation effectiveness, canonical affects, age ranges, coping peaks) are generated into each
   module's `*_data.cyr` at its milestone. ✅ Done in part 2: 60 of 60 bit-identical.
7. **The parity harness**: `tests/parity.tcyr`, `tests/parity_core.cyr` and `tests/ulp.cyr`, from rasayan's (its
   zero-sign rule; its corrected-oracle path kept but inert, since bodh writes no correction file). Each row is ok,
   FAILED, measured, accepted or pending; the exit code is the number of failing modules. Step 4's math check runs as
   its `math` module, with the stdlib's counterparts as shadow lines. ✅ Done in part 2: 5,825 ok, 0 failed, 15,538
   class-C rows measured (`port-parity.md` §0, §2a).
8. **Baselines on three targets** and `scripts/gates.sh` (rasayan's). Check each target's summary line, because wine
   truncates output under load and still exits 0.
9. **Probes** (`scripts/probes/`, written up in `docs/development/port-parity.md`):

   | Probe | Question | Pass |
   |---|---|---|
   | P1 | Shapes: struct and tuple out-pointers, the one-word `Option`, `(out, cap)` buffers; is the small-struct `Result` miscompile still there; method names on structs and enums from a bundle | every shape round-trips on three targets; the §8.4 naming rule confirmed |
   | P2 | f32: `max + 1 − score` and widening, f32 struct fields at 4 bytes | 10⁶ seeded triples bit-identical to the Python binary32 model, three targets |
   | P3 | A stable sort of `(index, f64)` pairs in a pool table, with no heap per call | order identical to the stable model on 10⁵ seeded arrays with ties and ±0 |
   | P4 | The Rust f64 surface helpers (step 4's checks as code) | identical on every special value, three targets |
   | P5 | The correctly rounded set assembled from three sources (§8.1) into one `_bdh_` file, with no duplicate helpers | `cr_verify.py`: ≥ 1M MPFR arguments per function, 0 mismatches, three targets |
   | P6 | JSON: serde_json's text for bodh's field kinds (f64, **f32**, usize, u32, enums as names); `fmtf.cyr`'s f32 shortest form | byte-identical to the Python serde_json model; if fmtf has no f32 form, add one and file it upstream |
   | P7 | Accuracy baseline (class R): each composite function against MPFR at 256 bits | a table of max ulp per function in `port-parity.md`; feeds D4 |
   | P8 | Dead-code elimination: a consumer that calls one function | it carries only that function's closure on x86_64 ELF; `dist/bodh.cyr` compiles standalone |

10. **File gaps upstream** that the probes find (§10), drafted in `docs/development/issues/` for the maintainer.

**M0 gate:** `cyrius build` and `cyrius bench` run; the harness runs on 0 modules with no warnings; `lint`,
`fmt --check` and `audit` are clean; `gen.py --digests` reproduces on a second host.

---

## 6. Parity policy

| Class | Tolerance | bodh examples |
|---|---|---|
| **A, exact** | bit-identical; equal integers, codes, bytes | error variants and check order; classifiers (`classify_emotion`, `kelley_attribution`, `classify_flow_channel`, `predict_motivation`, `EffectSize`, `from_age`); `total_capacity`; `attention_bottleneck` indices; `satisfice`; constants and tables; JSON text; the f64 surface helpers |
| **B, arithmetic** | **0 ulp** (`+ − × ÷ √`, f32 operations, in 1.1.0's order). *Narrowed at M2 part 2 from "≤ 2 ulp, expected 0", the siblings' rule for Rust's own bits: a regrouped `rescorla_wagner` moved 156 rows by 1–2 ulp and passed under it (`port-parity.md` §5b)* | Fitts and Hick bodies before the log, Rescorla-Wagner, expected utility, anchoring, Cronbach's α and split-half, T-scores, profile distance and similarity, posner and visual search, cognitive load, `powi(x, 2)` |
| **C, transcendental** | **0 ulp** against the accurate value | every function that calls exp, ln, log1p, log2, pow, tanh or atan2: prospect theory, probability weighting, Ebbinghaus, power law of practice, IRT, ACT-R activation and latency, Bayes in log-odds, d′ and c, Weber-Fechner, Stevens, the logistic bridges, Asch, social impact, stress and burnout curves, `Affect::angle` |
| **R, reference** | the bound written before the comparison | §3.4 |

There is no class D (no iteration stops on a tolerance), no class T (no state is stepped) and no class S (no random
stream).

- **A zero carries the spec's sign** in every class: `sum` starts at −0.0, and explicit accumulators at +0.0, as
  written in 1.1.0.
- **Never widen a class to make a row pass** (§0.1).
- **Test branch points on both sides** (§2 item 2), and every validator's NaN, ±∞, ±0 and negative edge.

---

## 7. Milestones

Every milestone ends with the same gate:
- `cyrius build`; `cyrius test` and `test --bounds` with no warnings;
- the full corpus on ELF, PE and aarch64 through `scripts/gates.sh`;
- `cyrius bench` against the Rust column;
- `vet`, `lint`, `fmt --check`, `doc --check`, `audit`; `coverage --exec` ≥ 80 %;
- `fuzz --poison --bounds` on every JSON reader;
- `distlib --all` and `--check`; `deps --locked`;
- surface parity and the Rust-test ledger for the milestone's modules;
- the range-edge sweep and the JSON codecs;
- `CHANGELOG.md` and `docs/development/state.md`.

| Milestone | Modules | Key work | Golden grid (minimum) |
|---|---|---|---|
| **M1 Foundation** | error, validate, mathx (+ data), constants, fmtf, json, pool | `BDH_ERR_*`; the validators in 1.1.0's check order; the vendored correctly rounded set (P5); the Rust f64 surface (P4); JSON scalar writers and readers (P6); the work-table pool | every validator over NaN, ±∞, ±0, negatives and the boundaries; the math sweep; the JSON text of every scalar kind |
| **M2 Closed forms** | psychophysics, learning, decision, irt, bridge | Fitts (both forms), Hick, Weber-Fechner's log-difference fallback, Stevens; Ebbinghaus, spacing (D5), power law, Rescorla-Wagner; TK92 and the γ floor; 1PL–3PL and information; the bridges' NaN and ∞ handling | 14 edges per argument plus 300 seeded calls per function; the Rust tests' cases; each branch point ±1 ulp |
| **M3 Cognition and memory** | cognition, memory, attention | `WorkingMemory` (usize and f32 fields, saturating capacity); `attention_bottleneck` (P3); n-back, complex span, updating cost; ACT-R base level with the log-sum-exp fallback, spreading activation, retrieval, partial matching, encoding effects; Posner, IOR, visual search, blink | ages and decays that over- and underflow the direct sum; capacity at 0, n and past n; ties and ±0 in salience |
| **M4 Inference and measurement** | bayesian, perception, psychometrics | the odds loop and its log-odds fallback; Edwards conservatism; AS241 (its 48 coefficients generated); the f32 item matrix (D8); the scale-aware zero-variance test | long evidence chains that cross the normal range and come back; probit at the splits and near 0 and 1; small-unit and constant data; reverse-key indices at the edge |
| **M5 Affect, motivation, social** | emotion, stress, motivation, social, development | `Affect` and its struct-returning methods (D7); appraisal and regulation; Yerkes-Dodson; the coping crossover at 0.5; SDT, expectancy-value, flow; Asch, social impact, Kelley, comparison; the stage tables; **bhava's call shapes** | every classifier over a dense angle or threshold grid; every enum variant's table value; bhava's calls as dedicated rows |
| **M6 Release 2.0.0** | all | the Rust-test ledger complete; the surface-parity diff; `docs/benchmarks-rust-v-cyrius.md`; `docs/examples/basic.cyr` with its gated `.expected`; `docs/guides/migration-2.0.md` (§4.3, the names, the shapes); README and getting-started; the Rust CI job removed and the Cyrius CI (three targets, `gen.py` and `validate.py` before `cyrius test`) in place; `VERSION` 2.0.0 | the full corpus green on three targets |

Order: M1 → M6. Each milestone splits into verified parts of one module each, as in the siblings: the port and the
independent model written side by side, compared, gated, then a summary and a request to commit.

---

## 8. Rust → Cyrius mapping

### 8.1 Math functions

As 2.0 mapped them. Since 2.1.0 the `_bdh_cr_*` names here are ganita's `ganita_f64_<f>_cr` (bodh's own `_bdh_cr_rsqrt`
apart), and `_bdh_clamp`, `_bdh_max`, `_bdh_min` and `_bdh_u64_to_f64` the stdlib's `f64_clamp`, `f64_max`, `f64_min` and
`f64_from_u64` (ADR 0003's 2.1.0 amendment).

| Rust (via `math.rs`) | Sites | Cyrius | Source of the code | Class |
|---|---|---|---|---|
| `exp` | 14 | `_bdh_cr_exp` | kimiya's two-phase set, as in pramana `src/crmath.cyr` | C |
| `ln` | 12 | `_bdh_cr_ln` | same | C |
| `powf` | 11 | `_bdh_cr_pow` | same | C |
| `atan2` | 1 (`Affect::angle`) | `_bdh_cr_atan2` | same (ushma and pramana carry it) | C |
| `ln_1p` | 1 (`smoothing_alpha_to_stability`) | `_bdh_cr_log1p` | pramana `src/crmath_ext.cyr` | C |
| `log2` | 3 (Fitts, Hick) | `_bdh_cr_log2` | pramana `src/crmath_ext.cyr` | C |
| `tanh` | 1 (`z_score_to_valence`) | `_bdh_cr_tanh` | ushma `src/mathx.cyr` | C |
| `sqrt` | 10 | builtin `f64_sqrt` (correctly rounded, so its rows are class A) | — | A |
| `powi(x, 2)` | 4 | `x * x` | — | B |
| `powi(ease, n)` | 1 | `_bdh_cr_pow(ease, n)` (D5) | — | C |
| `clamp`, `max`, `min`, `clamp01` | 24, 7, 3, 2 | `_bdh_clamp`, `_bdh_max`, `_bdh_min`, `_bdh_clamp01`, with Rust's NaN semantics | pramana `src/mathx.cyr` | A |
| `is_finite`, `is_nan`, `is_normal` | 17, 5, 4 | bit tests | pramana `src/mathx.cyr` (`is_normal` new) | A |
| `abs` | 6 | builtin `f64_abs` | — | A |
| `sum` | 4 | `_bdh_sum`, from −0.0 | pramana's bridge | B |
| `as f64` from `usize`/`u32` | 31 | `_bdh_u64_to_f64` (unsigned, to nearest) | pramana `src/mathx.cyr` | A |
| `f64::EPSILON`, `MIN_POSITIVE`, `MAX`, `INFINITY`, `NEG_INFINITY`, `NAN`, `SQRT_2` | 12 | generated `_BDH_F64_*` consts | — | A |

The correctly rounded functions come from three sibling files with different prefixes and overlapping helpers
(`two_sum`, `td_add`, the exp and log cores).
- ✅ **Done at M0 part 3 (P5, ADR 0003 amended):** `scripts/vendor_crmath.py` assembles them from the three siblings'
  git tags into the generated `src/crmath.cyr` and `src/crmath_data.cyr`.
  - It renames every prefix to `_bdh_` and keeps one copy of each shared helper, asserting the copies are kimiya's.
  - The result is 65 functions and 47 tables, and the class-C corpus rows run on them at 0 ulp.
  - `scripts/golden/cr_verify.py` checks 7,748,227 arguments per target, with 0 mismatches on three targets.
- The Rust-semantics helpers stay hand-written, in `src/mathx.cyr` (M1).
- bodh joins ganita's correctly-rounded-tier issue as a consumer, asking for tanh, log1p and log2 with the rest
  (§10).

### 8.2 Libraries

| Rust | Cyrius |
|---|---|
| `serde` (derive) + `serde_json` (tests) | hand codecs: readers on bayan's value tree, writers on `str_builder` with the vendored `fmtf.cyr` (D10) |
| `thiserror` | `BDH_ERR_*`, `bdh_err_name`, `bdh_err_message` (D6) |
| `libm` | the correctly rounded set (§8.1) |
| `criterion` | `cyrius bench` (`*.bcyr`), one twin per Rust bench |

### 8.3 Types, shapes and memory

| Rust | Cyrius |
|---|---|
| plain structs with pub fields (`Affect`, `BigFiveProfile`, `ItemParameters`, …) | `Bdh*` structs, same field order and widths (f64 8 bytes, f32 4, usize and u32 as i64 words); JSON codecs per type |
| `impl Default for WorkingMemory / DualProcess` | `BdhWorkingMemory_default(out)`, `BdhDualProcess_default(out)`, values generated |
| `Affect::new`, `blend`, `canonical_affect`, `appraise`, `regulate`, `SignalDetection::new`, `fundamental_attribution_error` | fill `out`, return a code; `out` written last, so it may alias an input. (An infallible 16-byte result could return by value; P1 decides whether that is worth a second convention) |
| tuples: `typical_age_range` (×2), `correlation_effect_size`, `loglog_regression_to_learning_rate` | `out` with the elements in order (an `EffectSize` as its integer) |
| `Option<usize>` (`satisfice`), `Option<Self>` (`from_age` ×2) | one word, −1 for `None` |
| `Result<Vec<usize>>` (`attention_bottleneck`) | `(out, cap)`, returns the count; `BUFFER_TOO_SMALL` when `cap < min(capacity, n)` |
| `&[f64]`; `&[usize]` | `(ptr, n)` of f64; `(ptr, n)` of i64 words |
| `&[(f64, f64)]` (`sequential_update`, `cognitive_load`, `expected_utility`, `test_information_2pl`, `spreading_activation`, `partial_matching`) | `(ptr, n)` of n 16-byte records |
| `&[Vec<f32>]` (`cronbachs_alpha`, `split_half_reliability`), `&[f32]` | flat row-major f32 `(ptr, k, n)`; `(ptr, n)` of f32 (D8) |
| `ChunkHistory { presentation_ages: Vec<f64> }` | `BdhChunkHistory { ages, n }`, a borrowed view |
| internal `Vec` scratch (psychometrics totals and halves, the bottleneck's pairs) | work tables from `src/pool.cyr` (kimiya ADR 0007); `OUT_OF_MEMORY` if one can't be had. Never a `var buf[N]`, whose size is fixed |
| `#[non_exhaustive]` enums, derived `Ord` | integer enums with `BDH_` members, append-only; `Ord` is the integer order, the declaration order |
| struct methods (`intensity`, `probability`, `satisfaction`, `net_value`, …) | `impl Bdh<Type>` methods, mangled `Bdh<Type>_<method>` (§8.4) |
| enum methods (`value`, `effectiveness`, `encoding_strength`, `typical_age_range`, …) | free functions `bdh_<enum>_<method>(v)` |
| `#[must_use]` | `#must_use` (and `#pure` where true) |

Every function that takes a pointer checks it for null (and for `n < 0`) before any work, returning
`BDH_ERR_INVALID_PARAMETER`. kimiya's 2.0.1 review found null-buffer and aliasing checks missing, so they are
designed in at M1.

### 8.4 Names

- A free function `foo` in any module becomes `bdh_foo`. Its module prefix is dropped, since no two modules share a
  free-function name.
- A struct's methods and associated functions live in `impl Bdh<Type>`, which Cyrius mangles to
  `Bdh<Type>_<method>`, as pramana's `PmnNormal_new`: `BdhAffect_new(out, valence, arousal)`,
  `BdhAffect_blend(self, other, t, out)`, `BdhItemParameters_probability(self, ability)`.
- An enum is an integer, so its methods are free functions `bdh_<enum_snake>_<method>(v)`:
  `bdh_piaget_stage_from_age`, `bdh_stevens_exponent_value`.
- That settles the clashes Rust's namespaces hid. memory's free `encoding_strength` becomes `bdh_encoding_strength`,
  and `ProcessingLevel::encoding_strength` becomes `bdh_processing_level_encoding_strength`. `from_age` and
  `typical_age_range` split the same way across the two stage enums.
- Enum members are `BDH_<ENUM>_<VARIANT>`: `BDH_BASIC_EMOTION_JOY`, `BDH_EFFECT_SIZE_LARGE`.
- Private helpers are `_bdh_<module>_<name>`; private constants are `_BDH_<MODULE>_<NAME>`.
- No name ends in `_str`, `_int` or `_cstr` (reserved suffixes, §1.2 trap 7).
- P1 confirms the scheme from a consumer of `dist/bodh.cyr`, and ADR 0002 records it.

### 8.5 CLAUDE.md after the port

The Key Principles carry over in their Cyrius form, as in the siblings' CLAUDE.md files:

| 1.x rule | 2.0 rule |
|---|---|
| `#[non_exhaustive]` on all public enums | `BDH_` enums are append-only; never renumber a member or an error code |
| `#[must_use]` on all pure functions | `#must_use` (and `#pure`) on every function whose result matters |
| `#[inline]` on hot paths | `#inline` on hot helpers, where a bench shows the win (it declines more than 2 parameters, a pointer parameter, or a body with control flow or a `var`) |
| Serialize + Deserialize on every type, with round-trip tests | a JSON codec per type, serde_json's text, with round-trip tests and golden rows |
| zero unwrap/panic in library code | no abort paths: no out-of-bounds `vec_get`, null and length checks first, no per-call heap |
| real formulas with known-good reference values | unchanged, plus the oracle: every value from the Python/MPFR model |
| cleanliness check: fmt, clippy, audit, deny, rustdoc | `cyrius fmt --check`, `lint`, `vet`, `doc --check`, `audit`, `deps --locked`, `distlib --check`, `python3 -I -B scripts/golden/validate.py .` |
| `./scripts/bench-history.sh` | `cyrius bench` with the history script reworked for it |

Unchanged: the maintainer does all git; never use the `gh` CLI; no unnecessary dependencies (the oracle's Python
stays standard-library only).

---

## 9. Performance expectations

The correctly rounded primitives cost 39–138 ns a call in kimiya's measurements, against glibc's 5–20 ns, and the
siblings' benches landed at a median of 4–8× Rust's time. bodh's functions are tiny, often a few ns of arithmetic
around one transcendental, so expect its ratios at the high end, with the arithmetic-only functions (`orienting_effect`,
`regret`, the classifiers) closest to Rust. The numbers are recorded per milestone and never gated. A slow row is
filed with its numbers, and the shared answer is a faster correctly rounded tier upstream (ganita).

---

## 10. Upstream requests and the conversion ledger

File each at M0 step 10 or when found, in the owning repo's `docs/development/issues/`, as an addendum where an issue
is open. Each stand-in carries an `UPSTREAM(Ln)` comment; `scripts/upstream_ledger.py --check` runs in CI.

✅ **2.1.0: every row below is fixed upstream and its stand-in retired.** The live ledger, with the release that fixed
each, is [`issues/README.md`](issues/README.md).

| # | Gap | Owner | Stand-in |
|---|---|---|---|
| L1 | correctly rounded tier (exp, ln, pow, atan2, log1p, log2, tanh): join the open issue as a consumer | ganita (2026-11-09) | `src/crmath.cyr`, `src/crmath_data.cyr` (vendored) |
| L2 | the Rust f64 surface: NaN-correct `min`/`max`, public `is_nan`, `is_finite`, `is_normal`, `u64` → f64, an unsigned saturating add, typed constants | cyrius stdlib (2026-11-11) | `_bdh_*` helpers, `_BDH_F64_*` |
| L3 | f32 shortest-digit printing for serde-compatible JSON (P6 found `fmtf.cyr` has an f64 form only) | bayan (2026-11-11, the serde printer) | bodh's f32 form (M1) |
| L3b | a direct decimal-to-f32 parse (`f32_from(f64_parse)` rounds twice), and a number node that keeps its source span | cyrius stdlib (2026-11-12); bayan (2026-11-12) | the f32 reader's midpoint step (`src/json.cyr`, pravash's L15; M1 part 3b) |
| L4 | a stable sort on raw arrays | cyrius stdlib (2026-11-11) | P3's merge sort (M3) |
| L5 | a word-moving `memcpy` (it moves a byte per iteration) | cyrius stdlib (2026-11-02) | `_bdh_copy_words` (`src/pool.cyr`, from pramana) |
| L6 | non-aborting `str_builder` writers (`putc`, `add_cstr`, `add_int` end the process when a grow fails) | cyrius stdlib (2026-11-13) | `_bdh_json_w_reserve` before each printer (`src/json.cyr`) |
| L7 | bayan's tree: an integer at or above 2⁶³ refuses the document, `-0` reads as +0, a raw control byte in a string is accepted | bayan (2026-11-09) | the pre-pass `_bdh_json_lift` (`src/json.cyr`, pramana's L11; M1 part 3b) |
| L8 | `vec_push_a` ends the process past `VEC_CAP_MAX` | cyrius stdlib (2026-11-11) | the document-size guard in `_bdh_json_open` (pramana's L13; M1 part 3b) |
| L9 | `_f64_parse_n` cuts an exponent of 7 or more significant digits to its first 6 | cyrius stdlib (2026-11-17) | the pre-pass's exponent rewrite `_bdh_json_big_exp` (pramana's L16; M1 part 3b) |

✅ M0 step 10: all five are addenda to open issues, drafted in [`issues/`](issues/README.md) for the maintainer to
file. M1 part 3b adds L7–L9 and L3b's bayan half, each an addendum to an open issue (pramana's and pravash's), and one
cost without a stand-in: bayan in `[deps]` carries its unicode tables into every binary (bayan's 2026-10-31 issue;
the scaffold binary grows from 31,048 to 403,240 bytes, port-parity.md §4d). ✅ 2.0.1: all twelve addenda filed in
the owning repositories (L5 and L6 included), and `scripts/upstream_ledger.py` written, in the gates and CI.

Open issues the port worked around, all verified open at 6.7.18: the small-struct `Result` payload, `cyrius port`
clobbering docs, `f64_min`/`f64_max` NaN, `#must_use` warning on `?`, an attribute before a `var`, field stores of
struct calls, and `f64_parse` dropping exponent digits.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| A misreading of the Rust source shared by the Python model and the port passes silently, now that Rust is never run | two independent models (§3.2), the 390 Rust tests with their reference values, class R sources |
| The f32 trap (an f32 left operand reads its right operand's low 32 bits) | P2 before any psychometrics code; `cyrius lint` warns since 6.6.11; golden rows on non-integer scores |
| The correctly rounded set merged from three siblings breaks a helper | P5's MPFR sweep on three targets before M1 closes |
| JSON readers differ from serde_json at the edges (duplicate keys, deep nesting, huge integers) | as pramana's ADR 007 rows 16 and 19: refusal rows, accepted by name |
| Benchmark ratios look poor on nanosecond functions | measured, not gated (§9); recorded with both columns |
| bhava stays on Rust bodh 1.x until it ports | 1.1.0 stays on crates.io; a deprecation notice on the 1.x line after 2.0.0; bhava's call shapes are golden rows (M5) |
| A tooling host lacks libmpfr | it ships with every distribution's GCC toolchain; `gen.py` refuses to run without it and says so |

---

## 12. After 2.0.0

- **2.0.x** changes no API: retire `rust-old/`, help consumers move, convert the ledger's stand-ins as upstream
  ships, performance and docs.
- **2.1.x** takes the known model limitations from the 1.x roadmap: the Social Influence Model and a `dissenters`
  input for Asch, a neutral category and dominance for `classify_emotion`, suppression's real effect in `regulate`,
  a chance floor or d′ scoring for n-back, and validated constructors for the public-field classifiers. It also
  takes any class-R miss from probe P7.
- **Later:** the roadmap's candidate additions (full CPT, drift-diffusion, ACT-R fan effect, the SDT and IRT
  extensions, McDonald's ω, the effect-size suite), each on the oracle from day one.

---

## 13. Tracking

| Milestone | Status | Golden rows | Rust tests carried | Benches | Notes |
|---|---|---|---|---|---|
| M0 Freeze, scaffold, oracle, probes | ✅ done 2026-12-02 (parts 1–3: steps 0–10; `scripts/gates.sh` green in 127 s) | constants 60, math 21,303: all 21,363 ok on ELF, `--bounds`, PE and aarch64, class C at 0 ulp on `src/crmath.cyr`; `cr_verify.py` 7,748,227 arguments per target, 0 mismatches | — | Rust column recorded: 48 rows on 1.1.0's sources (`rust-old/bench-history.csv`, `8a18564`) | D1–D13 accepted (ADR 0001); ADRs 0002–0004 written; the run was under load, so the record takes the faster of two runs of the same sources (`state.md`) |
| M1 Foundation | ✅ done 2026-12-02: parts 1 (errors, validators, the f64 surface), 2 (the work-table pool), 3a (JSON writers) and 3b (JSON readers) | error 1,638 and json 17,256 (A; 9,831 documents read); corpus 40,248 ok and 9 accepted (ADR 0002 row 16) on three targets | 12 of 12 | Cyrius-only: the primitives 46–138 ns; JSON writes 0.09–4.4 µs, reads 0.52–4.0 µs | `scripts/rust_test_ledger.py`, `scripts/surface_parity.py` in the gates; the readers fuzzed (`tests/bodh.fcyr`) |
| M2 Closed forms | ✅ done 2026-12-02: parts 1–5 (psychophysics, learning, decision, irt, bridge) | psychophysics 21,679, learning 11,269, decision 8,510, irt 22,759, bridge 7,217 (C, B, A), from two models, the second written by a separate agent per part; corpus 111,233 ok and 458 accepted (ADR 0002 rows 8 and 16) on three targets | 108 of 109 (1 retired, D3) | 18 twins, 2.7–23.1× Rust (`docs/benchmarks-rust-v-cyrius.md`); the validators inlined (rescorla_wagner 47 → 22 ns) | enums, structs, tables and their rows shared (`emit/datafile.py`, `enumrows.py`, `structrows.py`, `model.py`); the first struct (ItemParameters); class B gated at 0 ulp (§6); signed zeros kept in the grids; ADR 0002 rows 17–19; P7 for the closed forms (`scripts/probes/p7_closed_forms.py`, `port-parity.md` §5): 2.1 candidates in the roadmap |
| M3 Cognition and memory | ✅ done 2026-12-02: parts 1–3 (cognition, memory, attention) | cognition 15,022, memory 21,192 and attention 26,075 (C, B, A), model 2 by a separate agent per part; corpus 173,137 ok and 843 accepted (ADR 0002 rows 8 and 16) on three targets | 86 of 86 | 11 twins, 3.1–12.5× Rust | the Defaults generated; usize, f32 and Vec<f64> struct fields; attention_bottleneck's stable sort; ChunkHistory a borrowed view; ADR 0002 rows 20–21; P7's 2.1 candidates in the roadmap (`port-parity.md` §6d) |
| M4 Inference and measurement | ✅ done 2026-12-03: parts 1–3 (bayesian, perception, psychometrics) | bayesian 31,671 (C, B), perception 9,686 (C, A) and psychometrics 11,025 (B, A), model 2 by a separate agent per part, agreeing on every row; corpus 225,492 ok and 870 accepted (ADR 0002 rows 8 and 16) on three targets | 67 of 67 | 8 twins, 2.7–9.2× Rust | the odds loop and its log-odds fallback, chains of up to 1,800 pairs; AS241 with its splits swept from both sides; the f32 item matrix (D8) and the scale-aware zero-variance test at its threshold; per-respondent sums in 1.1.0's order; ADR 0002 row 22; P7: the log-odds route near 0 a 2.1 candidate (`port-parity.md` §7d) |
| M5 Affect, motivation, social | ✅ done 2026-12-03: parts 1–5 (emotion, stress, motivation, social, development) | emotion 21,632, stress 17,033, motivation 10,086, social 6,363 and development 1,638 (C, B, A), model 2 by a separate agent per part, agreeing on every row; corpus 282,146 ok and 968 accepted (ADR 0002 rows 8 and 16) on three targets, 282,137 and 970 once the seeded grids carry full significands (`port-parity.md` §8g) | 116 of 116 | 11 twins, 2.9–15.3× Rust (48 of 48 in all) | struct-literal, free-function and tuple-literal match tables generated; Affect's struct-returning methods through `out`; a null struct read as NaN fields; classify_emotion across its exact Voronoi boundaries; bhava's call shapes as noted rows; full-significand seeded values; P7: `1 − e^(−x)` a 2.1 candidate (`port-parity.md` §8f) |
| M6 Release 2.0.0 | ✅ done 2026-12-03: parts 1–4 (the integration and doc tests, the surface-parity map; the example and its gate; the migration guide, README, getting-started, CONTRIBUTING and SECURITY; the CI on three targets, `VERSION` 2.0.0 and the release changelog) | no new module; development 1,639 with the example's age; the corpus 282,138 ok and 970 accepted on three targets | 421 of 422 (all 31 integration and the 1 doc test; 1 retired, D3) | 48 twins | `docs/development/surface-parity.md`: 328 items in 18 modules (the five `pub const` from part 3), 0 failures; the gate now runs the surface check with `--check` (`port-parity.md` §9a); `docs/examples/basic.cyr`, its output gated against `basic.expected` on three targets (§9b); `docs/guides/migration-2.0.md`, every snippet compiled (§9c); CI: checks, the corpus (gen.py, then validate.py), the suite and the example on four targets, benches (§9d) |
