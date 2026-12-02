<!-- Draft addendum: appended to cyrius/docs/development/issues/2026-11-11-no-stable-sort.md -->

## Also needed: bodh (2026-12-02, cyrius 6.7.18)

bodh 1.1.0's `cognition::attention_bottleneck` sorts `(index, salience)` pairs by descending salience with Rust's
stable `sort_by`, and returns the first `capacity` indices. Equal saliences, −0.0 and +0.0 among them, keep their index
order, and which items pass the bottleneck depends on it.

`vec_sort_by` is unstable and works on a `Vec` only. bodh's stand-in, its M0 probe P3, is a bottom-up merge sort of an
index array by an f64 key, with caller scratch and no heap per call. It matches Python's stable sort on 100,000 seeded
arrays (4,730,589 keys, heavy on ties and on both zeros) on x86_64 ELF, PE and aarch64 (bodh
`docs/development/port-parity.md` §3). A stable sort taking a raw array, a comparator and caller scratch would retire
it, and pravash's and pramana's too.
