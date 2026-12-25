<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-11-no-stable-sort.md -->

> **Closed in cyrius 6.7.21; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** cyrius 6.7.21's lib/sort.cyr has
> `sort_stable_words`: a raw array, a comparator with a context, caller scratch. `attention_bottleneck` calls it for a
> list past 32 saliences. The insertion sort for a shorter one stays by choice: it takes no pool claim and is faster
> there. Probe P3 now runs the shipped function on its 100,000 arrays.

## Also needed: bodh (2026-12-02, cyrius 6.7.18)

bodh 1.1.0's `cognition::attention_bottleneck` sorts `(index, salience)` pairs by descending salience with Rust's
stable `sort_by`, and returns the first `capacity` indices. Equal saliences, −0.0 and +0.0 among them, keep their index
order, and which items pass the bottleneck depends on it.

`vec_sort_by` is unstable and works on a `Vec` only. bodh 2.0.0 sorts a list of up to 32 saliences in its frame by a
stable insertion sort, and a longer one by its stand-in, probe P3: a bottom-up merge sort of an index array by an f64
key, in a work-table claim, with no heap per call. The merge sort matches Python's stable sort on 100,000 seeded
arrays (4,730,589 keys, heavy on ties and on both zeros) on x86_64 ELF, PE and aarch64 (bodh
`docs/development/port-parity.md` §3). A stable sort taking a raw array, a comparator and caller scratch would retire
it, and pravash's and pramana's too.
