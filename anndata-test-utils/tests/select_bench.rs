//! Manual benchmark for sparse `select` (subsetting) throughput.
//!
//! Run with:
//! ```text
//! cargo test --release -p anndata-test-utils --test select_bench -- --ignored --nocapture
//! ```
use anndata::backend::BackendData;
use anndata::data::{SelectInfoElem, Selectable};
use anndata_test_utils::bench::{bench_param, make_csr, time_it};
use num::ToPrimitive;
use sprs::SpIndex;

fn run_case<T>(label: &str, rows: usize, cols: usize, per_row: usize, repeats: u32)
where
    T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive,
{
    let csr = make_csr::<T>(rows, cols, per_row);
    #[expect(clippy::cast_precision_loss, reason = "only for display")]
    let density = 100.0 * csr.nnz() as f64 / (rows as f64 * cols as f64);
    println!(
        "\n=== {label}: {rows}x{cols}, nnz={}, density={density:.2}% ===",
        csr.nnz()
    );

    // Half the rows, every column (fast path: contiguous minor axis).
    let row_half: Vec<usize> = (0..rows / 2).collect();
    let full = SelectInfoElem::full();
    let sel_rows = [SelectInfoElem::Index(row_half.clone()), full.clone()];
    time_it("subset rows (index), all cols", repeats, || {
        csr.try_select(&sel_rows).expect("selection is in bounds")
    });

    // Half the rows, half the columns (the slow HashMap path).
    let col_half: Vec<usize> = (0..cols / 2).collect();
    let sel_both = [
        SelectInfoElem::Index(row_half.clone()),
        SelectInfoElem::Index(col_half.clone()),
    ];
    time_it("subset rows + cols (both index)", repeats, || {
        csr.try_select(&sel_both).expect("selection is in bounds")
    });

    // Strided column selection (monotonic, sparse in the minor axis).
    let col_stride: Vec<usize> = (0..cols).step_by(3).collect();
    let sel_stride = [
        SelectInfoElem::Index(row_half.clone()),
        SelectInfoElem::Index(col_stride),
    ];
    time_it("subset rows + strided cols", repeats, || {
        csr.try_select(&sel_stride).expect("selection is in bounds")
    });

    // Shuffled (non-monotonic) column selection: exercises the sorting path.
    let mut col_shuffled: Vec<usize> = (0..cols / 2).collect();
    col_shuffled.reverse();
    let sel_shuffled = [
        SelectInfoElem::Index(row_half),
        SelectInfoElem::Index(col_shuffled),
    ];
    time_it(
        "subset rows + reversed cols (non-monotonic)",
        repeats,
        || {
            csr.try_select(&sel_shuffled)
                .expect("selection is in bounds")
        },
    );
}

#[test]
#[ignore = "manual sparse select benchmark"]
fn bench_sparse_select() {
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 10);
    // i32 indices match what scipy uses, so the two move the same bytes.
    run_case::<i32>("small (i32 idx)", 5_000, 2_000, 100, repeats);
    run_case::<i32>("medium (i32 idx)", 20_000, 10_000, 500, repeats);
    run_case::<i64>("medium (i64 idx)", 20_000, 10_000, 500, repeats);
}
