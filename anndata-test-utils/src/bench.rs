//! Helpers shared by the manual benchmarks in `tests/*_bench.rs`.
use std::hint::black_box;
use std::str::FromStr;
use std::time::{Duration, Instant};

use anndata::backend::BackendData;
use sprs::{CsMatI, SpIndex};

/// Deterministic CSR matrix with up to `per_row` sorted, duplicate-free entries per row.
///
/// Generic over the index type so benchmarks can match scipy's `int32`
/// indices as well as the wider `i64` this crate also supports.
#[must_use]
pub fn make_csr<T>(rows: usize, cols: usize, per_row: usize) -> CsMatI<f32, T, u64>
where
    T: BackendData + SpIndex,
{
    let mut indptr = Vec::with_capacity(rows + 1);
    let mut indices = Vec::with_capacity(rows * per_row);
    let mut data = Vec::with_capacity(rows * per_row);
    indptr.push(0);

    // Deterministic row pattern without RNG overhead.
    let step = 7919usize;
    for row in 0..rows {
        let mut cols_for_row = (0..per_row)
            .map(|k| T::from_usize((row + k * step) % cols))
            .collect::<Vec<_>>();
        cols_for_row.sort_unstable();
        cols_for_row.dedup();
        #[expect(clippy::cast_precision_loss, reason = "arbitrary test values")]
        data.extend((0..cols_for_row.len()).map(|k| k as f32));
        indices.extend(cols_for_row);
        indptr.push(indices.len() as u64);
    }

    CsMatI::new((rows, cols), indptr, indices, data)
}

/// Read a size parameter from the environment.
#[must_use]
pub fn bench_param<T: FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(default)
}

/// Run `f` once as warmup, then `repeats` times, and print and return the average duration.
pub fn time_it<T>(label: &str, repeats: u32, mut f: impl FnMut() -> T) -> Duration {
    black_box(f());
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(f());
    }
    let avg = start.elapsed() / repeats;
    println!("{label:<44} {:>9.3} ms/iter", avg.as_secs_f64() * 1000.0);
    avg
}
