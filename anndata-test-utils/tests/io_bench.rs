#![allow(clippy::unwrap_used, reason = "test support code")]
//! Manual benchmark for h5ad write/read throughput at both compression settings.
//!
//! Run with:
//! ```text
//! cargo test --release -p anndata-test-utils --test io_bench -- --ignored --nocapture
//! ```
use std::hint::black_box;
use std::time::Instant;

use anndata::backend::{Compression, WriteConfig, set_default_write_config};
use anndata::{AnnData, AnnDataOp, ArrayElemOp, Backend};
use anndata_hdf5::H5;
use anndata_test_utils::bench::{bench_param, make_csr};
use sprs::CsMatI;
use tempfile::tempdir;

fn run_case(label: &str, compression: Option<Compression>, csr: &CsMatI<f32, i32, u64>) {
    let dir = tempdir().unwrap();
    let file = dir.path().join("bench.h5ad");
    set_default_write_config(WriteConfig {
        compression,
        block_size: None,
    });

    let start = Instant::now();
    let adata = AnnData::<H5>::new(&file).unwrap();
    adata.set_x(csr).unwrap();
    adata.close().unwrap();
    let write_ms = start.elapsed().as_secs_f64() * 1000.0;

    #[allow(clippy::cast_precision_loss)]
    let size_mb = std::fs::metadata(&file).unwrap().len() as f64 / (1024.0 * 1024.0);

    let start = Instant::now();
    let adata = AnnData::<H5>::open(H5::open(&file).unwrap()).unwrap();
    let x = adata
        .x()
        .unwrap()
        .read::<CsMatI<f32, i32, u64>>()
        .unwrap()
        .unwrap();
    let read_ms = start.elapsed().as_secs_f64() * 1000.0;
    black_box(x.nnz());

    println!(
        "{label:<26} write {write_ms:>8.1} ms   read {read_ms:>8.1} ms   file {size_mb:>7.1} MB"
    );
}

#[test]
#[ignore = "manual h5ad io benchmark"]
fn bench_h5ad_io() {
    let rows = bench_param("ANNDATA_BENCH_ROWS", 20_000);
    let cols = bench_param("ANNDATA_BENCH_COLS", 10_000);
    let per_row = bench_param("ANNDATA_BENCH_PER_ROW", 500);

    let csr = make_csr::<i32>(rows, cols, per_row);
    #[allow(clippy::cast_precision_loss)]
    let density = 100.0 * csr.nnz() as f64 / (rows as f64 * cols as f64);
    println!(
        "\n=== {rows}x{cols}, nnz={}, density={density:.2}% ===",
        csr.nnz()
    );

    run_case("zstd-5 (default)", Some(Compression::Zst(5)), &csr);
    run_case("gzip-5", Some(Compression::Gzip(5)), &csr);
    run_case("uncompressed", None, &csr);

    set_default_write_config(WriteConfig::default());
}
