#![allow(clippy::unwrap_used, reason = "test support code")]
//! Manual benchmarks for sparse full reads.
//!
//! Run with:
//! ```text
//! cargo test --release -p anndata-test-utils --test sparse_bench -- --ignored --nocapture
//! ```
//! The `pbmc_5k` benchmarks read `data/pbmc_5k.{h5ad,zarr}` or the files named by
//! `ANNDATA_BENCH_H5AD` / `ANNDATA_BENCH_ZARR`.
use anndata::backend::{AttributeOp, BackendData, DatasetOp, GroupOp};
use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, Backend, HasShape};
use anndata_hdf5::H5;
use anndata_test_utils::bench::{bench_param, make_csr, time_it};
use anndata_zarr::Zarr;
use ndarray::Ix1;
use sprs::{CompressedStorage, CsMatI};
use tempfile::tempdir;

#[test]
#[ignore = "manual sparse full-read benchmark"]
fn bench_sparse_full_read_zarr() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("sparse-full-read.zarr");
    let rows = bench_param("ANNDATA_BENCH_ROWS", 100_000);
    let cols = bench_param("ANNDATA_BENCH_COLS", 20_000);
    let per_row = bench_param("ANNDATA_BENCH_PER_ROW", 64);
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 5);

    let csr = make_csr::<i64>(rows, cols, per_row);
    let adata = AnnData::<Zarr>::new(&file).unwrap();
    adata.set_x(&csr).unwrap();
    adata.close().unwrap();

    let adata = AnnData::<Zarr>::open(Zarr::open(&file).unwrap()).unwrap();
    println!("\n=== {rows}x{cols}, nnz={} ===", csr.nnz());
    let avg = time_it("full read CsMatI<f32,i64,u64>", repeats, || {
        adata
            .x()
            .unwrap()
            .read::<CsMatI<f32, i64, u64>>()
            .unwrap()
            .unwrap()
    });
    let bytes_per_read = std::mem::size_of_val(csr.data())
        + std::mem::size_of_val(csr.indices())
        + std::mem::size_of_val(csr.indptr().raw_storage());
    #[allow(clippy::cast_precision_loss)]
    let mib_per_read = bytes_per_read as f64 / (1024.0 * 1024.0);
    println!(
        "payload {mib_per_read:.2} MiB/read, throughput {:.2} MiB/s",
        mib_per_read / avg.as_secs_f64()
    );
}

/// Writes of `i64`-indexed matrices, which are narrowed to `i32`, and of `i32` ones, which aren't.
fn bench_write<B: Backend>() {
    let dir = tempdir().unwrap();
    let rows = bench_param("ANNDATA_BENCH_ROWS", 100_000);
    let cols = bench_param("ANNDATA_BENCH_COLS", 20_000);
    let per_row = bench_param("ANNDATA_BENCH_PER_ROW", 64);
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 5);

    let csr_i64 = make_csr::<i64>(rows, cols, per_row);
    let csr_i32 = make_csr::<i32>(rows, cols, per_row);
    let adata = AnnData::<B>::new(dir.path().join("sparse-write")).unwrap();
    println!(
        "\n=== {} write {rows}x{cols}, nnz={} ===",
        B::NAME,
        csr_i64.nnz()
    );
    time_it("write CsMatI<f32,i64,u64> (narrowed)", repeats, || {
        adata.set_x(&csr_i64).unwrap();
    });
    time_it("write CsMatI<f32,i32,u64>", repeats, || {
        adata.set_x(&csr_i32).unwrap();
    });
}

#[test]
#[ignore = "manual sparse HDF5 write benchmark"]
fn bench_sparse_write_h5() {
    bench_write::<H5>();
}

#[test]
#[ignore = "manual sparse Zarr write benchmark"]
fn bench_sparse_write_zarr() {
    bench_write::<Zarr>();
}

/// Full reads of a real dataset, as `ArrayData` and as a concrete `CsMatI`.
fn bench_real<B: Backend>(path_var: &str, default_path: &str) {
    let path = std::env::var(path_var).unwrap_or_else(|_| default_path.to_string());
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 20);
    let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();

    println!(
        "\n=== {path} ({}): dtype={:?}, shape={:?} ===",
        B::NAME,
        adata.x().unwrap().dtype(),
        adata.x().unwrap().shape()
    );
    time_it("ArrayData", repeats, || {
        adata
            .x()
            .unwrap()
            .read::<ArrayData>()
            .unwrap()
            .unwrap()
            .shape()
    });
    time_it("CsMatI<i64,i32,u64>", repeats, || {
        adata
            .x()
            .unwrap()
            .read::<CsMatI<i64, i32, u64>>()
            .unwrap()
            .unwrap()
            .nnz()
    });
}

#[test]
#[ignore = "manual real-world sparse full-read benchmark"]
fn bench_real_pbmc_5k_h5() {
    bench_real::<H5>("ANNDATA_BENCH_H5AD", "data/pbmc_5k.h5ad");
}

#[test]
#[ignore = "manual real-world sparse Zarr full-read benchmark"]
fn bench_real_pbmc_5k_zarr() {
    bench_real::<Zarr>("ANNDATA_BENCH_ZARR", "data/pbmc_5k.zarr");
}

/// Raw backend reads of the three CSC arrays, sequentially and with rayon.
///
/// `P` is the `indptr` type to read: Zarr can only read the stored type, HDF5 converts.
/// Returns the opened datasets and shape for further measurements.
fn bench_raw_parts<B: Backend, P: BackendData>(
    path_var: &str,
    default_path: &str,
) -> (B::Dataset, B::Dataset, B::Dataset, Vec<u64>, u32) {
    let path = std::env::var(path_var).unwrap_or_else(|_| default_path.to_string());
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 20);
    let group = B::open(&path).unwrap().open_group("X").unwrap();
    let shape: Vec<u64> = group.get_attr("shape").unwrap();
    let data_ds = group.open_dataset("data").unwrap();
    let indices_ds = group.open_dataset("indices").unwrap();
    let indptr_ds = group.open_dataset("indptr").unwrap();

    println!(
        "\n=== {path} ({}) raw parts: shape={shape:?}, data={:?}, indices={:?}, indptr={:?} ===",
        B::NAME,
        data_ds.shape(),
        indices_ds.shape(),
        indptr_ds.shape()
    );
    time_it("read_array sequential", repeats, || {
        let data = data_ds.read_array::<i64, Ix1>().unwrap();
        let indices = indices_ds.read_array::<i32, Ix1>().unwrap();
        let indptr = indptr_ds.read_array::<P, Ix1>().unwrap();
        data.len() + indices.len() + indptr.len()
    });
    time_it("read_array rayon", repeats, || {
        let (data, (indptr, indices)) = rayon::join(
            || data_ds.read_array::<i64, Ix1>().unwrap(),
            || {
                rayon::join(
                    || indptr_ds.read_array::<P, Ix1>().unwrap(),
                    || indices_ds.read_array::<i32, Ix1>().unwrap(),
                )
            },
        );
        data.len() + indices.len() + indptr.len()
    });
    (data_ds, indices_ds, indptr_ds, shape, repeats)
}

#[test]
#[ignore = "manual real-world sparse Zarr raw-read benchmark"]
fn bench_real_pbmc_5k_zarr_raw_parts() {
    bench_raw_parts::<Zarr, i32>("ANNDATA_BENCH_ZARR", "data/pbmc_5k.zarr");
}

#[test]
#[ignore = "manual real-world sparse HDF5 raw-read benchmark"]
fn bench_real_pbmc_5k_h5_raw_parts() {
    let (data_ds, indices_ds, indptr_ds, shape, repeats) =
        bench_raw_parts::<H5, u64>("ANNDATA_BENCH_H5AD", "data/pbmc_5k.h5ad");
    let shape = (
        usize::try_from(shape[0]).unwrap(),
        usize::try_from(shape[1]).unwrap(),
    );
    let read_parts = || {
        let data = data_ds.read_array::<i64, Ix1>().unwrap();
        let indices = indices_ds.read_array::<i32, Ix1>().unwrap();
        let indptr = indptr_ds.read_array::<u64, Ix1>().unwrap();
        (
            indptr.into_raw_vec_and_offset().0,
            indices.into_raw_vec_and_offset().0,
            data.into_raw_vec_and_offset().0,
        )
    };

    time_it("read_array + try_new_csc", repeats, || {
        let (indptr, indices, data) = read_parts();
        CsMatI::try_new_csc(shape, indptr, indices, data)
            .unwrap()
            .nnz()
    });
    time_it("read_array + new_unchecked", repeats, || {
        let (indptr, indices, data) = read_parts();
        // SAFETY: measurement only; the file is assumed to be a valid CSC matrix
        unsafe { CsMatI::new_unchecked(CompressedStorage::CSC, shape, indptr, indices, data) }.nnz()
    });
}
