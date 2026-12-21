#![allow(clippy::unwrap_used, reason = "test support code")]
//! Manual benchmark for casting reads: blocked (`*_cast`) vs. reading everything, then converting.
//!
//! Run with:
//! ```text
//! cargo test --release -p anndata-test-utils --test cast_bench -- --ignored --nocapture
//! ```
use anndata::backend::{DatasetOp, GroupOp, get_default_write_config};
use anndata::data::{ArrayConvert, SelectInfoElem};
use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, Backend};
use anndata_hdf5::H5;
use anndata_test_utils::bench::{bench_param, make_csr, time_it};
use anndata_zarr::Zarr;
use ndarray::{Array2, Ix2};
use rand::seq::SliceRandom;
use sprs::CsMatI;
use tempfile::tempdir;

fn bench_cast<B: Backend>() {
    type Csr = CsMatI<f64, u64, u64>;
    let dir = tempdir().unwrap();
    let rows = bench_param("ANNDATA_BENCH_ROWS", 200_000);
    let cols = bench_param("ANNDATA_BENCH_COLS", 50);
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 5);

    let store = B::new(dir.path().join("dense")).unwrap();
    let arr = Array2::from_shape_fn((rows, cols), |(i, j)| i32::try_from(i + j).unwrap());
    let ds = store
        .new_array_dataset("x", arr.view().into(), get_default_write_config())
        .unwrap();
    println!(
        "\n=== {} dense i32 {rows}x{cols} -> f64, block {:?} ===",
        B::NAME,
        ds.write_block_shape()
    );
    time_it("full: uncast i32", repeats, || {
        ds.read_array::<i32, Ix2>().unwrap()
    });
    time_it("full: read all, then convert", repeats, || {
        let x: Array2<f64> = ds.read_dyn_array().unwrap().try_convert().unwrap();
        x
    });
    time_it("full: blocked cast", repeats, || {
        ds.read_array_cast::<f64, Ix2>().unwrap()
    });

    let mut idx: Vec<usize> = (0..rows).step_by(10).collect();
    idx.shuffle(&mut rand::rng());
    let sel = [SelectInfoElem::Index(idx)];
    time_it("shuffled 10% rows: uncast i32", repeats, || {
        ds.read_array_slice::<i32, _, Ix2>(&sel).unwrap()
    });
    time_it("shuffled 10% rows: read all, then convert", repeats, || {
        let x: Array2<f64> = ds
            .read_dyn_array_slice(&sel)
            .unwrap()
            .try_convert()
            .unwrap();
        x
    });
    time_it("shuffled 10% rows: blocked cast", repeats, || {
        ds.read_array_slice_cast::<f64, Ix2, _>(&sel).unwrap()
    });

    let sp_rows = bench_param("ANNDATA_BENCH_SPARSE_ROWS", 100_000);
    let csr = make_csr::<i64>(sp_rows, 20_000, 64);
    let adata = AnnData::<B>::new(dir.path().join("sparse")).unwrap();
    adata.set_x(&csr).unwrap();
    println!(
        "\n=== {} sparse f32 {sp_rows}x20000, nnz={} -> CsMatI<f64, u64, u64> ===",
        B::NAME,
        csr.nnz()
    );
    time_it("sparse: uncast CsMatI<f32, i32, u64>", repeats, || {
        adata
            .x()
            .unwrap()
            .read::<CsMatI<f32, i32, u64>>()
            .unwrap()
            .unwrap()
    });
    time_it("sparse: read all, then convert", repeats, || {
        let x: Csr = adata
            .x()
            .unwrap()
            .read::<ArrayData>()
            .unwrap()
            .unwrap()
            .try_convert()
            .unwrap();
        x
    });
    time_it("sparse: blocked cast", repeats, || {
        adata.x().unwrap().read_cast::<Csr>().unwrap().unwrap()
    });
}

#[test]
#[ignore = "manual HDF5 casting read benchmark"]
fn bench_cast_h5() {
    bench_cast::<H5>();
}

#[test]
#[ignore = "manual Zarr casting read benchmark"]
fn bench_cast_zarr() {
    bench_cast::<Zarr>();
}
