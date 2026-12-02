//! SnapATAC2-shaped benchmark: libhdf5 (`anndata-hdf5`) vs. pure Rust (`anndata-rust-hdf5`)
//! vs. Zarr (`anndata-zarr`).
//!
//! Per-sample cell × genome-bin count matrices (CSR, u32, blosc-zstd), as SnapATAC2's
//! `add_tile_matrix` writes them, then the passes its feature selection and spectral
//! embedding make over an `AnnDataSet` of all samples:
//!
//! - `write`:      build each sample's X from chunks (`set_x_from_iter`)
//! - `seq`:        one chunked pass over the `AnnDataSet` X, summing counts per bin
//! - `par_files`:  the same pass, one rayon task per sample file (the parallel version)
//! - `par_select`: `par_select` of a random 10% of cells across all samples
//!
//! ```sh
//! cargo run --release -p anndata-rust-hdf5 --example snapatac_bench
//! ```
//! Sizes via env: `N_FILES`, `N_CELLS` (per file), `N_BINS`, `NNZ` (per cell), `BENCH_DIR`, `REPS`.
//!
//! Zarr compresses with plain zstd 7 in shards whatever `WriteConfig` says, the HDF5 backends
//! with blosc-zstd 5 + byte shuffle, so sizes and decode costs differ by codec too.

use anndata::{
    AnnData, AnnDataOp, AnnDataSet, ArrayData, ArrayElemOp, Backend, data::SelectInfoElem,
};
use anndata_hdf5::H5;
use anndata_rust_hdf5::RustH5;
use anndata_zarr::Zarr;
use anyhow::Result;
use nalgebra_sparse::CsrMatrix;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

struct Params {
    n_files: usize,
    n_cells: usize,
    n_bins: usize,
    nnz: usize,
    reps: usize,
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect(name))
}

/// xorshift64*, so the data is the same for every backend and run.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Rows `[start, start + n)` of sample `file`: sorted random bins, small counts.
fn chunk(p: &Params, file: usize, start: usize, n: usize) -> CsrMatrix<u32> {
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * p.nnz);
    let mut data = Vec::with_capacity(n * p.nnz);
    indptr.push(0);
    for row in start..start + n {
        let mut rng = Rng((file as u64) << 32 | row as u64 | 1);
        let mut bins: Vec<usize> = (0..p.nnz).map(|_| rng.next() as usize % p.n_bins).collect();
        bins.sort_unstable();
        bins.dedup();
        data.extend(bins.iter().map(|_| 1 + (rng.next() % 4) as u32));
        indices.extend(bins);
        indptr.push(indices.len());
    }
    CsrMatrix::try_from_csr_data(n, p.n_bins, indptr, indices, data).unwrap()
}

fn add_counts(acc: &mut [u64], m: &CsrMatrix<u32>) {
    for (&j, &v) in m.col_indices().iter().zip(m.values()) {
        acc[j] += u64::from(v);
    }
}

fn time<T>(f: impl FnOnce() -> Result<T>) -> Result<(Duration, T)> {
    let t = Instant::now();
    let out = f()?;
    Ok((t.elapsed(), out))
}

/// Fastest of `reps` runs; the results must agree.
fn best<T: PartialEq + std::fmt::Debug>(
    reps: usize,
    mut f: impl FnMut() -> Result<T>,
) -> Result<(Duration, T)> {
    let (mut best, first) = time(&mut f)?;
    for _ in 1..reps {
        let (t, out) = time(&mut f)?;
        assert_eq!(out, first, "runs disagree");
        best = best.min(t);
    }
    Ok((best, first))
}

fn write<B: Backend>(p: &Params, files: &[PathBuf]) -> Result<()> {
    files.par_iter().enumerate().try_for_each(|(i, path)| {
        let adata = AnnData::<B>::new(path)?;
        let chunks = (0..p.n_cells)
            .step_by(1000)
            .map(|s| chunk(p, i, s, 1000.min(p.n_cells - s)));
        adata.set_x_from_iter(chunks)?;
        adata.close()
    })
}

fn seq<B: Backend>(set: &AnnDataSet<B>, n_bins: usize) -> Result<Vec<u64>> {
    let mut acc = vec![0; n_bins];
    for (m, _, _) in set.x().iter::<CsrMatrix<u32>>(500) {
        add_counts(&mut acc, &m);
    }
    Ok(acc)
}

fn par_files<B: Backend>(files: &[PathBuf], n_bins: usize) -> Result<Vec<u64>> {
    files
        .par_iter()
        .map(|path| {
            let adata = AnnData::<B>::open(B::open(path)?)?;
            let mut acc = vec![0; n_bins];
            for (m, _, _) in adata.x().iter::<CsrMatrix<u32>>(500) {
                add_counts(&mut acc, &m);
            }
            Ok(acc)
        })
        .try_reduce(
            || vec![0; n_bins],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                Ok(a)
            },
        )
}

fn par_select<B: Backend>(set: &AnnDataSet<B>, cells: &SelectInfoElem) -> Result<u64> {
    let x: ArrayData = set
        .x()
        .par_select(&[cells.clone(), SelectInfoElem::full()])?
        .unwrap();
    let m: CsrMatrix<u32> = x.try_into()?;
    Ok(m.values().iter().map(|&v| u64::from(v)).sum())
}

/// Read workloads with backend `B` on `files`.
fn read<B: Backend>(
    p: &Params,
    dir: &Path,
    files: &[PathBuf],
    cells: &SelectInfoElem,
) -> Result<(Vec<u64>, u64)> {
    let open = || -> Result<_> {
        let members = files
            .iter()
            .enumerate()
            .map(|(i, f)| Ok((format!("s{i}"), AnnData::<B>::open(B::open(f)?)?)))
            .collect::<Result<Vec<_>>>()?;
        AnnDataSet::<B>::new(
            members,
            dir.join(format!("set-{}.h5ads", B::NAME)),
            "sample",
            true,
        )
    };
    let set = open()?;
    let (t_seq, counts) = best(p.reps, || seq(&set, p.n_bins))?;
    let (t_par, counts_par) = best(p.reps, || par_files::<B>(files, p.n_bins))?;
    assert_eq!(counts, counts_par);
    let (t_sel, sel_sum) = best(p.reps, || par_select(&set, cells))?;
    set.close()?;
    println!(
        "  read with {:9}  seq {:>8.3?}  par_files {:>8.3?}  par_select {:>8.3?}",
        B::NAME,
        t_seq,
        t_par,
        t_sel
    );
    Ok((counts, sel_sum))
}

/// Bytes on disk of a file or (Zarr) directory tree.
fn disk_size(p: &Path) -> u64 {
    if p.is_dir() {
        let entries = std::fs::read_dir(p).unwrap();
        entries.map(|e| disk_size(&e.unwrap().path())).sum()
    } else {
        p.metadata().unwrap().len()
    }
}

fn main() -> Result<()> {
    let p = Params {
        n_files: env("N_FILES", 8),
        n_cells: env("N_CELLS", 10_000),
        n_bins: env("N_BINS", 500_000),
        nnz: env("NNZ", 1_000),
        reps: env("REPS", 3),
    };
    let tmp = tempfile::tempdir()?;
    let dir = std::env::var("BENCH_DIR").map_or_else(|_| tmp.path().to_path_buf(), PathBuf::from);
    println!(
        "{} files × {} cells × {} bins, ~{} nnz/cell, {} rayon threads, best of {}",
        p.n_files,
        p.n_cells,
        p.n_bins,
        p.nnz,
        rayon::current_num_threads(),
        p.reps
    );

    let mut rng = Rng(42);
    let total = p.n_files * p.n_cells;
    let mut idx: Vec<usize> = (0..total / 10)
        .map(|_| rng.next() as usize % total)
        .collect();
    idx.sort_unstable();
    idx.dedup();
    let cells = SelectInfoElem::Index(idx);

    let files_for = |tag: &str, ext: &str| -> Vec<PathBuf> {
        (0..p.n_files)
            .map(|i| dir.join(format!("{tag}-{i}.{ext}")))
            .collect()
    };
    let h5_files = files_for("hdf5", "h5ad");
    let rs_files = files_for("rust-hdf5", "h5ad");
    let zarr_files = files_for("zarr", "zarr");
    let size = |fs: &[PathBuf]| fs.iter().map(|f| disk_size(f)).sum::<u64>() >> 20;

    let (t, ()) = time(|| write::<H5>(&p, &h5_files))?;
    println!("write with hdf5       {t:>8.3?}  ({} MiB)", size(&h5_files));
    let (t, ()) = time(|| write::<RustH5>(&p, &rs_files))?;
    println!("write with rust-hdf5  {t:>8.3?}  ({} MiB)", size(&rs_files));
    let (t, ()) = time(|| write::<Zarr>(&p, &zarr_files))?;
    println!(
        "write with zarr       {t:>8.3?}  ({} MiB)",
        size(&zarr_files)
    );

    println!("files written by hdf5:");
    let reference = read::<H5>(&p, &dir, &h5_files, &cells)?;
    assert_eq!(read::<RustH5>(&p, &dir, &h5_files, &cells)?, reference);
    println!("files written by rust-hdf5:");
    assert_eq!(read::<H5>(&p, &dir, &rs_files, &cells)?, reference);
    assert_eq!(read::<RustH5>(&p, &dir, &rs_files, &cells)?, reference);
    println!("files written by zarr:");
    assert_eq!(read::<Zarr>(&p, &dir, &zarr_files, &cells)?, reference);
    println!("all results agree");
    Ok(())
}
