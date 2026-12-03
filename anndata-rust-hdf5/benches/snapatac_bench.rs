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
//! cargo bench -p anndata-rust-hdf5 --bench snapatac_bench
//! ```
//! Sizes via env: `N_FILES`, `N_CELLS` (per file), `N_BINS`, `NNZ` (per cell), `BENCH_DIR`.
//! Filter as usual, e.g. `cargo bench … -- 'with rust-hdf5'`.
//! Before timing reads, every reader/writer pair is checked to give the same results.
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
use criterion::{Criterion, criterion_group, criterion_main};
use nalgebra_sparse::CsrMatrix;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

struct Params {
    n_files: usize,
    n_cells: usize,
    n_bins: usize,
    nnz: usize,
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

/// Read workloads with backend `B` on `files` written by `writer`, after checking their
/// results against `reference` (or making them the reference).
fn read<B: Backend>(
    c: &mut Criterion,
    p: &Params,
    dir: &Path,
    (writer, files): (&str, &[PathBuf]),
    cells: &SelectInfoElem,
    reference: &mut Option<(Vec<u64>, u64)>,
) -> Result<()> {
    let members = files
        .iter()
        .enumerate()
        .map(|(i, f)| Ok((format!("s{i}"), AnnData::<B>::open(B::open(f)?)?)))
        .collect::<Result<Vec<_>>>()?;
    let set = AnnDataSet::<B>::new(
        members,
        dir.join(format!("set-{}.h5ads", B::NAME)),
        "sample",
        true,
    )?;

    let counts = seq(&set, p.n_bins)?;
    assert_eq!(counts, par_files::<B>(files, p.n_bins)?);
    let result = (counts, par_select(&set, cells)?);
    assert_eq!(reference.get_or_insert_with(|| result.clone()), &result);

    let mut g = c.benchmark_group(format!("read {writer} files with {}", B::NAME));
    g.sample_size(10);
    g.bench_function("seq", |b| b.iter(|| seq(&set, p.n_bins).unwrap()));
    g.bench_function("par_files", |b| {
        b.iter(|| par_files::<B>(files, p.n_bins).unwrap())
    });
    g.bench_function("par_select", |b| {
        b.iter(|| par_select(&set, cells).unwrap())
    });
    g.finish();
    set.close()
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

fn bench(c: &mut Criterion) {
    run(c).unwrap();
}

fn run(c: &mut Criterion) -> Result<()> {
    let p = Params {
        n_files: env("N_FILES", 8),
        n_cells: env("N_CELLS", 10_000),
        n_bins: env("N_BINS", 500_000),
        nnz: env("NNZ", 1_000),
    };
    let tmp = tempfile::tempdir()?;
    let dir = std::env::var("BENCH_DIR").map_or_else(|_| tmp.path().to_path_buf(), PathBuf::from);
    println!(
        "{} files × {} cells × {} bins, ~{} nnz/cell, {} rayon threads",
        p.n_files,
        p.n_cells,
        p.n_bins,
        p.nnz,
        rayon::current_num_threads(),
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

    // Write once up front, so filtering out `write` still leaves files to read.
    write::<H5>(&p, &h5_files)?;
    write::<RustH5>(&p, &rs_files)?;
    write::<Zarr>(&p, &zarr_files)?;
    let mut g = c.benchmark_group("write");
    g.sample_size(10);
    g.bench_function("hdf5", |b| b.iter(|| write::<H5>(&p, &h5_files).unwrap()));
    g.bench_function("rust-hdf5", |b| {
        b.iter(|| write::<RustH5>(&p, &rs_files).unwrap())
    });
    g.bench_function("zarr", |b| {
        b.iter(|| write::<Zarr>(&p, &zarr_files).unwrap())
    });
    g.finish();
    println!(
        "on disk: hdf5 {} MiB, rust-hdf5 {} MiB, zarr {} MiB",
        size(&h5_files),
        size(&rs_files),
        size(&zarr_files)
    );

    let mut reference = None;
    let h5 = ("hdf5", &h5_files[..]);
    let rs = ("rust-hdf5", &rs_files[..]);
    read::<H5>(c, &p, &dir, h5, &cells, &mut reference)?;
    read::<RustH5>(c, &p, &dir, h5, &cells, &mut reference)?;
    read::<H5>(c, &p, &dir, rs, &cells, &mut reference)?;
    read::<RustH5>(c, &p, &dir, rs, &cells, &mut reference)?;
    read::<Zarr>(c, &p, &dir, ("zarr", &zarr_files), &cells, &mut reference)?;
    Ok(())
}

criterion_group!(benches, bench);
criterion_main!(benches);
