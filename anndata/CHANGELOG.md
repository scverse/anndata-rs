# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.12.0](https://github.com/scverse/anndata-rs/compare/anndata-v0.11.0...anndata-v0.12.0) - 2026-12-22

### Fixed

- don’t write on open ([#95](https://github.com/scverse/anndata-rs/pull/95))
- add `chunks_cast` iter type ([#93](https://github.com/scverse/anndata-rs/pull/93))

## [0.11.0](https://github.com/scverse/anndata-rs/compare/anndata-v0.10.0...anndata-v0.11.0) - 2026-12-21

### Added

- casting reads ([#92](https://github.com/scverse/anndata-rs/pull/92))

### Fixed

- [**breaking**] make `from_csr_data` use the same types as `to_~`` ([#90](https://github.com/scverse/anndata-rs/pull/90))
- efficient `CsrNonCanonical::select` ([#89](https://github.com/scverse/anndata-rs/pull/89))

## [0.10.0](https://github.com/scverse/anndata-rs/compare/anndata-v0.9.0...anndata-v0.10.0) - 2026-12-20

### Added

- [**breaking**] rename `ArrayElemOp::iter` to `chunks`; clippy pedantic ([#87](https://github.com/scverse/anndata-rs/pull/87))
  - 32-bit targets are no longer built

### Fixed

- remove many possible crashes ([#83](https://github.com/scverse/anndata-rs/pull/83))
  - `concat`, `MMReader`, `AnnDataSet`, HDF5/Zarr I/O and Python bindings return errors instead of panicking
  - `concat` aligns layers to the joined variables and writes obsp block-diagonally
- reading and selection regressions from #73 ([#81](https://github.com/scverse/anndata-rs/pull/81))
  - broken CSR files (out-of-bounds indices, bad `indptr`) are rejected again
  - HDF5 index selections read one hyperslab per axis instead of one point per element
  - selections with fewer axes than the array, negative steps and 8-bit sparse indices work again
- allow combining matrices differing in index type or canonicalness ([#79](https://github.com/scverse/anndata-rs/pull/79))
- write narrowed index types again, write per shard/chunk ([#78](https://github.com/scverse/anndata-rs/pull/78))
  - sparse indices are written as i32 or i64, whichever fits
  - writes go one shard (Zarr) or chunk (HDF5) at a time: faster, less memory

### Other

- [**breaking**] no panic ([#85](https://github.com/scverse/anndata-rs/pull/85))
  - `AnnDataOp` getters, collection ops, chunk iteration and `Slot::inner` return `Result`
  - selections are validated up front (`SelectInfoBounds::new`, `Selectable::try_select`)
  - slices clamp to the axis like in Python (`a[90:1000]` on 100 rows → 10 rows)

## [0.9.0](https://github.com/scverse/anndata-rs/compare/anndata-v0.8.2...anndata-v0.9.0) - 2026-12-17

Performance and storage improvements ([#73](https://github.com/scverse/anndata-rs/pull/73)).

### Changed (breaking)

- Sparse matrices now use `sprs` instead of `nalgebra-sparse`. `CsrMatrix<T>`/`CscMatrix<T>` become `sprs::CsMatI<T, I, u64>`.
- `DynCsrMatrix`/`DynCscMatrix` are replaced by `DynIndSparseMatrix` and `DynSparseMatrix<I>`.
- The index type is now kept (i16 through u64) instead of always converting to `usize`. `DataType::CsrMatrix`/`CscMatrix` become struct variants `{ dtype, index_dtype }`.
- `backend::iter_containers` is replaced by `backend::read_containers`, which opens a group’s children in parallel and returns errors instead of panicking.
- Reading a sparse matrix whose `indptr` doesn’t start at 0 is now an error, like in scipy.

### Added

- New ways to move data out without copying (`take_x`, `take`, `drain`, `drain_slice`) and explicit cache control (`is_cached`, `enable_cache`, `disable_cache`).
- `ArrayConvert` for sparse matrices works for every value type the dense conversion supports, and converting a `DynArray` to `f32` now also accepts i32, i64, u32, u64 and f64 (failing on out-of-range values), as the sparse conversion did.

### Fixed

- Opening a file with an unreadable `obsm`/`varm`/`obsp`/`varp`/`layers` element returns an error instead of panicking.
- MatrixMarket import:
  - Skew-symmetric files are detected (they were read as symmetric, with the wrong sign on mirrored entries).
  - `double` and `pattern` files are supported.
  - Sorted reading (`is_sorted()`) keeps empty rows instead of dropping them, and rejects symmetric files instead of reading them wrong.
- Stepped slices whose span isn’t a multiple of the step get the right length (`0..5` with step 2 has 3 elements, not 2).
- Sparse index arrays whose values don’t fit the index type return an error instead of panicking.

## [0.8.2](https://github.com/scverse/anndata-rs/compare/anndata-v0.8.1...anndata-v0.8.2) - 2026-11-25

### Added

- anndata 0.13 compat ([#69](https://github.com/scverse/anndata-rs/pull/69))

### Fixed

- don’t panic when trying to convert out-of-range integers ([#65](https://github.com/scverse/anndata-rs/pull/65))

## [0.8.1](https://github.com/scverse/anndata-rs/compare/anndata-v0.8.0...anndata-v0.8.1) - 2026-11-25

### Other

- narrow core Polars feature set ([#43](https://github.com/scverse/anndata-rs/pull/43))

## [0.8.0](https://github.com/scverse/anndata-rs/compare/anndata-v0.7.0...anndata-v0.8.0) - 2026-10-28

### Added

- bump polars 0.53 -> 0.55.2 ([#41](https://github.com/scverse/anndata-rs/pull/41))

### Fixed

- prevent underflow in `split_indices` ([#50](https://github.com/scverse/anndata-rs/pull/50))
- `obsm` `data frame` have correct indices for python ([#44](https://github.com/scverse/anndata-rs/pull/44))
