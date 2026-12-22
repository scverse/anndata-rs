# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.2](https://github.com/scverse/anndata-rs/compare/anndata-hdf5-v0.7.1...anndata-hdf5-v0.7.2) - 2026-12-22

### Fixed

- don’t write on open ([#95](https://github.com/scverse/anndata-rs/pull/95))

## [0.7.0](https://github.com/scverse/anndata-rs/compare/anndata-hdf5-v0.6.0...anndata-hdf5-v0.7.0) - 2026-12-20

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
- write narrowed index types again, write per shard/chunk ([#78](https://github.com/scverse/anndata-rs/pull/78))
  - sparse indices are written as i32 or i64, whichever fits
  - writes go one shard (Zarr) or chunk (HDF5) at a time: faster, less memory

### Other

- [**breaking**] no panic ([#85](https://github.com/scverse/anndata-rs/pull/85))
  - `AnnDataOp` getters, collection ops, chunk iteration and `Slot::inner` return `Result`
  - selections are validated up front (`SelectInfoBounds::new`, `Selectable::try_select`)
  - slices clamp to the axis like in Python (`a[90:1000]` on 100 rows → 10 rows)

## [0.6.0](https://github.com/scverse/anndata-rs/compare/anndata-hdf5-v0.5.6...anndata-hdf5-v0.6.0) - 2026-12-17

Performance and storage improvements ([#73](https://github.com/scverse/anndata-rs/pull/73)).

### Changed (breaking)

- Updated for `anndata` 0.9 and its new sparse types.
- Edition 2024, MSRV 1.88 (`anndata` already required it).

### Fixed

- Index selections are read with HDF5 point selections instead of reading the whole dataset and selecting in memory.

## [0.5.6](https://github.com/scverse/anndata-rs/compare/anndata-hdf5-v0.5.5...anndata-hdf5-v0.5.6) - 2026-11-25

### Other

- update repository URL to scverse/anndata-rs ([#69](https://github.com/scverse/anndata-rs/pull/69))

## [0.5.4](https://github.com/scverse/anndata-rs/compare/anndata-hdf5-v0.5.3...anndata-hdf5-v0.5.4) - 2026-10-28

### Added

- bump polars 0.53 -> 0.55.2 ([#41](https://github.com/scverse/anndata-rs/pull/41))

## [0.5.3](https://github.com/scverse/anndata-rs/compare/anndata-hdf5-v0.5.2...anndata-hdf5-v0.5.3) - 2026-06-22

### Added

- 1GB zarr shard defaults ([#22](https://github.com/scverse/anndata-rs/pull/22))

### Fixed

- fix slicing for multi-dimensional arrays

### Other

- drop support for zarr backend
