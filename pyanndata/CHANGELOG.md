# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.2](https://github.com/scverse/anndata-rs/compare/pyanndata-v0.9.1...pyanndata-v0.9.2) - 2026-12-22

### Fixed

- don’t write on open ([#95](https://github.com/scverse/anndata-rs/pull/95))
- add `chunks_cast` iter type ([#93](https://github.com/scverse/anndata-rs/pull/93))

## [0.9.0](https://github.com/scverse/anndata-rs/compare/pyanndata-v0.8.0...pyanndata-v0.9.0) - 2026-12-20

### Added

- [**breaking**] rename `ArrayElemOp::iter` to `chunks`; clippy pedantic ([#87](https://github.com/scverse/anndata-rs/pull/87))
  - 32-bit targets are no longer built

### Fixed

- remove many possible crashes ([#83](https://github.com/scverse/anndata-rs/pull/83))
  - `concat`, `MMReader`, `AnnDataSet`, HDF5/Zarr I/O and Python bindings return errors instead of panicking
  - `concat` aligns layers to the joined variables and writes obsp block-diagonally

### Other

- [**breaking**] no panic ([#85](https://github.com/scverse/anndata-rs/pull/85))
  - `AnnDataOp` getters, collection ops, chunk iteration and `Slot::inner` return `Result`
  - selections are validated up front (`SelectInfoBounds::new`, `Selectable::try_select`)
  - slices clamp to the axis like in Python (`a[90:1000]` on 100 rows → 10 rows)

## [0.8.0](https://github.com/scverse/anndata-rs/compare/pyanndata-v0.7.3...pyanndata-v0.8.0) - 2026-12-17

Performance and storage improvements ([#73](https://github.com/scverse/anndata-rs/pull/73)).

### Changed (breaking)

- Updated for `anndata` 0.9 and its new sparse types.
- scipy CSR/CSC matrices with int32 or int64 indices keep their index type.

### Added

- New `take_x()` on AnnData and `take()` on elements, which move data out instead of copying it.

### Fixed

- Assigning an array of unsupported dtype (e.g. float16) raises `TypeError` instead of crashing.
- CSC matrices with unsorted indices are accepted; invalid CSR/CSC structure (e.g. duplicate CSC entries) raises `ValueError` instead of crashing.
- Reading a string sparse matrix raises `TypeError` instead of crashing.

## [0.7.3](https://github.com/scverse/anndata-rs/compare/pyanndata-v0.7.2...pyanndata-v0.7.3) - 2026-11-25

### Other

- update repository URL to scverse/anndata-rs ([#69](https://github.com/scverse/anndata-rs/pull/69))
- fix docstring formatting ([#69](https://github.com/scverse/anndata-rs/pull/69))

## [0.7.2](https://github.com/scverse/anndata-rs/compare/pyanndata-v0.7.1...pyanndata-v0.7.2) - 2026-11-25

### Added

- bump polars 0.53 -> 0.55.2 ([#41](https://github.com/scverse/anndata-rs/pull/41))

### Fixed

- `obsm` `data frame` have correct indices for python ([#44](https://github.com/scverse/anndata-rs/pull/44))

## [0.7.1](https://github.com/scverse/anndata-rs/compare/pyanndata-v0.7.0...pyanndata-v0.7.1) - 2026-06-22

### Other

- update Cargo.toml dependencies
