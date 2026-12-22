# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.2](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.8.1...anndata_rs-v0.8.2) - 2026-12-22

### Fixed

- don’t write on open ([#95](https://github.com/scverse/anndata-rs/pull/95))
- add `chunks_cast` iter type ([#93](https://github.com/scverse/anndata-rs/pull/93))

## [0.8.1](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.8.0...anndata_rs-v0.8.1) - 2026-12-21

### Added

- casting reads ([#92](https://github.com/scverse/anndata-rs/pull/92))

### Fixed

- [**breaking**] make `from_csr_data` use the same types as `to_~`` ([#90](https://github.com/scverse/anndata-rs/pull/90))
- efficient `CsrNonCanonical::select` ([#89](https://github.com/scverse/anndata-rs/pull/89))

## [0.8.0](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.7.0...anndata_rs-v0.8.0) - 2026-12-20

### Added

- [**breaking**] rename `ArrayElemOp::iter` to `chunks`; clippy pedantic ([#87](https://github.com/scverse/anndata-rs/pull/87))
  - 32-bit targets are no longer built

### Fixed

- allow combining matrices differing in index type or canonicalness ([#79](https://github.com/scverse/anndata-rs/pull/79))
- remove many possible crashes ([#83](https://github.com/scverse/anndata-rs/pull/83))
  - errors instead of crashes, e.g. `IndexError` for wrong-length masks, `KeyError` for unknown names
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
  - out-of-range slices are clamped (`a[90:1000]` on 100 rows → 10 rows) instead of crashing
  - methods on closed objects raise instead of crashing

## [0.7.0](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.6.3...anndata_rs-v0.7.0) - 2026-12-17

Performance and storage improvements ([#73](https://github.com/scverse/anndata-rs/pull/73)).

### Changed

- scipy CSR/CSC matrices with int32 or int64 indices keep their index type.
- Reading a sparse matrix whose `indptr` doesn’t start at 0 is now an error, like in scipy.
- Index selections on HDF5 files are read with point selections instead of reading the whole dataset and selecting in memory.

### Added

- New `take_x()` on AnnData and `take()` on elements, which move data out instead of copying it.

### Fixed

- Assigning an array of unsupported dtype (e.g. float16) raises `TypeError` instead of crashing.
- CSC matrices with unsorted indices are accepted; invalid CSR/CSC structure (e.g. duplicate CSC entries) raises `ValueError` instead of crashing.
- Reading a string sparse matrix raises `TypeError` instead of crashing.
- Opening a file with an unreadable `obsm`/`varm`/`obsp`/`varp`/`layers` element raises an error instead of crashing.
- `read_mtx`:
  - Skew-symmetric files are detected (they were read as symmetric, with the wrong sign on mirrored entries).
  - `double` and `pattern` files are supported.
  - Sorted reading keeps empty rows instead of dropping them, and rejects symmetric files instead of reading them wrong.
- Stepped slices whose span isn’t a multiple of the step get the right length (`0:5:2` has 3 elements, not 2).

## [0.6.3](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.6.2...anndata_rs-v0.6.3) - 2026-11-25

### Added

- anndata 0.13 compat ([#69](https://github.com/scverse/anndata-rs/pull/69))

### Fixed

- don’t panic when trying to convert out-of-range integers ([#65](https://github.com/scverse/anndata-rs/pull/65))

## [0.6.2](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.6.1...anndata_rs-v0.6.2) - 2026-11-25

### Other

- narrow core Polars feature set ([#43](https://github.com/scverse/anndata-rs/pull/43))

## [0.6.1](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.6.0...anndata_rs-v0.6.1) - 2026-10-28

### Added

- bump polars 0.53 -> 0.55.2 ([#41](https://github.com/scverse/anndata-rs/pull/41))

### Fixed

- `obsm` `data frame` have correct indices for python ([#44](https://github.com/scverse/anndata-rs/pull/44))

## [0.6.0](https://github.com/scverse/anndata-rs/releases/tag/anndata_rs-v0.6.0) - 2026-06-22

Earlier changes are only recorded in the git history.

### Added

- 1GB zarr shard defaults ([#22](https://github.com/scverse/anndata-rs/pull/22))

### Other

- Allow any index type when creating sparse matrix ([#18](https://github.com/scverse/anndata-rs/pull/18))
