# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.4](https://github.com/scverse/anndata-rs/compare/anndata_rs-v0.6.3...anndata_rs-v0.6.4) - 2026-12-17

### Fixed

- Performance and Storage Improvements ([#73](https://github.com/scverse/anndata-rs/pull/73))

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
