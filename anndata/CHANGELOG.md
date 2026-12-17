# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0](https://github.com/scverse/anndata-rs/compare/anndata-v0.8.2...anndata-v0.9.0) - 2026-12-17

### Fixed

- Performance and Storage Improvements ([#73](https://github.com/scverse/anndata-rs/pull/73))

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
