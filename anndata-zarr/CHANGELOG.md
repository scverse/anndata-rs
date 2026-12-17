# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0](https://github.com/scverse/anndata-rs/compare/anndata-zarr-v0.2.3...anndata-zarr-v0.3.0) - 2026-12-17

Performance and storage improvements ([#73](https://github.com/scverse/anndata-rs/pull/73)).

### Changed (breaking)

- Updated for `anndata` 0.9 and its new sparse types.

### Added

- Can open cloud and remote stores via `object_store`: `s3://`, `http(s)://`, plus GCP and Azure support.
  New dependencies: `object_store`, `zarrs_object_store`, `tokio`, `url`.

## [0.2.3](https://github.com/scverse/anndata-rs/compare/anndata-zarr-v0.2.2...anndata-zarr-v0.2.3) - 2026-11-25

### Other

- update repository URL to scverse/anndata-rs ([#69](https://github.com/scverse/anndata-rs/pull/69))

## [0.2.1](https://github.com/scverse/anndata-rs/compare/anndata-zarr-v0.2.0...anndata-zarr-v0.2.1) - 2026-10-28

### Other

- updated the following local packages: anndata
