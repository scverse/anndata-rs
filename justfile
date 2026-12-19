# just manual: https://github.com/casey/just/#readme

_default:
    @just --list

# Build the Python package into .venv, with type stubs (like the CI wheels)
venv:
    uv venv --allow-existing
    maturin develop --uv -m python/Cargo.toml -G test,docs --generate-stubs

# Format and lint everything (ruff, pyproject-fmt, cargo fmt, clippy)
lint:
    prek run --all-files

test-rs:
    cargo test --all-targets
    cargo test --doc  # `--all-targets` skips doctests

test-py: venv
    uv run --no-sync pytest python/tests

test: test-rs test-py

docs: venv
    uv run --no-sync sphinx-build -M html python/docs python/docs/_build -W
