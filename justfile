# just manual: https://github.com/casey/just/#readme

_default:
    @just --list

watch:
    cargo watch -s 'just doc' -s 'just fmt'

# Build package
build:
    cargo hack --feature-powerset build --verbose

# Runs clippy on the sources
check:
    cargo hack --feature-powerset clippy --locked -- -D warnings

# sync virtual environment
venv *args:
    uv venv --allow-existing
    cargo run --bin stub_gen --features stub-gen
    maturin develop --uv -G test {{args}}

# Runs unit tests
test: test-rs test-py
# venv: pyo3-ffi's build script needs the interpreter $VIRTUAL_ENV points to
test-rs: venv
    cargo hack --feature-powerset --skip=extension-module test --locked
test-py: venv
    uv run --no-sync pytest -v

# Build documentation
doc:
    RUSTDOCFLAGS="-Dwarnings -Z unstable-options --enable-index-page" cargo +nightly doc --all-features

# Format code
fmt *args:
    cargo fmt {{args}}

# Run benchmarks (walltime, locally)
bench: (venv "--release")
    uv run --no-sync pytest tests/test_bench.py --codspeed
