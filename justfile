# zenpsy justfile

apidoc_toolchain := "nightly-2026-10-06"

ci: fmt clippy test

fmt:
    cargo fmt --all -- --check
    cargo fmt --manifest-path examples/zenpsy-examples/Cargo.toml -- --check

clippy:
    cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
    cargo clippy --locked -p zenpsy-api --all-targets --no-default-features -- -D warnings
    cargo clippy --locked -p zenpsy-runner --all-targets --no-default-features -- -D warnings

test:
    cargo test --locked -p zenpsy-api --no-default-features
    cargo test --locked -p zenpsy-runner --no-default-features
    cargo test --locked --workspace --all-features
    cargo test --locked --workspace --doc --all-features

examples:
    cargo clippy --locked --manifest-path examples/zenpsy-examples/Cargo.toml --all-targets -- -D warnings
    cargo run --locked --manifest-path examples/zenpsy-examples/Cargo.toml --example generic_scoring
    cargo run --locked --manifest-path examples/zenpsy-examples/Cargo.toml --example butteraugli_adapter
    cargo run --locked --manifest-path examples/zenpsy-examples/Cargo.toml --example cms_convert

api-doc:
    ZEN_API_DOC_TOOLCHAIN={{apidoc_toolchain}} cargo test --manifest-path apidoc/Cargo.toml

api-doc-check:
    ZEN_API_DOC=check ZEN_API_DOC_TOOLCHAIN={{apidoc_toolchain}} cargo test --manifest-path apidoc/Cargo.toml
