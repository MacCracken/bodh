.PHONY: check fmt clippy test nostd audit deny bench coverage build doc clean

check: fmt clippy test nostd audit deny doc

fmt:
	cargo fmt --all -- --check

clippy:
	cargo clippy --all-features --all-targets -- -D warnings
	cargo clippy --no-default-features --all-targets -- -D warnings

test:
	cargo test --all-features
	cargo test --no-default-features

nostd:
	cargo build --lib --no-default-features --target thumbv7em-none-eabihf
	cargo build --lib --target wasm32-unknown-unknown

audit:
	cargo audit

deny:
	cargo deny check

bench:
	./scripts/bench-history.sh

coverage:
	cargo llvm-cov --all-features --html --output-dir coverage/

build:
	cargo build --release --all-features

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features

clean:
	cargo clean
