#!/usr/bin/env bash
# Makes the wheels for Linux and the source archive: ./build_wheels.sh [<folder>], or in dist/
# Before the first time: pip install --group wheels
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$here/dist}")
cd "$here"
targets=(x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu)
rustup target add "${targets[@]}"

# Without this, the paths of this computer are in the wheels, and another folder gives other bytes.
root=$(cd ../../.. && pwd)
rust=$(rustc --print sysroot)
flags=(
  "--remap-path-prefix=$root=/moonlet"
  "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
  "--remap-path-prefix=$rust=/rust"
)
CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f'; echo "${flags[*]}")
export CARGO_ENCODED_RUSTFLAGS

for target in "${targets[@]}"; do
  # as old as what the wheels of PyTorch need. zig links for that glibc, whatever this computer has
  maturin build --release --locked --zig --compatibility manylinux_2_28 --compression-level 9 --target "$target" --out "$out"
done
maturin sdist --out "$out"
