#!/usr/bin/env bash
# Do the proved rules and `moonlet check` say the same? Asks both about the same random programs.
# usage: proofs/compare.sh [<seed> [<number of programs>]]        needs Lean, Rust and Python; MOONLET=<path> takes a built moonlet
set -euo pipefail
MOONLET=${MOONLET:+$(realpath "$MOONLET")}
cd "$(dirname "$0")"
lake build --quiet
if [ -z "$MOONLET" ]; then
  # not the `moonlet` on PATH, which can be of another version
  cargo build --quiet --release --locked --bin moonlet
  MOONLET=$(cargo metadata --format-version 1 --no-deps --locked | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/moonlet
fi
export MOONLET
exec python3 -B compare/compare.py "$@"
