#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RAYON_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$CARGO_TARGET_DIR/uv-cache}"
cargo fmt --check
cargo test --release --locked
cargo build --release --locked --bins
clang -std=c11 -Wall -Wextra -Werror -O3 benchmarks/reference.c -o target/reference
uv run --no-project --python "${SDDP_PYTHON:-3.12}" --with scipy python benchmarks/check.py
if compgen -G '.github/workflows/*.yml' || compgen -G '.github/workflows/*.yaml' ||
    git ls-files | grep -E '(^\.github/workflows/.*\.ya?ml$|(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE)$)'; then
    echo "Hosted CI or runner artifacts detected" >&2
    exit 1
fi
