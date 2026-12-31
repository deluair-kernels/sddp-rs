#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$CARGO_TARGET_DIR/uv-cache}"
unset PYTHONOPTIMIZE
if compgen -G '.github/workflows/*.yml' || compgen -G '.github/workflows/*.yaml' ||
    git ls-files | grep -E '(^\.github/workflows/.*\.ya?ml$|(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.(DONE|dta|log)|target/.*|__pycache__/.*)$)'; then
    echo "Hosted CI or runner artifacts detected" >&2
    exit 1
fi
cargo fmt --check
cargo clippy --release --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
case "$(uname -m)" in
    arm64|aarch64) arch=-mcpu=native ;;
    *) arch=-march=native ;;
esac
flags=(-std=c11 -Wall -Wextra -Werror -O3 "$arch" -pthread)
export SDDP_CFLAGS="${flags[*]}"
clang "${flags[@]}" benchmarks/reference.c -lm -o target/reference
if [[ -n "${SDDP_PYTHON:-}" ]]; then
    "$SDDP_PYTHON" benchmarks/check.py
elif [[ -x /tmp/sota-venv/bin/python ]]; then
    /tmp/sota-venv/bin/python benchmarks/check.py
else
    uv run --no-project --python 3.12 --with scipy --with statsmodels python benchmarks/check.py
fi
git diff --check
