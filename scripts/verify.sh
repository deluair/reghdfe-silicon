#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Checking zero .github/workflows..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi

echo "[2/6] Emitting build/silicon_reghdfe..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_reghdfe.py

echo "[3/6] Compiling build/c_reghdfe..."
clang -O3 -mcpu=native -lm baselines/c/reghdfe.c -o build/c_reghdfe

echo "[4/6] Running ruff check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ tests/

echo "[5/6] Running pytest..."
PYTHONPATH=. uv run --with numpy,pytest pytest -q

echo "[6/6] Verifying data/manifest.json SHA-256 receipts..."
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    path = pathlib.Path(entry["file"])
    if not path.is_file():
        print(f"ERROR: Missing manifest file {path}", file=sys.stderr)
        sys.exit(1)
    actual_size = path.stat().st_size
    if actual_size != entry["size_bytes"]:
        print(
            f"ERROR: Size mismatch for {path}: {actual_size} != {entry['size_bytes']}",
            file=sys.stderr,
        )
        sys.exit(1)
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != entry["sha256"]:
        print(
            f"ERROR: SHA-256 mismatch for {path}: {actual_sha} != {entry['sha256']}",
            file=sys.stderr,
        )
        sys.exit(1)
print(f"Verified {len(manifest['files'])} dataset manifest SHA-256 receipts.")
EOF

echo "ALL CHECKS PASSED."
