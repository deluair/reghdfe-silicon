"""4-way benchmark harness for reghdfe-silicon on Apple Silicon.

Compares:
  1. raw_arm64          (build/silicon_reghdfe)
  2. c_o3               (build/c_reghdfe)
  3. python_pyfixest    (baselines/python/bench_pyfixest.py)
  4. python_scipy_sparse (baselines/python/bench_scipy_sparse.py)

Measures:
  - Real on-disk footprint (bytes / KiB / MiB)
  - End-to-end process wall-clock latency (perf_counter_ns)
  - Peak RSS memory (/usr/bin/time -l maximum resident set size)
  - Numerical accuracy vs pyfixest (max |diff| on beta, se_crv1, r2_full, r2_within)

Writes benchmarks/results_apple_m5.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DATA_DIR = REPO_ROOT / "data"
BASELINES_DIR = REPO_ROOT / "baselines"
OUTPUT_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"

HDR_FMT = "<8s5Q"
WORKLOAD_1M_PATH = Path("/tmp/c2s_hdfe_1m.bin")
MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)

PYFIXEST_STACK_PKGS = [
    "pyfixest",
    "numpy",
    "pandas",
    "scipy",
    "numba",
    "llvmlite",
    "formulaic",
]
SCIPY_STACK_PKGS = ["numpy", "scipy"]


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            out[k.strip()] = float(v.strip())
        except ValueError:
            pass
    return out


def compute_accuracy(kv: dict[str, float], ref: dict[str, float], k_cols: int) -> dict[str, float]:
    beta_diffs = [abs(kv[f"BETA_{j}"] - ref[f"BETA_{j}"]) for j in range(k_cols)]
    se_diffs = [abs(kv[f"SE_CRV1_{j}"] - ref[f"SE_CRV1_{j}"]) for j in range(k_cols)]
    return {
        "max_beta_diff": max(beta_diffs),
        "max_se_crv1_diff": max(se_diffs),
        "r2_full_diff": abs(kv["R2_FULL"] - ref["R2_FULL"]),
        "r2_within_diff": abs(kv["R2_WITHIN"] - ref["R2_WITHIN"]),
    }


def resolve_uv_python(with_pkgs: list[str]) -> str:
    cmd = [
        "uv",
        "run",
        "--with",
        ",".join(with_pkgs),
        "python3",
        "-c",
        "import sys; print(sys.executable)",
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return out.splitlines()[-1].strip()


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total


def measure_python_stack_footprint(python_exe: str, pkg_names: list[str]) -> dict[str, Any]:
    script = """
import importlib.metadata as md, json, os, sys
pkgs = json.loads(sys.argv[1])
site_pkgs = {}
for p in pkgs:
    try:
        dist = md.distribution(p)
    except md.PackageNotFoundError:
        continue
    sz = 0
    files = dist.files or []
    for f in files:
        try:
            fp = dist.locate_file(f)
            if os.path.isfile(fp):
                sz += os.path.getsize(fp)
        except OSError:
            pass
    site_pkgs[p] = {"version": dist.version, "bytes": sz}

# Also measure total site-packages size in this environment
total_env = 0
seen = set()
for sp in sys.path:
    if not sp or "site-packages" not in sp or not os.path.isdir(sp):
        continue
    rp = os.path.realpath(sp)
    if rp in seen:
        continue
    seen.add(rp)
    for root, _, files in os.walk(rp):
        for fn in files:
            try:
                total_env += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
print(json.dumps({"packages": site_pkgs, "total_site_packages_bytes": total_env}))
"""
    raw = subprocess.check_output([python_exe, "-c", script, json.dumps(pkg_names)], text=True)
    info = json.loads(raw)
    named_bytes = sum(v["bytes"] for v in info["packages"].values())
    return {
        "named_stack_bytes": named_bytes,
        "named_stack_mib": named_bytes / (1024 * 1024),
        "total_site_packages_bytes": info["total_site_packages_bytes"],
        "total_site_packages_mib": info["total_site_packages_bytes"] / (1024 * 1024),
        "packages": {
            k: {"version": v["version"], "mib": v["bytes"] / (1024 * 1024)}
            for k, v in info["packages"].items()
        },
    }


def generate_1m_dataset(python_exe: str, out_path: Path) -> dict[str, Any]:
    """Generate deterministic 1,000,000-row x 15,000-FE panel (K=5, G_cl=2,000)."""
    gen_code = """
import struct, sys, numpy as np
out_path = sys.argv[1]
N = 1_000_000
K = 5
G1 = 10_000
G2 = 5_000
G_cl = 2_000
rng = np.random.default_rng(20261224)

# Balanced backbone + random mixing guarantees connected graph and >=2 rows/FE
fe1 = (np.arange(N, dtype=np.uint32) % G1)
fe2 = ((np.arange(N, dtype=np.uint32) + (np.arange(N, dtype=np.uint32) // G1) * 37) % G2)
perm = rng.permutation(N)
fe2 = fe2[perm]
cl = rng.integers(0, G_cl, size=N, dtype=np.uint32)

# Verify no singletons exist
assert int(np.bincount(fe1, minlength=G1).min()) >= 2
assert int(np.bincount(fe2, minlength=G2).min()) >= 2
assert int(np.bincount(cl, minlength=G_cl).min()) >= 2

alpha = rng.normal(0.0, 1.5, size=G1)
gamma = rng.normal(0.0, 1.2, size=G2)
beta_true = np.array([0.45, -0.30, 0.80, 0.15, -0.55], dtype=np.float64)

X = np.empty((K, N), dtype=np.float64)
for j in range(K):
    scale = 0.8 + 0.25 * j
    X[j] = rng.normal(0.0, scale, size=N) + 0.25 * alpha[fe1] - 0.15 * gamma[fe2]

cl_shock = rng.normal(0.0, 0.35, size=G_cl)
eps = rng.normal(0.0, 1.0, size=N) + cl_shock[cl]
y = alpha[fe1] + gamma[fe2] + (beta_true @ X) + eps

with open(out_path, "wb") as f:
    f.write(struct.pack("<8s5Q", b"C2SHDF01", N, K, G1, G2, G_cl))
    f.write(y.astype("<f8", copy=False).tobytes())
    f.write(X.astype("<f8", copy=False).tobytes())
    f.write(fe1.astype("<u4", copy=False).tobytes())
    f.write(fe2.astype("<u4", copy=False).tobytes())
    f.write(cl.astype("<u4", copy=False).tobytes())
"""
    subprocess.check_call([python_exe, "-c", gen_code, str(out_path)])
    return {
        "name": "stress_1m_15k_fe",
        "label": "Synthetic 1M × 15k FE Panel",
        "path": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "N": 1_000_000,
        "K": 5,
        "G1": 10_000,
        "G2": 5_000,
        "G_cl": 2_000,
    }


def run_timed(cmd: list[str], warmup: int, repeats: int) -> dict[str, Any]:
    # Warmup (also captures stdout)
    last_stdout = ""
    for _ in range(max(1, warmup)):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        last_stdout = res.stdout

    # Exact high-resolution end-to-end process timings (ms)
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
        last_stdout = res.stdout

    # Dedicated /usr/bin/time -l run for kernel Peak RSS (bytes)
    rss_res = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    maxrss_bytes = int(m.group(1))
    # On macOS /usr/bin/time -l reports maximum resident set size in bytes.
    kv = parse_kv(last_stdout)
    return {
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "all_ms": [round(t, 4) for t in times_ms],
        "peak_rss_bytes": maxrss_bytes,
        "peak_rss_mib": maxrss_bytes / (1024 * 1024),
        "kv": kv,
    }


def get_machine_info(pf_python: str) -> dict[str, str]:
    def safe_cmd(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True).strip()
        except Exception:
            return "unknown"

    chip = safe_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    mem_bytes = safe_cmd(["sysctl", "-n", "hw.memsize"])
    mem_gb = f"{int(mem_bytes) / (1024**3):.0f} GB" if mem_bytes.isdigit() else "unknown"
    os_ver = f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
    clang_ver = safe_cmd(["clang", "--version"]).splitlines()[0]
    py_ver = safe_cmd([pf_python, "-c", "import platform; print(platform.python_version())"])
    pf_ver = safe_cmd([pf_python, "-c", "import pyfixest; print(pyfixest.__version__)"])
    sp_ver = safe_cmd([pf_python, "-c", "import scipy; print(scipy.__version__)"])
    np_ver = safe_cmd([pf_python, "-c", "import numpy; print(numpy.__version__)"])
    return {
        "chip": chip,
        "memory": mem_gb,
        "os": os_ver,
        "clang": clang_ver,
        "python": py_ver,
        "pyfixest": pf_ver,
        "scipy": sp_ver,
        "numpy": np_ver,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way reghdfe-silicon benchmark suite")
    parser.add_argument("--allow-partial", action="store_true", help="Skip raw_arm64 if missing")
    parser.add_argument("--output", type=Path, default=OUTPUT_JSON)
    args = parser.parse_args()

    silicon_bin = BUILD_DIR / "silicon_reghdfe"
    c_bin = BUILD_DIR / "c_reghdfe"
    if not c_bin.exists():
        raise FileNotFoundError(f"Missing C binary: {c_bin}")
    if not silicon_bin.exists() and not args.allow_partial:
        raise FileNotFoundError(f"Missing ARM64 binary: {silicon_bin}")

    # Use active Python interpreter directly (excludes uv wrapper overhead)
    print("[setup] Using active Python environment:", sys.executable, flush=True)
    pf_python = sys.executable
    sp_python = sys.executable

    # Footprints
    print("[setup] Measuring deployable on-disk footprints...", flush=True)
    pf_fp = measure_python_stack_footprint(pf_python, PYFIXEST_STACK_PKGS)
    sp_fp = measure_python_stack_footprint(sp_python, SCIPY_STACK_PKGS)

    footprints: dict[str, Any] = {
        "c_o3": {
            "label": "C -O3 (clang)",
            "bytes": c_bin.stat().st_size,
            "kib": c_bin.stat().st_size / 1024,
            "mib": c_bin.stat().st_size / (1024 * 1024),
        },
        "python_scipy_sparse": {
            "label": "Python scipy.sparse (numpy+scipy)",
            "bytes": sp_fp["named_stack_bytes"],
            "kib": sp_fp["named_stack_bytes"] / 1024,
            "mib": sp_fp["named_stack_mib"],
            "total_site_packages_mib": sp_fp["total_site_packages_mib"],
            "packages": sp_fp["packages"],
        },
        "python_pyfixest": {
            "label": "Python pyfixest stack (core deps)",
            "bytes": pf_fp["named_stack_bytes"],
            "kib": pf_fp["named_stack_bytes"] / 1024,
            "mib": pf_fp["named_stack_mib"],
            "total_site_packages_mib": pf_fp["total_site_packages_mib"],
            "packages": pf_fp["packages"],
        },
    }
    if silicon_bin.exists():
        footprints["raw_arm64"] = {
            "label": "Raw ARM64 Mach-O",
            "bytes": silicon_bin.stat().st_size,
            "kib": silicon_bin.stat().st_size / 1024,
            "mib": silicon_bin.stat().st_size / (1024 * 1024),
        }

    # Prepare workloads
    pw_path = DATA_DIR / "portwatch_hdfe_80k.bin"
    with open(pw_path, "rb") as f:
        _magic, pw_n, pw_k, pw_g1, pw_g2, pw_gcl = struct.unpack(HDR_FMT, f.read(48))

    workload_a = {
        "name": "portwatch_80k",
        "label": "IMF PortWatch 80k Panel",
        "path": str(pw_path),
        "size_bytes": pw_path.stat().st_size,
        "N": pw_n,
        "K": pw_k,
        "G1": pw_g1,
        "G2": pw_g2,
        "G_cl": pw_gcl,
    }

    impls: list[tuple[str, list[str], int, int, int, int]] = []
    # (name, prefix_cmd, warmup_80k, rep_80k, warmup_1m, rep_1m)
    if silicon_bin.exists():
        impls.append(("raw_arm64", [str(silicon_bin)], 2, 7, 1, 5))
    impls.append(("c_o3", [str(c_bin)], 2, 7, 1, 5))
    impls.append(
        ("python_pyfixest", [pf_python, str(BASELINES_DIR / "python" / "bench_pyfixest.py")], 1, 3, 1, 2)
    )
    impls.append(
        (
            "python_scipy_sparse",
            [sp_python, str(BASELINES_DIR / "python" / "bench_scipy_sparse.py")],
            1,
            3,
            1,
            2,
        )
    )

    results_workloads: dict[str, Any] = {}
    tmp_path = Path(tempfile.gettempdir()) / WORKLOAD_1M_PATH.name

    try:
        print("[workload B] Generating deterministic 1M-row x 15k-FE panel in /tmp...", flush=True)
        workload_b = generate_1m_dataset(sp_python, tmp_path)

        for wl in (workload_a, workload_b):
            print(
                f"\n=== Benchmarking {wl['label']} (N={wl['N']:,}, G1={wl['G1']:,}, G2={wl['G2']:,}) ===",
                flush=True,
            )
            wl_res: dict[str, Any] = {}
            is_large = wl["N"] >= 500_000

            for name, prefix_cmd, w80, r80, w1m, r1m in impls:
                w = w1m if is_large else w80
                r = r1m if is_large else r80
                cmd = [*prefix_cmd, wl["path"]]
                print(f"  running {name} (warmup={w}, repeats={r})...", flush=True)
                res = run_timed(cmd, warmup=w, repeats=r)
                print(
                    f"    median={res['median_ms']:.2f} ms  peak_rss={res['peak_rss_mib']:.2f} MiB",
                    flush=True,
                )
                wl_res[name] = res

            ref_kv = wl_res["python_pyfixest"]["kv"]
            pf_ms = wl_res["python_pyfixest"]["median_ms"]
            for name, res in wl_res.items():
                res["speedup_vs_pyfixest"] = pf_ms / res["median_ms"]
                res["accuracy_vs_pyfixest"] = compute_accuracy(res["kv"], ref_kv, wl["K"])

            # Store summary without dumping full duplicate kv dicts except key diagnostics
            cleaned: dict[str, Any] = {}
            for name, res in wl_res.items():
                kv = res["kv"]
                cleaned[name] = {
                    "median_ms": res["median_ms"],
                    "min_ms": res["min_ms"],
                    "max_ms": res["max_ms"],
                    "all_ms": res["all_ms"],
                    "peak_rss_bytes": res["peak_rss_bytes"],
                    "peak_rss_mib": res["peak_rss_mib"],
                    "speedup_vs_pyfixest": res["speedup_vs_pyfixest"],
                    "accuracy_vs_pyfixest": res["accuracy_vs_pyfixest"],
                    "n_eff": int(kv["N_EFF"]) if "N_EFF" in kv else None,
                    "map_iters": int(kv["MAP_ITERS"]) if "MAP_ITERS" in kv else None,
                    "r2_full": kv.get("R2_FULL"),
                    "r2_within": kv.get("R2_WITHIN"),
                    "betas": [kv[f"BETA_{j}"] for j in range(wl["K"])],
                    "se_crv1": [kv[f"SE_CRV1_{j}"] for j in range(wl["K"])],
                }

            wl_path = Path(wl["path"])
            try:
                portable_path = str(wl_path.relative_to(REPO_ROOT))
            except ValueError:
                portable_path = f"/tmp/{wl_path.name}"
            results_workloads[wl["name"]] = {
                "meta": {**wl, "path": portable_path},
                "implementations": cleaned,
            }
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
            print(f"[cleanup] Deleted {tmp_path}", flush=True)

    payload = {
        "machine": get_machine_info(pf_python),
        "footprints": footprints,
        "workloads": results_workloads,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[done] Wrote {args.output}")


if __name__ == "__main__":
    main()
