"""Numerical & structural parity tests for build/silicon_reghdfe vs pyfixest 0.70.1."""

from __future__ import annotations

import json
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_reghdfe"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
TOL = 1e-7


def _load_manifest_entry(rel_path: str) -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if entry["file"] == rel_path:
            return entry["reference_pyfixest"]
    raise KeyError(f"Manifest entry not found for {rel_path}")


def _parse_kv(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        kv[key.strip()] = val.strip()
    return kv


def _extract_vec(kv: dict[str, str], prefix: str, k: int) -> list[float]:
    if f"{prefix}_0" in kv:
        return [float(kv[f"{prefix}_{i}"]) for i in range(k)]
    if prefix in kv:
        parts = [p.strip() for p in kv[prefix].replace(",", " ").split() if p.strip()]
        assert len(parts) == k, f"Expected {k} values for {prefix}, got {parts}"
        return [float(p) for p in parts]
    raise KeyError(f"Missing vector key {prefix} (or {prefix}_0..{prefix}_{k - 1}) in {sorted(kv)}")


def _assert_vec_close(actual: list[float], expected: list[float], label: str, tol: float = TOL) -> None:
    assert len(actual) == len(expected), f"{label} length mismatch: {len(actual)} != {len(expected)}"
    for i, (a, e) in enumerate(zip(actual, expected)):
        diff = abs(a - e)
        assert diff < tol, f"{label}[{i}] mismatch: actual={a:.12f}, expected={e:.12f}, diff={diff:.3e}"


def test_portwatch_hdfe_80k_parity() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY} (run scripts/verify.sh to emit it)"
    data_path = REPO_ROOT / "data" / "portwatch_hdfe_80k.bin"
    ref = _load_manifest_entry("data/portwatch_hdfe_80k.bin")

    proc = subprocess.run([str(BINARY), str(data_path)], capture_output=True, text=True, check=True)
    kv = _parse_kv(proc.stdout)

    assert int(kv["N_EFF"]) == 80332
    assert int(kv["N_DROPPED_SINGLETONS"]) == 0
    assert int(kv["G1_ACTIVE"]) == 28
    assert int(kv["G2_ACTIVE"]) == 2869
    assert int(kv["N_COMPONENTS"]) == 1
    assert int(kv["DF_A"]) == 2896
    assert int(kv["G_CL_ACTIVE"]) == 2660

    k = ref["K"]
    _assert_vec_close(_extract_vec(kv, "BETA", k), ref["betas"], "BETA")
    _assert_vec_close(_extract_vec(kv, "SE_IID", k), ref["se_iid"], "SE_IID")
    _assert_vec_close(_extract_vec(kv, "SE_HC1", k), ref["se_hc1"], "SE_HC1")
    _assert_vec_close(_extract_vec(kv, "SE_CRV1", k), ref["se_crv1"], "SE_CRV1")
    _assert_vec_close(_extract_vec(kv, "TSTAT_CRV1", k), ref["tstat_crv1"], "TSTAT_CRV1")

    assert abs(float(kv["R2_FULL"]) - ref["r2_full"]) < TOL
    assert abs(float(kv["R2_WITHIN"]) - ref["r2_within"]) < TOL


def test_edge_singletons_components_parity() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY} (run scripts/verify.sh to emit it)"
    data_path = REPO_ROOT / "data" / "edge_singletons_components.bin"
    ref = _load_manifest_entry("data/edge_singletons_components.bin")

    proc = subprocess.run([str(BINARY), str(data_path)], capture_output=True, text=True, check=True)
    kv = _parse_kv(proc.stdout)

    assert int(kv["N_INPUT"]) == 704
    assert int(kv["N_EFF"]) == 700
    assert int(kv["N_DROPPED_SINGLETONS"]) == 4
    assert int(kv["N_COMPONENTS"]) == 2

    k = ref["K"]
    _assert_vec_close(_extract_vec(kv, "BETA", k), ref["betas"], "BETA")
    # Exact graph-rank DoF on 2 disconnected components is df_a = 18 + 35 - 2 = 51 (dof = 644),
    # whereas pyfixest 0.70.1 uses heuristic G1 + G2 - 1 = 52 (dof = 643).
    assert int(kv["DF_A"]) == 51
    assert int(kv["DF_A_NON_NESTED"]) == 35
    exact_iid_ref = [se * ((643.0 / 644.0) ** 0.5) for se in ref["se_iid"]]
    _assert_vec_close(_extract_vec(kv, "SE_IID", k), exact_iid_ref, "SE_IID")
    _assert_vec_close(_extract_vec(kv, "SE_CRV1", k), ref["se_crv1"], "SE_CRV1")

    assert abs(float(kv["R2_FULL"]) - ref["r2_full"]) < TOL
    assert abs(float(kv["R2_WITHIN"]) - ref["r2_within"]) < TOL


def test_cli_error_handling() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY} (run scripts/verify.sh to emit it)"

    no_args = subprocess.run([str(BINARY)], capture_output=True, text=True)
    assert no_args.returncode == 1, f"Expected exit 1 with no args, got {no_args.returncode}"

    missing = REPO_ROOT / "data" / "does_not_exist_fixture.bin"
    bad_path = subprocess.run([str(BINARY), str(missing)], capture_output=True, text=True)
    assert bad_path.returncode == 2, f"Expected exit 2 with missing path, got {bad_path.returncode}"
