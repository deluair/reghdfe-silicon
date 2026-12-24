"""SciPy sparse dummy-matrix FWL 2-way HDFE baseline reading C2SHDF01."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsqr

HDR_FMT = "<8s5Q"
HDR_SIZE = struct.calcsize(HDR_FMT)


def read_c2shdf01(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    data = path.read_bytes()
    magic, n, k, _g1, _g2, _g_cl = struct.unpack_from(HDR_FMT, data, 0)
    if magic != b"C2SHDF01":
        raise ValueError(f"Invalid magic: {magic!r}")
    expected = HDR_SIZE + (1 + k) * n * 8 + 3 * n * 4
    if len(data) != expected:
        raise ValueError(f"Size mismatch: got {len(data)}, expected {expected}")

    off = HDR_SIZE
    y = np.frombuffer(data, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    x = np.frombuffer(data, dtype="<f8", count=k * n, offset=off).reshape(k, n).copy()
    off += k * n * 8
    fe1 = np.frombuffer(data, dtype="<u4", count=n, offset=off).copy()
    off += n * 4
    fe2 = np.frombuffer(data, dtype="<u4", count=n, offset=off).copy()
    off += n * 4
    cl = np.frombuffer(data, dtype="<u4", count=n, offset=off).copy()
    return y, x, fe1, fe2, cl, int(k)


def drop_singletons(
    fe1: np.ndarray, fe2: np.ndarray
) -> tuple[np.ndarray, int]:
    mask = np.ones(len(fe1), dtype=bool)
    while True:
        idx = np.flatnonzero(mask)
        f1 = fe1[idx]
        f2 = fe2[idx]
        c1 = np.bincount(f1)
        c2 = np.bincount(f2)
        keep = (c1[f1] > 1) & (c2[f2] > 1)
        if np.all(keep):
            break
        mask[idx[~keep]] = False
    return mask, int(np.sum(~mask))


def is_nested_in_cluster(fe: np.ndarray, cl: np.ndarray) -> bool:
    order = np.argsort(fe, kind="mergesort")
    f_s = fe[order]
    c_s = cl[order]
    same_fe = f_s[1:] == f_s[:-1]
    return bool(np.all(c_s[1:][same_fe] == c_s[:-1][same_fe]))


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <input.bin>", file=sys.stderr)
        sys.exit(1)

    y, x, fe1, fe2, cl, k = read_c2shdf01(Path(sys.argv[1]))
    n_input = len(y)

    mask, n_dropped = drop_singletons(fe1, fe2)
    y = y[mask]
    x = x[:, mask].T  # (n_eff, k)
    _, fe1 = np.unique(fe1[mask], return_inverse=True)
    _, fe2 = np.unique(fe2[mask], return_inverse=True)
    _, cl = np.unique(cl[mask], return_inverse=True)

    n_eff = len(y)
    g1_act = int(fe1.max()) + 1
    g2_act = int(fe2.max()) + 1
    g_cl_act = int(cl.max()) + 1

    # Sparse bipartite adjacency for exact connected components
    ones = np.ones(n_eff, dtype=np.float64)
    adj_bi = sparse.csr_matrix((ones, (fe1, fe2)), shape=(g1_act, g2_act))
    n_comp, _ = connected_components(
        sparse.bmat([[None, adj_bi], [adj_bi.T, None]], format="csr"),
        directed=False,
    )
    df_a = g1_act + g2_act - int(n_comp)

    fe1_nested = is_nested_in_cluster(fe1, cl)
    fe2_nested = is_nested_in_cluster(fe2, cl)
    if fe1_nested and fe2_nested:
        df_a_non_nested = 0
    elif fe1_nested:
        df_a_non_nested = g2_act
    elif fe2_nested:
        df_a_non_nested = g1_act
    else:
        df_a_non_nested = df_a

    # Build sparse dummy indicator matrix D = [D1, D2] and demean via LSQR
    rows = np.arange(n_eff, dtype=np.int32)
    d1 = sparse.csr_matrix((ones, (rows, fe1)), shape=(n_eff, g1_act))
    d2 = sparse.csr_matrix((ones, (rows, fe2)), shape=(n_eff, g2_act))
    d_mat = sparse.hstack([d1, d2], format="csr")

    sst = float(np.sum((y - np.mean(y)) ** 2))

    y_hat_fe = d_mat @ lsqr(d_mat, y, atol=1e-12, btol=1e-12, iter_lim=2000)[0]
    y_tilde = y - y_hat_fe

    x_tilde = np.empty_like(x)
    for j in range(k):
        xj = x[:, j]
        x_hat_fe = d_mat @ lsqr(d_mat, xj, atol=1e-12, btol=1e-12, iter_lim=2000)[0]
        x_tilde[:, j] = xj - x_hat_fe

    xtx = x_tilde.T @ x_tilde
    xtx_inv = np.linalg.inv(xtx)
    beta = xtx_inv @ (x_tilde.T @ y_tilde)

    resid = y_tilde - x_tilde @ beta
    rss = float(np.sum(resid**2))
    sst_within = float(np.sum(y_tilde**2))
    r2_full = 1.0 - rss / sst if sst > 0 else 0.0
    r2_within = 1.0 - rss / sst_within if sst_within > 0 else 0.0

    dof_resid = n_eff - k - df_a
    s2 = rss / dof_resid
    se_iid = np.sqrt(np.diag(s2 * xtx_inv))

    meat_hc1 = (x_tilde * (resid**2)[:, None]).T @ x_tilde
    v_hc1 = (n_eff / dof_resid) * (xtx_inv @ meat_hc1 @ xtx_inv)
    se_hc1 = np.sqrt(np.diag(v_hc1))

    scores = np.zeros((g_cl_act, k), dtype=np.float64)
    np.add.at(scores, cl, x_tilde * resid[:, None])
    meat_crv = scores.T @ scores
    ssc_crv = ((n_eff - 1) / (n_eff - k - df_a_non_nested)) * (g_cl_act / (g_cl_act - 1))
    v_crv = ssc_crv * (xtx_inv @ meat_crv @ xtx_inv)
    se_crv1 = np.sqrt(np.diag(v_crv))
    tstat_crv1 = beta / se_crv1

    print(f"N_INPUT={n_input}")
    print(f"N_EFF={n_eff}")
    print(f"N_DROPPED_SINGLETONS={n_dropped}")
    print(f"G1_ACTIVE={g1_act}")
    print(f"G2_ACTIVE={g2_act}")
    print(f"N_COMPONENTS={n_comp}")
    print(f"DF_A={df_a}")
    print(f"DF_A_NON_NESTED={df_a_non_nested}")
    print(f"G_CL_ACTIVE={g_cl_act}")
    print(f"R2_FULL={r2_full:.15g}")
    print(f"R2_WITHIN={r2_within:.15g}")
    for j in range(k):
        print(f"BETA_{j}={beta[j]:.15g}")
    for j in range(k):
        print(f"SE_IID_{j}={se_iid[j]:.15g}")
    for j in range(k):
        print(f"SE_HC1_{j}={se_hc1[j]:.15g}")
    for j in range(k):
        print(f"SE_CRV1_{j}={se_crv1[j]:.15g}")
    for j in range(k):
        print(f"TSTAT_CRV1_{j}={tstat_crv1[j]:.15g}")


if __name__ == "__main__":
    main()
