"""pyfixest 2-way HDFE baseline reading C2SHDF01 binary files."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

HDR_FMT = "<8s5Q"
HDR_SIZE = struct.calcsize(HDR_FMT)


def read_c2shdf01(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    data = path.read_bytes()
    magic, n, k, g1, g2, g_cl = struct.unpack_from(HDR_FMT, data, 0)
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


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <input.bin>", file=sys.stderr)
        sys.exit(1)

    path = Path(sys.argv[1])
    y, x, fe1, fe2, cl, k = read_c2shdf01(path)
    n_input = len(y)

    cols: dict[str, np.ndarray] = {"y": y}
    x_names = [f"x{j}" for j in range(k)]
    for j, name in enumerate(x_names):
        cols[name] = x[j]
    cols["fe1"] = fe1
    cols["fe2"] = fe2
    cols["cl"] = cl
    df = pd.DataFrame(cols)

    fml = f"y ~ {' + '.join(x_names)} | fe1 + fe2"
    fit = pf.feols(fml, data=df, vcov={"CRV1": "cl"})

    betas = fit.coef().to_numpy()
    se_crv1 = fit.se().to_numpy()
    tstat_crv1 = fit.tstat().to_numpy()
    n_eff = int(fit._N)

    print(f"N_INPUT={n_input}")
    print(f"N_EFF={n_eff}")
    print(f"N_DROPPED_SINGLETONS={n_input - n_eff}")
    print(f"R2_FULL={float(fit._r2):.15g}")
    print(f"R2_WITHIN={float(fit._r2_within):.15g}")
    for j in range(k):
        print(f"BETA_{j}={float(betas[j]):.15g}")
    for j in range(k):
        print(f"SE_CRV1_{j}={float(se_crv1[j]):.15g}")
    for j in range(k):
        print(f"TSTAT_CRV1_{j}={float(tstat_crv1[j]):.15g}")


if __name__ == "__main__":
    main()
