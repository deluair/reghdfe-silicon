"""Generate editorial parchment benchmark & footprint charts matching assets/header.jpg."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"
ASSETS_DIR = REPO_ROOT / "assets"

# Editorial palette matching assets/header.jpg
BG_PARCHMENT = "#FAF6EE"
PANEL_BG = "#F3EDE0"
GRID_COLOR = "#DDD2BD"
BORDER_GOLD = "#C2A978"
INK_DARK = "#23201B"
INK_MUTED = "#5C5447"

COLORS = {
    "raw_arm64": "#0F6B5E",  # forest teal
    "c_o3": "#4C6A78",  # slate
    "python_pyfixest": "#C78B2B",  # amber gold
    "python_scipy_sparse": "#B84A39",  # coral
}

LABELS = {
    "raw_arm64": "Raw ARM64 Mach-O",
    "c_o3": "C -O3 (clang)",
    "python_pyfixest": "Python pyfixest\n(Numba)",
    "python_scipy_sparse": "Python scipy.sparse\n(LSQR)",
}

ORDER = ["raw_arm64", "c_o3", "python_pyfixest", "python_scipy_sparse"]


def apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_PARCHMENT,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": BORDER_GOLD,
            "axes.linewidth": 0.9,
            "text.color": INK_DARK,
            "axes.labelcolor": INK_DARK,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_DARK,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def add_double_border(fig: plt.Figure) -> None:
    outer = mpatches.Rectangle(
        (0.008, 0.012),
        0.984,
        0.976,
        transform=fig.transFigure,
        fill=False,
        edgecolor=BORDER_GOLD,
        linewidth=1.1,
    )
    inner = mpatches.Rectangle(
        (0.013, 0.019),
        0.974,
        0.962,
        transform=fig.transFigure,
        fill=False,
        edgecolor=BORDER_GOLD,
        linewidth=0.6,
        alpha=0.8,
    )
    fig.add_artist(outer)
    fig.add_artist(inner)


def fmt_latency(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    if ms >= 100.0:
        return f"{ms:.0f} ms"
    return f"{ms:.1f} ms"


def fmt_size(n_bytes: int) -> str:
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.1f} KiB"
    return f"{n_bytes / (1024 * 1024):.1f} MiB"


def plot_speedup(data: dict, out_path: Path) -> None:
    apply_editorial_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(left=0.145, right=0.965, top=0.77, bottom=0.18)

    wl_specs = [
        (
            "portwatch_80k",
            "Workload A · Real IMF PortWatch Panel\n80,332 rows · 2,897 absorbed FEs · 2,660 clusters",
        ),
        (
            "stress_1m_15k_fe",
            "Workload B · High-Dimensional Stress Test\n"
            "1,000,000 rows · 15,000 absorbed FEs · 2,000 clusters",
        ),
    ]

    for ax, (wl_key, title) in zip(axes, wl_specs):
        wl = data["workloads"][wl_key]["implementations"]
        present = [k for k in ORDER if k in wl]
        y_pos = np.arange(len(present))[::-1]
        vals = [wl[k]["median_ms"] for k in present]
        speedups = [wl[k]["speedup_vs_pyfixest"] for k in present]
        colors = [COLORS[k] for k in present]
        ylabels = [LABELS[k] for k in present]

        ax.barh(y_pos, vals, color=colors, height=0.58, edgecolor=INK_DARK, linewidth=0.5, zorder=3)
        ax.set_xscale("log")
        xmin = min(vals) * 0.45
        xmax = max(vals) * 14.0
        ax.set_xlim(xmin, xmax)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabels, fontsize=9.5, fontweight="medium")
        ax.grid(axis="x", which="major", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.grid(axis="x", which="minor", color=GRID_COLOR, linewidth=0.4, linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("End-to-End Wall-Clock Latency (ms, log scale — lower is faster)", fontsize=9.2)
        ax.set_title(title, pad=10, color=INK_DARK)

        for yp, v, sp, k in zip(y_pos, vals, speedups, present):
            if k == "python_pyfixest":
                txt = f"{fmt_latency(v)}  (1.0× ref)"
            elif sp >= 1.0:
                txt = f"{fmt_latency(v)}  ({sp:.1f}× faster)"
            else:
                txt = f"{fmt_latency(v)}  ({1.0 / sp:.1f}× slower)"
            weight = "bold" if k == "raw_arm64" else "normal"
            col = COLORS["raw_arm64"] if k == "raw_arm64" else INK_DARK
            ax.text(v * 1.18, yp, txt, va="center", ha="left", fontsize=8.8, fontweight=weight, color=col)

    machine = data["machine"]
    pw_impls = data["workloads"]["portwatch_80k"]["implementations"]
    st_impls = data["workloads"]["stress_1m_15k_fe"]["implementations"]
    pw_ref = pw_impls.get("raw_arm64", pw_impls["c_o3"])
    st_ref = st_impls.get("raw_arm64", st_impls["c_o3"])
    max_b_80k = pw_ref["accuracy_vs_pyfixest"]["max_beta_diff"]
    max_b_1m = st_ref["accuracy_vs_pyfixest"]["max_beta_diff"]

    fig.suptitle(
        "Two-Way High-Dimensional Fixed Effects (FWL + MAP + CRV1): End-to-End Latency",
        fontsize=14.2,
        fontweight="bold",
        y=0.925,
        color=INK_DARK,
    )
    fig.text(
        0.5,
        0.865,
        f"{machine['chip']} · {machine['memory']} · {machine['os']}  |  "
        "Full process wall-clock incl. startup, I/O, singleton drop, connected components & CRV1",
        ha="center",
        fontsize=9.3,
        color=INK_MUTED,
    )
    fig.text(
        0.5,
        0.042,
        f"Accuracy verified vs pyfixest {machine['pyfixest']}: max |β diff| = {max_b_80k:.1e} "
        f"(80k PortWatch), {max_b_1m:.1e} (1M × 15k FE). "
        "Python runtimes measured directly (no uv wrapper overhead).",
        ha="center",
        fontsize=8.3,
        color=INK_MUTED,
    )
    add_double_border(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_PARCHMENT)
    plt.close(fig)


def plot_footprint_rss(data: dict, out_path: Path) -> None:
    apply_editorial_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(left=0.145, right=0.965, top=0.77, bottom=0.18)

    fps = data["footprints"]
    present_fp = [k for k in ORDER if k in fps]
    y_pos = np.arange(len(present_fp))[::-1]

    # Left: Disk footprint (log scale, KiB)
    ax0 = axes[0]
    fp_kib = [fps[k]["kib"] for k in present_fp]
    fp_bytes = [fps[k]["bytes"] for k in present_fp]
    pf_bytes = fps["python_pyfixest"]["bytes"]
    ax0.barh(
        y_pos,
        fp_kib,
        color=[COLORS[k] for k in present_fp],
        height=0.58,
        edgecolor=INK_DARK,
        linewidth=0.5,
        zorder=3,
    )
    ax0.set_xscale("log")
    ax0.set_xlim(min(fp_kib) * 0.4, max(fp_kib) * 260.0)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([LABELS[k] for k in present_fp], fontsize=9.5, fontweight="medium")
    ax0.grid(axis="x", which="major", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax0.grid(axis="x", which="minor", color=GRID_COLOR, linewidth=0.4, linestyle=":", zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_xlabel("Deployable On-Disk Footprint (KiB, log scale — lower is smaller)", fontsize=9.2)
    ax0.set_title("Deployable Footprint\nStandalone binary vs Python package stack", pad=10)

    for yp, kib, nb, k in zip(y_pos, fp_kib, fp_bytes, present_fp):
        if k == "python_pyfixest":
            txt = f"{fmt_size(nb)}  (1× ref)"
        else:
            ratio = pf_bytes / nb
            txt = f"{fmt_size(nb)}  ({ratio:,.0f}× smaller)"
        weight = "bold" if k == "raw_arm64" else "normal"
        col = COLORS["raw_arm64"] if k == "raw_arm64" else INK_DARK
        ax0.text(kib * 1.22, yp, txt, va="center", ha="left", fontsize=8.8, fontweight=weight, color=col)

    # Right: Peak RSS on 1M-row x 15k-FE workload
    ax1 = axes[1]
    wl1m = data["workloads"]["stress_1m_15k_fe"]["implementations"]
    present_rss = [k for k in ORDER if k in wl1m]
    y_pos_r = np.arange(len(present_rss))[::-1]
    rss_mib = [wl1m[k]["peak_rss_mib"] for k in present_rss]
    pf_rss = wl1m["python_pyfixest"]["peak_rss_mib"]

    ax1.barh(
        y_pos_r,
        rss_mib,
        color=[COLORS[k] for k in present_rss],
        height=0.58,
        edgecolor=INK_DARK,
        linewidth=0.5,
        zorder=3,
    )
    ax1.set_xlim(0, max(rss_mib) * 1.42)
    ax1.set_yticks(y_pos_r)
    ax1.set_yticklabels([LABELS[k] for k in present_rss], fontsize=9.5, fontweight="medium")
    ax1.grid(axis="x", which="major", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Peak RSS Memory (MiB, linear scale — lower is leaner)", fontsize=9.2)
    ax1.set_title(
        "Peak Memory on 1M × 15k FE Stress Test\nKernel maximum resident set size (/usr/bin/time -l)",
        pad=10,
    )

    for yp, mib, k in zip(y_pos_r, rss_mib, present_rss):
        if k == "python_pyfixest":
            txt = f"{mib:.1f} MiB  (1.0× ref)"
        else:
            ratio = pf_rss / mib
            if ratio >= 1.0:
                txt = f"{mib:.1f} MiB  ({ratio:.1f}× leaner)"
            else:
                txt = f"{mib:.1f} MiB  ({1.0 / ratio:.1f}× higher)"
        weight = "bold" if k == "raw_arm64" else "normal"
        col = COLORS["raw_arm64"] if k == "raw_arm64" else INK_DARK
        ax1.text(
            mib + max(rss_mib) * 0.02,
            yp,
            txt,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight=weight,
            color=col,
        )

    machine = data["machine"]
    fig.suptitle(
        "Binary Footprint & Peak Memory: Bare-Metal ARM64 vs C vs Python Econometrics",
        fontsize=14.2,
        fontweight="bold",
        y=0.925,
        color=INK_DARK,
    )
    fig.text(
        0.5,
        0.865,
        f"{machine['chip']} · {machine['memory']} · {machine['os']}  |  "
        "Python pyfixest stack = pyfixest + numpy + pandas + scipy + numba + llvmlite + formulaic",
        ha="center",
        fontsize=9.2,
        color=INK_MUTED,
    )
    fig.text(
        0.5,
        0.042,
        "On-disk sizes measured from actual installed distributions and Mach-O binaries. "
        "Note: pyfixest total site-packages size is even larger when transitive dependencies are included.",
        ha="center",
        fontsize=8.3,
        color=INK_MUTED,
    )
    add_double_border(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_PARCHMENT)
    plt.close(fig)


def main() -> None:
    if not RESULTS_JSON.exists():
        raise FileNotFoundError(f"Missing benchmark results: {RESULTS_JSON}")
    data = json.loads(RESULTS_JSON.read_text())
    out_speed = ASSETS_DIR / "benchmark_speedup.png"
    out_fp = ASSETS_DIR / "footprint_vs_rss.png"
    plot_speedup(data, out_speed)
    plot_footprint_rss(data, out_fp)
    print(f"Wrote {out_speed}")
    print(f"Wrote {out_fp}")


def plot_stata_vs_silicon_m4() -> None:
    """Plot head-to-head Apple M4 (mm4) comparison: Raw ARM64 vs Actual StataNow SE reghdfe v6.13.1."""
    stata_json = Path(__file__).resolve().parent / "results_stata_mm4.json"
    if not stata_json.exists():
        return
    d = json.loads(stata_json.read_text())
    w80 = d["workloads_mm4_m4"]["portwatch_80k"]
    w1m = d["workloads_mm4_m4"]["panel_1m_15k_fe"]

    bg = "#FAF6EE"
    ink = "#1E2924"
    teal = "#0F6B5E"
    gold = "#C78B2B"
    coral = "#B84A39"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
    fig.patch.set_facecolor(bg)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#C9C0B1")
        ax.spines["bottom"].set_color("#C9C0B1")

    # Panel A: 80k IMF PortWatch on Apple M4
    labels = [
        "Raw ARM64\n(16.25 KiB)\nFull End-to-End",
        "StataNow SE\nCompute-Only\n(.dta in RAM)",
        "StataNow SE\nFull Batch\n(Load + reghdfe)",
    ]
    vals_80 = [w80["raw_arm64_ms"], w80["stata_compute_only_ms"], w80["stata_batch_ms"]]
    cols = [teal, gold, coral]
    b1 = ax1.bar(labels, vals_80, color=cols, width=0.52, edgecolor=ink, linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(top=max(vals_80) * 4.5)
    ax1.set_ylabel("Wall-Clock Time on Apple M4 (ms, log)", fontsize=9.5, color=ink)
    ax1.set_title(
        "A. Real IMF PortWatch 80k (2,897 FEs · 2,660 Clusters)", fontsize=10.5, fontweight="bold", color=ink
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#9A9182")
    ax1.set_axisbelow(True)
    for b, v in zip(b1, vals_80):
        ratio = v / vals_80[0]
        lbl = f"{v:.2f} ms\n(1.0×)" if b == b1[0] else f"{v:.1f} ms\n({ratio:.1f}× slower)"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v * 1.18,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if b == b1[0] else "normal",
            color=ink,
        )

    # Panel B: 1M-row x 15,000-FE Panel on Apple M4
    vals_1m = [w1m["raw_arm64_ms"], w1m["stata_compute_only_ms"], w1m["stata_batch_ms"]]
    b2 = ax2.bar(labels, vals_1m, color=cols, width=0.52, edgecolor=ink, linewidth=0.7)
    ax2.set_yscale("log")
    ax2.set_ylim(top=max(vals_1m) * 4.5)
    ax2.set_ylabel("Wall-Clock Time on Apple M4 (ms, log)", fontsize=9.5, color=ink)
    ax2.set_title(
        "B. 1,000,000-Row Panel (15,000 FEs · 2,000 Clusters)", fontsize=10.5, fontweight="bold", color=ink
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#9A9182")
    ax2.set_axisbelow(True)
    for b, v in zip(b2, vals_1m):
        ratio = v / vals_1m[0]
        lbl = f"{v:.1f} ms\n(1.0×)" if b == b2[0] else f"{v:,.0f} ms\n({ratio:.1f}× slower)"
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v * 1.18,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if b == b2[0] else "normal",
            color=ink,
        )

    fig.suptitle(
        "Head-to-Head on Apple M4: Raw ARM64 (16.25 KiB) vs. Actual StataNow SE reghdfe v6.13.1 (2,594 MiB)",
        fontsize=12.5,
        fontweight="bold",
        color=ink,
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Verified bit-for-bit (< 5e-10 max error on β, IID, HC1, CRV1, R², R²_within) "
        "against StataNow SE + reghdfe 6.13.1 + ftools 2.50.0 on the exact same Apple M4.",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = Path(__file__).resolve().parent.parent / "assets" / "stata_vs_silicon_m4.png"
    fig.savefig(out, facecolor=bg)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
    plot_stata_vs_silicon_m4()
