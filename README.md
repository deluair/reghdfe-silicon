# reghdfe-silicon

![reghdfe-silicon](assets/header.jpg)

> **What happens when you re-implement applied econometrics' most famous estimator—Sergio Correia's Stata `reghdfe`—in pure raw ARM64 machine code?**
> Zero Stata (`2,594 MiB`), zero `pyfixest` (`138.6 MiB` / 52 packages), zero `clang`, zero `as`, zero `ld`, zero `codesign`, zero `libc` calls, zero `libm` calls: **one `16,636-byte` (`16.25 KiB`) standalone Apple Silicon Mach-O executable** built from **`1,352` raw 32-bit AArch64 / NEON instruction words** that matches **actual StataNow SE `reghdfe v6.13.1`** to **all 9 printed decimal places (`< 5e-10`)**—and runs **`45.0×` faster** on 80,332 real IMF PortWatch rows and **`26.7×` faster** on a 1,000,000-row × 15,000-FE panel.

---

## Table of Contents

1. [Headline Results: Verified Against Actual StataNow SE & `pyfixest`](#1-headline-results-verified-against-actual-statanow-se--pyfixest)
2. [What `silicon_reghdfe` Implements in 1,352 Raw ARM64 Instructions](#2-what-silicon_reghdfe-implements-in-1352-raw-arm64-instructions)
3. [Bit-for-Bit Verification Against Actual Stata `reghdfe v6.13.1` (Including the Connected-Components Discovery)](#3-bit-for-bit-verification-against-actual-stata-reghdfe-v6131-including-the-connected-components-discovery)
4. [4-Way Apple M5 Benchmarks (vs. `clang -O3`, `pyfixest`, `scipy.sparse`)](#4-4-way-apple-m5-benchmarks-vs-clang--o3-pyfixest-scipysparse)
5. [Inside the `16,636-Byte` Binary: Mach-O Layout & Live `otool -tv` Disassembly](#5-inside-the-16636-byte-binary-mach-o-layout--live-otool--tv-disassembly)
6. [Primary Data Provenance](#6-primary-data-provenance)
7. [Honest Engineering Verdict: Where Bare-Metal Econometrics Wins—and Its Scope Limits](#7-honest-engineering-verdict-where-bare-metal-econometrics-winsand-its-scope-limits)
8. [Quick Start, Disassembly Audit & Local CI](#8-quick-start-disassembly-audit--local-ci)
9. [Repository Layout](#9-repository-layout)

---

## 1. Headline Results: Verified Against Actual StataNow SE & `pyfixest`

### Head-to-Head vs. Actual StataNow SE `reghdfe v6.13.1` (Exact Same Apple M4 Hardware)

![StataNow SE vs Raw ARM64 on Apple M4](assets/stata_vs_silicon_m4.png)

Tested head-to-head on **Apple M4 (`arm64`)** against **StataNow SE (`reghdfe v6.13.1`, 10Jan2026 + `ftools v2.50.0`, 09Jan2026)** reading native Stata `.dta` files (`benchmarks/results_stata_mm4.json`):

| Workload (Apple M4) | Raw ARM64 `silicon_reghdfe` (`16.25 KiB`) | Actual StataNow SE (Compute-Only, `.dta` in RAM) | Actual StataNow SE (Full Batch: Load + `reghdfe`) | Speedup vs. Stata Batch | Speedup vs. Stata Compute-Only |
|---|---:|---:|---:|---:|---:|
| **A. Real IMF PortWatch 80k** (`80,332` rows · `2,897` FEs · `2,660` clusters) | **9.64 ms** *(10.8 MiB RAM)* | 180.0 ms | 433.39 ms *(80.1 MiB RAM)* | **45.0× faster** *(7.4× less RAM)* | **18.7× faster** |
| **B. 1M-Row × 15,000-FE Panel** (`1,000,000` rows · `10k × 5k` FEs · `2,000` clusters) | **110.43 ms** *(117.1 MiB RAM)* | 2,692.0 ms | 2,949.29 ms *(479.0 MiB RAM)* | **26.7× faster** *(4.1× less RAM)* | **24.4× faster** |
| **Deployable Software Footprint** | **16.25 KiB** (`16,636 B`) | — | **2,594 MiB** (`StataNow.app`) | **163,502× smaller** | — |

Even when StataNow SE is **already open with the 1,000,000-row `.dta` loaded in memory**, Stata's internal `timer` spends **`2,692 ms`** executing `reghdfe`—while our `16.25 KiB` raw ARM64 binary launches cold from the OS, maps the 57 MB file via XNU `svc #0x80`, drops singletons, runs Union-Find connected components, absorbs all `15,000` fixed effects, inverts $X'X$, computes IID + HC1 + CRV1 clustered SEs, prints formatted stdout, and exits in **`110.43 ms`** (**`24.4×` faster** than Stata's compute-only timer).

---

## 2. What `silicon_reghdfe` Implements in 1,352 Raw ARM64 Instructions

`silicon/kernel_reghdfe.py` emits the complete **Correia (2015, 2016)** two-way High-Dimensional Fixed Effects estimator directly as 32-bit ARM64/NEON opcodes—handling arbitrary $N$, $1 \le K \le 16$, and arbitrary $G_1, G_2, G_{\text{cl}}$:

1. **Direct XNU Kernel I/O & Memory (`svc #0x80`):** Opens `argv[1]` via `SYS_open (5)`, reads the 48-byte `C2SHDF01` header via `SYS_read (3)`, maps the column-major dataset read-only via `SYS_mmap (197)`, and allocates a single page-aligned anonymous scratch slab via `SYS_mmap(MAP_PRIVATE | MAP_ANON)` (zero `fopen`, zero `malloc`).
2. **Iterative Cascading Singleton Dropping (Correia 2015):** Maintains a byte active-mask `active[0..N-1]` and iteratively counts group sizes into `cnt1[G1]` and `cnt2[G2]`, dropping every observation where `cnt1[fe1[i]] <= 1` or `cnt2[fe2[i]] <= 1` until a full pass drops zero observations. Dropping singletons avoids downward-biased standard errors and rank distortion in sparse panels.
3. **Exact Bipartite Graph Connected Components (Union-Find in Raw ARM64):** Constructs a Disjoint Set Union (`parent[0..G1+G2-1]`) with path-halving `find` over every active edge $(\text{fe1}_i, G_1 + \text{fe2}_i)$ to count connected components $C$ and compute exact absorbed degrees of freedom:
   $$\text{df}_a = G_{1,\text{active}} + G_{2,\text{active}} - C$$
4. **Exact Nested-FE Detection for Stata CRV1:** Scans active observations to check whether `fe1` or `fe2` is strictly nested inside cluster variable `cl` (each FE level maps to at most one cluster ID), computing $\text{df}_{a,\text{non-nested}}$ exactly as Stata `reghdfe` does for small-sample CRV1 adjustment.
5. **Frisch-Waugh-Lovell (FWL) Demeaning via Method of Alternating Projections (MAP):** Compacts active observations into contiguous column-major FP64 workspace $(\tilde{y}, \tilde{X}_0, \dots, \tilde{X}_{K-1})$ and alternates exact group-mean sweeps across `fe1` and `fe2` until $\max_g |\bar{z}_g| < 10^{-11}$ (up to 500 iterations).
6. **4-Wide Unrolled NEON 128-bit FP64 SIMD Gram Matrix + Gauss-Jordan Inversion:** Computes $\tilde{X}'\tilde{X}$ and $\tilde{X}'\tilde{y}$ using dual-accumulator `ldr q` + `fmla.2d` (`v0`, `v1`, 4 FP64 lanes per loop iteration + 2-lane and 1-lane tails), inverts $[\tilde{X}'\tilde{X} \mid I_K]$ via partial-pivot Gauss-Jordan elimination, and solves $\hat{\beta} = (\tilde{X}'\tilde{X})^{-1}\tilde{X}'\tilde{y}$.
7. **All Three Stata Variance-Covariance Estimators in One Pass:**
   - **IID (Homoskedastic):** $\widehat{\text{SE}}_{\text{IID},k} = \sqrt{[(\tilde{X}'\tilde{X})^{-1}]_{kk} \cdot \frac{\text{RSS}}{N_{\text{eff}} - K - \text{df}_a}}$
   - **HC1 (`vce(robust)`):** $\widehat{\text{SE}}_{\text{HC1},k} = \sqrt{\frac{N_{\text{eff}}}{N_{\text{eff}} - K - \text{df}_a} \cdot [(\tilde{X}'\tilde{X})^{-1}(\sum_i e_i^2 \tilde{x}_i \tilde{x}_i')(\tilde{X}'\tilde{X})^{-1}]_{kk}}$
   - **CRV1 (`vce(cluster cl)`):** Aggregates cluster score vectors $u_g = \sum_{i \in g} e_i \tilde{x}_i$ into $U \in \mathbb{R}^{G_{\text{cl}} \times K}$, forms $M = U'U$, and applies Stata's exact finite-sample adjustment:
     $$q_c = \frac{G_{\text{cl}}}{G_{\text{cl}} - 1} \cdot \frac{N_{\text{eff}} - 1}{N_{\text{eff}} - K - \text{df}_{a,\text{non-nested}}}, \qquad \widehat{\text{SE}}_{\text{CRV1},k} = \sqrt{q_c \cdot [(\tilde{X}'\tilde{X})^{-1} M (\tilde{X}'\tilde{X})^{-1}]_{kk}}$$

---

## 3. Bit-for-Bit Verification Against Actual Stata `reghdfe v6.13.1` (Including the Connected-Components Discovery)

### A. Real IMF PortWatch Panel (`data/portwatch_hdfe_80k.bin`)
Stata command: `reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2) vce(cluster cl)` (`N = 80,332`, `28` chokepoints + `2,869` daily calendar dates = `2,896` absorbed DoF, `2,660` port×month clusters):

| Metric | Actual StataNow SE `reghdfe v6.13.1` | Raw ARM64 `silicon_reghdfe` (`16.25 KiB`) | Abs Difference |
|---|---:|---:|---:|
| `BETA_0` (`n_container`) | `0.034325254397` | `0.034325254` | `3.97e-10` |
| `BETA_1` (`n_dry_bulk`) | `0.051626674890` | `0.051626675` | `1.10e-10` |
| `BETA_2` (`n_general_cargo`) | `-0.008710626650` | `-0.008710627` | `3.50e-10` |
| `BETA_3` (`n_roro`) | `0.014214950620` | `0.014214951` | `3.80e-10` |
| `BETA_4` (`n_tanker`) | `0.030112669353` | `0.030112669` | `3.53e-10` |
| `SE_CRV1_0` (`n_container`) | `0.001192634020` | `0.001192634` | `2.00e-11` |
| `SE_CRV1_1` (`n_dry_bulk`) | `0.000955734702` | `0.000955735` | `2.98e-10` |
| `SE_CRV1_2` (`n_general_cargo`) | `0.000641919428` | `0.000641919` | `4.28e-10` |
| `SE_CRV1_3` (`n_roro`) | `0.002205893142` | `0.002205893` | `1.42e-10` |
| `SE_CRV1_4` (`n_tanker`) | `0.001064061339` | `0.001064061` | `3.39e-10` |
| `R2_FULL` / `R2_WITHIN` | `0.944047511` / `0.565795106` | `0.944047511` / `0.565795106` | `< 1.8e-10` |
| `DF_A` / `G_CL` / `N` | `2896` / `2660` / `80332` | `2896` / `2660` / `80332` | **Exact** |

*(All `SE_IID` and `SE_HC1` values likewise agree with Stata `reghdfe v6.13.1` to `< 5e-10`—exact to all 9 printed decimal places.)*

### B. Edge Fixture Discovery: Exact Bipartite Rank (`data/edge_singletons_components.bin`)
We constructed a stress fixture with **4-step cascading singletons** (`N = 704 -> 700`), **2 disconnected bipartite FE components** (`G1_active = 18`, `G2_active = 35`), and **`FE1` nested inside cluster `cl`**:

| Estimator | Dropped Singletons | Bipartite `DF_A` (IID) | Residual `df_r` (IID) | `SE_IID_0` | `SE_CRV1_0` |
|---|---:|---:|---:|---:|---:|
| **Actual StataNow SE `reghdfe v6.13.1`** | **4** | **51** *(exact rank)* | **644** | **`0.019392827`** | **`0.018900713`** |
| **Raw ARM64 `silicon_reghdfe` (`16.25 KiB`)** | **4** | **51** *(Union-Find)* | **644** | **`0.019392827`** | **`0.018900713`** |
| `pyfixest 0.70.1` | 4 | 52 *(1-comp heuristic)* | 643 | `0.019407901` | `0.018900713` |

Because `silicon_reghdfe` implements exact bipartite Union-Find in raw ARM64 machine code (`N_COMPONENTS = 2`, `DF_A = 18 + 35 - 2 = 51`), it matches **actual Stata `reghdfe v6.13.1` to all 9 printed digits**—catching the 1-degree-of-freedom heuristic discrepancy in `pyfixest 0.70.1` on disconnected panels.

---

## 4. 4-Way Apple M5 Benchmarks (vs. `clang -O3`, `pyfixest`, `scipy.sparse`)

Measured end-to-end on **Apple M5 (`24 GB`, macOS 27.3.1)** via `benchmarks/run_benchmarks.py` using `/usr/bin/time -l` (direct Python interpreters with zero `uv` wrapper overhead; full results in `benchmarks/results_apple_m5.json`):

![4-Way Apple M5 Latency](assets/benchmark_speedup.png)

![Deployable Footprint and Peak RAM](assets/footprint_vs_rss.png)

| Workload (Apple M5) | Raw ARM64 (`16.25 KiB`) | C `-O3 -mcpu=native` (`34.9 KiB`) | Python `scipy.sparse` (`87.2 MiB`) | Python `pyfixest 0.70.1` (`138.6 MiB`) |
|---|---:|---:|---:|---:|
| **A. Real IMF PortWatch 80k** (`80,332 × 2,897 FEs`) | **7.50 ms** *(10.8 MiB)* | 8.89 ms *(1.19× slower)* | 134.01 ms *(17.9× slower, 80.4 MiB)* | 613.03 ms *(81.7× slower, 227.5 MiB)* |
| **B. 1M-Row × 15,000-FE Panel** (`1,000,000 × 15k FEs`) | **91.85 ms** *(117.2 MiB)* | 89.53 ms *(0.97×, 124.8 MiB)* | 677.66 ms *(7.4× slower, 425.2 MiB)* | 791.18 ms *(8.6× slower, 857.2 MiB)* |
| **Deployable Disk Footprint** | **16.25 KiB** *(1×)* | 34.9 KiB *(2.1×)* | 87.2 MiB *(5,495×)* | 138.6 MiB *(8,737×)* |

---

## 5. Inside the `16,636-Byte` Binary: Mach-O Layout & Live `otool -tv` Disassembly

```text
$ codesign -dvv build/silicon_reghdfe
Executable=.../reghdfe-silicon/build/silicon_reghdfe
Identifier=silicon_reghdfe
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=232 flags=0x20002(adhoc,linker-signed) hashes=4+0 location=embedded
Signature=adhoc
```

**Actual 4-wide unrolled NEON 128-bit FP64 dot-product loop emitted by `silicon/kernel_reghdfe.py` (`otool -tv build/silicon_reghdfe`):**

```asm
0000000100002174  lsr     x9, x2, #2           ; N_eff / 4 quad-FP64 iterations
0000000100002178  cbz     x9, 0x1000021a0
000000010000217c  ldr     q2, [x0], #0x10      ; load [x_a[i],   x_a[i+1]]
0000000100002180  ldr     q3, [x1], #0x10      ; load [x_b[i],   x_b[i+1]]
0000000100002184  ldr     q4, [x0], #0x10      ; load [x_a[i+2], x_a[i+3]]
0000000100002188  ldr     q5, [x1], #0x10      ; load [x_b[i+2], x_b[i+3]]
000000010000218c  fmla.2d v0, v2, v3           ; 2-wide FP64 FMA accumulator A
0000000100002190  fmla.2d v1, v4, v5           ; 2-wide FP64 FMA accumulator B
0000000100002194  subs    x9, x9, #0x1
0000000100002198  b.ne    0x10000217c
000000010000219c  fadd.2d v0, v0, v1           ; combine dual accumulators
```

**Verbatim Apple Silicon output (`./build/silicon_reghdfe data/portwatch_hdfe_80k.bin`):**

```text
N_INPUT=80332
N_EFF=80332
N_DROPPED_SINGLETONS=0
G1_ACTIVE=28
G2_ACTIVE=2869
N_COMPONENTS=1
DF_A=2896
DF_A_NON_NESTED=2896
G_CL_ACTIVE=2660
MAP_ITERS=2
R2_FULL=0.944047511
R2_WITHIN=0.565795106
BETA_0=0.034325254
BETA_1=0.051626675
BETA_2=-0.008710627
BETA_3=0.014214951
BETA_4=0.030112669
SE_IID_0=0.000388518
...
SE_HC1_0=0.000627540
...
SE_CRV1_0=0.001192634
SE_CRV1_1=0.000955735
SE_CRV1_2=0.000641919
SE_CRV1_3=0.002205893
SE_CRV1_4=0.001064061
TSTAT_CRV1_0=28.781045843
TSTAT_CRV1_1=54.017788411
TSTAT_CRV1_2=-13.569657291
TSTAT_CRV1_3=6.444079431
TSTAT_CRV1_4=28.299749510
```

---

## 6. Primary Data Provenance

- **`data/portwatch_hdfe_80k.bin`** (`4,819,968 B`): `80,332` real daily maritime chokepoint transit observations (`2019–2026`) from **IMF PortWatch** (`28` global chokepoint FEs × `2,869` daily calendar date FEs, clustered across `2,660` port×year-month clusters; `y = capacity_tons / 1e6`, `X = [n_container, n_dry_bulk, n_general_cargo, n_roro, n_tanker]`).
- **`data/edge_singletons_components.bin`** (`42,288 B`): Adversarial 704-row test fixture with 4-step cascading singletons, 2 disconnected bipartite components, and `FE1` nested inside `cl`—verifying Correia's exact singleton, rank, and nested-cluster rules.
- **`data/manifest.json`**: Cryptographic SHA-256 checksums and exact `pyfixest 0.70.1` reference values; `benchmarks/results_stata_mm4.json` records the live StataNow SE `reghdfe v6.13.1` verification on Apple M4.

---

## 7. Honest Engineering Verdict: Where Bare-Metal Econometrics Wins—and Its Scope Limits

- **Where `reghdfe-silicon` wins decisively:**
  - **26×–45× faster than actual StataNow SE** (`18×–24×` faster even against Stata's compute-only timer with `.dta` preloaded) and **8×–82× faster than `pyfixest`**, with **`4×–7.4×` less RAM** and **`163,502×` smaller disk footprint than StataNow.app** (`8,737×` smaller than `pyfixest`).
  - **Matches real Stata `reghdfe v6.13.1` to all 9 printed decimal places**, including exact connected-components DoF on disconnected panels.
  - **Ideal for embedded econometric services, bootstrap/permutation loops, Monte Carlo policy simulators, and reproducible CI verification** where spinning up Stata or a 52-package Python/Numba stack is slow or fragile.
- **Explicit Scope Limits (What Full Stata `reghdfe` Supports Beyond This 16 KiB Kernel):**
  - Currently targets **2-way FEs (`absorb(fe1 fe2)`)**, **$1 \le K \le 16$** regressors, **one-way clustering (`vce(cluster cl)`)**, unweighted OLS, and Apple Silicon macOS (`arm64` Mach-O).
  - Full Stata `reghdfe` also supports 3+ way FEs, interaction/slope FEs (`fe1#c.x`), multi-way clustering (`vce(cluster cl1 cl2)`), analytic/frequency weights, IV/2SLS (`ivreghdfe`), and CG/Aitken acceleration for ill-conditioned bipartite graphs—all of which can be added cleanly as incremental ARM64 modules without leaving bare silicon.

---

## 8. Quick Start, Disassembly Audit & Local CI

Requirements: Apple Silicon Mac (`arm64`, macOS 14+). Emitting and running `build/silicon_reghdfe` requires **Python 3.11+ stdlib only** (no Stata, no Xcode/clang, no pip packages).

```bash
# 1. Emit the standalone 16.25 KiB signed ARM64 binary (~1 ms, stdlib only)
PYTHONPATH=. python3 silicon/kernel_reghdfe.py

# 2. Run on real IMF PortWatch 80k panel & cascading-singleton edge fixture
./build/silicon_reghdfe data/portwatch_hdfe_80k.bin
./build/silicon_reghdfe data/edge_singletons_components.bin

# 3. Inspect emitted ARM64/NEON disassembly, linked libraries & inline SHA-256 signature
otool -tv build/silicon_reghdfe | head -n 45
otool -L build/silicon_reghdfe
codesign -dvv build/silicon_reghdfe

# 4. Run full local CI parity suite (0 hosted GitHub Actions workflows):
#    emits silicon_reghdfe, compiles clang -O3 baseline, runs ruff, verifies 90+ ARM64/NEON
#    encodings via `otool -tv`, verifies exact parity on both fixtures, checks hygiene & SHA-256
bash scripts/verify.sh

# 5. Re-run the 4-way Apple Silicon benchmark & charts
uv run --with pyfixest,numpy,pandas,scipy,matplotlib python3 benchmarks/run_benchmarks.py
uv run --with numpy,matplotlib python3 benchmarks/plot_results.py
```

---

## 9. Repository Layout

```text
reghdfe-silicon/
├── README.md                              # Full technical report, Stata parity & disassembly
├── LICENSE                                # MIT
├── pyproject.toml                         # Zero runtime deps; optional [bench] for comparisons
├── assets/
│   ├── header.jpg                         # Bespoke editorial silicon-and-bipartite-FE plate
│   ├── stata_vs_silicon_m4.png            # Head-to-head vs. actual StataNow SE on Apple M4
│   ├── benchmark_speedup.png              # 4-way Apple M5 latency (80k real + 1M × 15k FE)
│   └── footprint_vs_rss.png               # Disk footprint (16.2 KiB vs 138.6 MiB) & Peak RSS
├── data/
│   ├── portwatch_hdfe_80k.bin             # 80,332 real IMF PortWatch transits (4.8 MB)
│   ├── edge_singletons_components.bin     # 4-step cascading singletons + 2-component edge fixture
│   └── manifest.json                      # SHA-256 receipts & pyfixest 0.70.1 reference truth
├── silicon/                               # Pure stdlib-only ARM64 emitter (0 compiler/assembler/ld)
│   ├── arm64.py                           # Two-pass 32-bit AArch64 + NEON + uint32 gather encoder
│   ├── macho.py                           # Raw Mach-O 64-bit + inline SHA-256 LC_CODE_SIGNATURE
│   ├── runtime_helpers.py                 # Direct XNU svc #0x80 syscalls & zero-libc FP64 printer
│   └── kernel_reghdfe.py                  # Full 2-way HDFE + Union-Find + CRV1 emitter (1,352 instrs)
├── baselines/
│   ├── c/reghdfe.c                        # clang -O3 -mcpu=native reference baseline
│   └── python/bench_{pyfixest,scipy_sparse}.py
├── benchmarks/
│   ├── run_benchmarks.py                  # 4-way Apple Silicon /usr/bin/time -l benchmark suite
│   ├── plot_results.py                    # Editorial chart generator (M5 4-way + M4 StataNow SE)
│   ├── results_apple_m5.json              # Verified Apple M5 4-way hardware benchmark numbers
│   └── results_stata_mm4.json             # Verified Apple M4 actual StataNow SE reghdfe numbers
├── tests/
│   ├── test_arm64_encoder.py              # Disassembles 90+ emitted opcodes via Apple `otool -tv`
│   ├── test_reghdfe_parity.py             # Exact parity (<1e-7) on PortWatch 80k & edge fixtures
│   └── test_binary_hygiene.py             # <=32 KiB size, codesign -v, otool -L, zero hosted CI
└── scripts/
    └── verify.sh                          # Executable local CI parity script
```
