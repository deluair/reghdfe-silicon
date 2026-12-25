<div align="center">

# reghdfe-silicon

**Stata's `reghdfe` in Pure Raw ARM64 Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `16.25 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-16636-byte-binary-raw-hex-mach-o--live-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-16.25%20KiB%20(1%2C608%20instrs)-C78B2B?style=flat-square)](#5-inside-the-16636-byte-binary-raw-hex-mach-o--live-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%20reghdfe%206.13.1-Exact%209--Decimal%20Match-1E2924?style=flat-square)](#3-bit-for-bit-verification-against-actual-stata-reghdfe-v6131)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20SE-26.7%C3%97%E2%80%9345.0%C3%97%20Faster-B84A39?style=flat-square)](#1-headline-benchmarks-actual-statanow-se-vs-raw-arm64-silicon)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![reghdfe-silicon](assets/header.jpg)

</div>

**What happens when you compile applied econometrics' most widely used fixed-effects estimator—Sergio Correia's Stata `reghdfe`—straight from specification to raw 32-bit ARM64 machine code?**

No Stata (`2,594 MiB`). No `pyfixest` (`138.6 MiB` / 52 Python packages). No `clang`, `as`, `ld`, `codesign`, `libc`, or `libm`. Just **one `16,636-byte` (`16.25 KiB`) standalone Apple Silicon Mach-O executable** (`1,608` raw AArch64 + 128-bit NEON FP64 instruction words, signed inline with raw SHA-256 `LC_CODE_SIGNATURE` bytes) that:

- Runs **`45.0×` faster than actual StataNow SE `reghdfe v6.13.1`** (`18.7×` faster even against Stata's compute-only timer with `.dta` already loaded in RAM) on **80,332 real IMF PortWatch daily maritime transits** (`2,897` absorbed fixed effects, `2,660` CRV1 clusters).
- Runs **`26.7×` faster than actual StataNow SE** (`24.4×` faster than compute-only) and **`8.6×` faster than `pyfixest`** on a **1,000,000-row × 15,000-FE panel** (`110.4 ms` vs `2,949.3 ms` on Apple M4; `91.9 ms` vs `791.2 ms` on Apple M5).
- Uses **`4.1×–7.4×` less RAM than StataNow SE**, **`7.3×–21.0×` less RAM than `pyfixest`**, and is **`163,502×` smaller on disk than `StataNow.app`**.
- Matches **actual StataNow SE `reghdfe v6.13.1`** to **all 9 printed decimal places (`< 5e-10`)** across coefficients, IID, HC1, CRV1 clustered SEs, t-statistics, $R^2_{\text{full}}$, $R^2_{\text{within}}$, cascading singleton drops, nested-cluster DoF, and exact bipartite connected-components rank—even catching a 1-DoF heuristic discrepancy in `pyfixest 0.70.1` on disconnected panels.

```stata
* Exact StataNow SE command (2,594 MiB app · 433.4 ms batch / 180.0 ms compute-only on M4):
reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2) vce(cluster cl)
```

```bash
# Exact 16.25 KiB raw ARM64 silicon equivalent (9.64 ms end-to-end on the same M4):
./build/silicon_reghdfe data/portwatch_hdfe_80k.bin
```

---

## Contents

1. [Headline Benchmarks: Actual StataNow SE vs. Raw ARM64 Silicon](#1-headline-benchmarks-actual-statanow-se-vs-raw-arm64-silicon)
2. [How the 1,608-Instruction Estimator Works (End-to-End Architecture)](#2-how-the-1608-instruction-estimator-works-end-to-end-architecture)
3. [Bit-for-Bit Verification Against Actual Stata `reghdfe v6.13.1`](#3-bit-for-bit-verification-against-actual-stata-reghdfe-v6131)
4. [4-Way Apple M5 Comparison & Apple M5 Max Symmetric Audit Receipt (Dec 25, 2026)](#4-4-way-apple-m5-comparison--apple-m5-max-symmetric-audit-receipt-dec-25-2026)
5. [Inside the `16,636-Byte` Binary: Raw Hex, Mach-O & Live Disassembly](#5-inside-the-16636-byte-binary-raw-hex-mach-o--live-disassembly)
6. [Real Economic Application: IMF PortWatch Global Chokepoints](#6-real-economic-application-imf-portwatch-global-chokepoints)
7. [Honest Scope & Engineering Trade-Offs](#7-honest-scope--engineering-trade-offs)
8. [Reproduce Everything (Including Exact Stata `.do` Verification)](#8-reproduce-everything-including-exact-stata-do-verification)
9. [Repository Map & References](#9-repository-map--references)

---

## 1. Headline Benchmarks: Actual StataNow SE vs. Raw ARM64 Silicon

Measured head-to-head on the **exact same Apple M4 Mac Mini (`arm64`)** against **StataNow SE** running Sergio Correia's **`reghdfe v6.13.1` (10Jan2026)** and **`ftools v2.50.0` (09Jan2026)** over native binary `.dta` files (`benchmarks/results_stata_mm4.json`).

![Head-to-Head on Apple M4: Raw ARM64 vs Actual StataNow SE](assets/stata_vs_silicon_m4.png)

| Workload (Exact Same Apple M4) | Raw ARM64 `silicon_reghdfe` (`16.25 KiB`) | Actual StataNow SE Compute-Only (`.dta` in RAM) | Actual StataNow SE Full Batch (Load + `reghdfe`) | Speedup vs. Stata Batch | Speedup vs. Stata Compute-Only |
|---|---:|---:|---:|---:|---:|
| **A. Real IMF PortWatch 80k**<br>`N = 80,332` · `28 + 2,869` FEs · `2,660` clusters | **9.64 ms**<br>*(10.77 MiB RAM)* | 180.0 ms | 433.39 ms<br>*(80.06 MiB RAM)* | **45.0× faster**<br>*(7.4× less RAM)* | **18.7× faster** |
| **B. 1M-Row × 15,000-FE Panel**<br>`N = 1,000,000` · `10k + 5k` FEs · `2,000` clusters | **110.43 ms**<br>*(117.14 MiB RAM)* | 2,692.0 ms | 2,949.29 ms<br>*(478.98 MiB RAM)* | **26.7× faster**<br>*(4.1× less RAM)* | **24.4× faster** |
| **Deployable Footprint on Disk** | **16.25 KiB** (`16,636 B`) | — | **2,594 MiB** (`StataNow.app`) | **163,502× smaller** | — |

> **Why we report both Stata Batch and Stata Compute-Only:** Stata users often keep an interactive session open with data already in memory. Even when Stata's startup and `.dta` load are excluded completely via `timer on / timer off`, our cold-launched `16.25 KiB` raw ARM64 binary—including OS process creation, XNU `mmap`, singleton dropping, Union-Find, MAP demeaning, CRV1 clustering, and ASCII stdout—still finishes **`18.7×` faster** on 80k rows and **`24.4×` faster** on 1,000,000 rows.

---

## 2. How the 1,608-Instruction Estimator Works (End-to-End Architecture)

```mermaid
flowchart LR
    A["C2SHDF01 Binary<br/>(y, X, fe1, fe2, cl)"] -->|"XNU svc #0x80<br/>open + mmap"| B["Stage 1: Iterative<br/>Singleton Drop<br/>(Correia 2015)"]
    B --> C["Stage 2: Union-Find<br/>Connected Components<br/>df_a = G1 + G2 - C"]
    C --> D["Stage 3: Nested-FE<br/>Cluster Check<br/>(df_a_non_nested)"]
    D --> E["Stage 4: Column-Outer<br/>FWL MAP Demeaning<br/>tol < 1e-11"]
    E --> F["Stage 5: 8-Wide NEON<br/>fmla.2d Gram Matrix +<br/>Gauss-Jordan (X'X)^-1"]
    F --> G["Stage 6: Streaming NEON<br/>IID, HC1 & CRV1 Sandwich +<br/>Raw udiv/msub stdout"]
```

Every stage runs in pure raw ARM64 machine code emitted by `silicon/kernel_reghdfe.py` (supporting arbitrary $N$, $1 \le K \le 16$, and arbitrary $G_1, G_2, G_{\text{cl}}$):

1. **Zero-`libc` XNU Kernel I/O & Memory:** Reads the 48-byte `C2SHDF01` header (`SYS_open=5`, `SYS_read=3`), maps the column-major dataset read-only (`SYS_mmap=197`), and allocates one page-aligned anonymous scratch slab (`MAP_PRIVATE | MAP_ANON`) for all working arrays.
2. **Iterative Cascading Singleton Dropping (Correia 2015):** Maintains a byte mask `active[0..N-1]` and loops counting active group frequencies into `cnt1[G1]` and `cnt2[G2]`, dropping any observation with `cnt1[fe1[i]] <= 1` or `cnt2[fe2[i]] <= 1` until a pass drops zero rows. Compacts surviving $N_{\text{eff}}$ rows into contiguous column-major memory (zero-copying read-only FE/cluster arrays when $N_{\text{dropped}} = 0$) and computes $\text{TSS}_{\text{full}} = \sum_i (y_i - \bar{y})^2$ via 8-wide NEON FP64 prior to demeaning.
3. **Exact Bipartite Graph Connected Components (Raw ARM64 Union-Find):** Runs Disjoint Set Union with path-halving (`parent[x] = parent[parent[x]]`) across all active edges $(\text{fe1}_i, G_1 + \text{fe2}_i)$ to compute the exact number of connected components $C$ and exact dummy-matrix rank:
   $$\text{df}_a = \operatorname{rank}([D_1, D_2]) = G_{1,\text{active}} + G_{2,\text{active}} - C$$
4. **Exact Nested-FE Detection for Stata CRV1:** Verifies whether every active level of `fe1` or `fe2` maps uniquely to a single cluster ID in `cl`, yielding exact $\text{df}_{a,\text{non-nested}}$ for Stata's finite-sample clustered variance denominator.
5. **Column-Outer Frisch-Waugh-Lovell (FWL) Alternating Projections (MAP):** Demeans each column $(\tilde{y}, \tilde{X}_0, \dots, \tilde{X}_{K-1})$ to convergence ($\max_g |\bar{z}_g| < 10^{-11}$, capped at 500 iterations) before advancing to the next column so the active column stays L2-cache resident, using 4×-unrolled bottom-tested gather/scatter sweeps and branchless `fmaxnm`.
6. **8-Wide (4-Accumulator) NEON 128-bit FP64 SIMD Gram Matrix & Gauss-Jordan Inversion:** Computes $\tilde{X}'\tilde{X}$ and $\tilde{X}'\tilde{y}$ using `movi.2d #0` zero-idiom accumulators (`v0, v1, v6, v7`), `ldp q`, and `fmla.2d` (8 FP64 elements / 64 bytes per iteration with 4/2/1 tails), inverts $[\tilde{X}'\tilde{X} \mid I_K]$ via partial-pivot Gauss-Jordan elimination, and computes $\hat{\beta} = (\tilde{X}'\tilde{X})^{-1}\tilde{X}'\tilde{y}$.
7. **All Three Stata VCE Estimators via Streaming NEON Passes:** Computes $e = \tilde{y} - \tilde{X}\hat{\beta}$ in-place via 8-wide NEON `fmls.2d`, forms score columns $e \odot \tilde{X}_k$ via `fmul.2d`, reuses `_dot_neon` for $M_{\text{HC1}}$ and column-major $M_{\text{CRV1}} = U'U$, and emits:
   - **IID:** $\widehat{\text{SE}}_{\text{IID},k} = \sqrt{[(\tilde{X}'\tilde{X})^{-1}]_{kk} \cdot \frac{\text{RSS}}{N_{\text{eff}} - K - \text{df}_a}}$
   - **HC1 (`vce(robust)`):** $\widehat{\text{SE}}_{\text{HC1},k} = \sqrt{\frac{N_{\text{eff}}}{N_{\text{eff}} - K - \text{df}_a} \cdot [(\tilde{X}'\tilde{X})^{-1}(\sum_i e_i^2 \tilde{x}_i \tilde{x}_i')(\tilde{X}'\tilde{X})^{-1}]_{kk}}$
   - **CRV1 (`vce(cluster cl)`):** Aggregates cluster score vectors $u_g = \sum_{i \in g} e_i \tilde{x}_i$, forms $M = U'U$, and applies Stata's exact small-sample correction:
     $$q_c = \frac{G_{\text{cl}}}{G_{\text{cl}} - 1} \cdot \frac{N_{\text{eff}} - 1}{N_{\text{eff}} - K - \text{df}_{a,\text{non-nested}}}, \qquad \widehat{\text{SE}}_{\text{CRV1},k} = \sqrt{q_c \cdot [(\tilde{X}'\tilde{X})^{-1} M (\tilde{X}'\tilde{X})^{-1}]_{kk}}$$

---

## 3. Bit-for-Bit Verification Against Actual Stata `reghdfe v6.13.1`

### Panel A: Real IMF PortWatch 80k (`data/portwatch_hdfe_80k.bin`)

`reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2) vce(cluster cl)` (`N = 80,332`, `G1 = 28`, `G2 = 2,869`, `df_a = 2,896`, `G_cl = 2,660`, converged in `2` MAP iterations):

| Parameter | Actual StataNow SE `reghdfe v6.13.1` | Raw ARM64 `silicon_reghdfe` (`16.25 KiB`) | Abs Error |
|---|---:|---:|---:|
| `BETA_0` (`n_container`) | `0.034325254397103` | `0.034325254` | `3.97e-10` |
| `BETA_1` (`n_dry_bulk`) | `0.051626674890041` | `0.051626675` | `1.10e-10` |
| `BETA_2` (`n_general_cargo`) | `-0.008710626649688` | `-0.008710627` | `3.50e-10` |
| `BETA_3` (`n_roro`) | `0.014214950620041` | `0.014214951` | `3.80e-10` |
| `BETA_4` (`n_tanker`) | `0.030112669353434` | `0.030112669` | `3.53e-10` |
| `SE_CRV1_0` | `0.001192634019789` | `0.001192634` | `2.00e-11` |
| `SE_CRV1_1` | `0.000955734701635` | `0.000955735` | `2.98e-10` |
| `SE_CRV1_2` | `0.000641919428265` | `0.000641919` | `4.28e-10` |
| `SE_CRV1_3` | `0.002205893141642` | `0.002205893` | `1.42e-10` |
| `SE_CRV1_4` | `0.001064061338861` | `0.001064061` | `3.39e-10` |
| `SE_HC1_0..4` (max err) | exact match | exact to 9 decimals | `4.97e-10` |
| `SE_IID_0..4` (max err) | exact match | exact to 9 decimals | `4.54e-10` |
| `R2_FULL` / `R2_WITHIN` | `0.944047511` / `0.565795106` | `0.944047511` / `0.565795106` | `< 1.8e-10` |

*(The `< 5e-10` ceiling is strictly the `0.5e-9` rounding floor of our 9-decimal ASCII printer; internal IEEE-754 FP64 registers agree to `~1e-15`.)*

### Panel B: Adversarial Edge Fixture (`data/edge_singletons_components.bin`) — The Connected-Components Discovery

To stress-test every corner of Correia's specification, `data/edge_singletons_components.bin` contains **4-step cascading singletons** (`704 -> 700` rows), **2 disconnected bipartite FE components** (`G1_active = 18`, `G2_active = 35`), and **`FE1` strictly nested inside `cl`**:

| Estimator | Dropped Singletons | Bipartite `DF_A` (IID) | Residual `df_r` | `SE_IID_0` | `SE_CRV1_0` |
|---|---:|---:|---:|---:|---:|
| **Actual StataNow SE `reghdfe v6.13.1`** | **4** | **51** *(exact rank)* | **644** | **`0.019392827`** | **`0.018900713`** |
| **Raw ARM64 `silicon_reghdfe` (`16.25 KiB`)** | **4** | **51** *(Union-Find)* | **644** | **`0.019392827`** | **`0.018900713`** |
| `pyfixest 0.70.1` | 4 | 52 *(1-comp heuristic)* | 643 | `0.019407901` | `0.018900713` |

Because `silicon_reghdfe` runs exact graph Union-Find in raw ARM64 (`N_COMPONENTS = 2`, `DF_A = 18 + 35 - 2 = 51`), **it reproduces real Stata `reghdfe v6.13.1` to all 9 printed digits**, matching Stata even where `pyfixest 0.70.1` uses the 1-component heuristic `G1 + G2 - 1 = 52`.

---

## 4. 4-Way Apple M5 Comparison & Apple M5 Max Symmetric Audit Receipt (Dec 25, 2026)

Measured end-to-end on **Apple M5 (`24 GB`, macOS 27.3.1, Dec 24, 2026)** via `benchmarks/run_benchmarks.py` using `/usr/bin/time -l` (direct Python interpreters with zero `uv` wrapper overhead; full JSON in `benchmarks/results_apple_m5.json`):

![4-Way Apple M5 Latency](assets/benchmark_speedup.png)

![Deployable Footprint and Peak RAM](assets/footprint_vs_rss.png)

| Workload (Apple M5, Dec 24, 2026) | Raw ARM64 (`16.25 KiB`) | C `-O3 -mcpu=native` (`34.9 KiB`) | Python `scipy.sparse` (`87.2 MiB`) | Python `pyfixest 0.70.1` (`138.6 MiB`) |
|---|---:|---:|---:|---:|
| **A. Real IMF PortWatch 80k**<br>`80,332` rows · `2,897` FEs · `2,660` clusters | **7.50 ms**<br>*(10.8 MiB)* | 8.89 ms<br>*(1.19× slower · 10.9 MiB)* | 134.01 ms<br>*(17.9× slower · 80.4 MiB)* | 613.03 ms<br>*(81.7× slower · 227.5 MiB)* |
| **B. 1M-Row × 15,000-FE Panel**<br>`1,000,000` rows · `10k × 5k` FEs · `2,000` clusters | **91.85 ms**<br>*(117.2 MiB)* | 89.53 ms<br>*(0.97× · 124.8 MiB)* | 677.66 ms<br>*(7.4× slower · 425.2 MiB)* | 791.18 ms<br>*(8.6× slower · 857.2 MiB)* |
| **Deployable Disk Footprint** | **16.25 KiB** *(1×)* | 34.9 KiB *(2.1×)* | 87.2 MiB *(5,495×)* | 138.6 MiB *(8,737×)* |

### Apple M5 Max Symmetric Audit Receipt (Dec 25, 2026)

Audited symmetrically on **Apple M5 Max (`36 GB`, macOS 27.3, Apple clang `21.0.0`, `clang -O3 -mcpu=native -lm`, strict IEEE-754 — zero `-ffast-math`)** using interleaved alternating median trials:

- **ARM64 kernel fixes (`silicon/arm64.py`, `silicon/kernel_reghdfe.py`):** Replaced Apple Silicon non-zero-idiom `eor.16b v,v,v` clears in `_dot_neon` with `movi.2d #0` (verified zero `eor.16b` in `otool -tv`), eliminated top-tested 2-branch loops across Stages 1–6, switched Stage 4 MAP demeaning to column-outer order (keeping each 8 MB column L2-resident), unrolled `_map_sweep` 4× with branchless `fmaxnm`, upgraded `_dot_neon` to 4 accumulators (8 FP64 / 64 B per iter via `ldp q` + `fmla.2d`), and replaced row-strided Stage 6 with streaming NEON `fmls.2d`/`fmul.2d` + zero-copy FE/cluster pointers when `N_dropped == 0`. Total executable remains **exactly `16,636 B` (`16.25 KiB`)**.
- **C baseline symmetric fixes (`baselines/c/reghdfe.c`):** Added `restrict` qualifiers across hot functions, replaced 60 MB `fread` + `memcpy` double-copy with POSIX `mmap(PROT_READ)` (zero-copy FE/cluster arrays when `N_dropped == 0`), removed 3 redundant `remap_ids` scatter passes, added portable strict-IEEE-754 8-accumulator `dot_f64` (compiles under `-O3 -mcpu=native` to 4-acc `movi.2d` + `ldp q` + `fmla.2d`), and aligned Stage 6 to streaming passes.

| Workload (Apple M5 Max, Interleaved Median, Dec 25, 2026) | Pre-Audit ARM64 / C (`C/ARM64`) | Post-Audit Raw ARM64 (`16.25 KiB`) | Post-Audit C `-O3 -mcpu=native` (`50.57 KiB`) | Symmetric Parity (`C / ARM64`) | Max `\|ARM64 - C\|` |
|---|---:|---:|---:|---:|---:|
| **A. Real IMF PortWatch 80k** (`n = 25` interleaved)<br>`80,332` rows · `2,897` FEs · `2,660` clusters | `7.372` / `8.756 ms` (`1.188×`) | **7.260 ms**<br>*(min 6.939 · 10.1 MiB)* | **7.240 ms**<br>*(min 6.888 · 10.2 MiB)* | **0.997×** | `4.97e-10` |
| **B. 1M-Row × 15,000-FE Panel** (`n = 15` interleaved)<br>`1,000,000` rows · `10k × 5k` FEs · `2,000` clusters | `87.352` / `84.676 ms` (`0.969×`) | **60.926 ms** *(-30.3%)*<br>*(min 60.679 · 106.0 MiB)* | **60.740 ms** *(-28.3%)*<br>*(min 60.528 · 105.8 MiB)* | **0.997×** | `4.72e-10` |
| **C. Cascading Singletons Edge** (`n = 25` interleaved)<br>`704 -> 700` rows · `4` drops · `2` components | `1.945` / `1.899 ms` (`0.976×`) | **1.837 ms**<br>*(min 1.544 · 1.6 MiB)* | **1.758 ms**<br>*(min 1.620 · 1.7 MiB)* | **0.957×** *(spawn-bound)* | `4.71e-10` |

> Both implementations improved by **~28%–30%** on the 1M-row panel (`87.35 -> 60.93 ms` for ARM64; `84.68 -> 60.74 ms` for C) while cutting Peak RSS by `11–19 MiB` and converging to **`0.997×` symmetric parity** (within `0.3%` across both 80k and 1M workloads) under strict IEEE-754 arithmetic with `scripts/verify.sh` 100% PASS.

---

## 5. Inside the `16,636-Byte` Binary: Raw Hex, Mach-O & Live Disassembly

`silicon/macho.py` emits a spec-compliant Apple Silicon Mach-O 64-bit executable directly from raw bytes: one 16 KiB VM page (`0x0000..0x3FFF`) holding the Mach-O header, 10 load commands, `1,608` raw 32-bit AArch64 words (`6,432 B` in `__TEXT,__text`), and `232 B` of FP64/string constants (`__TEXT,__const`), followed by a `252 B` embedded **SHA-256 `CS_CodeDirectory` (`v=20400`, `flags=0x20002`)** in `__LINKEDIT`.

> **Note on `otool -L`:** macOS ARM64 requires every executable to declare `/usr/lib/dyld` and `/usr/lib/libSystem.B.dylib` in its Mach-O header so XNU's loader will launch it. Inside `__text`, `silicon_reghdfe` contains **zero `libc` stubs, zero GOT/PLT entries, and zero external library calls**—every OS interaction traps directly via `svc #0x80`.

### Actual Raw 32-Bit Machine Words at Entry (`0x100001000`, `otool -tv build/silicon_reghdfe`)

```text
  Raw 32-bit Hex  |  Virtual Addr      Disassembly                 Meaning
  ────────────────┼──────────────────────────────────────────────────────────────────
  0xF100081F      |  0000000100001000  cmp   x0, #0x2              ; require argc >= 2
  0x5400008A      |  0000000100001004  b.ge  0x100001014           ; jump to main if ok
  0xD2800020      |  0000000100001008  mov   x0, #0x1              ; exit status = 1
  0xD2800030      |  000000010000100c  mov   x16, #0x1             ; XNU SYS_exit
  0xD4001001      |  0000000100001010  svc   #0x80                 ; trap to XNU kernel
  0xD10803FF      |  0000000100001014  sub   sp, sp, #0x200        ; 512 B frame
  0x910003FC      |  0000000100001018  mov   x28, sp
  0xF9400433      |  000000010000101c  ldr   x19, [x1, #0x8]       ; x19 = argv[1]
  0xAA1303E0      |  0000000100001020  mov   x0, x19               ; path
  0xD2800001      |  0000000100001024  mov   x1, #0x0              ; O_RDONLY
  0xD2800002      |  0000000100001028  mov   x2, #0x0              ; mode = 0
  0xD28000B0      |  000000010000102c  mov   x16, #0x5             ; XNU SYS_open
  0xD4001001      |  0000000100001030  svc   #0x80                 ; open file directly
```

### Actual 8-Wide (4-Accumulator) NEON 128-bit FP64 Dot-Product Loop (`otool -tv build/silicon_reghdfe`)

```asm
0000000100002498  movi.2d v0, #0000000000000000 ; Apple Silicon zero-idiom clear (no eor.16b stall)
000000010000249c  movi.2d v1, #0000000000000000
00000001000024a0  movi.2d v6, #0000000000000000
00000001000024a4  movi.2d v7, #0000000000000000
00000001000024a8  lsr     x9, x2, #3            ; N_eff / 8 (64 bytes = 1 cache line per iter)
00000001000024ac  cbz     x9, 0x1000024ec
00000001000024b0  ldp     q2, q3, [x0]          ; load 4x FP64 from column A
00000001000024b4  ldp     q4, q5, [x1]          ; load 4x FP64 from column B
00000001000024b8  fmla.2d v0, v2, v4            ; 128-bit NEON FP64 FMA (acc 0)
00000001000024bc  fmla.2d v1, v3, v5            ; 128-bit NEON FP64 FMA (acc 1)
00000001000024c0  ldp     q16, q17, [x0, #0x20] ; load next 4x FP64 from column A
00000001000024c4  ldp     q18, q19, [x1, #0x20] ; load next 4x FP64 from column B
00000001000024c8  fmla.2d v6, v16, v18          ; 128-bit NEON FP64 FMA (acc 2)
00000001000024cc  fmla.2d v7, v17, v19          ; 128-bit NEON FP64 FMA (acc 3)
00000001000024d0  add     x0, x0, #0x40
00000001000024d4  add     x1, x1, #0x40
00000001000024d8  subs    x9, x9, #0x1
00000001000024dc  b.ne    0x1000024b0
00000001000024e0  fadd.2d v0, v0, v1            ; pairwise reduction across 4 accumulators
00000001000024e4  fadd.2d v6, v6, v7
00000001000024e8  fadd.2d v0, v0, v6
```

---

## 6. Real Economic Application: IMF PortWatch Global Chokepoints

Our primary benchmark dataset (`data/portwatch_hdfe_80k.bin`, `4.82 MB`) is drawn directly from **IMF PortWatch** daily global maritime chokepoint transit records (`2019–2026`, `80,332` observations across 28 chokepoints including the Suez Canal, Panama Canal, Strait of Malacca, Strait of Hormuz, and Bab el-Mandeb).

Absorbing **28 chokepoint FEs + 2,869 daily global calendar-date FEs** (sweeping out every global shipping cycle, COVID shock, and Red Sea disruption) and clustering standard errors across **2,660 chokepoint×year-month clusters** reveals:
- **Container ships (`+0.0343 Mt/transit`, `t = 28.8`):** Once chokepoint heterogeneity and daily global shocks are absorbed, each additional container transit adds `~34.3 kt` of daily capacity (compared to a heavily downward-biased `+3.2 kt` in naive pooled OLS!).
- **Dry bulk (`+0.0516 Mt/transit`, `t = 54.0`)** and **Tankers (`+0.0301 Mt/transit`, `t = 28.3`)** drive the largest within-chokepoint tonnage elasticities, while **CRV1 clustering inflates SEs by `2.0×–3.5×` over IID** (`0.00119` vs `0.00039` for containers), confirming strong within-month serial correlation at chokepoints.
- **Model fit:** $R^2_{\text{full}} = 0.9440$, $R^2_{\text{within}} = 0.5658$.

---

## 7. Honest Scope & Engineering Trade-Offs

| Capability | `silicon_reghdfe` (`16.25 KiB`) | Actual StataNow SE `reghdfe v6.13.1` (`2,594 MiB`) |
|---|---|---|
| Two-way HDFE (`absorb(fe1 fe2)`) + FWL MAP | **Yes** (`< 5e-10` parity) | Yes |
| Iterative cascading singleton dropping | **Yes** (exact) | Yes |
| Exact bipartite connected-components `df_a` | **Yes** (Union-Find) | Yes |
| IID, HC1 (`vce(robust)`), CRV1 (`vce(cluster cl)`) + nested-FE DoF | **Yes** (exact) | Yes |
| Speed on 80k real / 1M × 15k-FE panel (Apple M4) | **`9.6 ms` / `110.4 ms`** | `433.4 ms` / `2,949.3 ms` |
| 3+ way FEs, slope FEs (`fe#c.x`), multi-way cluster, weights, IV/2SLS | Not yet (incremental ARM64 modules) | **Yes** |
| Cross-OS / x86-64 portability | Apple Silicon macOS (`arm64`) only | **Yes** (macOS / Linux / Windows) |

**Bottom line:** `reghdfe-silicon` does not replace Stata for interactive exploration or exotic IV/multi-way-cluster syntax. It proves empirically that the computational heart of applied econometrics can be compiled straight to **16 KiB of verified bare-metal ARM64 silicon**—delivering **`26×–45×` speedups over StataNow SE** and **`8×–82×` speedups over `pyfixest`** with zero runtime stack, ideal for bootstrap loops, structural simulations, policy engines, and CI verification.

---

## 8. Reproduce Everything (Including Exact Stata `.do` Verification)

### A. Emit, Run & Audit on Any Apple Silicon Mac (Stdlib Only — Zero Dependencies)

```bash
# 1. Emit build/silicon_reghdfe (16,636 bytes, ~1 ms, Python stdlib only)
PYTHONPATH=. python3 silicon/kernel_reghdfe.py

# 2. Run on real IMF PortWatch 80k & cascading-singleton edge fixture
./build/silicon_reghdfe data/portwatch_hdfe_80k.bin
./build/silicon_reghdfe data/edge_singletons_components.bin

# 3. Inspect raw ARM64/NEON disassembly & inline SHA-256 signature
otool -tv build/silicon_reghdfe | head -n 45
codesign -dvv build/silicon_reghdfe

# 4. Run full local CI suite (0 hosted GitHub Actions):
#    emits silicon_reghdfe, compiles C -O3 baseline, runs ruff, verifies 90+ ARM64/NEON
#    instructions via `otool -tv`, checks parity on both fixtures, verifies SHA-256 receipts
bash scripts/verify.sh
```

### B. Re-Run the 4-Way Apple Silicon Benchmark & Charts

```bash
uv run --with pyfixest,numpy,pandas,scipy,matplotlib python3 benchmarks/run_benchmarks.py
uv run --with numpy,matplotlib python3 benchmarks/plot_results.py
```

### C. Verify Directly Inside Your Own Stata (`reghdfe`)

Export `data/portwatch_hdfe_80k.bin` or `data/edge_singletons_components.bin` to `.dta` and run:

```stata
* Real IMF PortWatch 80k (matches silicon_reghdfe to all 9 printed decimals):
use portwatch_80k.dta, clear
reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2) vce(cluster cl)
reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2) vce(robust)
reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2)

* Cascading singletons + 2 disconnected components (exact df_a=51, df_r=644):
use edge.dta, clear
reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2) vce(cluster cl)
reghdfe y x0 x1 x2 x3 x4, absorb(fe1 fe2)
```

---

## 9. Repository Map & References

```text
reghdfe-silicon/
├── silicon/
│   ├── arm64.py                       # Two-pass 32-bit AArch64 + NEON + uint32 gather encoder
│   ├── macho.py                       # Raw Mach-O 64-bit + inline SHA-256 LC_CODE_SIGNATURE
│   ├── runtime_helpers.py             # Direct XNU svc #0x80 syscalls & zero-libc FP64 formatter
│   └── kernel_reghdfe.py              # Complete 2-way HDFE + Union-Find + CRV1 emitter (1,608 instrs)
├── data/
│   ├── portwatch_hdfe_80k.bin         # 80,332 real IMF PortWatch transits (4.82 MB)
│   ├── edge_singletons_components.bin # 4-step cascading singletons + 2-component fixture
│   └── manifest.json                  # SHA-256 receipts & pyfixest 0.70.1 oracle
├── baselines/
│   ├── c/reghdfe.c                    # clang -O3 -mcpu=native reference baseline
│   └── python/bench_{pyfixest,scipy_sparse}.py
├── benchmarks/
│   ├── run_benchmarks.py              # 4-way Apple Silicon /usr/bin/time -l benchmark harness
│   ├── plot_results.py                # Publication chart generator
│   ├── results_apple_m5.json          # Live Apple M5 4-way results
│   └── results_stata_mm4.json         # Live Apple M4 actual StataNow SE reghdfe v6.13.1 results
├── tests/
│   ├── test_arm64_encoder.py          # Verifies 90+ emitted opcodes against Apple `otool -tv`
│   ├── test_reghdfe_parity.py         # Exact parity (<1e-7) on PortWatch 80k & edge fixtures
│   └── test_binary_hygiene.py         # <=32 KiB size, codesign -v, otool -L, zero hosted CI
├── assets/                            # Bespoke header plate + 3 live hardware benchmark charts
└── scripts/verify.sh                  # Executable local CI parity script
```

### Companion Repository & Academic References
- **Companion Repo:** [`deluair/command-to-silicon`](https://github.com/deluair/command-to-silicon) — Raw ARM64 NEON OLS, Hidalgo-Hausmann ECI/RCA, and zero-`libm` 10M-path Monte Carlo VaR on Apple Silicon.
- **Correia, S. (2015).** *Singletons, Cluster-Robust Standard Errors and Fixed Effects: A Bad Mix.* Technical Note, Duke University.
- **Correia, S. (2016).** *A Feasible Estimator for Linear Models with Multi-Way Fixed Effects.* Working Paper (`reghdfe`).
- **Gaure, S. (2013).** *OLS with Multiple High Dimensional Category Variables.* Computational Statistics & Data Analysis, 66, 8–18.
- **IMF PortWatch.** Global Maritime Chokepoint Daily Transit Statistics (2019–2026).

---

*Built and verified on Apple M4, Apple M5 & Apple M5 Max (`arm64`) by Md Deluair Hossen. MIT License.*
