#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HDR_SIZE 48
#define MAP_TOL 1e-11
#define MAP_MAX_ITERS 500

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) die("out of memory");
    return p;
}

static uint32_t uf_find(uint32_t *restrict parent, uint32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static double dot_f64(const double *restrict a, const double *restrict b, uint64_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    double s = ((s0 + s2) + (s4 + s6)) + ((s1 + s3) + (s5 + s7));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void axpy_neg(double *restrict dst, const double *restrict src, uint64_t n, double alpha) {
    for (uint64_t i = 0; i < n; i++) {
        dst[i] -= alpha * src[i];
    }
}

static void mul_inplace(double *restrict dst, const double *restrict src, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        dst[i] *= src[i];
    }
}

static void scatter_add(
    const double *restrict src,
    uint64_t n,
    const uint32_t *restrict ids,
    double *restrict dst
) {
    for (uint64_t i = 0; i < n; i++) {
        dst[ids[i]] += src[i];
    }
}

static void invert_matrix(const double *restrict a, double *restrict inv, uint64_t k) {
    double *aug = (double *)xmalloc(k * (2 * k) * sizeof(double));
    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t j = 0; j < k; j++) {
            aug[i * 2 * k + j] = a[i * k + j];
            aug[i * 2 * k + k + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (uint64_t col = 0; col < k; col++) {
        uint64_t piv = col;
        double max_val = fabs(aug[col * 2 * k + col]);
        for (uint64_t row = col + 1; row < k; row++) {
            double v = fabs(aug[row * 2 * k + col]);
            if (v > max_val) {
                max_val = v;
                piv = row;
            }
        }
        if (max_val < 1e-18) die("singular X'X matrix");
        if (piv != col) {
            for (uint64_t j = 0; j < 2 * k; j++) {
                double tmp = aug[col * 2 * k + j];
                aug[col * 2 * k + j] = aug[piv * 2 * k + j];
                aug[piv * 2 * k + j] = tmp;
            }
        }
        double inv_piv = 1.0 / aug[col * 2 * k + col];
        for (uint64_t j = 0; j < 2 * k; j++) {
            aug[col * 2 * k + j] *= inv_piv;
        }
        for (uint64_t row = 0; row < k; row++) {
            if (row == col) continue;
            double factor = aug[row * 2 * k + col];
            if (factor == 0.0) continue;
            for (uint64_t j = 0; j < 2 * k; j++) {
                aug[row * 2 * k + j] -= factor * aug[col * 2 * k + j];
            }
        }
    }

    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t j = 0; j < k; j++) {
            inv[i * k + j] = aug[i * 2 * k + k + j];
        }
    }
    free(aug);
}

static void sandwich_diag(
    const double *restrict bread,
    const double *restrict meat,
    double *restrict out_se,
    double scale,
    uint64_t k
) {
    double *tmp = (double *)xcalloc(k * k, sizeof(double));
    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t l = 0; l < k; l++) {
            double bil = bread[i * k + l];
            for (uint64_t j = 0; j < k; j++) {
                tmp[i * k + j] += bil * meat[l * k + j];
            }
        }
    }
    for (uint64_t i = 0; i < k; i++) {
        double s = 0.0;
        for (uint64_t l = 0; l < k; l++) {
            s += tmp[i * k + l] * bread[l * k + i];
        }
        out_se[i] = sqrt(scale * s);
    }
    free(tmp);
}

static int demean_column(
    double *restrict v,
    uint64_t n,
    const uint32_t *restrict fe1,
    const uint32_t *restrict fe2,
    uint64_t g1,
    uint64_t g2,
    const double *restrict inv_cnt1,
    const double *restrict inv_cnt2,
    double *restrict buf1,
    double *restrict buf2
) {
    const double tol = MAP_TOL;
    int iter = 0;
    for (iter = 1; iter <= MAP_MAX_ITERS; iter++) {
        memset(buf1, 0, g1 * sizeof(double));
        for (uint64_t i = 0; i < n; i++) {
            buf1[fe1[i]] += v[i];
        }
        double max_diff = 0.0;
        for (uint64_t g = 0; g < g1; g++) {
            double m = buf1[g] * inv_cnt1[g];
            buf1[g] = m;
            double am = fabs(m);
            if (am > max_diff) max_diff = am;
        }
        for (uint64_t i = 0; i < n; i++) {
            v[i] -= buf1[fe1[i]];
        }

        memset(buf2, 0, g2 * sizeof(double));
        for (uint64_t i = 0; i < n; i++) {
            buf2[fe2[i]] += v[i];
        }
        for (uint64_t g = 0; g < g2; g++) {
            double m = buf2[g] * inv_cnt2[g];
            buf2[g] = m;
            double am = fabs(m);
            if (am > max_diff) max_diff = am;
        }
        for (uint64_t i = 0; i < n; i++) {
            v[i] -= buf2[fe2[i]];
        }

        if (max_diff < tol) break;
    }
    return iter;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("open failed");

    struct stat st;
    if (fstat(fd, &st) != 0) die("fstat failed");
    uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < HDR_SIZE) die("file too small");

    const uint8_t *mapped = (const uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) die("mmap failed");

    if (memcmp(mapped, "C2SHDF01", 8) != 0) die("invalid magic");
    uint64_t hdr[5];
    memcpy(hdr, mapped + 8, 5 * sizeof(uint64_t));
    uint64_t n = hdr[0];
    uint64_t k = hdr[1];
    uint64_t g1_in = hdr[2];
    uint64_t g2_in = hdr[3];
    uint64_t gcl_in = hdr[4];

    uint64_t expected = HDR_SIZE + (1 + k) * n * sizeof(double) + 3 * n * sizeof(uint32_t);
    if (file_size != expected) die("file size mismatch");

    size_t off = HDR_SIZE;
    const double *in_y = (const double *)(mapped + off);
    off += n * sizeof(double);
    const double *in_x = (const double *)(mapped + off);
    off += k * n * sizeof(double);
    const uint32_t *in_fe1 = (const uint32_t *)(mapped + off);
    off += n * sizeof(uint32_t);
    const uint32_t *in_fe2 = (const uint32_t *)(mapped + off);
    off += n * sizeof(uint32_t);
    const uint32_t *in_cl = (const uint32_t *)(mapped + off);

    /* Iterative cascading singleton dropping */
    uint8_t *active = (uint8_t *)xmalloc(n);
    memset(active, 1, n);
    uint32_t *cnt1 = (uint32_t *)xmalloc(g1_in * sizeof(uint32_t));
    uint32_t *cnt2 = (uint32_t *)xmalloc(g2_in * sizeof(uint32_t));

    uint64_t n_eff = n;
    for (;;) {
        memset(cnt1, 0, g1_in * sizeof(uint32_t));
        memset(cnt2, 0, g2_in * sizeof(uint32_t));
        for (uint64_t i = 0; i < n; i++) {
            if (!active[i]) continue;
            cnt1[in_fe1[i]]++;
            cnt2[in_fe2[i]]++;
        }
        uint64_t dropped = 0;
        for (uint64_t i = 0; i < n; i++) {
            if (!active[i]) continue;
            if (cnt1[in_fe1[i]] <= 1 || cnt2[in_fe2[i]] <= 1) {
                active[i] = 0;
                dropped++;
            }
        }
        n_eff -= dropped;
        if (dropped == 0) break;
    }

    uint64_t n_dropped = n - n_eff;
    if (n_eff == 0) die("all observations dropped as singletons");

    /* Copy active y & X once; zero-copy FE/cluster arrays when no singletons dropped */
    double *y = (double *)xmalloc(n_eff * sizeof(double));
    double *x = (double *)xmalloc(k * n_eff * sizeof(double));
    uint32_t *fe1_own = NULL;
    uint32_t *fe2_own = NULL;
    uint32_t *cl_own = NULL;
    const uint32_t *fe1 = in_fe1;
    const uint32_t *fe2 = in_fe2;
    const uint32_t *cl = in_cl;
    uint32_t *cnt_cl = (uint32_t *)xcalloc(gcl_in, sizeof(uint32_t));

    double y_sum = 0.0;
    if (n_dropped == 0) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        uint64_t i = 0;
        for (; i + 4 <= n_eff; i += 4) {
            double v0 = in_y[i + 0], v1 = in_y[i + 1], v2 = in_y[i + 2], v3 = in_y[i + 3];
            y[i + 0] = v0;
            y[i + 1] = v1;
            y[i + 2] = v2;
            y[i + 3] = v3;
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
        }
        y_sum = (s0 + s2) + (s1 + s3);
        for (; i < n_eff; i++) {
            double vi = in_y[i];
            y[i] = vi;
            y_sum += vi;
        }
        for (uint64_t r = 0; r < n_eff; r++) cnt_cl[in_cl[r]]++;
        memcpy(x, in_x, k * n_eff * sizeof(double));
    } else {
        fe1_own = (uint32_t *)xmalloc(n_eff * sizeof(uint32_t));
        fe2_own = (uint32_t *)xmalloc(n_eff * sizeof(uint32_t));
        cl_own = (uint32_t *)xmalloc(n_eff * sizeof(uint32_t));
        uint64_t w = 0;
        for (uint64_t i = 0; i < n; i++) {
            if (!active[i]) continue;
            double yi = in_y[i];
            y[w] = yi;
            y_sum += yi;
            fe1_own[w] = in_fe1[i];
            fe2_own[w] = in_fe2[i];
            uint32_t ci = in_cl[i];
            cl_own[w] = ci;
            cnt_cl[ci]++;
            w++;
        }
        for (uint64_t j = 0; j < k; j++) {
            const double *src = in_x + j * n;
            double *dst = x + j * n_eff;
            uint64_t wj = 0;
            for (uint64_t i = 0; i < n; i++) {
                if (active[i]) dst[wj++] = src[i];
            }
        }
        fe1 = fe1_own;
        fe2 = fe2_own;
        cl = cl_own;
    }
    free(active);

    /* Active group counts and precomputed inverse FE counts */
    double *inv_cnt1 = (double *)xmalloc(g1_in * sizeof(double));
    double *inv_cnt2 = (double *)xmalloc(g2_in * sizeof(double));
    uint64_t g1_act = 0, g2_act = 0, gcl_act = 0;
    for (uint64_t g = 0; g < g1_in; g++) {
        if (cnt1[g]) {
            g1_act++;
            inv_cnt1[g] = 1.0 / (double)cnt1[g];
        } else {
            inv_cnt1[g] = 0.0;
        }
    }
    for (uint64_t g = 0; g < g2_in; g++) {
        if (cnt2[g]) {
            g2_act++;
            inv_cnt2[g] = 1.0 / (double)cnt2[g];
        } else {
            inv_cnt2[g] = 0.0;
        }
    }
    for (uint64_t g = 0; g < gcl_in; g++) {
        if (cnt_cl[g]) gcl_act++;
    }
    free(cnt_cl);

    /* Exact bipartite connected components via Union-Find (path halving) */
    uint64_t total_nodes = g1_in + g2_in;
    uint32_t *parent = (uint32_t *)xmalloc(total_nodes * sizeof(uint32_t));
    for (uint64_t i = 0; i < total_nodes; i++) parent[i] = (uint32_t)i;
    for (uint64_t i = 0; i < n_eff; i++) {
        uint32_t ru = uf_find(parent, fe1[i]);
        uint32_t rv = uf_find(parent, (uint32_t)g1_in + fe2[i]);
        if (ru != rv) parent[ru] = rv;
    }
    uint64_t n_comp = 0;
    for (uint64_t g = 0; g < g1_in; g++) {
        if (cnt1[g] && parent[g] == (uint32_t)g) n_comp++;
    }
    for (uint64_t g = 0; g < g2_in; g++) {
        uint32_t node = (uint32_t)(g1_in + g);
        if (cnt2[g] && parent[node] == node) n_comp++;
    }
    free(parent);
    free(cnt1);
    free(cnt2);

    uint64_t df_a = g1_act + g2_act - n_comp;

    /* Nested-FE detection inside CRV1 cluster */
    uint32_t *seen1 = (uint32_t *)xmalloc(g1_in * sizeof(uint32_t));
    memset(seen1, 0xFF, g1_in * sizeof(uint32_t));
    int fe1_nested = 1;
    for (uint64_t i = 0; i < n_eff; i++) {
        uint32_t f = fe1[i];
        uint32_t c = cl[i];
        if (seen1[f] == 0xFFFFFFFFu) seen1[f] = c;
        else if (seen1[f] != c) {
            fe1_nested = 0;
            break;
        }
    }
    free(seen1);

    uint32_t *seen2 = (uint32_t *)xmalloc(g2_in * sizeof(uint32_t));
    memset(seen2, 0xFF, g2_in * sizeof(uint32_t));
    int fe2_nested = 1;
    for (uint64_t i = 0; i < n_eff; i++) {
        uint32_t f = fe2[i];
        uint32_t c = cl[i];
        if (seen2[f] == 0xFFFFFFFFu) seen2[f] = c;
        else if (seen2[f] != c) {
            fe2_nested = 0;
            break;
        }
    }
    free(seen2);

    uint64_t df_a_non_nested = df_a;
    if (fe1_nested && fe2_nested) {
        df_a_non_nested = 0;
    } else if (fe1_nested) {
        df_a_non_nested = g2_act;
    } else if (fe2_nested) {
        df_a_non_nested = g1_act;
    }

    /* Precompute total sum of squares of original active y before demeaning */
    double y_mean = y_sum / (double)n_eff;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
    double t4 = 0.0, t5 = 0.0, t6 = 0.0, t7 = 0.0;
    uint64_t ti = 0;
    for (; ti + 8 <= n_eff; ti += 8) {
        double d0 = y[ti + 0] - y_mean, d1 = y[ti + 1] - y_mean;
        double d2 = y[ti + 2] - y_mean, d3 = y[ti + 3] - y_mean;
        double d4 = y[ti + 4] - y_mean, d5 = y[ti + 5] - y_mean;
        double d6 = y[ti + 6] - y_mean, d7 = y[ti + 7] - y_mean;
        t0 += d0 * d0;
        t1 += d1 * d1;
        t2 += d2 * d2;
        t3 += d3 * d3;
        t4 += d4 * d4;
        t5 += d5 * d5;
        t6 += d6 * d6;
        t7 += d7 * d7;
    }
    double sst = ((t0 + t2) + (t4 + t6)) + ((t1 + t3) + (t5 + t7));
    for (; ti < n_eff; ti++) {
        double d = y[ti] - y_mean;
        sst += d * d;
    }

    /* Demean y and X via Method of Alternating Projections (column-outer for L2 residency) */
    double *buf1 = (double *)xmalloc(g1_in * sizeof(double));
    double *buf2 = (double *)xmalloc(g2_in * sizeof(double));

    int max_iters = demean_column(y, n_eff, fe1, fe2, g1_in, g2_in, inv_cnt1, inv_cnt2, buf1, buf2);
    for (uint64_t j = 0; j < k; j++) {
        int it = demean_column(
            x + j * n_eff, n_eff, fe1, fe2, g1_in, g2_in, inv_cnt1, inv_cnt2, buf1, buf2
        );
        if (it > max_iters) max_iters = it;
    }
    free(buf1);
    free(buf2);
    free(inv_cnt1);
    free(inv_cnt2);
    free(fe1_own);
    free(fe2_own);

    /* Compute X'X and X'y via strict IEEE-754 multi-accumulator dot products */
    double *xtx = (double *)xcalloc(k * k, sizeof(double));
    double *xty = (double *)xcalloc(k, sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        const double *xa = x + a * n_eff;
        xty[a] = dot_f64(xa, y, n_eff);
        for (uint64_t b = a; b < k; b++) {
            const double *xb = x + b * n_eff;
            double s = dot_f64(xa, xb, n_eff);
            xtx[a * k + b] = s;
            xtx[b * k + a] = s;
        }
    }

    double *xtx_inv = (double *)xmalloc(k * k * sizeof(double));
    invert_matrix(xtx, xtx_inv, k);
    free(xtx);

    double *beta = (double *)xcalloc(k, sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        double s = 0.0;
        for (uint64_t b = 0; b < k; b++) s += xtx_inv[a * k + b] * xty[b];
        beta[a] = s;
    }
    free(xty);

    /* Streaming residuals (in-place in y), SST_within, RSS, HC1 meat, and CRV1 scores */
    double sst_within = dot_f64(y, y, n_eff);
    for (uint64_t j = 0; j < k; j++) {
        axpy_neg(y, x + j * n_eff, n_eff, beta[j]);
    }
    double rss = dot_f64(y, y, n_eff);

    double *scores = (double *)xcalloc(k * gcl_in, sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        double *xj = x + j * n_eff;
        mul_inplace(xj, y, n_eff);
        scatter_add(xj, n_eff, cl, scores + j * gcl_in);
    }
    free(y);
    free(cl_own);

    double r2_full = (sst > 0.0) ? (1.0 - rss / sst) : 0.0;
    double r2_within = (sst_within > 0.0) ? (1.0 - rss / sst_within) : 0.0;

    /* IID SEs */
    double dof_resid = (double)n_eff - (double)k - (double)df_a;
    double s2 = rss / dof_resid;
    double *se_iid = (double *)xmalloc(k * sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        se_iid[j] = sqrt(s2 * xtx_inv[j * k + j]);
    }

    /* HC1 SEs: meat_hc1 = (e*X)'(e*X) */
    double *meat_hc1 = (double *)xcalloc(k * k, sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        const double *exa = x + a * n_eff;
        for (uint64_t b = a; b < k; b++) {
            const double *exb = x + b * n_eff;
            double s = dot_f64(exa, exb, n_eff);
            meat_hc1[a * k + b] = s;
            meat_hc1[b * k + a] = s;
        }
    }
    free(x);

    double hc1_scale = (double)n_eff / dof_resid;
    double *se_hc1 = (double *)xmalloc(k * sizeof(double));
    sandwich_diag(xtx_inv, meat_hc1, se_hc1, hc1_scale, k);
    free(meat_hc1);

    /* CRV1 SEs: meat_crv = U'U on column-major scores[K][G_cl] */
    double *meat_crv = (double *)xcalloc(k * k, sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        const double *sa = scores + a * gcl_in;
        for (uint64_t b = a; b < k; b++) {
            const double *sb = scores + b * gcl_in;
            double s = dot_f64(sa, sb, gcl_in);
            meat_crv[a * k + b] = s;
            meat_crv[b * k + a] = s;
        }
    }
    free(scores);

    double dof_crv = (double)n_eff - (double)k - (double)df_a_non_nested;
    double ssc_crv = ((double)(n_eff - 1) / dof_crv) * ((double)gcl_act / (double)(gcl_act - 1));
    double *se_crv1 = (double *)xmalloc(k * sizeof(double));
    sandwich_diag(xtx_inv, meat_crv, se_crv1, ssc_crv, k);
    free(meat_crv);
    free(xtx_inv);

    double *tstat_crv1 = (double *)xmalloc(k * sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        tstat_crv1[j] = beta[j] / se_crv1[j];
    }

    munmap((void *)mapped, file_size);

    /* Output identical KEY=VALUE lines */
    printf("N_INPUT=%llu\n", (unsigned long long)n);
    printf("N_EFF=%llu\n", (unsigned long long)n_eff);
    printf("N_DROPPED_SINGLETONS=%llu\n", (unsigned long long)n_dropped);
    printf("G1_ACTIVE=%llu\n", (unsigned long long)g1_act);
    printf("G2_ACTIVE=%llu\n", (unsigned long long)g2_act);
    printf("N_COMPONENTS=%llu\n", (unsigned long long)n_comp);
    printf("DF_A=%llu\n", (unsigned long long)df_a);
    printf("DF_A_NON_NESTED=%llu\n", (unsigned long long)df_a_non_nested);
    printf("G_CL_ACTIVE=%llu\n", (unsigned long long)gcl_act);
    printf("MAP_ITERS=%d\n", max_iters);
    printf("R2_FULL=%.15g\n", r2_full);
    printf("R2_WITHIN=%.15g\n", r2_within);
    for (uint64_t j = 0; j < k; j++) printf("BETA_%llu=%.15g\n", (unsigned long long)j, beta[j]);
    for (uint64_t j = 0; j < k; j++) printf("SE_IID_%llu=%.15g\n", (unsigned long long)j, se_iid[j]);
    for (uint64_t j = 0; j < k; j++) printf("SE_HC1_%llu=%.15g\n", (unsigned long long)j, se_hc1[j]);
    for (uint64_t j = 0; j < k; j++) printf("SE_CRV1_%llu=%.15g\n", (unsigned long long)j, se_crv1[j]);
    for (uint64_t j = 0; j < k; j++) {
        printf("TSTAT_CRV1_%llu=%.15g\n", (unsigned long long)j, tstat_crv1[j]);
    }

    free(beta);
    free(se_iid);
    free(se_hc1);
    free(se_crv1);
    free(tstat_crv1);
    return 0;
}
