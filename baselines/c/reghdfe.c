#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

static uint64_t uf_find(uint64_t *parent, uint64_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static void uf_union(uint64_t *parent, uint8_t *rank, uint64_t a, uint64_t b) {
    uint64_t ra = uf_find(parent, a);
    uint64_t rb = uf_find(parent, b);
    if (ra == rb) return;
    if (rank[ra] < rank[rb]) {
        parent[ra] = rb;
    } else if (rank[ra] > rank[rb]) {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra]++;
    }
}

static void invert_matrix(const double *a, double *inv, uint64_t k) {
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

static void sandwich(const double *bread, const double *meat, double *out, double scale, uint64_t k) {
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
        for (uint64_t j = 0; j < k; j++) {
            double s = 0.0;
            for (uint64_t l = 0; l < k; l++) {
                s += tmp[i * k + l] * bread[l * k + j];
            }
            out[i * k + j] = scale * s;
        }
    }
    free(tmp);
}

static int demean_column(
    double *v,
    uint64_t n,
    const uint32_t *fe1,
    const uint32_t *fe2,
    uint64_t g1,
    uint64_t g2,
    const double *inv_cnt1,
    const double *inv_cnt2,
    double *buf1,
    double *buf2
) {
    double tol = MAP_TOL;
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

static uint64_t remap_ids(
    uint32_t *ids,
    uint64_t n,
    uint64_t g_max,
    uint64_t *out_counts
) {
    int64_t *map = (int64_t *)xmalloc(g_max * sizeof(int64_t));
    for (uint64_t g = 0; g < g_max; g++) map[g] = -1;

    uint64_t next_id = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t orig = ids[i];
        if (orig >= g_max) die("FE/cluster id out of range");
        int64_t m = map[orig];
        if (m < 0) {
            m = (int64_t)next_id++;
            map[orig] = m;
            out_counts[m] = 0;
        }
        ids[i] = (uint32_t)m;
        out_counts[m]++;
    }
    free(map);
    return next_id;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    struct stat st;
    if (stat(path, &st) != 0) die("stat failed");
    uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < HDR_SIZE) die("file too small");

    FILE *fp = fopen(path, "rb");
    if (!fp) die("fopen failed");

    uint8_t *raw = (uint8_t *)xmalloc(file_size);
    if (fread(raw, 1, file_size, fp) != file_size) die("fread failed");
    fclose(fp);

    if (memcmp(raw, "C2SHDF01", 8) != 0) die("invalid magic");
    uint64_t hdr[5];
    memcpy(hdr, raw + 8, 5 * sizeof(uint64_t));
    uint64_t n = hdr[0];
    uint64_t k = hdr[1];
    uint64_t g1_in = hdr[2];
    uint64_t g2_in = hdr[3];
    uint64_t gcl_in = hdr[4];

    uint64_t expected = HDR_SIZE + (1 + k) * n * sizeof(double) + 3 * n * sizeof(uint32_t);
    if (file_size != expected) die("file size mismatch");

    size_t off = HDR_SIZE;
    double *y = (double *)xmalloc(n * sizeof(double));
    memcpy(y, raw + off, n * sizeof(double));
    off += n * sizeof(double);

    double *x = (double *)xmalloc(k * n * sizeof(double));
    memcpy(x, raw + off, k * n * sizeof(double));
    off += k * n * sizeof(double);

    uint32_t *fe1 = (uint32_t *)xmalloc(n * sizeof(uint32_t));
    memcpy(fe1, raw + off, n * sizeof(uint32_t));
    off += n * sizeof(uint32_t);

    uint32_t *fe2 = (uint32_t *)xmalloc(n * sizeof(uint32_t));
    memcpy(fe2, raw + off, n * sizeof(uint32_t));
    off += n * sizeof(uint32_t);

    uint32_t *cl = (uint32_t *)xmalloc(n * sizeof(uint32_t));
    memcpy(cl, raw + off, n * sizeof(uint32_t));
    free(raw);

    /* Iterative cascading singleton dropping */
    uint8_t *active = (uint8_t *)xmalloc(n);
    memset(active, 1, n);
    uint64_t *cnt1_raw = (uint64_t *)xmalloc(g1_in * sizeof(uint64_t));
    uint64_t *cnt2_raw = (uint64_t *)xmalloc(g2_in * sizeof(uint64_t));

    uint64_t n_eff = n;
    for (;;) {
        memset(cnt1_raw, 0, g1_in * sizeof(uint64_t));
        memset(cnt2_raw, 0, g2_in * sizeof(uint64_t));
        for (uint64_t i = 0; i < n; i++) {
            if (!active[i]) continue;
            cnt1_raw[fe1[i]]++;
            cnt2_raw[fe2[i]]++;
        }
        uint64_t dropped = 0;
        for (uint64_t i = 0; i < n; i++) {
            if (!active[i]) continue;
            if (cnt1_raw[fe1[i]] <= 1 || cnt2_raw[fe2[i]] <= 1) {
                active[i] = 0;
                dropped++;
            }
        }
        n_eff -= dropped;
        if (dropped == 0) break;
    }
    free(cnt1_raw);
    free(cnt2_raw);

    uint64_t n_dropped = n - n_eff;
    if (n_eff == 0) die("all observations dropped as singletons");

    /* Compact active rows in place if any were dropped */
    if (n_dropped > 0) {
        uint64_t w = 0;
        for (uint64_t i = 0; i < n; i++) {
            if (!active[i]) continue;
            if (w != i) {
                y[w] = y[i];
                fe1[w] = fe1[i];
                fe2[w] = fe2[i];
                cl[w] = cl[i];
            }
            w++;
        }
        double *x_compact = (double *)xmalloc(k * n_eff * sizeof(double));
        for (uint64_t j = 0; j < k; j++) {
            double *src = x + j * n;
            double *dst = x_compact + j * n_eff;
            uint64_t wj = 0;
            for (uint64_t i = 0; i < n; i++) {
                if (active[i]) dst[wj++] = src[i];
            }
        }
        free(x);
        x = x_compact;
    }
    free(active);

    /* Remap active FE1, FE2, and cluster ids to dense [0..G_act-1] */
    uint64_t *cnt1 = (uint64_t *)xmalloc(g1_in * sizeof(uint64_t));
    uint64_t *cnt2 = (uint64_t *)xmalloc(g2_in * sizeof(uint64_t));
    uint64_t *cnt_cl = (uint64_t *)xmalloc(gcl_in * sizeof(uint64_t));

    uint64_t g1_act = remap_ids(fe1, n_eff, g1_in, cnt1);
    uint64_t g2_act = remap_ids(fe2, n_eff, g2_in, cnt2);
    uint64_t gcl_act = remap_ids(cl, n_eff, gcl_in, cnt_cl);
    free(cnt_cl);

    /* Exact bipartite connected components via Union-Find */
    uint64_t total_nodes = g1_act + g2_act;
    uint64_t *parent = (uint64_t *)xmalloc(total_nodes * sizeof(uint64_t));
    uint8_t *rank = (uint8_t *)xcalloc(total_nodes, 1);
    for (uint64_t i = 0; i < total_nodes; i++) parent[i] = i;
    for (uint64_t i = 0; i < n_eff; i++) {
        uf_union(parent, rank, fe1[i], g1_act + fe2[i]);
    }
    uint64_t n_comp = 0;
    for (uint64_t i = 0; i < total_nodes; i++) {
        if (parent[i] == i) n_comp++;
    }
    free(parent);
    free(rank);

    uint64_t df_a = g1_act + g2_act - n_comp;

    /* Nested-FE detection inside CRV1 cluster */
    int64_t *fe1_cl = (int64_t *)xmalloc(g1_act * sizeof(int64_t));
    for (uint64_t g = 0; g < g1_act; g++) fe1_cl[g] = -1;
    int fe1_nested = 1;
    for (uint64_t i = 0; i < n_eff; i++) {
        uint32_t f = fe1[i];
        int64_t c = (int64_t)cl[i];
        if (fe1_cl[f] == -1) fe1_cl[f] = c;
        else if (fe1_cl[f] != c) {
            fe1_nested = 0;
            break;
        }
    }
    free(fe1_cl);

    int64_t *fe2_cl = (int64_t *)xmalloc(g2_act * sizeof(int64_t));
    for (uint64_t g = 0; g < g2_act; g++) fe2_cl[g] = -1;
    int fe2_nested = 1;
    for (uint64_t i = 0; i < n_eff; i++) {
        uint32_t f = fe2[i];
        int64_t c = (int64_t)cl[i];
        if (fe2_cl[f] == -1) fe2_cl[f] = c;
        else if (fe2_cl[f] != c) {
            fe2_nested = 0;
            break;
        }
    }
    free(fe2_cl);

    uint64_t df_a_non_nested = df_a;
    if (fe1_nested && fe2_nested) {
        df_a_non_nested = 0;
    } else if (fe1_nested) {
        df_a_non_nested = g2_act;
    } else if (fe2_nested) {
        df_a_non_nested = g1_act;
    }

    /* Precompute total sum of squares of original active y before demeaning */
    double y_sum = 0.0;
    for (uint64_t i = 0; i < n_eff; i++) y_sum += y[i];
    double y_mean = y_sum / (double)n_eff;
    double sst = 0.0;
    for (uint64_t i = 0; i < n_eff; i++) {
        double d = y[i] - y_mean;
        sst += d * d;
    }

    /* Precompute inverse FE counts */
    double *inv_cnt1 = (double *)xmalloc(g1_act * sizeof(double));
    double *inv_cnt2 = (double *)xmalloc(g2_act * sizeof(double));
    for (uint64_t g = 0; g < g1_act; g++) inv_cnt1[g] = 1.0 / (double)cnt1[g];
    for (uint64_t g = 0; g < g2_act; g++) inv_cnt2[g] = 1.0 / (double)cnt2[g];
    free(cnt1);
    free(cnt2);

    /* Demean y and X via Method of Alternating Projections */
    double *buf1 = (double *)xmalloc(g1_act * sizeof(double));
    double *buf2 = (double *)xmalloc(g2_act * sizeof(double));

    int max_iters = demean_column(y, n_eff, fe1, fe2, g1_act, g2_act, inv_cnt1, inv_cnt2, buf1, buf2);
    for (uint64_t j = 0; j < k; j++) {
        int it = demean_column(
            x + j * n_eff, n_eff, fe1, fe2, g1_act, g2_act, inv_cnt1, inv_cnt2, buf1, buf2
        );
        if (it > max_iters) max_iters = it;
    }
    free(buf1);
    free(buf2);
    free(inv_cnt1);
    free(inv_cnt2);
    free(fe1);
    free(fe2);

    /* Compute X'X and X'y */
    double *xtx = (double *)xcalloc(k * k, sizeof(double));
    double *xty = (double *)xcalloc(k, sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        const double *xa = x + a * n_eff;
        double sy = 0.0;
        for (uint64_t i = 0; i < n_eff; i++) sy += xa[i] * y[i];
        xty[a] = sy;
        for (uint64_t b = a; b < k; b++) {
            const double *xb = x + b * n_eff;
            double s = 0.0;
            for (uint64_t i = 0; i < n_eff; i++) s += xa[i] * xb[i];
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

    /* Compute residuals, SST_within, RSS, HC1 meat, and CRV1 cluster scores */
    double *resid = (double *)xmalloc(n_eff * sizeof(double));
    double sst_within = 0.0;
    double rss = 0.0;
    for (uint64_t i = 0; i < n_eff; i++) {
        double yi = y[i];
        sst_within += yi * yi;
        double yhat = 0.0;
        for (uint64_t j = 0; j < k; j++) yhat += x[j * n_eff + i] * beta[j];
        double ei = yi - yhat;
        resid[i] = ei;
        rss += ei * ei;
    }
    free(y);

    double r2_full = (sst > 0.0) ? (1.0 - rss / sst) : 0.0;
    double r2_within = (sst_within > 0.0) ? (1.0 - rss / sst_within) : 0.0;

    /* IID SEs */
    double dof_resid = (double)n_eff - (double)k - (double)df_a;
    double s2 = rss / dof_resid;
    double *se_iid = (double *)xmalloc(k * sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        se_iid[j] = sqrt(s2 * xtx_inv[j * k + j]);
    }

    /* HC1 SEs */
    double *meat_hc1 = (double *)xcalloc(k * k, sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        const double *xa = x + a * n_eff;
        for (uint64_t b = a; b < k; b++) {
            const double *xb = x + b * n_eff;
            double s = 0.0;
            for (uint64_t i = 0; i < n_eff; i++) {
                double ei = resid[i];
                s += (ei * ei) * xa[i] * xb[i];
            }
            meat_hc1[a * k + b] = s;
            meat_hc1[b * k + a] = s;
        }
    }
    double hc1_scale = (double)n_eff / dof_resid;
    double *v_hc1 = (double *)xmalloc(k * k * sizeof(double));
    sandwich(xtx_inv, meat_hc1, v_hc1, hc1_scale, k);
    free(meat_hc1);
    double *se_hc1 = (double *)xmalloc(k * sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        se_hc1[j] = sqrt(v_hc1[j * k + j]);
    }
    free(v_hc1);

    /* CRV1 SEs */
    double *scores = (double *)xcalloc(gcl_act * k, sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        const double *xj = x + j * n_eff;
        for (uint64_t i = 0; i < n_eff; i++) {
            scores[(uint64_t)cl[i] * k + j] += xj[i] * resid[i];
        }
    }
    free(x);
    free(resid);
    free(cl);

    double *meat_crv = (double *)xcalloc(k * k, sizeof(double));
    for (uint64_t g = 0; g < gcl_act; g++) {
        const double *sg = scores + g * k;
        for (uint64_t a = 0; a < k; a++) {
            double sa = sg[a];
            for (uint64_t b = a; b < k; b++) {
                meat_crv[a * k + b] += sa * sg[b];
            }
        }
    }
    for (uint64_t a = 0; a < k; a++) {
        for (uint64_t b = 0; b < a; b++) {
            meat_crv[a * k + b] = meat_crv[b * k + a];
        }
    }
    free(scores);

    double dof_crv = (double)n_eff - (double)k - (double)df_a_non_nested;
    double ssc_crv = ((double)(n_eff - 1) / dof_crv) * ((double)gcl_act / (double)(gcl_act - 1));
    double *v_crv = (double *)xmalloc(k * k * sizeof(double));
    sandwich(xtx_inv, meat_crv, v_crv, ssc_crv, k);
    free(meat_crv);
    free(xtx_inv);

    double *se_crv1 = (double *)xmalloc(k * sizeof(double));
    double *tstat_crv1 = (double *)xmalloc(k * sizeof(double));
    for (uint64_t j = 0; j < k; j++) {
        se_crv1[j] = sqrt(v_crv[j * k + j]);
        tstat_crv1[j] = beta[j] / se_crv1[j];
    }
    free(v_crv);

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
