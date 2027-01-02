/* Small first-run comparison program for a new bench host.
 *
 * Usage: new_host_smoke CELL THREADS LAUNCHES
 *   CELL: gemm | qr | small_ops
 * Prints one CSV line per launch: cell,threads,launch,ms
 *
 * Self-contained (OpenMP only) so both machines run the same code with the
 * same compiler flags and no benchmark library setup.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static volatile double sink;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static double *alloc_matrix(int n, unsigned seed) {
    double *a = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    if (!a) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    for (int i = 0; i < n * n; i++) {
        seed = seed * 1664525u + 1013904223u;
        a[i] = ((double)(seed >> 8) / 16777216.0) - 0.5;
    }
    return a;
}

static void gemm(int n, const double *a, const double *b, double *c) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            c[(size_t)i * n + j] = 0.0;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double aik = a[(size_t)i * n + k];
            const double *brow = b + (size_t)k * n;
            double *crow = c + (size_t)i * n;
            for (int j = 0; j < n; j++)
                crow[j] += aik * brow[j];
        }
    }
}

/* Householder QR of an n x n row-major matrix. */
static void qr(int n, double *a) {
    for (int k = 0; k < n; k++) {
        double norm = 0.0;
        for (int i = k; i < n; i++) {
            double x = a[(size_t)i * n + k];
            norm += x * x;
        }
        norm = sqrt(norm);
        if (norm == 0.0)
            continue;
        double x0 = a[(size_t)k * n + k];
        double alpha = x0 > 0.0 ? -norm : norm;
        double v0 = x0 - alpha;
        double vnorm2 = v0 * v0;
        for (int i = k + 1; i < n; i++) {
            double x = a[(size_t)i * n + k];
            vnorm2 += x * x;
        }
        if (vnorm2 == 0.0)
            continue;
        double beta = 2.0 / vnorm2;
        double *v = (double *)malloc((size_t)n * sizeof(double));
        if (!v) {
            fprintf(stderr, "out of memory\n");
            exit(2);
        }
        v[k] = v0;
        for (int i = k + 1; i < n; i++)
            v[i] = a[(size_t)i * n + k];
#pragma omp parallel for schedule(static)
        for (int j = k + 1; j < n; j++) {
            double dot = v0 * a[(size_t)k * n + j];
            for (int i = k + 1; i < n; i++)
                dot += v[i] * a[(size_t)i * n + j];
            double factor = beta * dot;
            a[(size_t)k * n + j] -= factor * v0;
            for (int i = k + 1; i < n; i++)
                a[(size_t)i * n + j] -= factor * v[i];
        }
        free(v);
    }
}

static void small_ops(int n, double *x, double *y, double *z) {
    for (int pass = 0; pass < 64; pass++) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            double a = x[i];
            double b = y[i];
            double c = a * 0.999 + b * 0.001;
            z[i] = c + sin(a) * 1e-6;
            x[i] = c;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s CELL THREADS LAUNCHES\n", argv[0]);
        return 2;
    }
    const char *cell = argv[1];
    int threads = atoi(argv[2]);
    int launches = atoi(argv[3]);
    if (threads < 1 || launches < 1) {
        fprintf(stderr, "threads and launches must be positive\n");
        return 2;
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    if (strcmp(cell, "gemm") == 0) {
        const int n = 384;
        double *a = alloc_matrix(n, 1u);
        double *b = alloc_matrix(n, 2u);
        double *c = alloc_matrix(n, 3u);
        for (int launch = 0; launch < launches; launch++) {
            double t0 = now_ms();
            gemm(n, a, b, c);
            double t1 = now_ms();
            sink = c[(size_t)(launch % n) * n + (launch % n)];
            printf("gemm,%d,%d,%.6f\n", threads, launch + 1, t1 - t0);
        }
        free(a);
        free(b);
        free(c);
    } else if (strcmp(cell, "qr") == 0) {
        const int n = 256;
        double *base = alloc_matrix(n, 4u);
        double *a = alloc_matrix(n, 5u);
        for (int launch = 0; launch < launches; launch++) {
            memcpy(a, base, (size_t)n * (size_t)n * sizeof(double));
            double t0 = now_ms();
            qr(n, a);
            double t1 = now_ms();
            sink = a[(size_t)(launch % n) * n + (launch % n)];
            printf("qr,%d,%d,%.6f\n", threads, launch + 1, t1 - t0);
        }
        free(base);
        free(a);
    } else if (strcmp(cell, "small_ops") == 0) {
        const int n = 131072;
        double *x = (double *)malloc((size_t)n * sizeof(double));
        double *y = (double *)malloc((size_t)n * sizeof(double));
        double *z = (double *)malloc((size_t)n * sizeof(double));
        if (!x || !y || !z) {
            fprintf(stderr, "out of memory\n");
            return 2;
        }
        for (int i = 0; i < n; i++) {
            x[i] = (double)(i % 97) * 0.01;
            y[i] = (double)(i % 89) * 0.01;
        }
        for (int launch = 0; launch < launches; launch++) {
            double t0 = now_ms();
            small_ops(n, x, y, z);
            double t1 = now_ms();
            sink = z[launch % n];
            printf("small_ops,%d,%d,%.6f\n", threads, launch + 1, t1 - t0);
        }
        free(x);
        free(y);
        free(z);
    } else {
        fprintf(stderr, "unknown cell %s\n", cell);
        return 2;
    }
    (void)sink;
    return 0;
}
