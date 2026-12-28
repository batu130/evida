/* Numerical kernels of EVIDA. The statements are those of benchmarks/frozen/evida.c (SHA-256 e8ebc563...);
   tests/test_frozen.py compares the two files token by token. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
typedef unsigned short u16;
typedef int i32;
/* Score F = lp + sum_j [ w_ij u_j E(c,y) + wd_ij d(c) ]; weighted log loss, gradient and, on request, probabilities.
   idx: cell number, w and wd: n x J */
double lg(int n, int J, int K, const i32* idx, const float* w, const float* wd, const u16* y, const double* sw,
          const double* lp, const double* u, const float* E, const double* d, int nc, double* gu, double* gd,
          double* P) {
  double L = 0;
  double F[64], r[64];
  if (gd) memset(gd, 0, sizeof(double) * nc * K);
  if (gu) memset(gu, 0, sizeof(double) * J);
  for (int i = 0; i < n; i++) {
    if (sw[i] == 0 && !P) continue;
    const i32* ix = idx + (size_t)i * J;
    const float *wi = w + (size_t)i * J, *vi = wd + (size_t)i * J;
    int yi = y[i];
    for (int k = 0; k < K; k++) F[k] = lp[k];
    for (int j = 0; j < J; j++) {
      float a = wi[j];
      if (a == 0) continue;
      float b = vi[j];
      size_t c = ix[j];
      const double* dd = d + c * K;
      double uj = u[j] * a;
      const float* e = E ? E + (c * K + yi) * K : 0;
      if (e)
        for (int k = 0; k < K; k++) F[k] += uj * e[k] + b * dd[k];
      else
        for (int k = 0; k < K; k++) F[k] += b * dd[k];
    }
    double m = F[0];
    for (int k = 1; k < K; k++)
      if (F[k] > m) m = F[k];
    double S = 0;
    for (int k = 0; k < K; k++) {
      F[k] = exp(F[k] - m);
      S += F[k];
    }
    for (int k = 0; k < K; k++) F[k] /= S;
    if (P)
      for (int k = 0; k < K; k++) P[(size_t)i * K + k] = F[k];
    if (sw[i] == 0) continue;
    L -= sw[i] * log(F[yi] > 1e-12 ? F[yi] : 1e-12);
    if (gd) {
      for (int k = 0; k < K; k++) r[k] = sw[i] * (F[k] - (k == yi));
      for (int j = 0; j < J; j++) {
        float a = wi[j];
        if (a == 0) continue;
        float b = vi[j];
        size_t c = ix[j];
        double* g = gd + c * K;
        for (int k = 0; k < K; k++) g[k] += b * r[k];
        if (E) {
          const float* e = E + (c * K + yi) * K;
          double t = 0;
          for (int k = 0; k < K; k++) t += e[k] * r[k];
          gu[j] += a * t;
        }
      }
    }
  }
  return L;
}
/* Prediction with the full evidence table Ef (cells x K). */
void pr(int n, int J, int K, const i32* idx, const float* w, const float* wd, const double* lp, const double* u,
        const double* Ef, const double* d, double* P) {
  double F[64];
  for (int i = 0; i < n; i++) {
    const i32* ix = idx + (size_t)i * J;
    const float *wi = w + (size_t)i * J, *vi = wd + (size_t)i * J;
    for (int k = 0; k < K; k++) F[k] = lp[k];
    for (int j = 0; j < J; j++) {
      if (wi[j] == 0) continue;
      size_t c = (size_t)ix[j] * K;
      double a = u[j] * wi[j], b = vi[j];
      for (int k = 0; k < K; k++) F[k] += a * Ef[c + k] + b * d[c + k];
    }
    double m = F[0];
    for (int k = 1; k < K; k++)
      if (F[k] > m) m = F[k];
    double S = 0;
    for (int k = 0; k < K; k++) {
      F[k] = exp(F[k] - m);
      S += F[k];
    }
    for (int k = 0; k < K; k++) P[(size_t)i * K + k] = F[k] / S;
  }
}
/* Penalty 0.5 lam |d|^2 + 0.5 sum_edges we (d_a - d_b)^2 and its gradient. */
double pen(int nc, int K, const double* lam, const double* d, int ne, const i32* ea, const i32* eb, const double* we,
           double* g) {
  double L = 0;
  for (int c = 0; c < nc; c++)
    for (int k = 0; k < K; k++) {
      double v = d[(size_t)c * K + k];
      L += .5 * lam[c] * v * v;
      g[(size_t)c * K + k] += lam[c] * v;
    }
  for (int e = 0; e < ne; e++) {
    size_t a = (size_t)ea[e] * K, b = (size_t)eb[e] * K;
    for (int k = 0; k < K; k++) {
      double v = d[a + k] - d[b + k], q = we[e] * v;
      L += .5 * q * v;
      g[a + k] += q;
      g[b + k] -= q;
    }
  }
  return L;
}
/* Scan of all pairs: cross-fitted gain. b: n x p (0..G-1, missing -1), R, H: n x K, fo: fold number. */
void scan(int n, int p, int G, int K, int nf, const signed char* b, const float* R, const float* H,
          const signed char* fo, int np, const i32* pi, const i32* pj, double lam, double* out) {
  int C = G * G;
  double *A = malloc(sizeof(double) * nf * C * K * 2), *T = malloc(sizeof(double) * C * K * 2);
  for (int q = 0; q < np; q++) {
    memset(A, 0, sizeof(double) * nf * C * K * 2);
    for (int i = 0; i < n; i++) {
      int x = b[(size_t)i * p + pi[q]], z = b[(size_t)i * p + pj[q]];
      if (x < 0 || z < 0) continue;
      double* a = A + ((size_t)fo[i] * C + x * G + z) * K * 2;
      const float *r = R + (size_t)i * K, *h = H + (size_t)i * K;
      for (int k = 0; k < K; k++) {
        a[2 * k] += r[k];
        a[2 * k + 1] += h[k];
      }
    }
    memset(T, 0, sizeof(double) * C * K * 2);
    for (int f = 0; f < nf; f++)
      for (int c = 0; c < C * K * 2; c++) T[c] += A[(size_t)f * C * K * 2 + c];
    double g = 0;
    for (int f = 0; f < nf; f++) {
      double* a = A + (size_t)f * C * K * 2;
      for (int c = 0; c < C * K; c++) {
        if (a[2 * c + 1] == 0) continue;
        double gr = T[2 * c] - a[2 * c], he = T[2 * c + 1] - a[2 * c + 1], dl = gr / (he + lam);
        g += a[2 * c] * dl - .5 * a[2 * c + 1] * dl * dl;
      }
    }
    out[q] = g;
  }
  free(A);
  free(T);
}
/* Two-way evidence: observed over expected counts, smoothed with a two-dimensional kernel.
   full: C x K, loo: C x K(y) x K */
void pairev(int gi, int gj, int K, const double* zi, const double* zj, double rho, double h, const double* N,
            const double* X, double m, double* full, float* loo) {
  int C = gi * gj;
  double c0 = 1 / (2 * h * h * (1 - rho * rho)), A[64], B[64], q[64];
  for (int a = 0; a < gi; a++)
    for (int b = 0; b < gj; b++) {
      int c = a * gj + b;
      for (int k = 0; k < K; k++) A[k] = B[k] = 0;
      for (int e = 0; e < gi; e++) {
        double da = zi[a] - zi[e];
        if (da * da * .5 / (h * h) > 12) continue;
        for (int f = 0; f < gj; f++) {
          const double* x = X + (e * gj + f) * K;
          double db = zj[b] - zj[f], s = 0;
          for (int k = 0; k < K; k++) s += x[k];
          if (s == 0) continue;
          double w = (da * da + db * db - 2 * rho * da * db) * c0;
          if (w > 12) continue;
          w = exp(-w);
          const double* n = N + (e * gj + f) * K;
          for (int k = 0; k < K; k++) {
            A[k] += w * n[k];
            B[k] += w * x[k];
          }
        }
      }
      double S = 0, T = 0;
      for (int k = 0; k < K; k++) S += B[k];
      if (S <= 0) {
        for (int k = 0; k < K; k++) {
          full[c * K + k] = 0;
          for (int y = 0; y < K; y++) loo[(c * K + y) * K + k] = 0;
        }
        continue;
      }
      for (int k = 0; k < K; k++) {
        q[k] = B[k] / S;
        double v = log((A[k] + m * q[k]) / (B[k] + m * q[k]));
        full[c * K + k] = v;
        T += v;
      }
      for (int k = 0; k < K; k++) full[c * K + k] -= T / K;
      const double* n0 = N + c * K;
      for (int y = 0; y < K; y++) {
        if (n0[y] <= 0) {
          for (int k = 0; k < K; k++) loo[(c * K + y) * K + k] = full[c * K + k];
          continue;
        }
        T = 0;
        for (int k = 0; k < K; k++) {
          double a2 = A[k] - (k == y), b2 = B[k] - q[k];
          if (a2 < 0) a2 = 0;
          if (b2 < 0) b2 = 0;
          double v = log((a2 + m * q[k]) / (b2 + m * q[k]));
          loo[(c * K + y) * K + k] = v;
          T += v;
        }
        for (int k = 0; k < K; k++) loo[(c * K + y) * K + k] -= T / K;
      }
    }
}
/* Leave-one-out evidence on the occupied cells only (used while candidates are ranked). */
double pairgain(int no, int K, const double* zi, const double* zj, double rho, double h, const double* N,
                const double* X, double m, float* loo) {
  double c0 = 1 / (2 * h * h * (1 - rho * rho)), A[64], B[64], q[64];
  for (int c = 0; c < no; c++) {
    for (int k = 0; k < K; k++) A[k] = B[k] = 0;
    for (int e = 0; e < no; e++) {
      double da = zi[c] - zi[e], db = zj[c] - zj[e], w = (da * da + db * db - 2 * rho * da * db) * c0;
      if (w > 12) continue;
      w = exp(-w);
      const double *n = N + e * K, *x = X + e * K;
      for (int k = 0; k < K; k++) {
        A[k] += w * n[k];
        B[k] += w * x[k];
      }
    }
    double S = 0, T;
    for (int k = 0; k < K; k++) S += B[k];
    for (int k = 0; k < K; k++) q[k] = B[k] / S;
    const double* n0 = N + c * K;
    for (int y = 0; y < K; y++) {
      if (n0[y] <= 0) continue;
      T = 0;
      for (int k = 0; k < K; k++) {
        double a2 = A[k] - (k == y), b2 = B[k] - q[k];
        if (a2 < 0) a2 = 0;
        if (b2 < 0) b2 = 0;
        double v = log((a2 + m * q[k]) / (b2 + m * q[k]));
        loo[(c * K + y) * K + k] = v;
        T += v;
      }
      for (int k = 0; k < K; k++) loo[(c * K + y) * K + k] -= T / K;
    }
  }
  return 0;
}

/* Two classes, fast form: f = c0 + sum_j [ ev_ij u_j + wd_ij (d1 - d0) ] with ev = w (e1 - e0) collected beforehand.
 */
double lg2(int n, int J, const i32* idx, const float* ev, const float* wd, const u16* y, const double* sw, double c0,
           const double* u, const double* d, int nc, double* gu, double* gd, double* t) {
  double L = 0;
  float dl[1];
  memset(gd, 0, sizeof(double) * nc * 2);
  memset(gu, 0, sizeof(double) * J);
  for (int c = 0; c < nc; c++) t[c] = d[2 * c + 1] - d[2 * c];
  double* g = t + nc;
  memset(g, 0, sizeof(double) * nc);
  for (int i = 0; i < n; i++) {
    if (sw[i] == 0) continue;
    const i32* ix = idx + (size_t)i * J;
    const float *e = ev + (size_t)i * J, *b = wd + (size_t)i * J;
    double f = c0, h = 0;
    for (int j = 0; j < J; j++) f += u[j] * e[j];
    for (int j = 0; j < J; j++) h += b[j] * t[ix[j]];
    f += h;
    double p = 1 / (1 + exp(-f)), q = y[i] ? p : 1 - p;
    L -= sw[i] * log(q > 1e-12 ? q : 1e-12);
    double r = sw[i] * (p - y[i]);
    for (int j = 0; j < J; j++) gu[j] += r * e[j];
    for (int j = 0; j < J; j++) g[ix[j]] += r * b[j];
  }
  for (int c = 0; c < nc; c++) {
    gd[2 * c + 1] = g[c];
    gd[2 * c] = -g[c];
  }
  return L;
}

/* Empty module, so that Python can find the compiled file; the functions are called through ctypes. */
static struct PyModuleDef _m = {PyModuleDef_HEAD_INIT, "_core", 0, -1, 0};
PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&_m); }
