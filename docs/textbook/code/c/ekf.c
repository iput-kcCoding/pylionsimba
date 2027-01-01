#include "ekf.h"
#include <string.h>

/* Work memory of the generated functions, shared because calls never overlap */
static casadi_int iw[step_sensitivity_SZ_IW + outputs_sensitivity_SZ_IW + 1];
static casadi_real w[step_sensitivity_SZ_W + outputs_sensitivity_SZ_W + 1];
static real_t nonzeros[N_X * N_X], F[N_X][N_X], FP[N_X][N_X];

/* Write a matrix in compressed column storage to a dense array with n_col columns */
static void expand(const casadi_int *sparsity, const real_t *value, real_t *dense, int n_col) {
  const casadi_int rows = sparsity[0], columns = sparsity[1];
  const casadi_int *start = sparsity + 2, *row = start + columns + 1;
  memset(dense, 0, (size_t)(rows * columns) * sizeof(real_t));
  if (sparsity[2] == 1) { /* the compact form of a dense matrix */
    for (casadi_int c = 0; c < columns; ++c)
      for (casadi_int r = 0; r < rows; ++r) dense[r * n_col + c] = *value++;
    return;
  }
  for (casadi_int c = 0; c < columns; ++c)
    for (casadi_int k = start[c]; k < start[c + 1]; ++k) dense[row[k] * n_col + c] = value[k];
}

/* snippet: predict */
void ekf_predict(ekf_t *f, real_t current) {
  const real_t *arg[step_sensitivity_SZ_ARG] = {f->x, &current};
  real_t x_next[N_X], *res[step_sensitivity_SZ_RES] = {x_next, nonzeros, NULL};
  step_sensitivity(arg, res, iw, w, 0);
  expand(step_sensitivity_sparsity_out(1), nonzeros, &F[0][0], N_X);
  memcpy(f->x, x_next, sizeof x_next);
  /* P = F P F' + Q */
  for (int i = 0; i < N_X; ++i)
    for (int j = 0; j < N_X; ++j) {
      real_t sum = 0;
      for (int k = 0; k < N_X; ++k) sum += F[i][k] * f->P[k][j];
      FP[i][j] = sum;
    }
  for (int i = 0; i < N_X; ++i)
    for (int j = 0; j <= i; ++j) {
      real_t sum = 0;
      for (int k = 0; k < N_X; ++k) sum += FP[i][k] * F[j][k];
      f->P[i][j] = f->P[j][i] = sum + (i == j ? f->q[i] : 0);
    }
}
/* snippet: end */

/* snippet: update */
static void scalar_update(ekf_t *f, const real_t *h, real_t innovation, real_t variance) {
  real_t Ph[N_X], s = variance;
  for (int i = 0; i < N_X; ++i) {
    Ph[i] = 0;
    for (int j = 0; j < N_X; ++j) Ph[i] += f->P[i][j] * h[j];
    s += h[i] * Ph[i];
  }
  for (int i = 0; i < N_X; ++i) {
    f->x[i] += Ph[i] * innovation / s;
    for (int j = 0; j < N_X; ++j) f->P[i][j] -= Ph[i] * Ph[j] / s;
  }
}
/* snippet: end */

void ekf_update(ekf_t *f, real_t voltage, real_t temperature, real_t current) {
  static real_t H[6][N_X];
  const real_t *arg[outputs_sensitivity_SZ_ARG] = {f->x, &current};
  real_t y[6], *res[outputs_sensitivity_SZ_RES] = {y, nonzeros, NULL};
  outputs_sensitivity(arg, res, iw, w, 0);
  expand(outputs_sensitivity_sparsity_out(1), nonzeros, &H[0][0], N_X);
  const real_t rate = current / f->one_c, model = f->r_model * rate * rate;
  real_t before[N_X], second = temperature - y[2];
  memcpy(before, f->x, sizeof before);
  scalar_update(f, H[0], voltage - y[0], f->r_voltage + model * model);
  /* The second measurement is used with the same linearisation as the first */
  for (int i = 0; i < N_X; ++i) second -= H[2][i] * (f->x[i] - before[i]);
  scalar_update(f, H[2], second, f->r_temperature);
  for (int i = 0; i < N_X; ++i) {
    if (f->x[i] < f->lower[i]) f->x[i] = f->lower[i];
    if (f->x[i] > f->upper[i]) f->x[i] = f->upper[i];
  }
}

real_t ekf_soc(const ekf_t *f) {
  const real_t zero = 0, *arg[outputs_SZ_ARG] = {f->x, &zero};
  real_t y[6], *res[outputs_SZ_RES] = {y};
  outputs(arg, res, iw, w, 0);
  return y[1];
}
