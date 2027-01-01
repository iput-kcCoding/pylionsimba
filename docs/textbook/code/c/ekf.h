/* Extended Kalman filter on the exported reduced model. No dynamic memory. */
#ifndef EKF_H
#define EKF_H
#include "reduced_model.h"

typedef casadi_real real_t;
enum { N_X = EKF_N_X };

typedef struct {
  real_t x[N_X];         /* dimensionless states of the reduced model */
  real_t P[N_X][N_X];    /* covariance */
  real_t q[N_X];         /* process variance of every state per sample */
  real_t r_voltage;      /* variance of the voltage residual at rest [V2] */
  real_t r_model;        /* extra standard deviation at 1C [V] */
  real_t r_temperature;  /* variance of the temperature residual [K2] */
  real_t one_c;          /* current density at 1C [A/m2] */
  real_t lower[N_X], upper[N_X];
} ekf_t;

void ekf_predict(ekf_t *f, real_t current);
void ekf_update(ekf_t *f, real_t voltage, real_t temperature, real_t current);
real_t ekf_soc(const ekf_t *f);
#endif
