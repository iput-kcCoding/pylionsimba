"""Chapters 4 and 9: particle models against the exact solution for a constant flux."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from bookutils import panels, record, save
from pylionsimba.spatial_methods import (
    get_chebyshev_gradient_matrix,
    get_neumann_laplacian_matrix,
    get_ninth_order_gradient_matrix,
)

# Dimensionless problem: u_t = (r^2 u_r)_r / r^2, u_r(1) = 1, u(r, 0) = 0
roots = np.array(
    [brentq(lambda x: np.sin(x) - x * np.cos(x), n * np.pi + 1e-9, (n + 0.5) * np.pi) for n in range(1, 4001)]
)
tau = np.logspace(-4, 0, 200)


# snippet: exact
def exact_surface(tau):
    """Surface value of a sphere with a constant unit flux."""
    decay = np.exp(-np.outer(tau, roots**2)) @ (1 / roots**2)
    return 3 * tau + 1 / 5 - 2 * decay


def quadratic_surface(tau):
    return 3 * tau + 1 / 5


def quartic_surface(tau):
    return 3 * tau + 1 / 35 + 6 / 35 * (1 - np.exp(-30 * tau))


# snippet: end


def solve_finite_difference(points, times):
    gradient = get_ninth_order_gradient_matrix(points)
    laplacian, weight = get_neumann_laplacian_matrix(points)
    r = np.linspace(0, 1, points)
    matrix = laplacian.copy()
    matrix[0] *= 3
    matrix[1:-1] += (2 / r[1:-1])[:, None] * gradient[1:-1]
    source = np.zeros(points)
    source[-1] = weight + 2
    return integrate(matrix, source, times)


def solve_chebyshev(points, times):
    D, nodes = get_chebyshev_gradient_matrix(points)
    inner = D.copy()
    inner[0] = inner[-1] = 0
    slope = np.zeros(points)
    slope[-1] = 0.5
    area = (nodes + 1) ** 2
    divergence = D * area[None, :]
    matrix, source = divergence @ inner, divergence @ slope
    matrix[1:] /= area[1:, None]
    source[1:] /= area[1:]
    matrix[0], source[0] = 3 * D[0] @ inner, 3 * D[0] @ slope
    return integrate(4 * matrix, 4 * source, times)


def integrate(matrix, source, times):
    result = solve_ivp(
        lambda _, u: matrix @ u + source,
        (0, times[-1]),
        np.zeros(source.size),
        "BDF",
        times,
        jac=matrix,
        rtol=1e-10,
        atol=1e-12,
    )
    return result.y[-1]


figure, (a, b) = panels(2, height=2.2)
for curve, label, style in (
    (exact_surface, "exact", "-"),
    (quadratic_surface, "quadratic", "--"),
    (quartic_surface, "quartic", "-."),
):
    a.semilogx(tau, curve(tau) - 3 * tau, ls=style, label=label)
a.set(title="Surface minus mean, in units of $-jR/D$", xlabel=r"Dimensionless time $\tau=Dt/R^2$")
a.legend()
b.loglog(tau, np.abs(quadratic_surface(tau) - exact_surface(tau)), color="#f47230", ls="--", label="quadratic")
b.loglog(tau, np.abs(quartic_surface(tau) - exact_surface(tau)), color="#00b894", ls="-.", label="quartic")
b.loglog(tau, np.abs(solve_chebyshev(12, tau) - exact_surface(tau)), color="#257de0", label="Chebyshev, 12 nodes")
b.set(title="Error of the surface value", xlabel=r"Dimensionless time $\tau=Dt/R^2$", ylim=(1e-9, 1))
b.legend()
save(figure, "particles")

window = tau[tau >= 1e-3]
counts = {"finite difference": (10, 14, 20, 28, 40, 60), "Chebyshev": (4, 5, 6, 8, 10, 12, 16, 20)}
errors = {
    "finite difference": [
        np.abs(solve_finite_difference(n, window) - exact_surface(window)).max() for n in counts["finite difference"]
    ],
    "Chebyshev": [np.abs(solve_chebyshev(n, window) - exact_surface(window)).max() for n in counts["Chebyshev"]],
}
figure, (a, b) = panels(2, height=2.2)
for (label, error), marker in zip(errors.items(), "so", strict=True):
    a.loglog(counts[label], error, marker=marker, ms=4, label=label)
for label, curve, color in (("quadratic", quadratic_surface, "#f2a600"), ("quartic", quartic_surface, "#00b894")):
    a.axhline(np.abs(curve(window) - exact_surface(window)).max(), color=color, ls=":", label=label)
a.set(title=r"Largest surface error for $\tau\geq10^{-3}$", xlabel="Nodes in one particle")
a.legend(fontsize=7)


def stiffness(points, scheme):
    """Largest decay rate of the discrete diffusion operator."""
    if scheme == "Chebyshev":
        D, nodes = get_chebyshev_gradient_matrix(points)
        inner = D.copy()
        inner[0] = inner[-1] = 0
        area = (nodes + 1) ** 2
        matrix = (D * area[None, :]) @ inner
        matrix[1:] /= area[1:, None]
        matrix[0] = 3 * D[0] @ inner
        matrix *= 4
    else:
        matrix, _ = get_neumann_laplacian_matrix(points)
        gradient, r = get_ninth_order_gradient_matrix(points), np.linspace(0, 1, points)
        matrix[0] *= 3
        matrix[1:-1] += (2 / r[1:-1])[:, None] * gradient[1:-1]
    values = np.linalg.eigvals(matrix)
    return -values.real.min(), values.real.max()


rates = {k: [stiffness(n, k)[0] for n in counts[k]] for k in counts}
for (label, rate), marker in zip(rates.items(), "so", strict=True):
    b.loglog(counts[label], rate, marker=marker, ms=4, label=label)
for axis in (a, b):
    axis.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    axis.minorticks_off()
b.set(title="Largest decay rate [$D/R^2$]", xlabel="Nodes in one particle")
save(figure, "radial_convergence")
slope = {k: np.polyfit(np.log(counts[k][-3:]), np.log(rates[k][-3:]), 1)[0] for k in rates}
record(
    "ch04_particles",
    first_roots=roots[:3],
    errors=errors,
    counts=counts,
    largest_rates=rates,
    stiffness_exponent=slope,
    positive_real_part={k: max(stiffness(n, k)[1] for n in counts[k]) for k in counts},
    quadratic_error=np.abs(quadratic_surface(window) - exact_surface(window)).max(),
    quartic_error=np.abs(quartic_surface(window) - exact_surface(window)).max(),
    time_1pct_quadratic=tau[np.argmax(np.abs(quadratic_surface(tau) - exact_surface(tau)) < 0.002)],
    time_1pct_quartic=tau[np.nonzero(np.abs(quartic_surface(tau) - exact_surface(tau)) > 0.002)[0][-1] + 1],
    series_at_zero=2 * np.sum(1 / roots**2),
)
