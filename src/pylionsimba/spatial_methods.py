from __future__ import annotations

import numpy as np
import numpy.typing as npt


def get_ninth_order_gradient_matrix(npts: int) -> npt.NDArray[np.float64]:
    """
    First-derivative matrix with nine-point stencils on a uniform grid over [0, 1].

    Parameters
    ----------
    npts : int
        Number of nodes, at least 10.

    Returns
    -------
    numpy.ndarray
        Matrix of shape ``(npts, npts)``.
    """
    if npts < 10:
        raise ValueError("the nine-point scheme needs at least 10 nodes")
    head = np.array(
        [
            [-109584, 322560, -564480, 752640, -705600, 451584, -188160, 46080, -5040],
            [-5040, -64224, 141120, -141120, 117600, -70560, 28224, -6720, 720],
            [720, -11520, -38304, 80640, -50400, 26880, -10080, 2304, -240],
            [-240, 2880, -20160, -18144, 50400, -20160, 6720, -1440, 144],
        ],
        dtype=float,
    )
    interior = np.array([144, -1536, 8064, -32256, 0, 32256, -8064, 1536, -144.0])
    matrix = np.zeros((npts, npts))
    matrix[:4, :9] = head
    for i in range(4, npts - 4):
        matrix[i, i - 4 : i + 5] = interior
    matrix[-4:, -9:] = -head[::-1, ::-1]
    return matrix * (npts - 1) / 40320


def get_neumann_laplacian_matrix(npts: int) -> tuple[npt.NDArray[np.float64], float]:
    """
    Second-derivative matrix over [0, 1] whose end rows assume a known slope.

    Parameters
    ----------
    npts : int
        Number of nodes, at least 6.

    Returns
    -------
    tuple
        The matrix, and the weight that multiplies the outward slope in the last row.
    """
    dx = 1 / (npts - 1)
    scale = 1 / (12 * dx**2)
    matrix = np.zeros((npts, npts))
    matrix[0, :6] = [-415 / 6, 96, -36, 32 / 3, -3 / 2, 0]
    matrix[1, :6] = [10, -15, -4, 14, -6, 1]
    for i in range(2, npts - 2):
        matrix[i, i - 2 : i + 3] = [-1, 16, -30, 16, -1]
    matrix[-2, -6:] = [1, -6, 14, -4, -15, 10]
    matrix[-1, -6:] = [0, -3 / 2, 32 / 3, -36, 96, -415 / 6]
    return matrix * scale, 50 * dx * scale


def get_chebyshev_gradient_matrix(
    npts: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Chebyshev differentiation matrix on [-1, 1].

    Parameters
    ----------
    npts : int
        Number of nodes, at least 2.

    Returns
    -------
    tuple
        The matrix and the nodes in ascending order.
    """
    order = npts - 1
    nodes = np.cos(np.pi * np.arange(npts) / order)
    weights = np.r_[2.0, np.ones(npts - 2), 2.0] * (-1.0) ** np.arange(npts)
    spacing = nodes[:, None] - nodes[None, :]
    matrix = np.outer(weights, 1 / weights) / (spacing + np.eye(npts))
    matrix -= np.diag(matrix.sum(axis=1))
    return matrix[::-1, ::-1], nodes[::-1]


def get_spherical_average_weights(npts: int, mesh: str) -> npt.NDArray[np.float64]:
    """
    Weights of the volume average over a sphere of nodal values.

    Parameters
    ----------
    npts : int
        Number of radial nodes, from the centre to the surface.
    mesh : str
        ``"uniform"`` (piecewise-linear interpolant) or ``"Chebyshev"`` (polynomial).

    Returns
    -------
    numpy.ndarray
        Weights that sum to one.
    """
    if mesh == "Chebyshev":
        _, nodes = get_chebyshev_gradient_matrix(npts)
        points, weights = np.polynomial.legendre.leggauss(npts + 4)
        basis = np.polynomial.chebyshev.chebvander(points, npts - 1)
        moments = 3 * (weights / 2 * ((points + 1) / 2) ** 2) @ basis
        vandermonde = np.polynomial.chebyshev.chebvander(nodes, npts - 1)
        return np.linalg.solve(vandermonde.T, moments)
    edges = np.linspace(0, 1, npts)
    points, weights = np.polynomial.legendre.leggauss(4)
    average = np.zeros(npts)
    for i in range(npts - 1):
        width = edges[i + 1] - edges[i]
        local = (points + 1) / 2
        volume = 3 * weights * width / 2 * (edges[i] + local * width) ** 2
        average[i] += np.sum(volume * (1 - local))
        average[i + 1] += np.sum(volume * local)
    return average
