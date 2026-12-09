"""References of the closed-cavity tests: analytic modes of a rectangular
PEC cavity and the count of the resonances of a lossless Galerkin system.
"""

import numpy as np
from scipy.constants import c as C0


def rectangular_cavity_modes(a, b, t, eps_r, f_max):
    """Modes of the PEC cavity a x b x t filled with eps_r, up to f_max:
    sorted list of (frequency, m, n, p, polarization to z).

    f = c/(2 sqrt(eps_r)) sqrt((m/a)^2 + (n/b)^2 + (p/t)^2); TM: m, n >= 1,
    p >= 0; TE: p >= 1, (m, n) != (0, 0).
    """
    scale = C0/(2*np.sqrt(eps_r))
    limit = f_max/scale
    modes = []
    for m in range(int(limit*a)+1):
        for n in range(int(limit*b)+1):
            for p in range(int(limit*t)+1):
                f = scale*np.sqrt((m/a)**2+(n/b)**2+(p/t)**2)
                if f > f_max:
                    continue
                if m >= 1 and n >= 1:
                    modes.append((f, m, n, p, 'TM'))
                if p >= 1 and (m, n) != (0, 0):
                    modes.append((f, m, n, p, 'TE'))
    return sorted(modes)


def count_negative(reactance, frequency):
    """Number of negative eigenvalues of the real symmetric X(f)."""
    return int(np.sum(np.linalg.eigvalsh(reactance(frequency)) < 0))


def reactance_events(reactance, f_min, f_max, points, tolerance=1e-8,
                     cluster=1e-6):
    """Frequencies where the number of negative eigenvalues of X(f)
    changes, f_min to f_max: list of (frequency, change).

    The eigenvalues of the reactance matrix of a lossless system grow
    with frequency (energy theorem), so each resonance (an eigenvalue
    through zero) lowers the count by one, and each pole of X raises it.
    A grid of `points` brackets the changes; each is refined by bisection
    to tolerance*f. Next to a pole the diverging eigenvalue spoils the
    signs of the small ones, and the bisection can return a spurious
    pair of changes there: changes closer than cluster*f are merged into
    their sum, and a sum of zero is dropped. A resonance and a pole
    inside one grid cell cancel and are missed: the grid has to be fine
    enough.
    """
    grid = np.linspace(f_min, f_max, points)
    counts = [count_negative(reactance, f) for f in grid]
    raw = []

    def refine(f_low, f_high, n_low, n_high):
        if n_low == n_high:
            return
        if f_high-f_low <= tolerance*f_high:
            raw.append((0.5*(f_low+f_high), n_high-n_low))
            return
        f_mid = 0.5*(f_low+f_high)
        n_mid = count_negative(reactance, f_mid)
        refine(f_low, f_mid, n_low, n_mid)
        refine(f_mid, f_high, n_mid, n_high)

    for i in range(points-1):
        refine(grid[i], grid[i+1], counts[i], counts[i+1])
    events = []
    for f, change in raw:
        if events and f-events[-1][0] <= cluster*f:
            events[-1] = (events[-1][0], events[-1][1]+change)
        else:
            events.append((f, change))
    return [(f, change) for f, change in events if change != 0]


def resonances(reactance, f_min, f_max, points, tolerance=1e-8):
    """Resonances (count lowered) between f_min and f_max, each repeated
    by its multiplicity."""
    return [f for f, change in reactance_events(reactance, f_min, f_max,
                                                points, tolerance)
            for _ in range(-change)]


def eigenvalue_crossings(reactance, f_min, f_max, points, tolerance=1e-12):
    """Frequencies where the eigenvalue of X(f) closest to zero goes from
    negative to positive (a resonance: the eigenvalues grow with
    frequency), bracketed on a grid of `points` and refined by Brent's
    method. Unlike the count of the negative eigenvalues this is not
    disturbed by a pole of X next to the resonance."""
    from scipy.optimize import brentq

    def nearest(frequency):
        values = np.linalg.eigvalsh(reactance(frequency))
        return values[np.argmin(np.abs(values))]

    grid = np.linspace(f_min, f_max, points)
    values = [nearest(f) for f in grid]
    return [brentq(nearest, grid[i], grid[i+1], rtol=tolerance)
            for i in range(points-1) if values[i] < 0 < values[i+1]]


def mixed_element_wavenumbers(mesh, terminal=None, branch_length=0.0):
    """Squared wavenumbers kt^2 of the plate cavity by lowest-order mixed
    finite elements on a TriMesh: K x = kt^2 M x with K = C^T A^-1 C (C:
    face-edge incidence of the RWGs, A: face areas) and M the Gram matrix
    of the RWGs f = sigma (rho - v)/(2 A).

    Two plates that carry opposite currents across a gap much thinner
    than the mesh obey these equations: the potential difference is the
    local charge times d/eps and the tangential field the local current
    times j omega mu d.

    terminal = (zero-based faces, weights): a branch from plate to plate
    (a bump) that takes its current from these faces adds one column to
    C and one unknown of mass branch_length = L/(mu0 d), L its series
    inductance (0: the unknown is eliminated).
    """
    import scipy.linalg

    N = mesh.num_active_edges
    M = np.zeros((N, N))
    halves = {}
    for basis in range(N):
        for face, sign, opposite in zip(mesh.support_faces[basis],
                                        mesh.support_signs[basis],
                                        mesh.support_opposite[basis]):
            if face > 0:
                halves.setdefault(face-1, []).append(
                    (basis, sign, mesh.P[opposite-1, :2]))
    for face, members in halves.items():
        corners = mesh.P[mesh.FP[face]-1, :2]
        centre = corners.mean(axis=0)
        area = mesh.face_areas[face]
        spread = np.sum((corners-centre)**2)/12
        for i, sign_i, v_i in members:
            for j, sign_j, v_j in members:
                M[i, j] += sign_i*sign_j/(4*area)*(
                    (centre-v_i) @ (centre-v_j)+spread)
    C = mesh.Matrix_C[:, mesh.active_edges-1].toarray()
    if terminal is None:
        K = C.T @ (C/mesh.face_areas[:, None])
        return scipy.linalg.eigh(K, M, eigvals_only=True)
    faces, weights = terminal
    column = np.zeros((mesh.num_faces, 1))
    column[np.asarray(faces), 0] = weights
    E = np.hstack([C, column])
    K = E.T @ (E/mesh.face_areas[:, None])
    if branch_length == 0:
        reduced = K[:N, :N]-np.outer(K[:N, N], K[N, :N])/K[N, N]
        return scipy.linalg.eigh(reduced, M, eigvals_only=True)
    mass = np.zeros((N+1, N+1))
    mass[:N, :N] = M
    mass[N, N] = branch_length
    return scipy.linalg.eigh(K, mass, eigvals_only=True)
