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


def reactance_events(reactance, f_min, f_max, points, tolerance=1e-9):
    """Frequencies where the number of negative eigenvalues of X(f)
    changes, f_min to f_max: list of (frequency, change).

    The eigenvalues of the reactance matrix of a lossless system grow
    with frequency (energy theorem), so each resonance (an eigenvalue
    through zero) lowers the count by one, and each pole of X raises it.
    A grid of `points` brackets the changes; each is refined by bisection
    to tolerance*f. A resonance and a pole inside one grid cell cancel
    and are missed: the grid has to be fine enough.
    """
    grid = np.linspace(f_min, f_max, points)
    counts = [count_negative(reactance, f) for f in grid]
    events = []

    def refine(f_low, f_high, n_low, n_high):
        if n_low == n_high:
            return
        if f_high-f_low <= tolerance*f_high:
            events.append((0.5*(f_low+f_high), n_high-n_low))
            return
        f_mid = 0.5*(f_low+f_high)
        n_mid = count_negative(reactance, f_mid)
        refine(f_low, f_mid, n_low, n_mid)
        refine(f_mid, f_high, n_mid, n_high)

    for i in range(points-1):
        refine(grid[i], grid[i+1], counts[i], counts[i+1])
    return events
