"""Independent slow reference of the TE/TM transfer impedances between
planes of a shielded layered stack.

Arbitrary-precision (mpmath) ABCD cascade, written without any code of
the package: the stack below the lower plane and the stack above the
upper plane are reduced to input impedances by the transmission-line
recursion from the shorted walls; the layers between the two planes are
cascaded into one ABCD matrix. A unit shunt current source at the lower
plane then gives

    V_low  = 1/(1/Z_bot + (C Z_top + D)/(A Z_top + B)),
    V_high = V_low Z_top/(A Z_top + B),

i.e. Z(low, low) and Z(high, low). Time dependence exp(+j omega t).
"""

import mpmath as mp

MU0 = mp.mpf(4)*mp.pi*mp.mpf('1e-7')
EPS0 = mp.mpf('8.85418781762e-12')


def _line(eps_r, omega, kt, polarization):
    """(kz, Z0) of a layer; kz with Im kz <= 0."""
    kz = mp.sqrt(omega**2*MU0*EPS0*eps_r-kt**2)
    if mp.im(kz) > 0:
        kz = -kz
    if polarization == 'TE':
        return kz, omega*MU0/kz
    return kz, kz/(omega*EPS0*eps_r)


def _input_impedance(stack, omega, kt, polarization):
    """Input impedance of layers (eps_r, thickness) ordered from the
    shorted wall towards the plane."""
    Z = mp.mpc(0)
    for eps_r, thickness in stack:
        kz, Z0 = _line(eps_r, omega, kt, polarization)
        tangent = mp.tan(kz*thickness)
        Z = Z0*(Z+1j*Z0*tangent)/(Z0+1j*Z*tangent)
    return Z


def _abcd(section, omega, kt, polarization):
    """ABCD matrix of layers (eps_r, thickness) ordered from the lower
    plane to the upper plane."""
    matrix = mp.eye(2)
    for eps_r, thickness in section:
        kz, Z0 = _line(eps_r, omega, kt, polarization)
        theta = kz*thickness
        matrix = matrix*mp.matrix([[mp.cos(theta), 1j*Z0*mp.sin(theta)],
                                   [1j*mp.sin(theta)/Z0, mp.cos(theta)]])
    return matrix


def transfer_impedance(layers, z_low, z_high, frequency, kt, polarization,
                       digits=60):
    """(Z(low, low), Z(high, low), Z(high, high)) for one transverse
    wavenumber kt [1/m].

    layers: (z_bot, z_top, eps_r) from the bottom wall to the top wall;
    z_low <= z_high: layer interfaces. Returned as Python complex.
    """
    with mp.workdps(digits):
        omega = 2*mp.pi*mp.mpf(frequency)
        kt = mp.mpf(kt)
        tolerance = 1e-12*float(layers[-1][1])
        below = [(mp.mpmathify(complex(eps)), mp.mpf(top)-mp.mpf(bot))
                 for bot, top, eps in layers if top <= z_low+tolerance]
        between = [(mp.mpmathify(complex(eps)), mp.mpf(top)-mp.mpf(bot))
                   for bot, top, eps in layers
                   if bot >= z_low-tolerance and top <= z_high+tolerance]
        above = [(mp.mpmathify(complex(eps)), mp.mpf(top)-mp.mpf(bot))
                 for bot, top, eps in reversed(layers)
                 if bot >= z_high-tolerance]
        if len(below)+len(between)+len(above) != len(layers):
            raise ValueError('the planes must lie on layer interfaces')
        Z_bot = _input_impedance(below, omega, kt, polarization)
        Z_top = _input_impedance(above, omega, kt, polarization)
        M = _abcd(between, omega, kt, polarization)
        A, B, C, D = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        V_low = 1/(1/Z_bot+(C*Z_top+D)/(A*Z_top+B))
        V_high = V_low*Z_top/(A*Z_top+B)
        # Source at the upper plane: the mirrored cascade (inverse order).
        V_high_self = 1/(1/Z_top+(C*Z_bot+A)/(D*Z_bot+B))
        return complex(V_low), complex(V_high), complex(V_high_self)
