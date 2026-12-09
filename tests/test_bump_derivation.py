"""Field of a vertical current between the planes, mode by mode.

A current density K psi_mn(x, y) z, uniform in z across the gap layer
of the layered box, has a TM field with a vertical vector potential
a(z) psi:

    a'' - gamma_l^2 a = -mu0 K (in the gap, 0 elsewhere),
    a and a'/eps continuous at the interfaces, a' = 0 on the covers,
    E_t = grad_t(a')/(j omega mu0 eps),
    E_z = (kt^2 a - mu0 K) psi/(j omega mu0 eps).

The six coefficients of the three layers come from a linear system
(reference below). The package states the same field with the TM line
of the planes (docs/flipchip-derivation.md, section 11): the vertical
current acts as the shunt sources -/+ eta K/kt at the lower and upper
plane, eta = kt^2/gamma_g^2, plus the local term j omega mu0 d/gamma_g^2.
"""

import numpy as np
import pytest
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0
from scipy.constants import mu_0 as MU0

import metal_aperture_ie.core as ie
from metal_aperture_ie.core import bumps
from metal_aperture_ie.core.planes import plane_impedance

from flipchip_cases import UM, TwoPlateBox


def vertical_current_field(kappa, omega, eps, chips, gap):
    """For K = 1: a'(z)/(j omega mu0 eps) at the lower and upper plane
    (E_t = that times grad_t psi) and the integral of the coefficient of
    psi in E_z across the gap."""
    t1, t3 = chips
    gamma = [np.sqrt(complex(kappa**2-e*(omega/C0)**2)) for e in eps]
    g1, g2, g3 = gamma
    e1, e2, e3 = eps
    particular = MU0/g2**2
    # a = A cosh(g1 z) below (a' = 0 on the cover), B cosh(g2 s) +
    # C sinh(g2 s) + particular in the gap (s from the lower plane),
    # D cosh(g3 (H - z)) above.
    rows = [
        [np.cosh(g1*t1), -1, 0, 0],
        [g1*np.sinh(g1*t1)/e1, 0, -g2/e2, 0],
        [0, np.cosh(g2*gap), np.sinh(g2*gap), -np.cosh(g3*t3)],
        [0, g2*np.sinh(g2*gap)/e2, g2*np.cosh(g2*gap)/e2,
         g3*np.sinh(g3*t3)/e3]]
    A, B, C, D = np.linalg.solve(np.array(rows, dtype=complex),
                                 np.array([particular, 0, -particular, 0]))
    scale = 1j*omega*MU0*EPS0*e2
    slope_low = g2*C
    slope_up = g2*(B*np.sinh(g2*gap)+C*np.cosh(g2*gap))
    integral = (B*np.sinh(g2*gap)+C*(np.cosh(g2*gap)-1))/g2+particular*gap
    return (slope_low/scale, slope_up/scale,
            (kappa**2*integral-MU0*gap)/scale)


@pytest.fixture(scope='module')
def layered():
    case = TwoPlateBox()
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=6, n_max=6,
        num_threads=1)
    return case, prepared


@pytest.mark.parametrize('frequency', [5e9, 150e9, 420e9])
def test_vertical_current_on_the_tm_line(layered, frequency):
    """E_t on the planes and the reaction of the vertical current on
    itself, from the vector potential and from the TM line."""
    case, prepared = layered
    omega = 2*np.pi*frequency
    kappa = prepared.modal.modes.kappa
    ids = [plane.index for plane in prepared.planes]
    Z_TE, Z_TM = (Z[np.ix_(ids, ids)]
                  for Z in plane_impedance(prepared.modal, frequency))
    k2_gap = case.eps[1]*(omega/C0)**2
    gamma2 = kappa**2-k2_gap
    G, vertical = bumps.vertical_kernels(kappa, (Z_TE, Z_TM), omega, k2_gap,
                                         case.gap)
    scalar = Z_TM-Z_TE
    for mode in range(kappa.size):
        low, up, reaction = vertical_current_field(
            kappa[mode], omega, case.eps, case.chips, case.gap)
        for p, slope in enumerate((low, up)):
            # E_t = -sum_r Z_TM eta lambda_r grad_t(psi)/kt,
            # lambda = -/+ 1/kt: the part of the charges and G.
            line = ((scalar+G)[p, 1, mode]-(scalar+G)[p, 0, mode])/kappa[mode]**2
            assert abs(line+slope) < 1e-9*abs(slope)
        ends = sum(sign*(scalar+2*G)[p, r, mode]
                   for p, r, sign in ((0, 0, 1), (1, 1, 1), (0, 1, -1),
                                      (1, 0, -1)))
        own = ends/kappa[mode]**2+vertical[mode]
        assert abs(own+reaction) < 1e-9*abs(reaction)
    # In a homogeneous box the charges do not see the vertical current.
    assert np.abs(G).max() > 1e-3*np.abs(Z_TE).max()


def test_no_coupling_in_a_homogeneous_box():
    case = TwoPlateBox(eps=(1.0, 1.0, 1.0))
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=6, n_max=6,
        num_threads=1)
    frequency = 150e9
    omega = 2*np.pi*frequency
    ids = [plane.index for plane in prepared.planes]
    Z_TE, Z_TM = (Z[np.ix_(ids, ids)]
                  for Z in plane_impedance(prepared.modal, frequency))
    G, _ = bumps.vertical_kernels(prepared.modal.modes.kappa, (Z_TE, Z_TM),
                                  omega, (omega/C0)**2, case.gap)
    assert np.abs(G).max() < 1e-10*np.abs(Z_TE).max()
