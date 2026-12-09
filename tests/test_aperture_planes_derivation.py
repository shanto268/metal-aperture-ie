"""Checks of docs/flipchip-derivation.md, section 10: the aperture
formulation on two planes. Symbolic checks of the two-port of the gap,
its static-form asymptote and its image expansion, and numerical checks
of the package functions against them and against a slow cascade of
ABCD matrices in arbitrary precision.
"""

import mpmath as mp
import numpy as np
import pytest
import sympy as sy

import metal_aperture_ie.core as ie
from metal_aperture_ie.core import cavity, gap_static, planes
from metal_aperture_ie.core.constants import EPS0, MU0

from flipchip_cases import UM

kappa, d, omega, mu0, eg = sy.symbols('kappa d omega mu_0 epsilon_g',
                                      positive=True)
z, kz, Yc = sy.symbols('z k_z Y_c')


def _zero(expression):
    return sy.simplify(expression.rewrite(sy.exp)) == 0


# --- two-port of the gap ----------------------------------------------------

def test_gap_two_port_from_the_line_equations():
    """dV/dz = -j kz I/Yc, dI/dz = -j kz Yc V between the planes at 0
    and d, currents into the section at both ends."""
    A, B = sy.symbols('A B')
    V = A*sy.cos(kz*z)+B*sy.sin(kz*z)
    current = -Yc/(sy.I*kz)*sy.diff(V, z)
    assert sy.simplify(sy.diff(current, z)+sy.I*kz*Yc*V) == 0
    V0, V1 = sy.symbols('V_0 V_1')
    solution = sy.solve([V.subs(z, 0)-V0, V.subs(z, d)-V1], [A, B])
    into_0 = current.subs(z, 0).subs(solution)
    into_1 = -current.subs(z, d).subs(solution)
    y11 = -sy.I*Yc*sy.cot(kz*d)
    y12 = sy.I*Yc/sy.sin(kz*d)
    assert sy.simplify(into_0-(y11*V0+y12*V1)) == 0
    assert sy.simplify(into_1-(y12*V0+y11*V1)) == 0


def test_evanescent_two_port_is_coth_and_csch():
    """kz = -j kappa: y11 = Yc coth(kappa d), y12 = -Yc csch(kappa d),
    with Yc (at this kz) the admittance of the half space."""
    y11 = (-sy.I*Yc*sy.cot(kz*d)).subs(kz, -sy.I*kappa)
    y12 = (sy.I*Yc/sy.sin(kz*d)).subs(kz, -sy.I*kappa)
    assert _zero(y11-Yc*sy.coth(kappa*d))
    assert _zero(y12+Yc/sy.sinh(kappa*d))


def test_static_form_keeps_the_leading_orders_of_the_half_space():
    """Exact admittances of the half space, kappa_g = sqrt(kappa^2 -
    omega^2 mu0 eps_g), against the static form of the package
    (cavity.high_kt_admittance): TE kappa/(j omega mu0) + j omega
    eps_g/kappa, TM j omega eps_g/kappa. The leading order agrees. The
    next order of TE is half the weak term (the modal remainder decays
    as 1/kappa, as on one plane)."""
    kg = sy.sqrt(kappa**2-omega**2*mu0*eg)
    exact_TE = kg/(sy.I*omega*mu0)
    exact_TM = sy.I*omega*eg/kg
    strong = kappa/(sy.I*omega*mu0)
    weak = sy.I*omega*eg/kappa
    assert sy.limit(exact_TE/strong, kappa, sy.oo) == 1
    assert sy.limit(exact_TM/weak, kappa, sy.oo) == 1
    assert sy.limit((exact_TE-strong)/weak, kappa, sy.oo) == sy.Rational(1, 2)


@pytest.mark.parametrize('P', [0, 1, 4])
def test_image_expansion_and_its_remainder(P):
    """coth x = 1 + 2 sum_{n>=1} exp(-2 n x), csch x = 2 sum_{n>=0}
    exp(-(2 n + 1) x). Truncated after P terms the remainders are
    2 exp(-2 (P + 1) x)/(1 - exp(-2 x)) and 2 exp(-(2 P + 1) x)/(1 -
    exp(-2 x))."""
    x = sy.symbols('x', positive=True)
    t = sy.exp(-2*x)
    same = 1+2*sum(sy.exp(-2*n*x) for n in range(1, P+1))
    cross = 2*sum(sy.exp(-(2*n+1)*x) for n in range(P))
    assert _zero(sy.coth(x)-same-2*sy.exp(-2*(P+1)*x)/(1-t))
    assert _zero(1/sy.sinh(x)-cross-2*sy.exp(-(2*P+1)*x)/(1-t))


def test_thin_gap_limits_of_the_two_port():
    """Equal aperture fields on the two planes: coth - csch = tanh(x/2)
    -> x/2, no field in a thin gap. Opposite fields: coth + csch =
    coth(x/2) -> 2/x: the strong term gives 2/(j omega mu0 d), local,
    the inductance of the gap."""
    x = kappa*d
    assert _zero(sy.coth(x)-1/sy.sinh(x)-sy.tanh(x/2))
    assert _zero(sy.coth(x)+1/sy.sinh(x)-sy.coth(x/2))
    strong = kappa/(sy.I*omega*mu0)
    assert sy.limit(strong*sy.coth(x/2)*d, d, 0) == 2/(sy.I*omega*mu0)


def test_spatial_kernel_of_an_image():
    """exp(-kappa zeta)/kappa is the Hankel transform of
    1/sqrt(rho^2 + zeta^2): each term of the expansion is the kernel of
    the half space displaced by zeta (section 5)."""
    rho, zeta = sy.symbols('rho zeta', positive=True)
    transform = sy.integrate(sy.exp(-kappa*zeta)/kappa*sy.besselj(0, kappa*rho)
                             * kappa, (kappa, 0, sy.oo))
    assert sy.simplify(transform-1/sy.sqrt(rho**2+zeta**2)) == 0


# --- package functions ------------------------------------------------------

LAYERS = ((0.0, 40*UM, 11.45), (40*UM, 60*UM, 4.0), (60*UM, 64*UM, 1.0),
          (64*UM, 70*UM, 2.5), (70*UM, 120*UM, 9.0-0.3j))
BOX = (300*UM, 200*UM, 120*UM)


def stack_of(z_planes, layers=LAYERS):
    return planes.PlaneStack(
        dim_x=BOX[0], dim_y=BOX[1], dim_z=BOX[2], z_planes=z_planes,
        layers=tuple(cavity.Layer(*layer, label=f'layer {k}')
                     for k, layer in enumerate(layers)))


def modal_of(stack, cutoff=6):
    modes = cavity.enumerate_cavity_modes(stack.dim_x, stack.dim_y, cutoff,
                                          cutoff)
    return planes.prepare_plane_modal(stack, modes)


def slow_cavity_two_port(layers, kt2, frequency, polarization):
    """Y matrix between the two ends of a cascade of layers by ABCD
    matrices in 40 digits: (y11, y12, y22), currents into the cascade."""
    w = 2*mp.pi*frequency
    total = mp.matrix([[1, 0], [0, 1]])
    for _, thickness, eps_r in layers:
        k = mp.sqrt(w**2*MU0*EPS0*mp.mpc(eps_r)-kt2)
        Y0 = k/(w*MU0) if polarization == 'TE' else w*EPS0*mp.mpc(eps_r)/k
        total = total*mp.matrix([[mp.cos(k*thickness),
                                  1j*mp.sin(k*thickness)/Y0],
                                 [1j*Y0*mp.sin(k*thickness),
                                  mp.cos(k*thickness)]])
    A, B, D = total[0, 0], total[0, 1], total[1, 1]
    return D/B, -1/B, A/B


def slow_aperture_admittance(z_planes, kt2, frequency, polarization):
    """Admittance matrix of the apertures of the planes: the cavities
    between consecutive PEC surfaces, shorted beyond the outer planes."""
    edges = [0.0, *z_planes, BOX[2]]
    size = len(z_planes)
    Y = mp.matrix(size, size)
    for index in range(size+1):
        inside = [(0, min(top, edges[index+1])-max(bot, edges[index]), eps)
                  for bot, top, eps in LAYERS
                  if min(top, edges[index+1])-max(bot, edges[index]) > 1e-12]
        y11, y12, y22 = slow_cavity_two_port(inside, kt2, frequency,
                                             polarization)
        if index > 0:                   # lower end: plane index - 1
            Y[index-1, index-1] += y11
        if index < size:                # upper end: plane index
            Y[index, index] += y22
        if 0 < index < size:
            Y[index-1, index] += y12
            Y[index, index-1] += y12
    return Y


@pytest.mark.parametrize('z_planes', [(60*UM, 64*UM), (40*UM, 70*UM),
                                      (64*UM,), (40*UM, 60*UM, 70*UM)])
def test_aperture_admittance_matches_the_slow_cascade(z_planes):
    """Propagating and evanescent modes, lossy layer, one to three
    planes, gaps of one and of several layers."""
    modal = modal_of(stack_of(z_planes))
    frequency = 400e9
    Y_TE, Y_TM = planes.aperture_admittance(modal, frequency)
    size = len(z_planes)
    assert Y_TE.shape == Y_TM.shape == (size, size, modal.modes.num_modes)
    for mode in (0, 1, 7, modal.modes.num_modes-1):
        for name, value in (('TE', Y_TE), ('TM', Y_TM)):
            if name == 'TM' and not modal.modes.is_tm[mode]:
                continue
            with mp.workdps(40):
                slow = slow_aperture_admittance(z_planes, modal.kt2[mode],
                                                frequency, name)
            for p in range(size):
                for q in range(size):
                    reference = complex(slow[p, q])
                    assert value[p, q, mode] == pytest.approx(
                        reference, rel=1e-11, abs=1e-11*abs(complex(
                            slow[p, p])))


def test_aperture_admittance_of_one_plane_is_the_upstream_one():
    stack = stack_of((60*UM,))
    modal = modal_of(stack)
    upstream = cavity.prepare_modal_background(stack.single_plane(0),
                                               modal.modes)
    for frequency in (5e9, 400e9):
        Y_TE, Y_TM = planes.aperture_admittance(modal, frequency)
        ref_TE, ref_TM = cavity.modal_admittance(upstream, frequency)
        tm = modal.modes.is_tm
        assert np.allclose(Y_TE[0, 0], ref_TE, rtol=1e-12, atol=0)
        assert np.allclose(Y_TM[0, 0][tm], ref_TM[tm], rtol=1e-12, atol=0)


def test_planes_farther_than_adjacent_do_not_couple():
    modal = modal_of(stack_of((40*UM, 60*UM, 70*UM)))
    Y_TE, Y_TM = planes.aperture_admittance(modal, 30e9)
    assert not np.any(Y_TE[0, 2]) and not np.any(Y_TM[2, 0])
    assert np.array_equal(Y_TE[0, 1], Y_TE[1, 0])


def test_image_series_of_the_aperture_gap():
    """Offsets 2 n d (same plane) and (2 n + 1) d (across), all of weight
    2, kept while their weight at the cutoff, with the tail of the
    series, exceeds the tolerance."""
    gap, cutoff = 4*UM, 0.3/UM
    images = gap_static.aperture_gap_images(gap, cutoff, tolerance=1e-8)
    tail = 1-np.exp(-2*cutoff*gap)
    for offsets, first in ((images.same_offsets, 2*gap),
                           (images.cross_offsets, gap)):
        assert np.allclose(np.diff(offsets), 2*gap)
        assert offsets[0] == pytest.approx(first)
        neglected = offsets[-1]+2*gap
        assert 2*np.exp(-cutoff*neglected)/tail <= 1e-8
        assert 2*np.exp(-cutoff*offsets[-1])/tail > 1e-8
    thick = gap_static.aperture_gap_images(100*UM, cutoff, tolerance=1e-8)
    assert thick.same_offsets.size == 0 and thick.cross_offsets.size == 0


def test_aperture_asymptote_matches_the_exact_admittance_at_high_kt():
    """Vacuum gap of 4 um between a silicon chip and a chip of
    permittivity 2.5: beyond the cutoff of the image series the exact
    admittances and the asymptote differ by the 1/kappa term of the
    static form (relative to the strong term: (k/kappa)^2), not by the
    images."""
    layers = ((0.0, 60*UM, 11.45), (60*UM, 64*UM, 1.0), (64*UM, 120*UM, 2.5))
    stack = stack_of((60*UM, 64*UM), layers)
    modal = modal_of(stack, cutoff=60)
    frequency = 10e9
    w = 2*np.pi*frequency
    kappa_all = modal.modes.kappa
    cutoff = 0.25/UM
    images = gap_static.aperture_gap_images(4*UM, cutoff, tolerance=1e-10)
    A_TE, A_TM = gap_static.aperture_asymptote(
        images, kappa_all, w, eps_below=11.45*EPS0, eps_gap=EPS0,
        eps_above=2.5*EPS0)
    Y_TE, Y_TM = planes.aperture_admittance(modal, frequency)
    high = kappa_all > cutoff
    assert high.sum() > 100
    strong = kappa_all/(w*MU0)
    weak = w*EPS0*11.45/kappa_all
    bound = w**2*MU0*EPS0*11.45/cutoff**2           # (k/kappa)^2 < 1e-5
    tm = high & modal.modes.is_tm
    for p, q in ((0, 0), (0, 1), (1, 1)):
        error_TE = np.abs(Y_TE[p, q]-A_TE[p, q])/strong
        error_TM = np.abs(Y_TM[p, q]-A_TM[p, q])/weak
        assert error_TE[high].max() < bound
        assert error_TM[tm].max() < bound
    # Without images the same comparison fails across the gap.
    none = gap_static.aperture_gap_images(4*UM, 100/UM, tolerance=1e-10)
    B_TE, _ = gap_static.aperture_asymptote(
        none, kappa_all, w, eps_below=11.45*EPS0, eps_gap=EPS0,
        eps_above=2.5*EPS0)
    assert (np.abs(Y_TE[0, 1]-B_TE[0, 1])/strong)[high].max() > 0.5
