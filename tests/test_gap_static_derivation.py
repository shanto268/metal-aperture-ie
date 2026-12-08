"""Checks of docs/flipchip-derivation.md: the quasi-static asymptote of
the two-plane transmission-line network and its image expansion.

Symbolic (sympy) checks of the algebra, an arbitrary-precision check of
the Fourier transform behind the Ewald sum with a z offset, and numerical
checks of the package functions against the closed forms.
"""

import mpmath as mp
import numpy as np
import pytest
import sympy as sy

import metal_aperture_ie.core as ie
from metal_aperture_ie.core import gap_static, planes
from metal_aperture_ie.core.constants import EPS0, MU0

kappa, d, omega, mu0 = sy.symbols('kappa d omega mu_0', positive=True)
e1, eg, e2 = sy.symbols('epsilon_1 epsilon_g epsilon_2', positive=True)
t = sy.exp(-2*kappa*d)
COTH, CSCH = sy.coth(kappa*d), 1/sy.sinh(kappa*d)
K1, K2 = (eg-e1)/(eg+e1), (eg-e2)/(eg+e2)


def _equal(a, b):
    return sy.simplify((a-b).rewrite(sy.exp)) == 0


# --- section 3: asymptote of the nodal network ----------------------------

def test_te_asymptote_is_the_free_space_kernel_with_a_z_offset():
    """Every layer has Y0 = kappa/(j omega mu0): the inverse of the
    two-node admittance matrix is j omega mu0/(2 kappa) [[1, e], [e, 1]],
    e = exp(-kappa d)."""
    Y0 = kappa/(sy.I*omega*mu0)
    Y = Y0*sy.Matrix([[1+COTH, -CSCH], [-CSCH, 1+COTH]])
    Z = Y.inv()
    vector = sy.I*omega*mu0/(2*kappa)
    assert _equal(Z[0, 0], vector)
    assert _equal(Z[1, 1], vector)
    assert _equal(Z[0, 1], vector*sy.exp(-kappa*d))


def _tm_asymptote():
    Y = (sy.I*omega/kappa)*sy.Matrix([[e1+eg*COTH, -eg*CSCH],
                                      [-eg*CSCH, e2+eg*COTH]])
    return Y.inv()


def test_tm_asymptote_closed_form():
    Z = _tm_asymptote()
    delta = e1*e2+eg*(e1+e2)*COTH+eg**2
    scale = kappa/(sy.I*omega*delta)
    assert _equal(Z[0, 0], scale*(e2+eg*COTH))
    assert _equal(Z[1, 1], scale*(e1+eg*COTH))
    assert _equal(Z[0, 1], scale*eg*CSCH)
    assert _equal(Z[1, 0], Z[0, 1])


def test_thin_gap_limit_is_local():
    """Opposite currents on the two planes, kappa d -> 0 (section 9): the
    asymptote of Z_00 + Z_11 - 2 Z_01 tends to the plate capacitor,
    kappa^2 d/(j omega eps_g) (the potential d/eps_g per unit charge
    between a divergence and a gradient), plus the plate inductance
    j omega mu0 d. Neither depends on the chips: the coupling is local."""
    Z = _tm_asymptote()
    scalar = sy.simplify((Z[0, 0]+Z[1, 1]-2*Z[0, 1]).rewrite(sy.exp))
    assert sy.simplify(sy.limit(scalar/d, d, 0)
                       - kappa**2/(sy.I*omega*eg)) == 0
    vector = sy.I*omega*mu0/(2*kappa)*2*(1-sy.exp(-kappa*d))
    assert sy.simplify(sy.limit(vector/d, d, 0)-sy.I*omega*mu0) == 0


def test_tm_asymptote_image_form():
    """The closed form as reflection coefficients K1, K2 of the two
    interfaces seen from the gap and t = exp(-2 kappa d)."""
    Z = _tm_asymptote()
    q = K1*K2
    assert _equal(Z[0, 0], kappa/(sy.I*omega*(e1+eg))*(1+K2*t)/(1-q*t))
    assert _equal(Z[1, 1], kappa/(sy.I*omega*(e2+eg))*(1+K1*t)/(1-q*t))
    assert _equal(Z[0, 1], kappa/(sy.I*omega)*2*eg*sy.exp(-kappa*d)
                  / ((e1+eg)*(e2+eg)*(1-q*t)))


def test_image_series_coefficients():
    """(1 + K2 x)/(1 - q x) = 1 + sum_{n>=1} (q^n + K2 q^(n-1)) x^n and
    1/(1 - q x) = sum q^n x^n: the weights of the z images."""
    x, q, K = sy.symbols('x q K')
    order = 7
    series_self = sy.series((1+K*x)/(1-q*x), x, 0, order).removeO()
    expected_self = 1+sum((q**n+K*q**(n-1))*x**n for n in range(1, order))
    assert sy.expand(series_self-expected_self) == 0
    series_cross = sy.series(1/(1-q*x), x, 0, order).removeO()
    assert sy.expand(series_cross-sum(q**n*x**n
                                      for n in range(order))) == 0


def test_tm_asymptote_limits():
    Z = _tm_asymptote()
    half_space = kappa/(sy.I*omega*(e1+eg))
    # Far planes: the two half-spaces adjacent to plane 1, no coupling.
    assert sy.simplify(sy.limit(Z[0, 0]/half_space, d, sy.oo)-1) == 0
    assert sy.limit(Z[0, 1], d, sy.oo) == 0
    # Merged planes: one interface between eps_1 and eps_2.
    merged = kappa/(sy.I*omega*(e1+e2))
    for entry in (Z[0, 0], Z[0, 1], Z[1, 1]):
        assert sy.simplify(sy.limit(entry/merged, d, 0, '+')-1) == 0
    # Homogeneous medium: no images.
    same = Z.subs({e1: eg, e2: eg})
    assert _equal(same[0, 1], kappa/(2*sy.I*omega*eg)*sy.exp(-kappa*d))
    assert _equal(same[0, 0], kappa/(2*sy.I*omega*eg))


# --- section 5: Fourier transform of the screened kernel ------------------

@pytest.mark.parametrize('g, eta, zeta', [(3.0, 1.0, 0.0), (3.0, 1.0, 0.4),
                                          (0.7, 2.0, 1.5), (9.0, 0.5, 0.05),
                                          (2.0, 1.0, 3.0)])
def test_fourier_transform_of_the_screened_kernel(g, eta, zeta):
    """2D transform of erfc(eta R)/R, R = sqrt(rho^2 + zeta^2):
    (2 pi/g) [exp(-g zeta) - E(g, zeta)],
    E = (1/2) [exp(-g zeta) erfc(g/(2 eta) - eta zeta)
               + exp(g zeta) erfc(g/(2 eta) + eta zeta)],
    so that the long-range part erf(eta R)/R transforms to (2 pi/g) E."""
    with mp.workdps(30):
        g, eta, zeta = mp.mpf(g), mp.mpf(eta), mp.mpf(zeta)

        def integrand(rho):
            R = mp.sqrt(rho**2+zeta**2)
            if R == 0:
                return mp.mpf(0)
            return 2*mp.pi*rho*mp.besselj(0, g*rho)*mp.erfc(eta*R)/R
        value = mp.quad(integrand, mp.linspace(0, 12/eta, 49))
        E = (mp.exp(-g*zeta)*mp.erfc(g/(2*eta)-eta*zeta)
             + mp.exp(g*zeta)*mp.erfc(g/(2*eta)+eta*zeta))/2
        expected = 2*mp.pi/g*(mp.exp(-g*zeta)-E)
        assert abs(value-expected) < mp.mpf('1e-18')*abs(expected)+mp.mpf(
            '1e-20')
        # The package evaluates E without overflow.
        assert abs(gap_static.screened_spectrum(float(g), float(eta),
                                                float(zeta))
                   - float(E)) < 1e-13*float(E)+1e-300


def test_screened_spectrum_does_not_overflow():
    """exp(g zeta) erfc(g/(2 eta) + eta zeta) with g zeta in the hundreds
    (far z images, high reciprocal orders)."""
    g = np.array([1e3, 1e5, 4e6])
    values = gap_static.screened_spectrum(g, 4e3, 3e-4)
    assert np.all(np.isfinite(values)) and np.all(values >= 0)
    with mp.workdps(60):
        for gi, value in zip(g, values):
            gi, eta, zeta = mp.mpf(gi), mp.mpf(4e3), mp.mpf(3e-4)
            E = (mp.exp(-gi*zeta)*mp.erfc(gi/(2*eta)-eta*zeta)
                 + mp.exp(gi*zeta)*mp.erfc(gi/(2*eta)+eta*zeta))/2
            assert abs(value-float(E)) <= 1e-12*float(E)+1e-300


# --- package functions against the closed forms ---------------------------

SILICON = 11.45
CASES = {'silicon-vacuum-silicon': (SILICON, 1.0, SILICON),
         'asymmetric': (SILICON, 1.0, 9.8),
         'lossy': (SILICON*(1-1e-3j), 1.0, 4.0-0.02j),
         'homogeneous': (1.0, 1.0, 1.0),
         'filled gap': (SILICON, 3.9, SILICON)}


def _closed_form(eps_1, eps_g, eps_2, kappa_values, gap, omega_value):
    """(A_TE, A_TM) of shape (2, 2, K) from the closed forms with coth."""
    e_1, e_g, e_2 = EPS0*eps_1, EPS0*eps_g, EPS0*eps_2
    x = kappa_values*gap
    coth, csch = 1/np.tanh(x), 1/np.sinh(x)
    vector = 1j*omega_value*MU0/(2*kappa_values)
    delta = e_1*e_2+e_g*(e_1+e_2)*coth+e_g**2
    scale = kappa_values/(1j*omega_value*delta)
    A_TE = np.array([[vector, vector*np.exp(-x)],
                     [vector*np.exp(-x), vector]])
    A_TM = A_TE+np.array([[scale*(e_2+e_g*coth), scale*e_g*csch],
                          [scale*e_g*csch, scale*(e_1+e_g*coth)]])
    return A_TE, A_TM


@pytest.mark.parametrize('name', sorted(CASES))
def test_image_series_sums_to_the_closed_form(name):
    eps_1, eps_g, eps_2 = CASES[name]
    gap = 6e-6
    kappa_values = np.geomspace(2e3, 3e6, 40)
    omega_value = 2*np.pi*5e9
    images = gap_static.gap_image_series(eps_1, eps_g, eps_2, gap,
                                         tolerance=1e-15)
    A_TE, A_TM = gap_static.layered_asymptote(images, kappa_values,
                                              omega_value)
    expected_TE, expected_TM = _closed_form(eps_1, eps_g, eps_2,
                                            kappa_values, gap, omega_value)
    np.testing.assert_allclose(A_TE, expected_TE, rtol=1e-13)
    np.testing.assert_allclose(A_TM, expected_TM, rtol=1e-12)


def test_image_series_truncation_follows_the_tolerance():
    loose = gap_static.gap_image_series(SILICON, 1.0, SILICON, 6e-6,
                                        tolerance=1e-3)
    tight = gap_static.gap_image_series(SILICON, 1.0, SILICON, 6e-6,
                                        tolerance=1e-9)
    assert loose.num_images < tight.num_images
    q = ((1-SILICON)/(1+SILICON))**2
    assert abs(q)**tight.num_images <= 1e-9 < abs(q)**(tight.num_images-2)
    # Homogeneous medium: the direct terms only.
    none = gap_static.gap_image_series(2.0, 2.0, 2.0, 6e-6, tolerance=1e-9)
    assert none.num_images == 1
    assert np.allclose(none.weights[(0, 1)], [1.0])
    assert none.offsets[(0, 0)].size == 0


def test_asymptote_matches_the_exact_impedance_at_high_kt():
    """Flip-chip stack at 5 GHz: the exact transfer impedances tend to the
    layered asymptote; the remainder is of relative order (k0/kappa)^2."""
    gap, chip, dim = 8e-6, 300e-6, 2e-3
    stack = ie.PlaneStack(
        dim_x=dim, dim_y=dim, dim_z=2*chip+gap, z_planes=(chip, chip+gap),
        layers=[ie.Layer(0.0, chip, SILICON), ie.Layer(chip, chip+gap, 1.0),
                ie.Layer(chip+gap, 2*chip+gap, SILICON)])
    modes = ie.enumerate_cavity_modes(dim, dim, 60, 60)
    frequency = 5e9
    Z_TE, Z_TM = planes.plane_impedance(
        planes.prepare_plane_modal(stack, modes), frequency)
    images = gap_static.gap_image_series(SILICON, 1.0, SILICON, gap,
                                         tolerance=1e-14)
    A_TE, A_TM = gap_static.layered_asymptote(images, modes.kappa,
                                              2*np.pi*frequency)
    high = modes.kappa > 0.5*modes.kappa.max()
    k0 = 2*np.pi*frequency*np.sqrt(MU0*EPS0*SILICON)
    bound = 5*(k0/modes.kappa[high].min())**2
    for exact, asymptote in ((Z_TE, A_TE), (Z_TM, A_TM)):
        relative = np.abs(exact[:, :, high]-asymptote[:, :, high])/np.abs(
            exact[:, :, high])
        assert relative.max() < bound
    # The half-space asymptote of the single plane misses the gap images.
    # Where the far walls no longer matter (kappa h >= 8) but the gap is
    # still thin (kappa d < 0.3), the scalar part is the half-space value
    # times (1 + K2 t)/(1 - q t): off by 12 % or more.
    window = (modes.kappa*chip >= 8) & (modes.kappa*gap < 0.3)
    assert window.sum() > 20
    half_space = modes.kappa/(1j*2*np.pi*frequency*EPS0*(SILICON+1))
    ratio = (Z_TM[0, 0]-Z_TE[0, 0])[window]/half_space[window]
    K = (1-SILICON)/(1+SILICON)
    decay = np.exp(-2*modes.kappa[window]*gap)
    predicted = (1+K*decay)/(1-K**2*decay)
    np.testing.assert_allclose(ratio, predicted, rtol=1e-3)
    assert np.abs(predicted-1).min() > 0.12
