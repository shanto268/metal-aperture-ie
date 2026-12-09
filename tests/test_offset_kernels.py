"""Integrals of 1/R between triangles of two parallel planes (the direct
cell of the cross-plane static completion) against slow independent
references: the edge-integral form and subdivided quadrature."""

import numpy as np
import pytest
import sympy as sp

from metal_aperture_ie.core import kernels

from reference_offset import line_integral_m00, subdivided_moments

H = 10e-6
TARGET = H*np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
SOURCES = {
    'stacked': TARGET,
    'crossing': H*np.array([[0.3, -0.2], [1.1, 0.4], [-0.1, 0.9]]),
    'adjacent': H*np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    'sliver': H*np.array([[-0.4, 0.45], [1.6, 0.5], [0.2, 0.62]]),
    'near': H*np.array([[1.6, 0.3], [2.6, 0.3], [1.6, 1.3]]),
    'far': H*np.array([[9.0, 4.0], [10.0, 4.0], [9.0, 5.0]]),
}
RATIOS = (0.05, 0.25, 1.0, 4.0)


def area(triangle):
    a, b, c = triangle
    return 0.5*abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))


def moments(target, source, zeta, weights=(1.0,), **options):
    zeta = np.atleast_1d(zeta)
    m00, m10, m01, m11 = kernels.offset_face_moments(
        np.asarray(target)[None], np.asarray(source)[None], zeta,
        np.asarray(weights, dtype=float), 1, **options)
    return m00[0, 0], m10[0, 0], m01[0, 0], m11[0, 0]


def test_potential_of_the_line_integral_form():
    rho, zeta = sp.symbols('rho zeta', positive=True)
    R = sp.sqrt(rho**2+zeta**2)
    potential = R-zeta*sp.log(R+zeta)
    laplacian = sp.diff(rho*sp.diff(potential, rho), rho)/rho
    assert sp.simplify(laplacian-1/R) == 0


@pytest.mark.parametrize('name', sorted(SOURCES))
@pytest.mark.parametrize('ratio', RATIOS)
def test_m00_matches_line_integral_form(name, ratio):
    zeta = ratio*H
    source = SOURCES[name]
    reference = line_integral_m00(TARGET, source, zeta)
    value = moments(TARGET, source, zeta)[0]
    plate = 2*np.pi*zeta*min(area(TARGET), area(source))
    assert abs(value-reference) <= 2e-8*plate+2e-8*abs(reference)


@pytest.mark.parametrize('name', ['crossing', 'sliver', 'near'])
def test_m00_is_symmetric_in_the_roles(name):
    zeta = 0.05*H
    source = SOURCES[name]
    forward = moments(TARGET, source, zeta)
    backward = moments(source, TARGET, zeta)
    plate = 2*np.pi*zeta*min(area(TARGET), area(source))
    assert abs(forward[0]-backward[0]) <= 2e-8*plate
    # The first moments exchange roles with the triangles.
    scale = plate*H
    np.testing.assert_allclose(forward[1], backward[2], atol=2e-8*scale)
    np.testing.assert_allclose(forward[2], backward[1], atol=2e-8*scale)
    assert abs(forward[3]-backward[3]) <= 2e-8*scale*H


@pytest.mark.parametrize('name', ['stacked', 'crossing', 'near', 'far'])
@pytest.mark.parametrize('ratio', [0.25, 1.0])
def test_moments_match_subdivided_quadrature(name, ratio):
    zeta = ratio*H
    source = SOURCES[name]
    coarse = subdivided_moments(TARGET, source, zeta, 32)
    fine = subdivided_moments(TARGET, source, zeta, 48)
    value = moments(TARGET, source, zeta)
    for order, (got, low, high) in enumerate(zip(value, coarse, fine)):
        power = (0, 1, 1, 2)[order]
        scale = abs(fine[0])*H**power
        # Error of the reference from its own convergence.
        reference_error = np.max(np.abs(np.asarray(high)-np.asarray(low)))
        assert reference_error <= 2e-6*scale
        np.testing.assert_allclose(got, high, rtol=0,
                                   atol=3*reference_error+2e-8*scale)


def test_offsets_and_weights_superpose():
    source = SOURCES['crossing']
    offsets = np.array([0.3, 0.9, 2.5, 7.0])*H
    weights = np.array([1.0, -0.4, 0.25, 2.0])
    combined = moments(TARGET, source, offsets, weights)
    for order in range(4):
        expected = sum(w*np.asarray(moments(TARGET, source, z)[order])
                       for z, w in zip(offsets, weights))
        np.testing.assert_allclose(combined[order], expected, rtol=1e-12,
                                   atol=0)


def test_refinement_is_converged():
    zeta = 0.05*H
    for name in ('crossing', 'sliver', 'adjacent'):
        source = SOURCES[name]
        default = moments(TARGET, source, zeta)
        tight = moments(TARGET, source, zeta, refinement=0.1)
        plate = 2*np.pi*zeta*min(area(TARGET), area(source))
        assert abs(default[0]-tight[0]) <= 1e-8*plate
        assert abs(default[3]-tight[3]) <= 1e-8*plate*H**2


def test_far_rule_matches_adaptive_rule():
    """Beyond far_factor sizes the 7-by-7 point rule replaces the analytic
    inner integral: both must agree at the switch."""
    source = SOURCES['far']
    zeta = 0.25*H
    point_rule = moments(TARGET, source, zeta)
    forced = moments(TARGET, source, zeta, far_factor=1e-9)
    adaptive = moments(TARGET, source, zeta, far_factor=1e9)
    for order, (got, same, expected) in enumerate(zip(point_rule, forced,
                                                      adaptive)):
        np.testing.assert_array_equal(got, same)     # the default is far
        assert np.any(np.asarray(got) != np.asarray(expected))
        scale = abs(adaptive[0])*H**(0, 1, 1, 2)[order]
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8*scale)


def test_block_of_faces_and_threads():
    rng = np.random.default_rng(3)
    targets = H*(rng.random((5, 3, 2))+rng.integers(0, 3, (5, 1, 2)))
    sources = H*(rng.random((4, 3, 2))+rng.integers(0, 3, (4, 1, 2)))
    offsets = np.array([0.2, 1.1])*H
    weights = np.array([1.0, -0.5])
    serial = kernels.offset_face_moments(targets, sources, offsets, weights,
                                         1)
    threaded = kernels.offset_face_moments(targets, sources, offsets,
                                           weights, 2)
    assert serial[0].shape == (5, 4) and serial[1].shape == (5, 4, 2)
    assert serial[2].shape == (5, 4, 2) and serial[3].shape == (5, 4)
    for a, b in zip(serial, threaded):
        np.testing.assert_array_equal(a, b)
    single = moments(targets[3], sources[1], offsets, weights)
    np.testing.assert_allclose(serial[0][3, 1], single[0], rtol=1e-13)
    np.testing.assert_allclose(serial[1][3, 1], single[1], rtol=1e-12,
                               atol=1e-30)


# --- radial lattice kernel on point samples -------------------------------

BOX = (300e-6, 240e-6)


def _lattice_images(shells=1):
    images = [(p, q, sx, sy) for p in range(-shells, shells+1)
              for q in range(-shells, shells+1) for sx in (-1, 1)
              for sy in (-1, 1) if (p, q, sx, sy) != (0, 0, 1, 1)]
    return np.array(images, dtype=float).T


def _table(function, derivative, step, count):
    rho = step*np.arange(count)
    return np.asfortranarray(np.vstack([function(rho), derivative(rho)]))


def _lattice_reference(xy_t, xy_s, images, direct, image):
    a, b = BOX
    delta = xy_t[:, None, :]-xy_s[None, :, :]
    base = direct(np.hypot(delta[..., 0], delta[..., 1]))
    out = {'dd': base.copy(), 'nd': base.copy(), 'dn': base.copy(),
           'nn': base.copy()}
    for p, q, sx, sy in images.T:
        dx = xy_t[:, None, 0]-(2*p*a+sx*xy_s[None, :, 0])
        dy = xy_t[:, None, 1]-(2*q*b+sy*xy_s[None, :, 1])
        value = image(np.hypot(dx, dy))
        out['dd'] += sx*sy*value
        out['nd'] += sy*value
        out['dn'] += sx*value
        out['nn'] += value
    return out


def test_lattice_block_matches_direct_sum():
    rng = np.random.default_rng(5)
    xy_t = rng.random((7, 2))*BOX
    xy_s = np.vstack([rng.random((8, 2))*BOX, xy_t[:1]])   # one rho = 0
    scale = 20e-6
    step = scale/256
    count = int(4*np.hypot(*BOX)/step)+2
    images = _lattice_images()

    def direct(r):
        return np.cos(r/scale)/(1+(r/scale)**2)

    def direct_slope(r):
        x = r/scale
        return (-np.sin(x)/(1+x**2)-2*x*np.cos(x)/(1+x**2)**2)/scale

    def image(r):
        return np.exp(-(r/(4*scale))**2)

    def image_slope(r):
        return -2*r/(4*scale)**2*np.exp(-(r/(4*scale))**2)

    Kdd, Knd, Kdn, Knn = kernels.evaluate_offset_lattice_block(
        xy_t, xy_s, BOX[0], BOX[1], *images, step,
        _table(direct, direct_slope, step, count),
        _table(image, image_slope, step, count), 2)
    expected = _lattice_reference(xy_t, xy_s, images, direct, image)
    for got, name in ((Kdd, 'dd'), (Knd, 'nd'), (Kdn, 'dn'), (Knn, 'nn')):
        assert got.shape == (7, 9)
        np.testing.assert_allclose(got, expected[name], rtol=0, atol=2e-10)
    # The four parities are different kernels.
    assert np.abs(Knn-Kdd).max() > 1e-3 and np.abs(Knn-Knd).max() > 1e-3


def test_lattice_block_vanishes_beyond_the_image_table():
    rng = np.random.default_rng(6)
    xy_t = rng.random((6, 2))*BOX
    xy_s = rng.random((6, 2))*BOX
    step = 0.5e-6
    cut = 150e-6
    images = _lattice_images()
    count_direct = int(np.hypot(*BOX)/step)+2
    count_image = int(cut/step)+1

    def zero(r):
        return np.zeros_like(r)

    def one(r):
        return np.ones_like(r)

    Kdd, Knd, Kdn, Knn = kernels.evaluate_offset_lattice_block(
        xy_t, xy_s, BOX[0], BOX[1], *images, step,
        _table(zero, zero, step, count_direct),
        _table(one, zero, step, count_image), 1)
    end = step*(count_image-1)
    expected = _lattice_reference(xy_t, xy_s, images, zero,
                                  lambda r: (r <= end).astype(float))
    np.testing.assert_allclose(Kdd, expected['dd'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(Knd, expected['nd'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(Kdn, expected['dn'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(Knn, expected['nn'], rtol=0, atol=1e-12)
    assert np.abs(expected['nd']).max() >= 1    # some images are in range


# --- coplanar pairs (zeta = 0) ---------------------------------------------

COPLANAR = {
    'self': TARGET,
    'edge': SOURCES['adjacent'],
    'vertex': H*np.array([[1.0, 0.0], [2.0, 0.0], [1.0, -1.0]]),
    'near': SOURCES['near'],
}


def self_term_closed_form(triangle):
    """int_T int_T dS dS'/R of a flat triangle (Eibert and Hansen, IEEE
    Trans. Antennas Propag. 43, 1499 (1995))."""
    lengths = [np.linalg.norm(triangle[(i+1) % 3]-triangle[i])
               for i in range(3)]
    half = sum(lengths)/2
    return -(4*area(triangle)**2/3)*sum(np.log(1-length/half)/length
                                        for length in lengths)


def test_line_integral_reference_reproduces_the_closed_self_term():
    for triangle in (TARGET, SOURCES['crossing'], SOURCES['sliver']):
        np.testing.assert_allclose(line_integral_m00(triangle, triangle, 0.0),
                                   self_term_closed_form(triangle),
                                   rtol=1e-10)


@pytest.mark.parametrize('name', sorted(COPLANAR))
def test_coplanar_m00_matches_line_integral_form(name):
    source = COPLANAR[name]
    reference = line_integral_m00(TARGET, source, 0.0)
    value = moments(TARGET, source, 0.0)[0]
    assert abs(value-reference) <= 3e-6*abs(reference)


def test_coplanar_refinement_converges():
    """At zeta = 0 the depth of the subdivision sets the accuracy: the
    error of the self term falls by about 16 per two levels."""
    reference = self_term_closed_form(TARGET)
    errors = [abs(moments(TARGET, TARGET, 0.0, coplanar_depth=depth)[0]
                  - reference)/reference for depth in (2, 4, 6, 8)]
    assert errors[0] < 1e-3 and errors[-1] < 2e-7
    for coarse, fine in zip(errors[:-1], errors[1:]):
        assert 10 < coarse/fine < 20
    # The other moments converge with it.
    low = moments(TARGET, SOURCES['adjacent'], 0.0)
    high = moments(TARGET, SOURCES['adjacent'], 0.0, coplanar_depth=10)
    for order, (a, b) in enumerate(zip(low, high)):
        scale = abs(high[0])*H**(0, 1, 1, 2)[order]
        np.testing.assert_allclose(a, b, rtol=0, atol=3e-6*scale)


def test_zero_offset_combines_with_positive_offsets():
    source = SOURCES['adjacent']
    offsets = np.array([0.0, 0.4*H])
    weights = np.array([1.0, -0.3])
    combined = moments(TARGET, source, offsets, weights)
    parts = [moments(TARGET, source, z) for z in offsets]
    for order in range(4):
        expected = sum(w*np.asarray(part[order])
                       for w, part in zip(weights, parts))
        np.testing.assert_allclose(combined[order], expected, rtol=1e-12,
                                   atol=0)


def test_negative_offset_is_rejected():
    with pytest.raises(ValueError, match='InvalidOffset'):
        moments(TARGET, TARGET, -1e-6)
