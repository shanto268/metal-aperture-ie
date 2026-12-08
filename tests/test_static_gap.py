"""Static kernels of two planes across a gap (z images and cross-plane
terms of the static completion) against brute-force modal sums of the
same auxiliary kernels, which converge exponentially across the gap."""

import numpy as np
import pytest

import metal_aperture_ie.core as ie
from metal_aperture_ie.core import gap_static, kernels, static_gap
from metal_aperture_ie.core.constants import EPS0

from flipchip_cases import TinyFlipChip, UM
from reference_offset import line_integral_m00, screened_sum

CUTOFF = (64, 54)       # kappa_max gap >= 33 for the 10 um gap


@pytest.fixture(scope='module')
def tiny(num_threads):
    """Case, modal data at a cutoff that converges across the gap, the
    image series and the static kernels under test."""
    case = TinyFlipChip()
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads, static_model='half_space')
    images = gap_static.gap_image_series(*case.eps, case.gap, tolerance=1e-9)
    incidences = static_gap.plane_incidences(prepared)
    static = static_gap.prepare_gap_static(
        [plane.mesh for plane in prepared.planes], incidences, *case.box,
        images, num_threads)
    return case, prepared, images, static


@pytest.fixture(scope='module')
def scales(tiny, num_threads):
    """Largest entries of the direct same-plane kernels (vacuum units, as
    the kernels under test): the scale of the static operator, to which
    the errors of its z-image and cross-plane parts are referred."""
    _, prepared, _, _ = tiny
    charge, vector = [], []
    for plane in prepared.planes:
        direct = static_gap.prepare_static_direct_adaptive(plane.mesh,
                                                           num_threads)
        charge.append(np.abs(direct.S).max()*4*np.pi*EPS0)
        vector.append(np.abs(direct.L).max()/1e-7)
    return charge, vector


def modal_charge(prepared, images, pair):
    """charge_p diag(2 pi alpha sum_n w_n exp(-kappa zeta_n)/kappa)
    charge_q^T over [RWGs, own branches] of the two planes."""
    p, q = pair
    modes = prepared.modal.modes
    spectrum = np.zeros(modes.num_modes, dtype=complex)
    for offset, weight in zip(images.offsets[pair], images.weights[pair]):
        spectrum += weight*np.exp(-modes.kappa*offset)
    weights = 2*np.pi*modes.alpha*spectrum/modes.kappa
    rows = []
    for index in (p, q):
        plane = prepared.planes[index]
        select = np.concatenate([np.arange(plane.num_bases),
                                 plane.num_bases+plane.static_branches])
        rows.append(plane.charge[select])
    return (rows[0]*weights) @ rows[1].T


def relative_error(value, reference):
    return np.abs(value-reference).max()/np.abs(reference).max()


def modal_vector(prepared, gap):
    modes = prepared.modal.modes
    weights = 2*np.pi*modes.alpha*np.exp(-modes.kappa*gap)/modes.kappa
    rows = [plane.projection.rows for plane in prepared.planes]
    return (rows[0].T*np.concatenate([weights, weights])) @ rows[1]


@pytest.mark.parametrize('pair', [(0, 1), (0, 0), (1, 1)])
def test_charge_kernels_match_modal_sums(tiny, scales, pair):
    _, prepared, images, static = tiny
    reference = modal_charge(prepared, images, pair)
    assert np.abs(reference.imag).max() == 0
    error = np.abs(static.charge[pair]-reference.real).max()
    assert error < 1e-7*np.sqrt(scales[0][pair[0]]*scales[0][pair[1]])
    assert error < 1e-5*np.abs(reference).max()


def test_cross_vector_kernel_matches_modal_sum(tiny, scales):
    case, prepared, _, static = tiny
    reference = modal_vector(prepared, case.gap)
    error = np.abs(static.vector-reference).max()
    assert error < 1e-7*np.sqrt(scales[1][0]*scales[1][1])
    assert error < 1e-6*np.abs(reference).max()


def test_refinement_converges_to_the_modal_sums(tiny, num_threads):
    """A tighter outer rule brings every kernel to the modal sums: what
    is left at the default setting is quadrature error of the direct
    cell."""
    case, prepared, images, _ = tiny
    static = static_gap.prepare_gap_static(
        [plane.mesh for plane in prepared.planes],
        static_gap.plane_incidences(prepared), *case.box, images,
        num_threads, refinement=0.125)
    for pair in ((0, 1), (0, 0), (1, 1)):
        reference = modal_charge(prepared, images, pair).real
        assert relative_error(static.charge[pair], reference) < 1e-7
    assert relative_error(static.vector,
                          modal_vector(prepared, case.gap)) < 1e-7


def test_modal_reference_is_converged(tiny):
    case, prepared, images, _ = tiny
    modes = prepared.modal.modes
    assert modes.kappa.max()*case.gap > 30
    keep = modes.kappa < 0.8*modes.kappa.max()
    full = modal_charge(prepared, images, (0, 1))
    plane_0, plane_1 = prepared.planes
    spectrum = sum(w*np.exp(-modes.kappa*z) for z, w in
                   zip(images.offsets[(0, 1)], images.weights[(0, 1)]))
    weights = np.where(keep, 2*np.pi*modes.alpha*spectrum/modes.kappa, 0)
    select = [np.concatenate([np.arange(pl.num_bases),
                              pl.num_bases+pl.static_branches])
              for pl in (plane_0, plane_1)]
    cut = (plane_0.charge[select[0]]*weights) @ plane_1.charge[select[1]].T
    assert relative_error(cut, full.real) < 1e-9


def test_kernels_are_independent_of_the_ewald_parameter(tiny, num_threads):
    case, prepared, images, static = tiny
    incidences = static_gap.plane_incidences(prepared)
    other = static_gap.prepare_gap_static(
        [plane.mesh for plane in prepared.planes], incidences, *case.box,
        images, num_threads, _alpha=7.0/min(case.box))
    for pair in ((0, 0), (0, 1), (1, 1)):
        assert relative_error(other.charge[pair], static.charge[pair]) < 1e-7
    assert relative_error(other.vector, static.vector) < 1e-7


def test_same_plane_image_kernels_are_symmetric(tiny):
    _, _, _, static = tiny
    for pair in ((0, 0), (1, 1)):
        kernel = static.charge[pair]
        assert np.abs(kernel-kernel.T).max() <= 1e-12*np.abs(kernel).max()


def test_swapping_the_planes_transposes_the_cross_kernels(tiny, num_threads):
    """The cross kernels average the two choices of the outer triangle,
    so the mirrored problem gives the transposed blocks to rounding."""
    case, prepared, images, static = tiny
    swapped_images = gap_static.gap_image_series(
        case.eps[2], case.eps[1], case.eps[0], case.gap, tolerance=1e-9)
    incidences = static_gap.plane_incidences(prepared)
    swapped = static_gap.prepare_gap_static(
        [plane.mesh for plane in prepared.planes][::-1], incidences[::-1],
        *case.box, swapped_images, num_threads)
    scale = np.abs(static.charge[(0, 1)]).max()
    assert np.abs(swapped.charge[(0, 1)]
                  - static.charge[(0, 1)].T).max() <= 1e-12*scale
    assert np.abs(swapped.vector
                  - static.vector.T).max() <= 1e-12*np.abs(static.vector).max()
    assert relative_error(swapped.charge[(0, 0)], static.charge[(1, 1)]) < 1e-12


def test_complex_permittivity_gives_complex_weights(num_threads):
    """Lossy layers: the image weights are complex and the kernels are
    the same linear combination of the real ones."""
    case = TinyFlipChip(eps_below=11.45-0.3j, eps_above=9.0-0.1j)
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads, static_model='half_space')
    images = gap_static.gap_image_series(*case.eps, case.gap, tolerance=1e-9)
    static = static_gap.prepare_gap_static(
        [plane.mesh for plane in prepared.planes],
        static_gap.plane_incidences(prepared), *case.box, images,
        num_threads)
    for pair in ((0, 1), (0, 0), (1, 1)):
        reference = modal_charge(prepared, images, pair)
        assert np.abs(reference.imag).max() > 1e-4*np.abs(reference).max()
        assert relative_error(static.charge[pair], reference) < 1e-5
        assert relative_error(static.charge[pair].imag,
                              reference.imag) < 1e-5


def test_radial_tables_reproduce_the_screened_sums(num_threads):
    offsets = np.array([4.0, 12.0, 20.0, 28.0])*UM
    weights = np.array([1.0, 0.7, 0.49, 0.343])
    eta = 4/(50*UM)
    step, direct, image = static_gap.radial_tables(
        offsets, weights, eta, direct_extent=90*UM, image_extent=200*UM)
    rho = np.concatenate([[0.0], np.geomspace(1e-9, 89e-6, 400)])
    xy_t = np.column_stack([rho+1*UM, np.full(rho.size, 2*UM)])
    xy_s = np.array([[1*UM, 2*UM]])
    none = np.zeros(0)
    K = kernels.evaluate_offset_lattice_block(
        xy_t, xy_s, 1.0, 1.0, none, none, none, none, step, direct, image,
        num_threads)[0][:, 0]
    expected = -screened_sum(rho, offsets, weights, eta, 'erf')
    np.testing.assert_allclose(K, expected, rtol=1e-10, atol=0)
    K = kernels.evaluate_offset_lattice_block(
        xy_t, xy_s, 1.0, 1.0, none, none, none, none, step, image, direct,
        num_threads)[0][:, 0]
    expected = screened_sum(rho, offsets, weights, eta, 'erfc')
    # Referred to the largest value: the relative error grows in the
    # Gaussian tail, where the function is negligible.
    np.testing.assert_allclose(K, expected, rtol=0,
                               atol=3e-10*np.abs(expected).max())


# --- accurate direct kernels of one plane -----------------------------------

def test_adaptive_direct_kernels_of_a_plane(num_threads):
    case = TinyFlipChip()
    mesh = case.meshes()[1]
    upstream = ie.prepare_static_direct(mesh, num_threads)
    accurate = static_gap.prepare_static_direct_adaptive(mesh, num_threads)
    for name in ('S', 'L'):
        new, old = getattr(accurate, name), getattr(upstream, name)
        assert new.shape == old.shape
        assert np.abs(new-new.T).max() <= 1e-12*np.abs(new).max()
        # Same operator. The 7-point outer rule of the upstream kernels
        # errs by a fraction of a percent on the near pairs of faces,
        # about 1% on the diagonal of the RWG kernels.
        assert 1e-4 < relative_error(new, old) < 3e-2
    # Potential of a face on itself against the closed form.
    triangles = mesh.P[mesh.FP-1][:, :, :2]
    P = static_gap.face_potential(mesh, mesh, [0.0], [1.0], num_threads)
    for face in (0, 7, 31):
        reference = (line_integral_m00(triangles[face], triangles[face], 0.0)
                     / (4*np.pi*EPS0*mesh.face_areas[face]**2))
        assert abs(P[face, face]-reference) < 3e-6*reference
