"""Static kernels of the apertures of two planes across a gap (magnetic
parity of the wall images, z images of the gap between two metal planes)
against brute-force modal sums of the same kernels, which converge
exponentially with the z offset."""

import numpy as np
import pytest

from metal_aperture_ie.core import (cavity, gap_static, projection,
                                    static_gap)

from aperture_cases import TinySlots
from flipchip_cases import UM

CUTOFF = (64, 54)       # kappa_max gap >= 33 for the 10 um gap
PAIRS = ((0, 0), (0, 1), (1, 1))


@pytest.fixture(scope='module')
def tiny(num_threads):
    case = TinySlots()
    meshes = case.aperture_meshes()
    modes = cavity.enumerate_cavity_modes(*case.box, *CUTOFF)
    rows = [projection.prepare_aperture_projection(mesh, modes,
                                                   num_threads).rows
            for mesh in meshes]
    images = gap_static.aperture_gap_images(case.gap, 0.25/UM,
                                            tolerance=1e-6)
    static = static_gap.prepare_aperture_gap_static(
        meshes, *case.box, images, num_threads)
    return case, meshes, modes, rows, images, static


def offsets_of(images, pair):
    return (images.cross_offsets if pair == (0, 1) else images.same_offsets)


def modal_kernels(modes, rows, pair, offsets, weight):
    """(charge, vector) in vacuum units, <div f, div f/R> and <f, f/R>
    summed over the offsets: 2 pi rows_p^T diag(w) rows_q with w = kappa
    exp(-kappa zeta) on the TE rows (charge) and exp(-kappa zeta)/kappa
    on every row (vector)."""
    p, q = pair
    kappa = np.concatenate([modes.kappa, modes.kappa[modes.is_tm]])
    spectrum = sum(weight*np.exp(-kappa*offset) for offset in offsets)
    te = slice(0, modes.num_modes)
    charge = 2*np.pi*(rows[p][te].T*(kappa*spectrum)[te]) @ rows[q][te]
    vector = 2*np.pi*(rows[p].T*(spectrum/kappa)) @ rows[q]
    return charge, vector


@pytest.fixture(scope='module')
def scales(tiny, num_threads):
    """Largest entries of the direct kernels of each plane."""
    _, meshes, _, _, _, _ = tiny
    out = []
    for mesh in meshes:
        direct = static_gap.prepare_static_direct_adaptive(mesh, num_threads)
        out.append((np.abs(direct.S).max()*4*np.pi*8.8541878128e-12,
                    np.abs(direct.L).max()/1e-7))
    return out


def test_image_series_has_same_plane_and_cross_terms(tiny):
    _, _, _, _, images, _ = tiny
    assert images.same_offsets.size >= 2 and images.cross_offsets.size >= 2


@pytest.mark.parametrize('pair', PAIRS)
def test_kernels_match_modal_sums(tiny, scales, pair):
    _, _, modes, rows, images, static = tiny
    charge, vector = modal_kernels(modes, rows, pair, offsets_of(images, pair),
                                   images.weight)
    p, q = pair
    for kind, value, reference in ((0, static.charge[pair], charge),
                                   (1, static.vector[pair], vector)):
        error = np.abs(value-reference).max()
        # Measured: up to 1.1e-7 of the direct kernels (cells of a sixth
        # of the box, apertures up to the walls), with any Ewald
        # tolerance, far factor or cutoff of the reference.
        assert error < 3e-7*np.sqrt(scales[p][kind]*scales[q][kind])
        assert error < 1e-5*np.abs(reference).max()


def test_modal_reference_is_converged(tiny):
    _, meshes, modes, rows, images, _ = tiny
    small = cavity.enumerate_cavity_modes(*TinySlots.box, 48, 40)
    keep = (modes.m <= 48) & (modes.n <= 40)
    select = np.concatenate([keep, keep[modes.is_tm]])
    for pair in PAIRS:
        offsets = offsets_of(images, pair)
        full = modal_kernels(modes, rows, pair, offsets, images.weight)
        part = modal_kernels(small, [r[select] for r in rows], pair, offsets,
                             images.weight)
        for a, b in zip(full, part):
            assert np.abs(a-b).max() < 1e-9*np.abs(a).max()


def test_kernels_are_independent_of_the_ewald_parameter(tiny, num_threads):
    case, meshes, _, _, images, static = tiny
    other = static_gap.prepare_aperture_gap_static(
        meshes, *case.box, images, num_threads,
        _alpha=1.7*static.ewald.alpha)
    for pair in PAIRS:
        for a, b in ((static.charge[pair], other.charge[pair]),
                     (static.vector[pair], other.vector[pair])):
            assert np.abs(a-b).max() < 1e-7*np.abs(a).max()


def test_same_plane_kernels_are_symmetric(tiny):
    _, _, _, _, _, static = tiny
    for pair in ((0, 0), (1, 1)):
        for value in (static.charge[pair], static.vector[pair]):
            assert np.array_equal(value, value.T)


def test_swapping_the_planes_transposes_the_cross_kernels(tiny, num_threads):
    case, meshes, _, _, images, static = tiny
    swapped = static_gap.prepare_aperture_gap_static(
        meshes[::-1], *case.box, images, num_threads)
    for a, b in ((static.charge[(0, 1)], swapped.charge[(0, 1)]),
                 (static.vector[(0, 1)], swapped.vector[(0, 1)])):
        assert np.abs(a-b.T).max() < 1e-12*np.abs(a).max()


def test_thick_gap_has_no_images(num_threads):
    case = TinySlots(gap=100*UM)
    images = gap_static.aperture_gap_images(case.gap, 0.25/UM)
    static = static_gap.prepare_aperture_gap_static(
        case.aperture_meshes(), *case.box, images, num_threads)
    for pair in PAIRS:
        assert not np.any(static.charge[pair])
        assert not np.any(static.vector[pair])


def test_magnetic_wall_images_with_the_adaptive_rule(tiny, num_threads):
    """prepare_static_images_adaptive with the magnetic parity: the
    kernels of a plane with its wall images (direct term excluded) agree
    with the single-plane ones to the accuracy of their 7-point rule on
    the nearest images, and exactly without near-wall corrections on
    both sides."""
    from metal_aperture_ie.core import static_images
    case, meshes, _, _, _, _ = tiny
    mesh = meshes[0]
    upstream = static_images.prepare_static_images(
        mesh, *case.box, 'magnetic', num_threads)
    adaptive = static_gap.prepare_static_images_adaptive(
        mesh, *case.box, num_threads, parity='magnetic')
    for a, b in ((upstream.I, adaptive.I), (upstream.V, adaptive.V)):
        difference = np.abs(a-b).max()/np.abs(b).max()
        assert 0 < difference < 2e-2
