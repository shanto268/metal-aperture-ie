"""T3: symmetry and reciprocity of the two-plane metal system.

* The Galerkin matrix of a reciprocal stack is complex symmetric: checked
  on the raw assembly, where every block (p, q) is computed on its own
  (no mirroring, no final symmetrization).
* Mirroring a mirror-symmetric stack in z permutes the plane blocks and
  leaves every port quantity unchanged.
* The port admittance matrix is symmetric.
"""

import numpy as np
import pytest

import metal_aperture_ie.core as ie

from flipchip_cases import MiniFlipChip

FREQUENCY = 5e9
CUTOFF = 12


def _prepare(model, num_threads, **options):
    return ie.prepare_metal_planes(model.meshes(), model.stack,
                                   model.branches(), m_max=CUTOFF,
                                   n_max=CUTOFF, num_threads=num_threads,
                                   **options)


@pytest.fixture(scope='module')
def prepared(num_threads):
    return _prepare(MiniFlipChip(), num_threads)


def test_raw_system_is_symmetric(prepared):
    Z, _ = ie.assemble_metal_planes_system(prepared, FREQUENCY,
                                           symmetrize=False)
    assert np.linalg.norm(Z-Z.T) <= 1e-12*np.linalg.norm(Z)


def test_symmetrized_system_equals_raw_system(prepared):
    raw, rhs_raw = ie.assemble_metal_planes_system(prepared, FREQUENCY,
                                                   symmetrize=False)
    Z, rhs = ie.assemble_metal_planes_system(prepared, FREQUENCY)
    assert np.array_equal(Z, Z.T)
    assert np.linalg.norm(Z-raw) <= 1e-12*np.linalg.norm(raw)
    assert np.array_equal(rhs, rhs_raw)


def test_cross_plane_blocks_couple_the_planes(prepared):
    """The off-diagonal plane blocks are not negligible: the facing pads
    interact across the gap."""
    Z, _ = ie.assemble_metal_planes_system(prepared, FREQUENCY)
    first, second = prepared.plane_slices
    cross = np.linalg.norm(Z[first, second])
    assert cross > 1e-3*np.linalg.norm(Z[first, first])


def test_mirrored_stack_permutes_the_plane_blocks(prepared, num_threads):
    mirrored = _prepare(MiniFlipChip(swapped=True), num_threads)
    Z, _ = ie.assemble_metal_planes_system(prepared, FREQUENCY)
    Zm, _ = ie.assemble_metal_planes_system(mirrored, FREQUENCY)
    N = prepared.num_bases
    low, high = prepared.plane_slices
    low_m, high_m = mirrored.plane_slices
    # Unknown order of the mirrored problem: [upper pads, lower pads].
    assert (high_m.stop-high_m.start, low_m.stop-low_m.start) == (
        low.stop-low.start, high.stop-high.start)
    scale = np.linalg.norm(Z[:N, :N])
    for (a, b), (c, d) in (((low, low), (high_m, high_m)),
                           ((high, high), (low_m, low_m)),
                           ((low, high), (high_m, low_m)),
                           ((high, low), (low_m, high_m))):
        assert np.linalg.norm(Z[a, b]-Zm[c, d]) <= 1e-10*scale
    # Branch rows and columns: same branches, permuted RWG rows.
    permutation = np.concatenate([np.arange(high_m.start, high_m.stop),
                                  np.arange(low_m.start, low_m.stop),
                                  np.arange(N, Z.shape[0])])
    assert np.linalg.norm(Z-Zm[np.ix_(permutation, permutation)]) <= (
        1e-10*np.linalg.norm(Z))


def test_mirrored_stack_keeps_the_port_response(prepared, num_threads):
    mirrored = _prepare(MiniFlipChip(swapped=True), num_threads)
    ports = ['feed', 'top']
    a = ie.solve_metal_planes(prepared, FREQUENCY, port_branches=ports)
    b = ie.solve_metal_planes(mirrored, FREQUENCY, port_branches=ports)
    np.testing.assert_allclose(b.input_impedance, a.input_impedance,
                               rtol=1e-9)
    np.testing.assert_allclose(b.port_admittance, a.port_admittance,
                               rtol=1e-9, atol=1e-12*np.abs(
                                   a.port_admittance).max())


def test_port_admittance_is_reciprocal(prepared):
    solution = ie.solve_metal_planes(prepared, FREQUENCY,
                                     port_branches=['feed', 'top'])
    Y = solution.port_admittance
    assert abs(Y[0, 1]-Y[1, 0]) <= 1e-9*np.abs(Y).max()
    # The two planes are coupled: a nonzero transfer admittance.
    assert abs(Y[0, 1]) > 1e-6*np.abs(Y).max()
    assert solution.relative_residual < 1e-9
