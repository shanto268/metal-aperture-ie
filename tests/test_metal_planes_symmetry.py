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

import reference_modal
from flipchip_cases import MiniFlipChip

FREQUENCY = 5e9
CUTOFF = 12


def _prepare(model, num_threads, **options):
    return ie.prepare_metal_planes(model.meshes(), model.stack,
                                   model.branches(), m_max=CUTOFF,
                                   n_max=CUTOFF, num_threads=num_threads,
                                   **options)


@pytest.fixture(scope='module', params=['half_space', 'layered'])
def prepared(request, num_threads):
    return _prepare(MiniFlipChip(), num_threads, static_model=request.param)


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


def test_cross_plane_entries_match_slow_reference(num_threads):
    """Entries of the cross-plane block against a direct evaluation of
    the modal series (tensor Gauss projections, arbitrary-precision ABCD
    transfer impedances). Half-space model: its cross blocks are the
    plain modal series."""
    model = MiniFlipChip()
    prepared = _prepare(model, num_threads, static_model='half_space')
    Z, _ = ie.assemble_metal_planes_system(prepared, FREQUENCY)
    low, high = prepared.plane_slices
    block = Z[low, high]
    layers = [(layer.z_bot, layer.z_top, layer.eps_r)
              for layer in model.stack.layers]
    mesh_low, mesh_high = prepared.meshes
    # Facing, neighbouring and distant RWG pairs.
    rng = np.random.default_rng(7)
    strongest = np.unravel_index(np.argsort(np.abs(block), axis=None)[-3:],
                                 block.shape)
    pairs = list(zip(*strongest))+[
        (int(rng.integers(block.shape[0])), int(rng.integers(block.shape[1])))
        for _ in range(5)]
    scale = np.abs(block).max()
    for i, j in pairs:
        expected = reference_modal.modal_entry(
            layers, model.stack.dim_x, model.stack.dim_y, CUTOFF, FREQUENCY,
            mesh_low, i, model.z_planes[0], mesh_high, j, model.z_planes[1])
        assert abs(block[i, j]-expected) <= 1e-9*scale


def test_mirrored_stack_permutes_the_plane_blocks(prepared, num_threads):
    mirrored = _prepare(MiniFlipChip(swapped=True), num_threads,
                        static_model=prepared.static_model)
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
    mirrored = _prepare(MiniFlipChip(swapped=True), num_threads,
                        static_model=prepared.static_model)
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
