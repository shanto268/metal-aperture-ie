"""T1: the multi-plane metal solver reduces to the upstream single-plane
solver.

One metal plane, or two planes of which one carries no metal, must give
the upstream results on the reduced benchmarks B1 and B2 to 1e-10
relative (input impedance and port admittance matrix).
"""

import numpy as np
import pytest

import metal_aperture_ie.core as ie

import benchmarks

TOLERANCE = 1e-10


def _split(layers, z):
    """The layers with the one containing z split at z."""
    out = []
    for z_bot, z_top, eps_r in layers:
        if z_bot < z < z_top:
            out += [(z_bot, z, eps_r), (z, z_top, eps_r)]
        else:
            out.append((z_bot, z_top, eps_r))
    return out


def _solve(case, z_planes, meshes, num_threads):
    layers = case.layers
    for z in z_planes:
        layers = _split(layers, z)
    stack = ie.PlaneStack(dim_x=case.box[0], dim_y=case.box[1],
                          dim_z=case.box[2], z_planes=z_planes,
                          layers=[ie.Layer(*layer) for layer in layers])
    branches = case.branches()
    prepared = ie.prepare_metal_planes(
        meshes, stack, branches,
        maximum_terminal_distance=case.maximum_terminal_distance,
        m_max=benchmarks.MODAL_CUTOFF, n_max=benchmarks.MODAL_CUTOFF,
        num_threads=num_threads)
    ports = [b.name for b in branches]
    return [ie.solve_metal_planes(prepared, frequency, port_branches=ports)
            for frequency in benchmarks.FREQUENCIES]


def _assert_same(solutions, upstream):
    for solution, expected in zip(solutions, upstream):
        np.testing.assert_allclose(solution.input_impedance,
                                   expected.input_impedance,
                                   rtol=TOLERANCE, atol=0)
        difference = np.linalg.norm(solution.port_admittance
                                    - expected.port_admittance)
        assert difference <= TOLERANCE*np.linalg.norm(
            expected.port_admittance)
        np.testing.assert_allclose(solution.branch_current,
                                   expected.branch_current,
                                   rtol=1e-8, atol=1e-12*np.abs(
                                       expected.branch_current).max())


def test_one_plane_reproduces_upstream(case, upstream_metal, num_threads):
    solutions = _solve(case, (case.z_metal,), [case.metal_mesh()],
                       num_threads)
    _assert_same(solutions, upstream_metal)


@pytest.mark.parametrize('offset', [10e-6, -20e-6])
def test_empty_second_plane_reproduces_upstream(case, upstream_metal,
                                                num_threads, offset):
    """A second plane without metal, above (offset > 0) or below the
    metal plane, changes nothing."""
    z_other = case.z_metal+offset
    if offset > 0:
        z_planes, meshes = (case.z_metal, z_other), [case.metal_mesh(), None]
    else:
        z_planes, meshes = (z_other, case.z_metal), [None, case.metal_mesh()]
    solutions = _solve(case, z_planes, meshes, num_threads)
    _assert_same(solutions, upstream_metal)
