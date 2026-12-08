"""T2: TE/TM transfer impedances between metal planes of a layered stack.

Oracles: an independent arbitrary-precision ABCD cascade
(tests/reference_tl.py), the upstream single-plane modal impedance (the
parallel of the two shorted stacks, eq. (13) of the paper), reciprocity
and the limit of a vanishing gap.
"""

import numpy as np
import pytest

import metal_aperture_ie.core as ie
from metal_aperture_ie.core import cavity, planes

import reference_tl

FREQUENCY = 5e9
SILICON = 11.45
LOSSY = 11.45*(1-2e-3j)

# (dim_x, dim_y, layers, z_planes)
STACKS = {
    'flipchip': (2e-3, 1.5e-3,
                 ((0.0, 500e-6, SILICON), (500e-6, 505e-6, 1.0),
                  (505e-6, 1005e-6, SILICON)),
                 (500e-6, 505e-6)),
    'flipchip_backed': (5e-3, 5e-3,
                        ((0.0, 100e-6, 1.0), (100e-6, 600e-6, LOSSY),
                         (600e-6, 608e-6, 1.0), (608e-6, 958e-6, SILICON),
                         (958e-6, 1958e-6, 1.0)),
                        (600e-6, 608e-6)),
    'layered_gap': (1e-3, 1e-3,
                    ((0.0, 300e-6, SILICON), (300e-6, 302e-6, 3.9),
                     (302e-6, 310e-6, 1.0), (310e-6, 311e-6, 3.9-0.02j),
                     (311e-6, 700e-6, 9.8)),
                    (300e-6, 311e-6)),
    'three_planes': (1e-3, 2e-3,
                     ((0.0, 200e-6, SILICON), (200e-6, 210e-6, 1.0),
                      (210e-6, 400e-6, SILICON), (400e-6, 430e-6, 2.1),
                      (430e-6, 900e-6, 1.0)),
                     (200e-6, 210e-6, 400e-6)),
}


def make_stack(name):
    dim_x, dim_y, layers, z_planes = STACKS[name]
    return ie.PlaneStack(dim_x=dim_x, dim_y=dim_y, dim_z=layers[-1][1],
                         z_planes=z_planes,
                         layers=[ie.Layer(*layer) for layer in layers])


def modal(stack, cutoff):
    modes = ie.enumerate_cavity_modes(stack.dim_x, stack.dim_y, cutoff,
                                      cutoff)
    return planes.prepare_plane_modal(stack, modes)


@pytest.mark.parametrize('name', sorted(STACKS))
def test_transfer_impedance_matches_abcd_reference(name):
    stack = make_stack(name)
    prepared = modal(stack, 40)
    Z_TE, Z_TM = planes.plane_impedance(prepared, FREQUENCY)
    num_planes = len(stack.z_planes)
    kappa = prepared.modes.kappa
    assert Z_TE.shape == Z_TM.shape == (num_planes, num_planes, kappa.size)
    # Lowest modes, a few in the middle and the highest (kappa d up to
    # hundreds across the thick layers).
    order = np.argsort(kappa)
    sample = np.unique(np.concatenate([order[:6], order[::97], order[-6:]]))
    layers = STACKS[name][2]
    worst = 0.0
    for low in range(num_planes):
        for high in range(low, num_planes):
            for mode in sample:
                for Z, polarization in ((Z_TE, 'TE'), (Z_TM, 'TM')):
                    Z_ll, Z_hl, Z_hh = reference_tl.transfer_impedance(
                        layers, stack.z_planes[low], stack.z_planes[high],
                        FREQUENCY, kappa[mode], polarization)
                    for value, expected in ((Z[low, low, mode], Z_ll),
                                            (Z[high, low, mode], Z_hl),
                                            (Z[low, high, mode], Z_hl),
                                            (Z[high, high, mode], Z_hh)):
                        if abs(expected) < 1e-290:
                            assert abs(value) < 1e-280
                            continue
                        worst = max(worst, abs(value-expected)/abs(expected))
    assert worst < 1e-11


@pytest.mark.parametrize('name', sorted(STACKS))
def test_self_term_is_the_single_plane_modal_impedance(name):
    """Z_pp is the parallel of the two shorted stacks seen from plane p:
    cavity.modal_impedance with z_metal = z_p."""
    stack = make_stack(name)
    prepared = modal(stack, 25)
    Z_TE, Z_TM = planes.plane_impedance(prepared, FREQUENCY)
    for p in range(stack.num_planes):
        single = cavity.prepare_modal_background(stack.single_plane(p),
                                                 prepared.modes)
        expected_TE, expected_TM = cavity.modal_impedance(single, FREQUENCY)
        np.testing.assert_allclose(Z_TE[p, p], expected_TE, rtol=1e-11,
                                   atol=0)
        np.testing.assert_allclose(Z_TM[p, p], expected_TM, rtol=1e-11,
                                   atol=0)


@pytest.mark.parametrize('name', sorted(STACKS))
def test_transfer_impedance_is_reciprocal(name):
    prepared = modal(make_stack(name), 25)
    for Z in planes.plane_impedance(prepared, FREQUENCY):
        np.testing.assert_allclose(Z, np.swapaxes(Z, 0, 1), rtol=1e-13,
                                   atol=0)


def test_vanishing_gap_recovers_the_self_term():
    """Two planes a distance d apart in one medium: for d -> 0 every
    entry tends to the single-plane impedance of the merged plane, with a
    difference of first order in kappa d."""
    dim = 1e-3
    z0 = 500e-6
    modes = ie.enumerate_cavity_modes(dim, dim, 12, 12)
    merged = ie.LayeredBackground(
        dim_x=dim, dim_y=dim, dim_z=1e-3, z_metal=z0,
        layers=[ie.Layer(0.0, z0, SILICON), ie.Layer(z0, 1e-3, 1.0)])
    expected = cavity.modal_impedance(
        cavity.prepare_modal_background(merged, modes), FREQUENCY)
    errors = []
    for gap in (1e-7, 1e-8, 1e-9):
        stack = ie.PlaneStack(
            dim_x=dim, dim_y=dim, dim_z=1e-3, z_planes=(z0, z0+gap),
            layers=[ie.Layer(0.0, z0, SILICON), ie.Layer(z0, z0+gap, 1.0),
                    ie.Layer(z0+gap, 1e-3, 1.0)])
        Z = planes.plane_impedance(planes.prepare_plane_modal(stack, modes),
                                   FREQUENCY)
        errors.append(max(
            np.max(np.abs(Z[k][p, q]-expected[k])/np.abs(expected[k]))
            for k in range(2) for p in range(2) for q in range(2)))
    # First order in kappa d (times the permittivity contrast).
    assert errors[-1] < 20*modes.kappa.max()*1e-9
    assert errors[1] < 0.2*errors[0] and errors[2] < 0.2*errors[1]


def test_single_plane_stack_equals_layered_background():
    stack = make_stack('flipchip')
    single = stack.single_plane(1)
    assert isinstance(single, ie.LayeredBackground)
    assert single.z_metal == stack.z_planes[1]
    assert single.layers == stack.layers


@pytest.mark.parametrize('z_planes', [(), (250e-6,), (505e-6, 500e-6),
                                      (500e-6, 500e-6)])
def test_plane_stack_validation(z_planes):
    _, _, layers, _ = STACKS['flipchip']
    with pytest.raises(ValueError):
        ie.PlaneStack(dim_x=1e-3, dim_y=1e-3, dim_z=layers[-1][1],
                      z_planes=z_planes,
                      layers=[ie.Layer(*layer) for layer in layers])
