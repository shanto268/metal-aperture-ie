"""T5: capacitance of two plates facing each other across the gap.

A plate on the lower chip and a plate on the upper chip overlap over
20 um x 30 um. Each is driven against a grounded pad of its own plane,
and the low-frequency port admittance gives the Maxwell capacitance
matrix of the two plates (entries BB, BC, CC).

Reference: finite elements of the same box
(tests/data/make_overlap_reference.py), extrapolated in the two mesh
parameters. The two methods bound the capacitance from the two sides:
finite elements minimize the energy over the potentials (from above),
the Galerkin moment method with exact static integrals over the charges
(from below). Both converge at first order in the cell at the edges of
the plates.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import epsilon_0 as EPS0

import metal_aperture_ie.core as ie

from flipchip_cases import UM, OverlapCapacitor
from reference_fem import capacitance_matrix, covered_cpw_capacitance

logging.getLogger('skfem').setLevel(logging.ERROR)

REFERENCE = json.loads((Path(__file__).parent/'data'
                        / 'overlap_capacitor_fem.json').read_text())
FREQUENCY = 1e8
CUTOFF = 20
STEPS = (5*UM, 2.5*UM)


def entries(C):
    """(BB, BC, CC) [fF]."""
    return np.array([C[0, 0], C[0, 1], C[1, 1]])*1e15


def port_capacitance(gap, step, num_threads, frequency=FREQUENCY,
                     **options):
    case = OverlapCapacitor(gap=gap, step=step)
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=CUTOFF,
        n_max=CUTOFF, num_threads=num_threads, **options)
    Y = ie.solve_metal_planes(prepared, frequency,
                              port_branches=list(case.ports),
                              reconstruct_current=False).port_admittance
    return Y/(2j*np.pi*frequency)


def test_reference_solver_on_plates_across_layers():
    """Two plates over the whole cross-section, open side walls: the
    potential is linear in each layer and the elements are exact."""
    box = (30*UM, 20*UM, 50*UM)
    layers = [(0, 20*UM, 11.45), (20*UM, 30*UM, 1.0), (30*UM, 50*UM, 4.0)]
    plates = [[(0, box[0], 0, box[1], 20*UM)], [(0, box[0], 0, box[1], 30*UM)]]
    C, _ = capacitance_matrix(box, layers, plates, far_size=10*UM,
                              edge_size=10*UM, side_walls='open')
    below, across, above = (EPS0*box[0]*box[1]*eps/(top-bot)
                            for bot, top, eps in layers)
    assert np.allclose(C, [[below+across, -across], [-across, across+above]],
                       rtol=1e-12, atol=0)


def test_reference_solver_on_edges_against_conformal_mapping():
    """A covered coplanar line extruded along x between open walls: strip
    edges at a silicon-vacuum interface, exact capacitance by conformal
    mapping. The elements approach it from above, 0.5% and 0.3% here."""
    length, width, height = 8*UM, 96*UM, 10*UM
    strip, slot, eps = 12*UM, 6*UM, (11.45, 1.0)
    low, high = 0.5*(width-strip), 0.5*(width+strip)
    centre = [[(0, length, low, high, height)]]
    grounds = [[(0, length, 0, low-slot, height)],
               [(0, length, high+slot, width, height)]]
    layers = [(0, height, eps[0]), (height, 2*height, eps[1])]
    exact = length*covered_cpw_capacitance(strip, slot, (height, height), eps)
    errors = [capacitance_matrix(
        (length, width, 2*height), layers, centre, grounds, far_size=far,
        edge_size=edge, zone=4*UM, side_walls='open')[0][0, 0]/exact-1
        for far, edge in ((4*UM, 0.5*UM), (2.83*UM, 0.25*UM))]
    assert 0 < errors[1] < 0.7*errors[0] < 0.7*6e-3


def test_stored_reference_comes_from_this_solver_and_from_above():
    """The coarsest mesh of the stored family, recomputed: same value,
    above the extrapolated one. The stored family decreases with the
    mesh size at the edges."""
    stored = REFERENCE['gaps']['10']
    case = OverlapCapacitor(gap=10*UM)
    plates, grounded = case.conductors()
    C, info = capacitance_matrix(case.box+(case.stack.dim_z,), case.layers,
                                 plates, grounded, far_size=5*UM,
                                 edge_size=0.01*UM)
    assert info['dofs'] == stored['coarse_dofs']
    assert np.allclose(entries(C), stored['coarse'], rtol=1e-7, atol=0)
    value, uncertainty = (np.array(stored[key])
                          for key in ('value', 'uncertainty'))
    assert np.all(np.abs(stored['coarse']) > np.abs(value)+10*uncertainty)
    for gap in REFERENCE['gaps'].values():
        for family in gap['raw'].values():
            sizes = sorted(family, key=float, reverse=True)
            steps = np.diff([np.abs(family[size]) for size in sizes], axis=0)
            assert np.all(steps < 0)
        assert np.all(np.array(gap['uncertainty'])
                      < 3e-4*np.abs(gap['value']))


@pytest.fixture(scope='module', params=[10, 2])
def capacitor(request, num_threads):
    gap = request.param
    return (np.array(REFERENCE['gaps'][f'{gap}']['value']),
            [entries(port_capacitance(gap*UM, step, num_threads).real)
             for step in STEPS])


def test_metal_ie_approaches_the_capacitance_from_below(capacitor):
    """Cells of 5 and 2.5 um (plates of 30 um x 40 um, gaps of 10 and
    2 um). Measured against the finite elements: -3.8% and -1.9% for the
    plates to ground, -4.1% and -2.3% between the plates."""
    reference, (coarse, fine) = capacitor
    assert np.all(np.abs(coarse) < np.abs(fine))
    assert np.all(np.abs(fine) < np.abs(reference))
    assert np.all(np.abs(coarse/reference-1) < 0.045)
    assert np.all(np.abs(fine/reference-1) < 0.025)
    assert np.all(np.abs(fine/reference-1) < 0.6*np.abs(coarse/reference-1))


def test_extrapolated_metal_ie_agrees_with_the_finite_elements(capacitor):
    """First order in the cell: 2 C(h/2) - C(h), still from below.
    Measured at the gap of 10 um: -0.10% and -0.08% for the plates to
    ground, -0.32% between the plates. At 2 um: -0.21%, -0.22% and
    -0.48%. (With cells of 1.25 um and a second step the three entries
    agree with the finite elements within 0.02%.)"""
    reference, (coarse, fine) = capacitor
    error = (2*fine-coarse)/reference-1
    assert np.all(error < 0) and np.all(error > -6e-3)
    assert abs(error[0]) < 3e-3 and abs(error[2]) < 3e-3
    assert np.all(np.abs(error) < 0.25*np.abs(fine/reference-1))


def test_capacitance_is_real_symmetric_and_independent_of_frequency(
        num_threads):
    C = port_capacitance(2*UM, STEPS[0], num_threads)
    scale = np.abs(C).max()
    assert np.abs(C.imag).max() < 1e-12*scale
    assert abs(C[0, 1]-C[1, 0]) < 1e-12*scale
    lower = port_capacitance(2*UM, STEPS[0], num_threads, frequency=2e7)
    assert np.abs(C-lower).max() < 1e-6*scale


def test_outer_rule_of_the_single_plane_kernels_biases_the_capacitance(
        num_threads):
    """near_field 'upstream' keeps the 7-point outer rule on the direct
    kernels and on the wall images: the capacitances come out smaller,
    by 4e-4 at 5 um cells and a gap of 2 um (2e-4 at 2.5 um cells)."""
    adaptive = entries(port_capacitance(2*UM, STEPS[0], num_threads).real)
    upstream = entries(port_capacitance(2*UM, STEPS[0], num_threads,
                                        near_field='upstream').real)
    bias = adaptive/upstream-1
    assert np.all(bias > 1e-4) and np.all(bias < 1e-3)
