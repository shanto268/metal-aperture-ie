"""T5 for the apertures: capacitance of two plates facing each other
across the gap, from the fields in the apertures of the two planes, and
the bracket with the metal solver.

At low frequency the magnetic currents are loops, M = z x grad(phi) with
phi the potential in the apertures, linear on each face and constant on
each conductor. Each layer has the exact field of that potential on its
boundary, so the Galerkin solution minimizes the electrostatic energy
over these potentials: the capacitance comes out from above. The metal
solver restricts the charges and gives it from below.

Reference: the finite elements of the metal test
(tests/data/overlap_capacitor_fem.json).
"""

import json
from pathlib import Path

import numpy as np
import pytest

import metal_aperture_ie.core as ie

from aperture_cases import OverlapSlots
from flipchip_cases import UM
from test_metal_planes_capacitor import entries, port_capacitance

REFERENCE = json.loads((Path(__file__).parent/'data'
                        / 'overlap_capacitor_fem.json').read_text())
FREQUENCY = 1e8
CUTOFF = 20
STEPS = (5*UM, 2.5*UM)


def aperture_capacitance(gap, step, num_threads, frequency=FREQUENCY,
                         **options):
    case = OverlapSlots(gap=gap, step=step)
    prepared = ie.prepare_aperture_planes(
        case.aperture_meshes(), case.stack, case.branches(), m_max=CUTOFF,
        n_max=CUTOFF, num_threads=num_threads, **options)
    Y = ie.solve_aperture_planes(prepared, frequency,
                                 port_branches=list(case.ports),
                                 diagnostic_level=0).port_admittance
    return Y/(2j*np.pi*frequency)


@pytest.fixture(scope='module', params=[10, 2])
def capacitor(request, num_threads):
    gap = request.param
    return (gap, np.array(REFERENCE['gaps'][f'{gap}']['value']),
            [aperture_capacitance(gap*UM, step, num_threads).real
             for step in STEPS])


def test_aperture_ie_approaches_the_capacitance_from_above(capacitor):
    """Cells of 5 and 2.5 um, gaps of 10 and 2 um. Measured against the
    finite elements: +6.7% and +3.1% (gap of 10 um), +7.3% and +3.3%
    (2 um) for the lower plate to ground, +8.1% and +3.7%, +9.2% and
    +4.1% between the plates. About twice the error of the metal solver
    on the same cells."""
    _, reference, matrices = capacitor
    coarse, fine = (entries(C) for C in matrices)
    assert np.all(np.abs(coarse) > np.abs(fine))
    assert np.all(np.abs(fine) > np.abs(reference))
    assert np.all(np.abs(coarse/reference-1) < 0.10)
    assert np.all(np.abs(fine/reference-1) < 0.6*np.abs(coarse/reference-1))


def test_extrapolated_aperture_ie_agrees_with_the_finite_elements(capacitor):
    """First order in the cell: 2 C(h/2) - C(h). Measured: -0.6%, -0.7%
    and +0.1% at the gap of 10 um, -0.8%, -1.1% and -0.2% at 2 um (the
    error falls a little faster than the cell)."""
    _, reference, matrices = capacitor
    coarse, fine = (entries(C) for C in matrices)
    error = (2*fine-coarse)/reference-1
    assert np.all(np.abs(error) < 1.2e-2)
    assert np.all(np.abs(error) < 0.35*np.abs(fine/reference-1))


def test_metal_and_aperture_solvers_bracket_the_capacitance(capacitor,
                                                            num_threads):
    """On the same cells the two solvers enclose the finite elements,
    entry by entry and as quadratic forms (the differences of the
    Maxwell matrices are positive definite). The middle of the bracket
    is closer to the reference than its half width (measured at 2.5 um
    cells: +0.6% to +0.9% against a half width of 2.5% to 3.2%)."""
    gap, reference, matrices = capacitor
    C_ref = np.array([[reference[0], reference[1]],
                      [reference[1], reference[2]]])
    for step, above in zip(STEPS, matrices):
        below = port_capacitance(gap*UM, step, num_threads).real
        assert np.all(np.abs(entries(below)) < np.abs(reference))
        assert np.all(np.abs(reference) < np.abs(entries(above)))
        assert np.all(np.linalg.eigvalsh(above*1e15-C_ref) > 0)
        assert np.all(np.linalg.eigvalsh(C_ref-below*1e15) > 0)
        middle = 0.5*(entries(above)+entries(below))
        width = 0.5*np.abs(entries(above)-entries(below))
        assert np.all(np.abs(middle-reference) < width)


def test_capacitance_is_real_symmetric_and_independent_of_frequency(
        num_threads):
    """100 against 50 MHz: 1.6e-7, the term in f^2 of the box. (At
    20 MHz the roundoff of the charge term, larger than the term of the
    loops by 1/(k h)^2, shows at 1e-6: the low-frequency limit of the
    formulation.)"""
    C = aperture_capacitance(2*UM, STEPS[0], num_threads)
    scale = np.abs(C).max()
    assert np.abs(C.imag).max() < 1e-12*scale
    assert abs(C[0, 1]-C[1, 0]) < 1e-7*scale
    lower = aperture_capacitance(2*UM, STEPS[0], num_threads, frequency=5e7)
    assert np.abs(C-lower).max() < 1e-6*scale


def test_capacitance_is_independent_of_the_cutoff(num_threads):
    """The images of the two planes carry the gap: cutoffs 20 and 40.
    Measured: 1e-7."""
    case = OverlapSlots(gap=2*UM, step=STEPS[0])
    values = []
    for cutoff in (20, 40):
        prepared = ie.prepare_aperture_planes(
            case.aperture_meshes(), case.stack, case.branches(),
            m_max=cutoff, n_max=cutoff, num_threads=num_threads)
        values.append(ie.solve_aperture_planes(
            prepared, FREQUENCY, port_branches=list(case.ports),
            diagnostic_level=0).port_admittance)
    assert np.abs(values[1]-values[0]).max() < 1e-6*np.abs(values[0]).max()
