"""T6 for the apertures: coplanar line on the lower chip under the ground
plane of the upper chip, from the fields in its slots.

The upper plane has no apertures and enters as the lid of the gap. C
and L per unit length from two lines of different length, as in the
metal test, against the same references. The bounds are the other way
round: the fields restricted to the mesh of the slots give the
capacitance from above and the inductance from below.
"""

import logging

import numpy as np
import pytest
from scipy.constants import epsilon_0 as EPS0
from scipy.constants import mu_0 as MU0

import metal_aperture_ie.core as ie

from aperture_cases import CoveredSlots
from flipchip_cases import UM
from reference_fem import covered_cpw_capacitance
from test_metal_planes_cpw import (FLIP_CHIP, FREQUENCY, LENGTHS, SYMMETRIC,
                                   WIDTH, end_to_end, relative,
                                   section_reference, summary)
from test_metal_planes_cpw import line_parameters as metal_line_parameters

logging.getLogger('skfem').setLevel(logging.ERROR)

CUTOFF = 20


def two_port(length, frequency, num_threads, cutoff=CUTOFF, **options):
    case = CoveredSlots(length, width=WIDTH, **options)
    prepared = ie.prepare_aperture_planes(
        case.aperture_meshes(), case.stack, case.branches(), m_max=cutoff,
        n_max=cutoff, num_threads=num_threads)
    return ie.solve_aperture_planes(
        prepared, frequency, port_branches=list(case.ports),
        diagnostic_level=0).port_admittance


def line_parameters(num_threads, lengths=LENGTHS, **options):
    values = [end_to_end(two_port(length, FREQUENCY, num_threads, **options),
                         FREQUENCY) for length in lengths]
    step = lengths[1]-lengths[0]
    return summary((values[1][0]-values[0][0])/step,
                   (values[1][1]-values[0][1])/step)


def test_symmetric_covered_line_matches_conformal_mapping(num_threads):
    """Ground planes at the same distance above and below, slots of two
    cells. Measured: C +4.5%, L -3.8%, Z0 -4.0%, eps_eff +0.5% (metal
    solver on the same grid: -3.5%, +4.2%, +3.9%, +0.6%)."""
    case = CoveredSlots(LENGTHS[0], width=WIDTH, **SYMMETRIC)
    C = covered_cpw_capacitance(case.strip, case.slot, (10*UM, 10*UM),
                                case.eps[:2])
    C_vacuum = covered_cpw_capacitance(case.strip, case.slot,
                                       (10*UM, 10*UM), (1.0, 1.0))
    exact = summary(C, MU0*EPS0/C_vacuum)
    error = relative(line_parameters(num_threads, **SYMMETRIC), exact)
    assert 0.03 < error['C'] < 0.06
    assert -0.05 < error['L'] < -0.025
    assert abs(error['eps_eff']) < 0.01


EDGE = 0.75*UM


@pytest.fixture(scope='module')
def flip_chip(num_threads):
    reference = section_reference(CoveredSlots(LENGTHS[0], width=WIDTH,
                                               **FLIP_CHIP))
    return reference, [line_parameters(num_threads, **options, **FLIP_CHIP)
                       for options in ({}, {'slot_edge': EDGE})]


def test_flip_chip_line_matches_the_cross_section(flip_chip):
    """Silicon chip under the line, vacuum gap of 10 um to the upper
    ground: uniform slots of two cells, then cells of 0.75 um at the
    edges of the slots. Measured: C +4.8% and +1.1%, L -3.8% and -1.0%,
    eps_eff +0.8% and +0.1% (first order in the cell at the edges: with
    1.5 and 0.375 um, C +2.2% and +0.6%)."""
    reference, lines = flip_chip
    uniform, graded = (relative(line, reference) for line in lines)
    assert 0.03 < uniform['C'] < 0.06
    assert -0.05 < uniform['L'] < -0.025
    assert abs(uniform['eps_eff']) < 0.01
    assert 0 < graded['C'] < 0.35*uniform['C']
    assert 0.35*uniform['L'] < graded['L'] < 0
    assert abs(graded['Z0']) < 0.35*abs(uniform['Z0'])
    assert abs(graded['eps_eff']) < 0.003


def test_metal_and_aperture_solvers_bracket_the_line(flip_chip,
                                                     num_threads):
    """On the uniform grid and with cells of 0.75 um at the edges (of
    the metal for one solver, of the slots for the other): C between the
    metal solver (below) and the apertures (above), L the other way
    round, and the geometric mean of the two within 0.5% of the
    reference (measured: C +0.3% and 0.0%, L +0.4% and +0.3%)."""
    reference, lines = flip_chip
    for options, above in zip(({}, {'edge': EDGE}), lines):
        below = metal_line_parameters(num_threads, **options, **FLIP_CHIP)
        assert below['C'] < reference['C'] < above['C']
        assert above['L'] < reference['L'] < below['L']
        assert above['Z0'] < reference['Z0'] < below['Z0']
        for key in ('C', 'L'):
            middle = np.sqrt(below[key]*above[key])
            assert abs(middle/reference[key]-1) < 6e-3


def test_line_is_independent_of_the_cutoff(num_threads):
    """The lid enters through its images: cutoffs 20 and 40 at 100 MHz.
    Measured: 3e-10."""
    values = [two_port(LENGTHS[0], FREQUENCY, num_threads, cutoff=cutoff,
                       **FLIP_CHIP) for cutoff in (20, 40)]
    assert np.abs(values[1]-values[0]).max() < 1e-7*np.abs(values[0]).max()
