"""T6: coplanar line on the lower chip under the ground plane of the upper
chip.

The line runs from wall to wall. Capacitance and inductance per unit
length follow from the difference between two lines of different length
(the ends cancel), at 100 MHz: C from the line open at the far end, L
from the line shorted there. References: the cross-section by finite
elements (the same side walls), and conformal mapping, exact when the
two ground planes are at the same distance from the line.

The Galerkin solution bounds the two from one side: the capacitance
from below (charges restricted to the mesh), the inductance from above
(currents restricted to the mesh). The errors come from the edges of
the slots, are of first order in the cell at the edges, and nearly
cancel in the product L C, the effective permittivity.

The ends decay slowly in L: between 96 and 144 um the increment is
still 0.5% above its limit (144 to 192 um and beyond agree to 0.1%).
"""

import logging

import numpy as np
import pytest
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0
from scipy.constants import mu_0 as MU0

import metal_aperture_ie.core as ie

from flipchip_cases import UM, CoveredCPW
from reference_fem import covered_cpw_capacitance, line_capacitance

logging.getLogger('skfem').setLevel(logging.ERROR)

LENGTHS = (96*UM, 144*UM)
WIDTH = 80*UM
FREQUENCY = 1e8
CUTOFF = 20
SYMMETRIC = dict(gap=10*UM, chips=(10*UM, 30*UM))
FLIP_CHIP = dict(gap=10*UM)

_prepared = {}


def prepared_line(length, num_threads, **options):
    key = (length, tuple(sorted(options.items())))
    if key not in _prepared:
        case = CoveredCPW(length, width=WIDTH, **options)
        _prepared[key] = ie.prepare_metal_planes(
            case.meshes(), case.stack, case.branches(), m_max=CUTOFF,
            n_max=CUTOFF, num_threads=num_threads)
    return _prepared[key]


def two_port(length, frequency, num_threads, **options):
    return ie.solve_metal_planes(
        prepared_line(length, num_threads, **options), frequency,
        port_branches=list(CoveredCPW.ports),
        reconstruct_current=False).port_admittance


def end_to_end(Y, frequency):
    """(C, L) between the ends of the strip: far end open, far end
    shorted."""
    omega = 2*np.pi*frequency
    return ((Y[0, 0]-Y[0, 1]*Y[1, 0]/Y[1, 1]).imag/omega,
            (1/Y[0, 0]).imag/omega)


def summary(C, L):
    return dict(C=C, L=L, eps_eff=C0**2*L*C, Z0=np.sqrt(L/C))


def line_parameters(num_threads, lengths=LENGTHS, **options):
    values = [end_to_end(two_port(length, FREQUENCY, num_threads, **options),
                         FREQUENCY) for length in lengths]
    step = lengths[1]-lengths[0]
    return summary((values[1][0]-values[0][0])/step,
                   (values[1][1]-values[0][1])/step)


def section_reference(case, far_size=1.25*UM, zone=12*UM):
    """Per unit length from the cross-section: C with the layers, L from
    the capacitance of the same conductors in vacuum."""
    width, layers, strip, grounds = case.section()
    C = line_capacitance(width, layers, strip, grounds, far_size=far_size,
                         zone=zone)[0][0, 0]
    vacuum = [(z_bot, z_top, 1.0) for z_bot, z_top, _ in layers]
    C_vacuum = line_capacitance(width, vacuum, strip, grounds,
                                far_size=far_size, zone=zone)[0][0, 0]
    return summary(C, MU0*EPS0/C_vacuum)


def relative(value, reference):
    return {key: value[key]/reference[key]-1 for key in reference}


def test_cross_section_reference_matches_conformal_mapping():
    """Ground planes at the same distance above and below: the slots are
    magnetic walls by symmetry and the mapping is exact, for any two
    permittivities. The finite elements approach it from above."""
    case = CoveredCPW(LENGTHS[0], **SYMMETRIC)
    width, layers, strip, grounds = case.section()
    exact = covered_cpw_capacitance(case.strip, case.slot, (10*UM, 10*UM),
                                    case.eps[:2])
    coarse = line_capacitance(width, layers, strip, grounds,
                              far_size=2.5*UM, zone=6*UM)[0][0, 0]
    fine = line_capacitance(width, layers, strip, grounds,
                            far_size=1.25*UM, zone=12*UM)[0][0, 0]
    assert 0 < fine/exact-1 < 1e-5
    assert fine < coarse < exact*(1+1e-3)


def test_symmetric_covered_line_matches_conformal_mapping(num_threads):
    """Lower layer as thick as the gap, strip of 4 cells. Side walls at
    22 um: they change the capacitance by less than 1e-3."""
    case = CoveredCPW(LENGTHS[0], width=WIDTH, **SYMMETRIC)
    C = covered_cpw_capacitance(case.strip, case.slot, (10*UM, 10*UM),
                                case.eps[:2])
    C_vacuum = covered_cpw_capacitance(case.strip, case.slot,
                                       (10*UM, 10*UM), (1.0, 1.0))
    exact = summary(C, MU0*EPS0/C_vacuum)
    walls = relative(section_reference(case), exact)
    assert abs(walls['C']) < 1e-3 and abs(walls['L']) < 1e-3
    error = relative(line_parameters(num_threads, **SYMMETRIC), exact)
    # Measured: C -3.5%, L +4.2%, Z0 +3.9%, eps_eff +0.6%.
    assert -0.045 < error['C'] < -0.02
    assert 0.02 < error['L'] < 0.055
    assert abs(error['Z0']) < 0.05
    assert abs(error['eps_eff']) < 0.01


@pytest.fixture(scope='module')
def flip_chip_reference():
    return section_reference(CoveredCPW(LENGTHS[0], width=WIDTH,
                                        **FLIP_CHIP))


def test_flip_chip_line_matches_the_cross_section(num_threads,
                                                  flip_chip_reference):
    """Silicon chip of 60 um under the line, vacuum gap of 10 um to the
    upper ground. Uniform strip of 4 cells, then cells of 1.5 um at the
    edges of the slots with the same number of unknowns: the errors
    halve. Measured: C -4.0% and -2.1%, L +4.8% and +2.7%, eps_eff +0.6%
    and +0.5% (+0.1% and 0.0% between 144 and 192 um)."""
    uniform = relative(line_parameters(num_threads, **FLIP_CHIP),
                       flip_chip_reference)
    graded = relative(line_parameters(num_threads, edge=1.5*UM, **FLIP_CHIP),
                      flip_chip_reference)
    assert -0.05 < uniform['C'] < -0.03
    assert 0.03 < uniform['L'] < 0.06
    assert abs(uniform['eps_eff']) < 0.01
    assert -0.03 < graded['C'] < 0
    assert 0 < graded['L'] < 0.035
    assert abs(graded['C']) < 0.6*abs(uniform['C'])
    assert abs(graded['L']) < 0.6*abs(uniform['L'])
    assert abs(graded['Z0']) < 0.6*abs(uniform['Z0'])
    assert abs(graded['eps_eff']) < 0.01


def test_propagation_constant_from_two_lines(num_threads):
    """At 20 GHz the transfer matrices of the two lines differ by the
    line between them: the eigenvalues of T2 T1^-1 are
    exp(+-j beta (l2 - l1)). The effective permittivity agrees with the
    low-frequency one of the same mesh."""
    frequency = 20e9
    transfer = []
    for length in LENGTHS:
        Y = two_port(length, frequency, num_threads, **FLIP_CHIP)
        # ABCD from Y, port 2 current into the network.
        transfer.append(np.array([[-Y[1, 1], -1.0],
                                  [-(Y[0, 0]*Y[1, 1]-Y[0, 1]*Y[1, 0]),
                                   -Y[0, 0]]])/Y[1, 0])
    values = np.linalg.eigvals(transfer[1] @ np.linalg.inv(transfer[0]))
    assert np.allclose(np.abs(values), 1.0, atol=1e-6)      # lossless
    beta = np.abs(np.angle(values)).mean()/(LENGTHS[1]-LENGTHS[0])
    eps_eff = (beta*C0/(2*np.pi*frequency))**2
    static = line_parameters(num_threads, **FLIP_CHIP)['eps_eff']
    assert abs(eps_eff/static-1) < 2e-3
