"""T7: two full metal planes close the box into three cavities.

With metal over both planes the lower chip, the gap and the upper chip
are separate PEC cavities with analytic modes. At each of them the
Galerkin matrix of the metal currents is singular: a current exists that
leaves no tangential field on the metal. The gap modes TM_mn0 lie at
c kt/(2 pi sqrt(eps_g)) for any gap: the capacitance and the inductance
between the planes have to balance, cross-plane terms included.
"""

import numpy as np
import pytest
from scipy.constants import c as C0

import metal_aperture_ie.core as ie
from metal_aperture_ie.analysis import find_box_modes

from flipchip_cases import TwoPlateBox
from reference_cavity import (count_negative, rectangular_cavity_modes,
                              reactance_events)

CUTOFF = 24


def gap_mode(case, m, n):
    a, b = case.box
    return C0/(2*np.sqrt(case.eps[1]))*np.hypot(m/a, n/b)


def analytic_modes(case, f_min, f_max):
    """(frequency, cavity index, m, n, p, polarization), sorted."""
    a, b = case.box
    modes = []
    for index, (thickness, eps_r) in enumerate(case.cavities):
        modes += [(f, index, m, n, p, polarization)
                  for f, m, n, p, polarization
                  in rectangular_cavity_modes(a, b, thickness, eps_r, f_max)
                  if f >= f_min]
    return sorted(modes)


class Reactance:
    def __init__(self, case, num_threads, **options):
        self.prepared = ie.prepare_metal_planes(
            case.meshes(), case.stack, case.branches(), m_max=CUTOFF,
            n_max=CUTOFF, num_threads=num_threads, **options)

    def system(self, frequency):
        return ie.assemble_metal_planes_system(self.prepared, frequency)[0]

    def __call__(self, frequency):
        return self.system(frequency).imag


@pytest.fixture(scope='module')
def case():
    return TwoPlateBox()


@pytest.fixture(scope='module')
def reactance(case, num_threads):
    return Reactance(case, num_threads)


@pytest.fixture(scope='module')
def window(case):
    """From below the first mode to above the gap mode TM_110."""
    return 0.3*gap_mode(case, 1, 1), 1.12*gap_mode(case, 1, 1)


@pytest.fixture(scope='module')
def events(reactance, window):
    return reactance_events(reactance, *window, points=120, tolerance=1e-8)


def test_lossless_system_is_reactive(reactance, window):
    Z = reactance.system(0.5*sum(window))
    assert np.abs(Z.real).max() <= 1e-12*np.abs(Z).max()


def test_resonances_are_the_modes_of_the_three_cavities(case, events,
                                                        window):
    found = [f for f, change in events for _ in range(-change)]
    expected = analytic_modes(case, *window)
    cavities = {index for _, index, *_ in expected}
    assert cavities == {0, 1, 2}        # the window holds modes of all
    assert len(found) == len(expected)
    for f, (f_ref, index, m, n, p, _) in zip(found, expected):
        # Coarse mesh: 8 x 7 cells. The error grows with the mode order.
        assert abs(f-f_ref) < 0.006*(m**2+n**2)*f_ref, (index, m, n, p)


def test_gap_mode_does_not_depend_on_the_gap(num_threads):
    """TM_110 of the gap for gaps from 2 to 50 um with the same mesh
    (cells of 75 um): the frequency stays at the analytic value to the
    discretization error of the mode, which does not depend on the gap."""
    found = []
    for gap in (2e-6, 10e-6, 50e-6):
        case = TwoPlateBox(gap=gap)
        reactance = Reactance(case, num_threads)
        f_ref = gap_mode(case, 1, 1)
        # Window free of other modes and of poles (checked analytically).
        low, high = 0.97*f_ref, 1.03*f_ref
        others = [mode for mode in analytic_modes(case, low, high)
                  if mode[1] != 1]
        assert not others
        (f, change), = reactance_events(reactance, low, high, points=4,
                                        tolerance=1e-9)
        assert change == -1
        found.append(f/f_ref-1)
    found = np.array(found)
    assert np.abs(found).max() < 0.01
    assert np.ptp(found) < 2e-4


def test_gap_mode_currents_are_opposite(case, reactance):
    """At TM_110 of the gap the singular vector carries opposite currents
    on the two planes. At a mode of the lower chip the upper plane
    carries none."""
    low, high = reactance.prepared.plane_slices
    f_ref = gap_mode(case, 1, 1)
    (f, _), = reactance_events(reactance, 0.97*f_ref, 1.03*f_ref, points=4,
                               tolerance=1e-10)
    values, vectors = np.linalg.eigh(reactance(f))
    vector = vectors[:, np.argmin(np.abs(values))]
    assert np.abs(values).min() < 1e-6*np.abs(values).max()
    # Same grid on both planes: the same unknown order.
    assert np.linalg.norm(vector[low]+vector[high]) < 0.02*np.linalg.norm(
        vector)

    f_chip = analytic_modes(case, 0.0, f_ref)[0]
    assert f_chip[1] == 0
    (f, _), = reactance_events(reactance, 0.97*f_chip[0], 1.03*f_chip[0],
                               points=4, tolerance=1e-10)
    values, vectors = np.linalg.eigh(reactance(f))
    vector = vectors[:, np.argmin(np.abs(values))]
    assert np.linalg.norm(vector[high]) < 1e-3*np.linalg.norm(vector)


def test_poles_are_the_modes_of_the_box_without_metal(case, events, window):
    """Where the box without the planes resonates the modal impedances
    diverge: a pole of X, not a resonance of the plated box."""
    found = [f for f, change in events for _ in range(max(change, 0))]
    modes = find_box_modes(case.stack.single_plane(0), window[1], 'box',
                           f_min=window[0])
    expected = modes.frequency
    assert len(found) == len(expected) > 0
    np.testing.assert_allclose(found, expected, rtol=1e-6)


def test_mesh_refinement_converges_at_second_order(num_threads):
    case = TwoPlateBox(cells=(16, 14))
    reactance = Reactance(case, num_threads)
    errors = {}
    for name, f_ref in (('gap', gap_mode(case, 1, 1)),
                        ('chip', analytic_modes(case, 0.0, 1e12)[0][0])):
        (f, _), = reactance_events(reactance, 0.99*f_ref, 1.01*f_ref,
                                   points=3, tolerance=1e-9)
        errors[name] = abs(f/f_ref-1)
    # 8 x 7 cells: see the log; four times smaller here.
    assert errors['gap'] < 2.5e-3
    assert errors['chip'] < 2.5e-3
