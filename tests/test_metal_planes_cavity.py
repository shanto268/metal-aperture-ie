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
from reference_cavity import (eigenvalue_crossings, mixed_element_wavenumbers,
                              rectangular_cavity_modes, reactance_events,
                              resonances)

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
        """Block of the plane currents."""
        N = self.prepared.num_bases
        return ie.assemble_metal_planes_system(self.prepared,
                                               frequency)[0][:N, :N]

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
    return 0.4*gap_mode(case, 1, 1), 1.04*gap_mode(case, 1, 1)


@pytest.fixture(scope='module')
def events(reactance, window):
    # Cells of 1.25 GHz: the closest resonance and pole are 2.4 GHz apart.
    return reactance_events(reactance, *window, points=200)


def single_resonance(reactance, f_ref, tolerance=1e-9):
    """The one resonance within 1% of f_ref (cells of 0.1%; f_ref itself
    is not a grid point: at the exact cutoff of a layer the modal
    admittances diverge)."""
    f, = resonances(reactance, 0.99*f_ref, 1.01*f_ref, 20, tolerance)
    return f


def gap_mode_error(case, num_threads, span=0.03, m=1, n=1, **options):
    """Relative error of the gap mode TM_mn0, found among the currents
    that are opposite on the two planes (same grid on both)."""
    reactance = Reactance(case, num_threads, **options)
    low, high = reactance.prepared.plane_slices
    f_ref = gap_mode(case, m, n)

    def opposite(frequency):
        X = reactance(frequency)
        return 0.5*(X[low, low]-X[low, high]-X[high, low]+X[high, high])
    found = eigenvalue_crossings(opposite, (1-span)*f_ref, (1+span)*f_ref,
                                 120)
    return min(found, key=lambda f: abs(f-f_ref))/f_ref-1


def test_lossless_system_is_reactive(reactance, window):
    Z = reactance.system(0.5*sum(window))
    assert np.abs(Z.real).max() <= 1e-12*np.abs(Z).max()


def test_resonances_are_the_modes_of_the_three_cavities(case, events,
                                                        window):
    """8 x 7 cells per plane, cells 7.5 times the gap. Measured errors:
    1e-5 for the gap mode, 3e-4 to 1.4e-3 for the chip modes."""
    found = [f for f, change in events for _ in range(-change)]
    expected = analytic_modes(case, *window)
    assert {index for _, index, *_ in expected} == {0, 1, 2}
    assert len(found) == len(expected) == 7
    for f, (f_ref, index, m, n, p, _) in zip(found, expected):
        tolerance = 5e-5 if index == 1 else 4e-4*(m**2+n**2)/2
        assert abs(f-f_ref) < tolerance*f_ref, (index, m, n, p)


def test_poles_are_the_modes_of_the_box_without_metal(case, events, window):
    """Where the box without the planes resonates the modal impedances
    diverge: a pole of X, not a resonance of the plated box."""
    found = [f for f, change in events for _ in range(max(change, 0))]
    modes = find_box_modes(case.stack.single_plane(0), window[1], 'box',
                           f_min=window[0])
    assert len(found) == len(modes.frequency) > 0
    np.testing.assert_allclose(found, modes.frequency, rtol=1e-6)


def mixed_element_error(case, m=1, n=1):
    a, b = case.box
    exact = np.pi**2*((m/a)**2+(n/b)**2)
    values = mixed_element_wavenumbers(case.meshes()[0])
    return np.sqrt(values[np.argmin(np.abs(values-exact))]/exact)-1


@pytest.mark.parametrize('eps', [(5.0, 1.0, 2.0), (11.45, 1.0, 11.45)])
def test_thin_gap_limit_is_the_mixed_element_plate_cavity(eps, num_threads):
    """Gap much thinner than the cells (75 um): the coupling between the
    plates becomes local and the error of TM_110 tends to that of
    lowest-order mixed elements on the same mesh (+2.1e-3), whatever the
    chips. An error of the static kernels that does not scale with the
    gap would grow as cell/gap instead."""
    limit = mixed_element_error(TwoPlateBox())
    assert 1.5e-3 < limit < 2.5e-3
    for gap, tolerance in ((1e-6, 0.25), (0.25e-6, 0.25)):
        error = gap_mode_error(TwoPlateBox(gap=gap, eps=eps), num_threads)
        assert abs(error-limit) < tolerance*limit, gap


def test_gap_mode_for_gaps_around_the_cell_size(num_threads):
    """From the local regime to gaps comparable to the cells the error
    of TM_110 stays within the mixed-element one."""
    limit = mixed_element_error(TwoPlateBox())
    for gap in (5e-6, 20e-6, 50e-6):
        error = gap_mode_error(TwoPlateBox(gap=gap), num_threads)
        assert abs(error) < 1.2*limit, gap


def test_currents_of_the_modes(case, reactance):
    """At TM_110 of the gap the singular vector carries opposite currents
    on the two planes (same grid, same order of the unknowns). At a mode
    of the lower chip the upper plane carries none, up to the
    discretization error."""
    low, high = reactance.prepared.plane_slices
    f = single_resonance(reactance, gap_mode(case, 1, 1), 1e-11)
    values, vectors = np.linalg.eigh(reactance(f))
    vector = vectors[:, np.argmin(np.abs(values))]
    assert np.abs(values).min() < 1e-8*np.abs(values).max()
    assert np.linalg.norm(vector[low]+vector[high]) < 2e-3*np.linalg.norm(
        vector)

    f_chip, index, *_ = analytic_modes(case, 0.0, gap_mode(case, 1, 1))[0]
    assert index == 0
    f = single_resonance(reactance, f_chip, 1e-11)
    values, vectors = np.linalg.eigh(reactance(f))
    vector = vectors[:, np.argmin(np.abs(values))]
    assert np.abs(values).min() < 1e-8*np.abs(values).max()
    assert np.linalg.norm(vector[high]) < 5e-3*np.linalg.norm(vector)
    assert np.linalg.norm(vector[low]) > 0.99*np.linalg.norm(vector)


def test_mesh_refinement_reduces_the_error(num_threads):
    """16 x 14 cells: errors at least four times smaller than the bounds
    of the 8 x 7 mesh (measured: 7 times for the chip mode)."""
    case = TwoPlateBox(cells=(16, 14))
    reactance = Reactance(case, num_threads)
    f_ref = gap_mode(case, 1, 1)
    assert abs(single_resonance(reactance, f_ref)/f_ref-1) < 5e-6
    f_ref = analytic_modes(case, 0.0, f_ref)[0][0]
    assert abs(single_resonance(reactance, f_ref)/f_ref-1) < 1e-4
