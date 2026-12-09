"""T7 for the apertures: planes that are open over the whole
cross-section.

An aperture over a whole plane leaves no metal there. The Galerkin
matrix of the magnetic currents is then singular where the box without
that plane resonates: an aperture field exists whose magnetic fields on
the two sides agree. With both planes open these are the modes of the
three layers. With one plane open the other one is a lid at the distance
of the gap, and the modes are those of the two layers in front of it.
The modes of a layered box are analytic (transverse resonance).

Where a cavity closed by the planes resonates its modal admittances
diverge: a pole of the matrix, not a resonance of the open box.
"""

import numpy as np
import pytest
from scipy.constants import c as C0

import metal_aperture_ie.core as ie
from metal_aperture_ie.analysis import find_box_modes

from aperture_cases import OpenPlanes
from flipchip_cases import UM
from reference_cavity import (rectangular_cavity_modes, reactance_events,
                              resonances)

CUTOFF = 24
BOTH, LOWER, UPPER = (True, True), (True, False), (False, True)
NAMES = {BOTH: 'both', LOWER: 'lower', UPPER: 'upper'}


def gap_mode(case, m=1, n=1):
    a, b = case.box
    return C0/(2*np.sqrt(case.eps[1]))*np.hypot(m/a, n/b)


def layered_modes(case, f_min, f_max):
    """Modes of the layers that the apertures join, sorted."""
    layers = case.layered_box()
    background = ie.LayeredBackground(
        dim_x=case.box[0], dim_y=case.box[1], dim_z=layers[-1][1],
        z_metal=layers[0][1],
        layers=[ie.Layer(*layer, f'layer {k}')
                for k, layer in enumerate(layers)])
    return np.sort(find_box_modes(background, f_max, 'box',
                                  f_min=f_min).frequency)


def closed_modes(case, f_min, f_max):
    """Modes of the cavities next to an open plane, with the planes
    closed, sorted."""
    a, b = case.box
    lower, upper = case.open
    seen = (lower, True, upper)
    return sorted(f for (thickness, eps_r), is_seen in zip(case.cavities,
                                                           seen) if is_seen
                  for f, *_ in rectangular_cavity_modes(a, b, thickness,
                                                        eps_r, f_max)
                  if f >= f_min)


class Susceptance:
    def __init__(self, case, num_threads, cutoff=CUTOFF, **options):
        self.prepared = ie.prepare_aperture_planes(
            case.aperture_meshes(), case.stack, case.branches(),
            m_max=cutoff, n_max=cutoff, num_threads=num_threads, **options)

    def system(self, frequency):
        """Block of the magnetic currents."""
        N = self.prepared.num_bases
        return ie.assemble_aperture_planes_system(self.prepared,
                                                  frequency)[0][:N, :N]

    def __call__(self, frequency):
        return self.system(frequency).imag


def window(case):
    """From below the first mode to above the gap mode TM_110."""
    return 0.4*gap_mode(case), 1.04*gap_mode(case)


def test_two_layer_modes_of_the_reference():
    """The reference against the two-layer equations written out: with
    kz_i^2 = eps_i k0^2 - kt^2, TM modes solve
    (kz_1/eps_1) tan(kz_1 d_1) + (kz_2/eps_2) tan(kz_2 d_2) = 0 and TE
    modes kz_1 cot(kz_1 d_1) + kz_2 cot(kz_2 d_2) = 0."""
    case = OpenPlanes(open=LOWER)
    f_min, f_max = window(case)
    modes = layered_modes(case, f_min, f_max)
    assert modes.size >= 3
    (_, d1, eps1), (z1, z2, eps2) = case.layered_box()
    d2 = z2-z1
    a, b = case.box
    scale = np.pi/min(a, b)

    def residuals(frequency, m, n):
        k0 = 2*np.pi*frequency/C0
        kt2 = (m*np.pi/a)**2+(n*np.pi/b)**2
        kz1, kz2 = (np.sqrt(complex(eps*k0**2-kt2)) for eps in (eps1, eps2))
        tm = kz1/eps1*np.tan(kz1*d1)+kz2/eps2*np.tan(kz2*d2)
        te = kz1/np.tan(kz1*d1)+kz2/np.tan(kz2*d2)
        return abs(tm)/scale, abs(te)/scale

    for f in modes:
        best = min(min(residuals(f, m, n)) for m in range(4)
                   for n in range(4) if m+n > 0)
        detuned = min(min(residuals(1.001*f, m, n)) for m in range(4)
                      for n in range(4) if m+n > 0)
        assert best < 1e-6 and detuned > 1e-4, f


def test_lossless_system_is_reactive(num_threads):
    case = OpenPlanes()
    K = Susceptance(case, num_threads).system(0.7*gap_mode(case))
    assert np.abs(K.real).max() <= 1e-12*np.abs(K).max()


@pytest.fixture(scope='module', params=[
    (BOTH, 10), (LOWER, 10), (UPPER, 10), (BOTH, 1), (LOWER, 1)],
    ids=lambda p: f'{NAMES[p[0]]}-{p[1]}um')
def opened(request, num_threads):
    which, gap = request.param
    case = OpenPlanes(open=which, gap=gap*UM)
    susceptance = Susceptance(case, num_threads)
    # Cells of 0.3 GHz: with the lid at 10 um a resonance and a pole are
    # 1.2 GHz apart.
    return case, susceptance, reactance_events(susceptance, *window(case),
                                               points=800)


def test_resonances_are_the_modes_of_the_layered_box(opened):
    """8 x 7 cells per plane, cells 7.5 and 75 times the gap. Measured,
    all from below: -4.3e-4 for the lowest mode of the three layers
    (TM_11), up to -1.9e-3 for the modes with one index 2 and -3.4e-3
    for TM_22. With a lid: -1.4e-4 (10 um) and -7.4e-6 (1 um) for the
    lowest mode."""
    case, _, events = opened
    found = [f for f, change in events for _ in range(-change)]
    expected = layered_modes(case, *window(case))
    assert len(found) == len(expected) >= 1
    error = np.array(found)/expected-1
    assert np.all(error < 0) and np.all(error > -4e-3), error
    assert error[0] > -6e-4


def test_poles_are_the_modes_of_the_closed_cavities(opened):
    case, _, events = opened
    found = [f for f, change in events for _ in range(max(change, 0))]
    expected = closed_modes(case, *window(case))
    assert len(found) == len(expected) > 0
    np.testing.assert_allclose(found, expected, rtol=1e-6)


def lowest_mode_error(which, gap, cells, num_threads, **options):
    case = OpenPlanes(open=which, gap=gap, cells=cells)
    f_ref = layered_modes(case, *window(case))[0]
    susceptance = Susceptance(case, num_threads, **options)
    found, = resonances(susceptance, 0.99*f_ref, 1.01*f_ref, 20, 1e-9)
    return found/f_ref-1


@pytest.mark.parametrize('which', [BOTH, LOWER])
def test_mesh_refinement_reduces_the_error(which, num_threads):
    """Cells halved: measured a factor of 8 (three layers) and of 9
    (lid)."""
    coarse = lowest_mode_error(which, 10*UM, (8, 7), num_threads)
    fine = lowest_mode_error(which, 10*UM, (16, 14), num_threads)
    assert abs(fine) < 0.2*abs(coarse)


def test_modes_do_not_depend_on_the_cutoff(num_threads):
    """Lid at 1 um over cells of 75 um, cutoffs 24 and 48."""
    low = lowest_mode_error(LOWER, 1*UM, (8, 7), num_threads)
    high = lowest_mode_error(LOWER, 1*UM, (8, 7), num_threads, cutoff=48)
    assert abs(low-high) < 1e-7
