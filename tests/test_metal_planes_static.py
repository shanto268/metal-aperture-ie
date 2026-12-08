"""T4: the layered static completion of two planes across a gap.

* The system matrix and the port response equal those of the uncompleted
  cross-plane series at a cutoff where that series has converged
  (brute force), for any cutoff of the completed one.
* With the completion the port response is independent of the cutoff;
  without it, it is not.
"""

import numpy as np
import pytest

import metal_aperture_ie.core as ie

from flipchip_cases import MiniFlipChip, TinyFlipChip

FREQUENCY = 5e9
PORTS = ['feed', 'top']
BRUTE_CUTOFF = (64, 54)     # kappa_max gap > 33 in the tiny case


def prepare(case, cutoff, num_threads, **options):
    cutoff = np.broadcast_to(cutoff, 2)
    return ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=int(cutoff[0]),
        n_max=int(cutoff[1]), num_threads=num_threads, **options)


def admittance(prepared):
    return ie.solve_metal_planes(prepared, FREQUENCY, port_branches=PORTS,
                                 reconstruct_current=False).port_admittance


def relative(value, reference):
    return np.linalg.norm(value-reference)/np.linalg.norm(reference)


@pytest.fixture(scope='module')
def brute_force(num_threads):
    """Half-space completion of each plane, plain modal cross blocks, at
    a cutoff that converges across the gap; same direct kernels as the
    layered model."""
    return prepare(TinyFlipChip(), BRUTE_CUTOFF, num_threads,
                   static_model='half_space', near_field='adaptive')


@pytest.mark.parametrize('cutoff', [6, 15, 30])
def test_layered_system_matches_brute_force(brute_force, cutoff,
                                            num_threads):
    layered = prepare(TinyFlipChip(), cutoff, num_threads,
                      static_model='layered')
    reference, _ = ie.assemble_metal_planes_system(brute_force, FREQUENCY)
    Z, _ = ie.assemble_metal_planes_system(layered, FREQUENCY)
    first, second = layered.plane_slices
    scale = np.abs(reference).max()
    tolerance = {6: 3e-4, 15: 1e-6, 30: 2e-7}[cutoff]
    for rows in (first, second, slice(layered.num_bases, None)):
        for columns in (first, second, slice(layered.num_bases, None)):
            assert np.abs(Z[rows, columns]
                          - reference[rows, columns]).max() < tolerance*scale
    assert relative(admittance(layered),
                    admittance(brute_force)) < 10*tolerance


def test_default_model_of_two_planes_across_a_gap_is_layered(num_threads):
    case = TinyFlipChip()
    default = prepare(case, 8, num_threads)
    layered = prepare(case, 8, num_threads, static_model='layered')
    assert default.static_model == 'layered'
    Z, _ = ie.assemble_metal_planes_system(default, FREQUENCY)
    reference, _ = ie.assemble_metal_planes_system(layered, FREQUENCY)
    assert np.array_equal(Z, reference)


@pytest.mark.parametrize('factory', [TinyFlipChip, MiniFlipChip])
def test_layered_port_response_is_independent_of_the_cutoff(factory,
                                                            num_threads):
    """Required: below 1e-4 between the cutoffs 15 and 30. Measured: 1e-8."""
    case = factory()
    low = admittance(prepare(case, 15, num_threads))
    high = admittance(prepare(case, 30, num_threads))
    assert relative(low, high) < 1e-6


def test_thin_gap_needs_the_layered_model(num_threads):
    """Gap of 2 um in a 300 um box: without the cross-plane completion
    the change of cutoff from 15 to 30 moves the port response by more
    than 1e-3, with it by less than 1e-6. The check above is not vacuous."""
    case = MiniFlipChip(gap=2e-6)
    change = {}
    for model in ('half_space', 'layered'):
        low = admittance(prepare(case, 15, num_threads, static_model=model,
                                 near_field='adaptive'))
        high = admittance(prepare(case, 30, num_threads, static_model=model,
                                  near_field='adaptive'))
        change[model] = relative(low, high)
    assert change['half_space'] > 1e-3
    assert change['layered'] < 1e-6


def test_lossy_layers(num_threads):
    case = TinyFlipChip(eps_below=11.45-0.3j, eps_above=9.0-0.1j)
    reference = admittance(prepare(case, BRUTE_CUTOFF, num_threads,
                                   static_model='half_space',
                                   near_field='adaptive'))
    value = admittance(prepare(case, 15, num_threads))
    assert relative(value, reference) < 1e-5


def test_layered_model_needs_two_planes_across_one_layer(num_threads):
    case = TinyFlipChip()
    meshes = case.meshes()
    with pytest.raises(ValueError, match='InvalidOption'):
        ie.prepare_metal_planes([meshes[0], None], case.stack,
                                case.branches()[:1], m_max=4, n_max=4,
                                num_threads=num_threads,
                                static_model='layered')
    with pytest.raises(ValueError, match='InvalidOption'):
        prepare(case, 4, num_threads, static_model='other')
    with pytest.raises(ValueError, match='InvalidOption'):
        prepare(case, 4, num_threads, near_field='other')


def test_one_plane_keeps_the_half_space_model(num_threads):
    case = TinyFlipChip()
    meshes = case.meshes()
    single = ie.prepare_metal_planes(
        [meshes[0], None], case.stack, case.branches()[:1], m_max=4,
        n_max=4, num_threads=num_threads)
    assert single.static_model == 'half_space'
    assert single.near_field == 'upstream'
