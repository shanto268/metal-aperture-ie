"""Aperture solver on two metal planes: limits that reduce to the
single-plane solver, symmetries, and independence of the modal cutoff."""

import numpy as np
import pytest

import metal_aperture_ie.core as ie
from metal_aperture_ie.core.planes import aperture_admittance

from aperture_cases import TinySlots, complement_mesh
from flipchip_cases import UM

CUTOFF = (12, 10)
FREQUENCY = 6e9


def relative(value, reference):
    return np.abs(value-reference).max()/np.abs(reference).max()


def port_admittance(case, num_threads, cutoff=CUTOFF, frequency=FREQUENCY,
                    **options):
    prepared = ie.prepare_aperture_planes(
        case.aperture_meshes(), case.stack, case.branches(),
        m_max=cutoff[0], n_max=cutoff[1], num_threads=num_threads, **options)
    return ie.solve_aperture_planes(
        prepared, frequency, port_branches=['feed', 'top']).port_admittance


def test_one_plane_is_the_single_plane_solver(num_threads):
    """A stack with one plane, upstream options: same matrix as
    aperture.py, series elements of the branch included."""
    case = TinySlots()
    mesh = case.aperture_meshes()[0]
    stack = ie.PlaneStack(dim_x=case.box[0], dim_y=case.box[1],
                          dim_z=case.stack.dim_z,
                          z_planes=case.z_planes[:1],
                          layers=case.stack.layers)
    feed = case.branches()[0]
    branches = [ie.LumpedBranch('feed', feed.start, feed.end,
                                source_voltage=1.0, R=30.0, L=2e-10,
                                role='feed')]
    upstream = ie.prepare_aperture(mesh, stack.single_plane(0),
                                   branches=branches, m_max=CUTOFF[0],
                                   n_max=CUTOFF[1], num_threads=num_threads)
    planes = ie.prepare_aperture_planes([mesh], stack, branches,
                                        m_max=CUTOFF[0], n_max=CUTOFF[1],
                                        num_threads=num_threads)
    assert planes.static_model == 'half_space'
    assert planes.near_field == 'upstream'
    K_upstream, rhs_upstream = ie.assemble_aperture_system(upstream,
                                                           FREQUENCY)
    K, rhs = ie.assemble_aperture_planes_system(planes, FREQUENCY)
    assert np.array_equal(rhs, rhs_upstream)
    assert relative(K, K_upstream) < 1e-12
    solution = ie.solve_aperture_planes(planes, FREQUENCY)
    reference = ie.solve_aperture(upstream, FREQUENCY,
                                  reconstruct_current=False)
    assert relative(solution.input_impedance,
                    reference.input_impedance) < 1e-10
    assert solution.relative_residual < 1e-10


def test_solid_upper_plane_is_a_lower_lid(num_threads):
    """Apertures on the lower plane only, half-space model: the single
    plane solver in the box that ends at the upper plane."""
    case = TinySlots(gap=30*UM)
    mesh = case.aperture_meshes()[0]
    branches = case.branches()[:1]
    z1, z2 = case.z_planes
    lowered = ie.LayeredBackground(
        dim_x=case.box[0], dim_y=case.box[1], dim_z=z2, z_metal=z1,
        layers=case.stack.layers[:2])
    upstream = ie.prepare_aperture(mesh, lowered, branches=branches,
                                   m_max=CUTOFF[0], n_max=CUTOFF[1],
                                   num_threads=num_threads)
    planes = ie.prepare_aperture_planes(
        [mesh, None], case.stack, branches, m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads, static_model='half_space')
    K_upstream, _ = ie.assemble_aperture_system(upstream, FREQUENCY)
    K, _ = ie.assemble_aperture_planes_system(planes, FREQUENCY)
    assert relative(K, K_upstream) < 1e-12


def three_planes(case, z3):
    """The stack of the case with a third plane at z3 inside the upper
    chip, another dielectric beyond it, and the two planes of the case in
    the box that ends at z3."""
    z1, z2 = case.z_planes
    lower, gap, upper = case.stack.layers
    layers = [lower, gap, ie.Layer(z2, z3, upper.eps_r, 'upper chip')]
    box = dict(dim_x=case.box[0], dim_y=case.box[1])
    three = ie.PlaneStack(
        dim_z=case.stack.dim_z, z_planes=(z1, z2, z3),
        layers=layers+[ie.Layer(z3, case.stack.dim_z, 2.5, 'beyond')], **box)
    two = ie.PlaneStack(dim_z=z3, z_planes=(z1, z2), layers=layers, **box)
    return three, two


def test_solid_third_plane_is_a_lid(num_threads):
    """Three planes, the last one solid: the two planes below it in the
    box that ends there. What lies beyond the solid plane does not
    enter."""
    case = TinySlots()
    meshes = case.aperture_meshes()
    three, two = three_planes(case, case.z_planes[1]+12*UM)
    options = dict(m_max=CUTOFF[0], n_max=CUTOFF[1], num_threads=num_threads,
                   static_model='half_space')
    K_three, _ = ie.assemble_aperture_planes_system(
        ie.prepare_aperture_planes(meshes+[None], three, case.branches(),
                                   **options), FREQUENCY)
    K_two, _ = ie.assemble_aperture_planes_system(
        ie.prepare_aperture_planes(meshes, two, case.branches(), **options),
        FREQUENCY)
    assert relative(K_three, K_two) < 1e-12


def test_solid_middle_plane_separates_the_outer_ones(num_threads):
    """Three planes, the middle one solid: the apertures of the outer
    planes do not see each other. The lower plane is the single plane
    solver under a lid, the upper one the single plane solver in the box
    that starts at the solid plane."""
    case = TinySlots()
    z1, z2 = case.z_planes
    z3 = z2+12*UM
    three, _ = three_planes(case, z3)
    lower = case.aperture_meshes()[0]
    upper = complement_mesh(*case.upper_lines, case.upper_pads, z3)
    branches = [case.branches()[0],
                ie.LumpedBranch('top', (27*UM, 25*UM, z3), (33*UM, 25*UM, z3),
                                R=50.0, role='load')]
    prepared = ie.prepare_aperture_planes(
        [lower, None, upper], three, branches, m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads)
    assert prepared.static_model == 'half_space'
    K, _ = ie.assemble_aperture_planes_system(prepared, FREQUENCY)
    N0, N = lower.num_active_edges, prepared.num_bases
    assert np.abs(K[N0:N, N0:N]).max() > 0
    assert np.abs(K[:N0, N0:N]).max() == 0
    lid = ie.LayeredBackground(
        dim_x=case.box[0], dim_y=case.box[1], dim_z=z2, z_metal=z1,
        layers=case.stack.layers[:2])
    upstream = ie.prepare_aperture(lower, lid, branches=branches[:1],
                                   m_max=CUTOFF[0], n_max=CUTOFF[1],
                                   num_threads=num_threads)
    K_lid, _ = ie.assemble_aperture_system(upstream, FREQUENCY)
    assert relative(K[:N0, :N0], K_lid[:N0, :N0]) < 1e-12
    top = three.dim_z
    above = ie.LayeredBackground(
        dim_x=case.box[0], dim_y=case.box[1], dim_z=top-z2, z_metal=z3-z2,
        layers=[ie.Layer(0.0, z3-z2, three.layers[2].eps_r, 'upper chip'),
                ie.Layer(z3-z2, top-z2, three.layers[3].eps_r, 'beyond')])
    raised = ie.prepare_aperture(
        complement_mesh(*case.upper_lines, case.upper_pads, z3-z2), above,
        branches=[ie.LumpedBranch('top', (27*UM, 25*UM), (33*UM, 25*UM),
                                  R=50.0, role='load')],
        m_max=CUTOFF[0], n_max=CUTOFF[1], num_threads=num_threads)
    K_raised, _ = ie.assemble_aperture_system(raised, FREQUENCY)
    N = prepared.num_bases
    assert relative(K[N0:N, N0:N], K_raised[:N-N0, :N-N0]) < 1e-12


@pytest.fixture(scope='module', params=['half_space', 'gap_images'])
def prepared(request, num_threads):
    case = TinySlots()
    return ie.prepare_aperture_planes(
        case.aperture_meshes(), case.stack, case.branches(), m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads, static_model=request.param)


def test_system_is_complex_symmetric(prepared):
    K, _ = ie.assemble_aperture_planes_system(prepared, FREQUENCY)
    assert relative(K, K.T) < 1e-13
    N = prepared.num_bases
    sizes = [plane.num_bases for plane in prepared.planes]
    assert N == sum(sizes) and K.shape == (N+2, N+2)
    assert np.abs(K[:sizes[0], sizes[0]:N]).max() > 0


def test_reciprocity_and_residual(prepared):
    solution = ie.solve_aperture_planes(prepared, FREQUENCY,
                                        port_branches=['feed', 'top'],
                                        diagnostic_level=2)
    Y = solution.port_admittance
    assert abs(Y[0, 1]-Y[1, 0]) < 1e-11*np.abs(Y).max()
    assert abs(Y[0, 1]) > 1e-6*np.abs(Y).max()      # the planes couple
    assert solution.relative_residual < 1e-10
    assert solution.symmetry_error < 1e-13


def test_load_on_the_other_plane_dissipates(num_threads):
    """The 50 ohm of 'top' are the only loss: the input impedance of
    'feed' has a positive real part, and the power into the feed is the
    power in the load."""
    case = TinySlots()
    prepared = ie.prepare_aperture_planes(
        case.aperture_meshes(), case.stack, case.branches(),
        m_max=CUTOFF[0], n_max=CUTOFF[1], num_threads=num_threads)
    solution = ie.solve_aperture_planes(prepared, FREQUENCY)
    feed, top = solution.branch_current
    delivered = (1.0*np.conj(feed)).real
    assert solution.input_impedance[0].real > 0
    assert delivered > 0
    assert abs(delivered-50.0*abs(top)**2) < 1e-9*delivered


def test_lossless_structure_has_a_reactive_admittance(num_threads):
    """Without the 50 ohm of 'top' in the ports: series elements belong
    to the port admittance, so compare at the branch level instead: Y of
    'feed' alone with 'top' open is imaginary."""
    case = TinySlots()
    branches = case.branches()[:1]
    prepared = ie.prepare_aperture_planes(
        case.aperture_meshes(), case.stack, branches, m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads)
    Y = ie.solve_aperture_planes(prepared, FREQUENCY,
                                 port_branches=['feed']).port_admittance
    assert abs(Y[0, 0].real) < 1e-10*abs(Y[0, 0].imag)
    assert Y[0, 0].imag > 0                           # capacitive slot


@pytest.mark.parametrize('static_model', ['half_space', 'gap_images'])
def test_upside_down_structure_has_the_same_admittance(static_model,
                                                       num_threads):
    Y = port_admittance(TinySlots(), num_threads, static_model=static_model)
    Y_flipped = port_admittance(TinySlots(flipped=True), num_threads,
                                static_model=static_model)
    assert relative(Y_flipped, Y) < 1e-9


def test_cross_block_matches_the_brute_force_modal_sum(num_threads):
    """The coupling between the planes converges exponentially across
    the gap: at a cutoff that resolves the 10 um gap the plain modal sum
    of the transfer admittance is the reference of the block that the
    image series completes at a low cutoff."""
    case = TinySlots()
    meshes = case.aperture_meshes()
    modes = ie.enumerate_cavity_modes(*case.box, 64, 54)
    modal = ie.prepare_plane_modal(case.stack, modes)
    Y_TE, Y_TM = aperture_admittance(modal, FREQUENCY)
    rows = [ie.prepare_aperture_projection(mesh, modes, num_threads).rows
            for mesh in meshes]
    weights = np.concatenate([Y_TE[0, 1], Y_TM[0, 1][modes.is_tm]])
    reference = (rows[0].T*weights) @ rows[1]
    prepared = ie.prepare_aperture_planes(
        meshes, case.stack, case.branches(), m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads)
    assert prepared.gap_images.cross_offsets.size >= 1
    K, _ = ie.assemble_aperture_planes_system(prepared, FREQUENCY)
    N0 = meshes[0].num_active_edges
    block = K[:N0, N0:prepared.num_bases]
    assert relative(block, reference) < 1e-6
    # Without the images the low cutoff misses the tail of the coupling,
    # exp(-kt d) at the cutoff: 1e-3 here.
    plain = ie.prepare_aperture_planes(
        meshes, case.stack, case.branches(), m_max=CUTOFF[0],
        n_max=CUTOFF[1], num_threads=num_threads, static_model='half_space',
        near_field='adaptive')
    K_plain, _ = ie.assemble_aperture_planes_system(plain, FREQUENCY)
    assert relative(K_plain[:N0, N0:prepared.num_bases], reference) > 3e-4


@pytest.mark.parametrize('gap', [10*UM, 2*UM])
def test_port_admittance_is_independent_of_the_cutoff(gap, num_threads):
    """T4 for the apertures: cutoffs 15 and 30, required < 1e-4.
    Measured: 5e-9 and 2e-9."""
    case = TinySlots(gap=gap)
    Y_15 = port_admittance(case, num_threads, cutoff=(15, 15))
    Y_30 = port_admittance(case, num_threads, cutoff=(30, 30))
    assert relative(Y_15, Y_30) < 1e-7


def test_thin_gap_needs_the_images(num_threads):
    """Without the images the remainder of the gap side decays as
    exp(-2 kt d) and the modal sum has to resolve the gap. Cells of
    10 um over a gap of 0.5 um, cutoffs 15 and 30: 3e-4 without the
    images, 3e-9 with them. (The remainder of the half-space model
    still decays exponentially: at a gap of 2 um the change is 2e-5.)"""
    case = TinySlots(gap=0.5*UM)
    change = {}
    for model in ('half_space', 'gap_images'):
        Y_15 = port_admittance(case, num_threads, cutoff=(15, 15),
                               static_model=model, near_field='adaptive')
        Y_30 = port_admittance(case, num_threads, cutoff=(30, 30),
                               static_model=model, near_field='adaptive')
        change[model] = relative(Y_15, Y_30)
    assert change['half_space'] > 1e-4
    assert change['gap_images'] < 1e-7


def test_images_follow_the_lower_of_the_two_cutoffs(num_threads):
    """With unequal cutoffs the modes left out start at the lower one,
    (n_max + 1) pi/b here, and the images have to reach that far."""
    case = TinySlots(gap=0.5*UM)
    Y_low = port_admittance(case, num_threads, cutoff=(48, 12))
    Y_high = port_admittance(case, num_threads, cutoff=(48, 40))
    assert relative(Y_low, Y_high) < 1e-7


def test_images_agree_with_the_converged_half_space_model(num_threads):
    """Gap of 10 um: the half-space model at a cutoff that resolves the
    gap against the image series at a low cutoff."""
    case = TinySlots()
    reference = port_admittance(case, num_threads, cutoff=(64, 54),
                                static_model='half_space',
                                near_field='adaptive')
    Y = port_admittance(case, num_threads, cutoff=(20, 20))
    assert relative(Y, reference) < 1e-7


def test_option_validation(num_threads):
    case = TinySlots()
    meshes, branches = case.aperture_meshes(), case.branches()
    with pytest.raises(ValueError, match='InvalidOption'):
        ie.prepare_aperture_planes(meshes, case.stack, branches,
                                   static_model='layered')
    with pytest.raises(ValueError, match='InvalidMeshes'):
        ie.prepare_aperture_planes([None, None], case.stack, branches)
    with pytest.raises(ValueError, match='InvalidMeshes'):
        ie.prepare_aperture_planes(meshes[:1], case.stack, branches)
    with pytest.raises(ValueError, match='TerminalOffPlane'):
        ie.prepare_aperture_planes([meshes[0], None], case.stack, branches)
