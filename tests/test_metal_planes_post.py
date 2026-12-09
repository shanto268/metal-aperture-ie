"""T8: a round post (bump) between two metal planes, with its vertical
current.

Each plane is cut along a polygon that stands for the footprint of the
post; the inside of the polygon (the cap) stays metal. The edges of the
polygon carry half-RWGs on both sides, as the edges in contact with a
side wall do: the current of the lower plane that reaches an edge runs
up a vertical strip of the post and enters the upper plane through the
same edge, or goes on into the cap. Three unknowns per edge, no lumped
element and no fitted number.

* The polygon has the logarithmic capacity of the circle, so that both
  look the same from a distance in the plane (bump_polygon).
* The vertical strips couple through their partial inductances: those of
  free space in closed form (strip_inductance, against direct
  integration), their images in the side walls (against a longer sum)
  and the rest of the field of a vertical current in the box, by modes
  (against the triple series of the vertical vector potential).
* A half-RWG of a rim has no line charge on its open edge, in the modal
  part too (against a slow sum with the charge of the faces).
* Reference: two full planes and a post. The gap modes do not depend on
  z, the post is a Dirichlet circle of a two-dimensional eigenproblem
  (reference_post), at any gap. The resonance is read from a probe
  branch between the planes: its admittance vanishes there.
"""

import logging

import numpy as np
import pytest
from scipy.constants import c as C0
from scipy.constants import mu_0 as MU0
from scipy.optimize import brentq

import metal_aperture_ie.core as ie

from flipchip_cases import UM, PostedPlates
from reference_cavity import mixed_element_wavenumbers
from reference_modal import face_average, homogeneous_entry
from reference_post import (box_strip_inductance, polygon_post_mesh, post_mesh,
                            post_wavenumbers, strip_images_reference,
                            strip_inductance_reference)

logging.getLogger('skfem').setLevel(logging.ERROR)

CUTOFF = 24
BOX = (600*UM, 500*UM)
CENTRE = (300*UM, 250*UM)
TM110 = C0*np.hypot(1/BOX[0], 1/BOX[1])/2


def circle_mode(radius):
    mesh = post_mesh(*BOX, CENTRE, radius, far_size=20*UM)
    return C0*post_wavenumbers(*BOX, mesh=mesh, count=1)[0][0]/(2*np.pi)


def prepare(case, num_threads, **options):
    return ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=CUTOFF,
        n_max=CUTOFF, num_threads=num_threads, bumps=[case.bump], **options)


def gap_mode(prepared, guess, span=0.04, points=9):
    """Frequency near `guess` where the admittance of the probe goes
    through zero from below: a mode of the gap with the post."""
    def admittance(frequency):
        return ie.solve_metal_planes(
            prepared, frequency, port_branches=['probe'],
            reconstruct_current=False).port_admittance[0, 0]

    def susceptance(frequency):
        return admittance(frequency).imag
    grid = np.linspace(1-span, 1+span, points)*guess
    values = np.array([admittance(f) for f in grid])
    assert np.abs(values.real).max() < 1e-6*np.abs(values).max()
    values = values.imag
    index, = [i for i in range(points-1) if values[i] < 0 < values[i+1]]
    return brentq(susceptance, grid[index], grid[index+1], rtol=1e-10)


def post_reactance(prepared, frequencies):
    """Reactance seen by a voltage in series with the post, the same in
    every strip, with the probe open."""
    ties, N = prepared.bump_ties, prepared.num_bases
    values = []
    for frequency in np.atleast_1d(frequencies):
        Z, _ = ie.assemble_metal_planes_system(prepared, frequency)
        rhs = np.zeros(N, dtype=np.complex128)
        rhs[ties.lower] = ties.up
        current = np.linalg.solve(Z[:N, :N], rhs)
        values.append(1/np.sum(ties.up*current[ties.lower]))
    values = np.array(values)
    assert np.abs(values.real).max() < 1e-6*np.abs(values).max()
    return values.imag


def post_mode(prepared, guess, span=0.04, points=9):
    """Frequency near `guess` where the reactance seen from the post
    goes through zero from below: a mode of the gap with the post."""
    grid = np.linspace(1-span, 1+span, points)*guess
    values = post_reactance(prepared, grid)
    index, = [i for i in range(points-1) if values[i] < 0 < values[i+1]]
    return brentq(lambda f: post_reactance(prepared, f)[0], grid[index],
                  grid[index+1], rtol=1e-10)


# -- the pieces -----------------------------------------------------------

@pytest.mark.parametrize('sides', [6, 8, 12])
def test_polygon_has_the_capacity_of_the_circle(sides):
    """Lowest mode around a polygonal hole against the circle of
    10 um, by finite elements. The inscribed polygon is off by more."""
    def mode(vertices):
        mesh = polygon_post_mesh(*BOX, vertices, far_size=20*UM)
        return post_wavenumbers(*BOX, mesh=mesh, count=1)[0][0]
    circle = 2*np.pi*circle_mode(10*UM)/C0
    polygon = ie.bump_polygon(CENTRE, 10*UM, sides)
    radius = np.hypot(*(polygon-np.array(CENTRE)).T)
    assert np.allclose(radius, radius[0]) and radius[0] > 10*UM
    inscribed = np.array(CENTRE)+(polygon-CENTRE)*10*UM/radius[0]
    error = mode(polygon)/circle-1
    assert abs(error) < 3e-4
    assert mode(inscribed)/circle-1 < -4*abs(error)-2e-4


def test_strip_inductances_against_direct_integration():
    """Partial inductances of the vertical strips of an octagon of
    10 um: self, neighbours and opposite sides, gaps of 2 and 20 um."""
    polygon = ie.bump_polygon(CENTRE, 10*UM, 8)
    segments = np.stack([polygon, np.roll(polygon, -1, axis=0)], axis=1)
    for gap in (2*UM, 20*UM):
        L = ie.strip_inductance(segments, gap)
        assert np.abs(L-L.T).max() < 1e-12*np.abs(L).max()
        for i, j in ((0, 0), (0, 1), (0, 2), (0, 4)):
            expected = strip_inductance_reference(segments[i], segments[j],
                                                  gap)
            assert abs(L[i, j]-expected) < 2e-4*abs(expected)
    # Thin tube: all strips in parallel, gap much longer than the radius.
    polygon = ie.bump_polygon(CENTRE, 1*UM, 24)
    segments = np.stack([polygon, np.roll(polygon, -1, axis=0)], axis=1)
    gap = 100*UM
    tube = ie.strip_inductance(segments, gap).mean()
    assert abs(tube/(MU0*gap/(2*np.pi)*(np.log(2*gap/(1*UM))-1))-1) < 2e-2


def test_rim_edges_become_tied_half_rwgs(num_threads):
    case = PostedPlates(10*UM, gap=10*UM)
    plain = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=6, n_max=6,
        num_threads=num_threads)
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=6, n_max=6,
        num_threads=num_threads, bumps=[case.bump])
    ties = prepared.bump_ties
    assert ties.lower.size == ties.upper.size == 8
    assert ties.caps[0].size == ties.caps[1].size == 8
    # Four half-RWGs on every edge of the polygon: plane and cap, twice.
    assert prepared.num_bases == plain.num_bases+32
    low, high = prepared.plane_slices
    for tied, plane in ((ties.lower, low), (ties.caps[0], low),
                        (ties.upper, high), (ties.caps[1], high)):
        assert np.all((tied >= plane.start) & (tied < plane.stop))
    assert np.unique(np.concatenate([ties.lower, ties.upper,
                                     *ties.caps])).size == 32
    assert np.all(np.abs(ties.signs) == 1)
    Z, rhs = ie.assemble_metal_planes_system(prepared, 100e9)
    assert np.abs(Z-Z.T).max() < 1e-12*np.abs(Z).max()
    # The upper unknowns of the ties are eliminated.
    for index in ties.upper:
        row = Z[index].copy()
        row[index] = 0
        assert not row.any() and Z[index, index] != 0 and rhs[index] == 0
    # Kirchhoff on every edge of the polygon: what leaves the plane and
    # the cap of the lower plane goes up the strip and enters those of
    # the upper plane.
    solution = ie.solve_metal_planes(prepared, 100e9,
                                     reconstruct_current=False)
    current = solution.rwg_electric_current

    def leaving(mesh, offset, index):
        return np.asarray(mesh.support_signs)[index-offset.start,
                                              0]*current[index]
    lower, upper = prepared.meshes
    up = leaving(lower, low, ties.lower)+leaving(lower, low, ties.caps[0])
    down = leaving(upper, high, ties.upper)+leaving(upper, high,
                                                    ties.caps[1])
    assert np.abs(up).max() > 0
    assert np.abs(up+down).max() < 1e-12*np.abs(up).max()
    # The plane and its cap exchange current across the polygon.
    assert np.abs(leaving(lower, low, ties.caps[0])).max() > 0


def test_bump_needs_its_footprint_on_both_planes(num_threads):
    case = PostedPlates(10*UM, gap=10*UM)
    with pytest.raises(ValueError, match='InvalidBump'):
        ie.prepare_metal_planes(
            case.meshes(), case.stack, case.branches(), m_max=6, n_max=6,
            num_threads=num_threads,
            bumps=[ie.Bump('post', (150*UM, 120*UM), 10*UM)])
    # A hole without its cap: the chips would see each other through it.
    with pytest.raises(ValueError, match='InvalidBump'):
        ie.prepare_metal_planes(
            case.meshes(cap=False), case.stack, case.branches(), m_max=6,
            n_max=6, num_threads=num_threads, bumps=[case.bump])
    moved = PostedPlates(10*UM, gap=10*UM, centre=(310*UM, 250*UM))
    with pytest.raises(ValueError, match='BumpMismatch'):
        ie.prepare_metal_planes(
            [case.meshes()[0], moved.meshes()[1]], case.stack,
            case.branches(), m_max=6, n_max=6, num_threads=num_threads,
            bumps=[ie.Bump('post', (305*UM, 250*UM), 16*UM)])

    def shrunk(mesh):
        """The cap drawn in by a tenth: a slot is left around it."""
        centre = np.array(case.centre)
        inside = np.hypot(*(mesh.face_barycentres[:, :2]
                            - centre).T) < 0.8*case.radius
        nodes = np.unique(mesh.FP[inside]-1)
        P = mesh.P.copy()
        P[nodes, :2] = centre+0.9*(P[nodes, :2]-centre)
        return ie.build_tri_mesh(P, mesh.FP, wall_box=case.box)
    with pytest.raises(ValueError, match='BumpMismatch'):
        ie.prepare_metal_planes(
            [shrunk(mesh) for mesh in case.meshes()], case.stack,
            case.branches(), m_max=6, n_max=6, num_threads=num_threads,
            bumps=[case.bump])


# -- physics --------------------------------------------------------------

def test_strips_and_their_images_in_the_walls():
    case = PostedPlates(10*UM, gap=40*UM)
    polygon = np.asarray(case.polygon)
    segments = np.stack([polygon, np.roll(polygon, -1, axis=0)], axis=1)
    images = ie.strip_wall_images(segments, case.gap, *case.box)
    reference = strip_images_reference(segments, case.gap, *case.box)
    scale = np.abs(reference).max()
    assert np.abs(images-reference).max() < 2e-3*scale
    # They take a few percent off the inductance of the post here.
    free = ie.strip_inductance(segments, case.gap)
    assert -0.08 < reference.sum()/free.sum() < -0.03


@pytest.mark.parametrize('gap', [10*UM, 40*UM])
def test_strip_inductance_in_the_box_against_the_series(gap, num_threads):
    """Closed form, wall images and modal remainder against the triple
    series of the vertical vector potential, above the first mode of
    the box."""
    case = PostedPlates(10*UM, gap=gap)
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=96, n_max=96,
        num_threads=num_threads, bumps=[case.bump])
    frequency = 1.2*TM110
    L = ie.bump_inductance(prepared, frequency)
    assert np.abs(L.imag).max() < 1e-9*np.abs(L).max()
    dims = (*case.box, case.stack.dim_z)
    coarse, middle, fine = (
        box_strip_inductance(prepared.bump_ties.segments, case.z_planes,
                             dims, frequency, cutoff)
        for cutoff in (600, 1200, 2400))
    # The series converges as 1/cutoff (the logarithm of the self term):
    # extrapolation with the terms in 1/cutoff and 1/cutoff^2.
    series = (8*fine-6*middle+coarse)/3
    assert np.abs(L.real-series).max() < 5e-5*np.abs(series).max()
    assert abs(L.real.sum()/series.sum()-1) < 5e-5
    # The box matters: the static free-space value is far off.
    free = ie.strip_inductance(prepared.bump_ties.segments, gap)
    assert abs(free.sum()/series.sum()-1) > 0.2


def test_rim_charge_is_that_of_the_faces(num_threads):
    """Entries between half-RWGs of the two rims (of the planes and of
    the caps), of a rim and a wall, and of a rim and an RWG, against the
    slow sum with the charge of the faces only. Across the gap the slow
    sum converges exponentially."""
    case = PostedPlates(10*UM, gap=10*UM)
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, case.branches(), m_max=48, n_max=48,
        num_threads=num_threads, bumps=[case.bump])
    frequency = 0.1*TM110
    Z, _ = ie.assemble_metal_planes_system(prepared, frequency, tie=False)
    low, high = prepared.plane_slices
    lower, upper = prepared.meshes
    rim = prepared.bump_ties.lower-low.start
    cap = prepared.bump_ties.caps[0]-low.start
    wall = lower.num_ordinary_edges
    neighbour = next(
        b-1 for b in lower.face_active_ids[lower.support_faces[rim[0], 0]-1]
        if b > 0 and b-1 != rim[0])
    dims = (*case.box, case.stack.dim_z)
    z1, z2 = case.z_planes
    for i, j in ((rim[0], rim[0]), (rim[0], rim[4]), (rim[0], wall),
                 (rim[0], neighbour), (wall, wall), (cap[0], cap[0]),
                 (cap[0], rim[0]), (cap[0], cap[3]), (cap[0], neighbour)):
        slow = homogeneous_entry(dims, 1.0, 200, frequency, lower, i, z1,
                                 upper, j, z2, order=32)
        assert abs(Z[low.start+i, high.start+j]-slow) < 2e-5*abs(slow), (i, j)


# -- the modes ------------------------------------------------------------

def test_thin_gap_post_is_the_mixed_element_hole(num_threads):
    """As the gap closes the strips drop out and the rim becomes the
    natural boundary of the mixed elements: E_z = 0 on the polygon."""
    case = PostedPlates(10*UM, gap=0.0625*UM)
    prepared = prepare(case, num_threads)
    values = mixed_element_wavenumbers(prepared.meshes[0])
    floor = 0.5*(2*np.pi*TM110/C0)**2
    limit = C0*np.sqrt(values[values > floor][0])/(2*np.pi)
    assert abs(gap_mode(prepared, limit)/limit-1) < 5e-4


@pytest.mark.parametrize('radius, gap, sides, cells, tolerance', [
    (10*UM, 10*UM, 8, (8, 7), 4e-3), (10*UM, 40*UM, 8, (8, 7), 2e-3),
    (5*UM, 10*UM, 8, (8, 7), 4e-3), (10*UM, 10*UM, 16, (16, 14), 1.5e-3),
    (10*UM, 40*UM, 16, (16, 14), 1e-3)])
def test_post_mode_against_the_eigenproblem(radius, gap, sides, cells,
                                            tolerance, num_threads):
    case = PostedPlates(radius, sides=sides, gap=gap, cells=cells)
    reference = circle_mode(radius)
    assert reference > 1.1*TM110        # the post moves the mode by > 10 %
    found = gap_mode(prepare(case, num_threads), reference)
    assert abs(found/reference-1) < tolerance


def test_post_mode_converges_with_the_mesh(num_threads):
    """First order in the size of the rim edges: the error falls with
    the number of sides and its extrapolation is the reference."""
    reference = circle_mode(10*UM)
    errors = []
    for sides, cells in ((8, (8, 7)), (16, (16, 14))):
        case = PostedPlates(10*UM, sides=sides, gap=10*UM, cells=cells)
        errors.append(gap_mode(prepare(case, num_threads),
                               reference)/reference-1)
    assert abs(errors[1]) < 0.5*abs(errors[0])
    assert abs(2*errors[1]-errors[0]) < 1.5e-3


def test_post_mode_needs_the_field_of_the_box(num_threads, monkeypatch):
    """Without the modal part of the strips (static inductances of free
    space only) the mode is off by a percent at this gap."""
    import metal_aperture_ie.core.bumps as bumps
    case = PostedPlates(10*UM, gap=10*UM)
    reference = circle_mode(10*UM)
    prepared = prepare(case, num_threads)
    monkeypatch.setattr(bumps, 'strip_modal_inductance',
                        lambda *args, **options: 0.0)
    assert gap_mode(prepared, reference)/reference-1 < -8e-3


def test_post_mode_seen_from_the_post(num_threads):
    """A voltage in series with the post and the probe see the same
    mode."""
    reference = circle_mode(10*UM)
    prepared = prepare(PostedPlates(10*UM, gap=10*UM), num_threads)
    assert abs(post_mode(prepared, reference)
               / gap_mode(prepared, reference)-1) < 1e-8


@pytest.mark.parametrize('eps', [(11.7, 1.0, 11.7), (11.7, 1.0, 1.0)])
def test_post_mode_does_not_depend_on_the_chips(eps, num_threads):
    """Full planes with their caps shield the gap from the chips: with
    silicon chips the mode of the gap stays where it is, and seen from
    the post the modes of the chips do not show (one zero in the scan).
    The probe is no use here: the vertical current of a branch between
    planes is not in the model, and with dielectric chips its terminal
    charges alone drive the modes of the chips."""
    reference = circle_mode(10*UM)
    options = dict(sides=16, gap=10*UM, cells=(16, 14))
    vacuum = post_mode(prepare(PostedPlates(10*UM, **options), num_threads),
                       reference)
    found = post_mode(prepare(PostedPlates(10*UM, eps=eps, **options),
                              num_threads), reference, points=33)
    assert abs(found/vacuum-1) < 1.5e-3
    assert abs(found/reference-1) < 2.5e-3


def test_post_with_silicon_chips_needs_the_coupling_to_the_charges(
        num_threads, monkeypatch):
    """Without the coupling G of the strips to the charges of the planes
    the post drives the modes of the silicon chips: the zero of the
    reactance next to the reference is lost."""
    import metal_aperture_ie.core.bumps as bumps
    reference = circle_mode(10*UM)
    case = PostedPlates(10*UM, gap=10*UM, eps=(11.7, 1.0, 11.7))
    prepared = prepare(case, num_threads)
    grid = np.linspace(0.97, 1.03, 25)*reference

    def zeros():
        values = post_reactance(prepared, grid)
        return [k for k in range(grid.size-1) if values[k]*values[k+1] < 0]
    assert len(zeros()) == 1
    kernels = bumps.vertical_kernels

    def without_coupling(*args):
        G, vertical = kernels(*args)
        return 0*G, vertical
    monkeypatch.setattr(bumps, 'vertical_kernels', without_coupling)
    assert not zeros()


def test_strips_couple_to_the_terminal_charges_of_a_branch(num_threads,
                                                           monkeypatch):
    """With dielectric chips the strips see every charge of the planes
    through G, those of the terminals of a branch too. Entries between
    a branch and the ties, minus what they are without G, against a slow
    sum over the modes: charge of the terminal faces, G between its
    plane and the two ends of the strip, average of psi on the edge."""
    import metal_aperture_ie.core.bumps as bumps
    from metal_aperture_ie.core.planes import plane_impedance
    case = PostedPlates(10*UM, gap=10*UM, eps=(11.7, 1.0, 4.0))
    z1, z2 = case.z_planes
    branches = case.branches()+[ie.LumpedBranch(
        'slot', (330*UM, 262*UM, z1), (352*UM, 262*UM, z1))]
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, branches, m_max=12, n_max=12,
        num_threads=num_threads, bumps=[case.bump])
    frequency = 150e9
    omega = 2*np.pi*frequency
    ties, N = prepared.bump_ties, prepared.num_bases
    with_G, _ = ie.assemble_metal_planes_system(prepared, frequency)
    kernels = bumps.vertical_kernels

    def without_coupling(*args):
        G, vertical = kernels(*args)
        return 0*G, vertical
    monkeypatch.setattr(bumps, 'vertical_kernels', without_coupling)
    without_G, _ = ie.assemble_metal_planes_system(prepared, frequency)
    found = (with_G-without_G)[N:, ties.lower]

    modes = prepared.modal.modes
    tm = modes.is_tm
    kx, ky, kappa, alpha = (v[tm] for v in (modes.kx, modes.ky, modes.kappa,
                                             modes.alpha))
    ids = [plane.index for plane in prepared.planes]
    Z_TE, Z_TM = (Z[np.ix_(ids, ids)][:, :, tm]
                  for Z in plane_impedance(prepared.modal, frequency))
    k2 = (omega/C0)**2                          # vacuum in the gap
    G = Z_TM*k2/(kappa**2-k2)+Z_TE
    edge = np.zeros((ties.lower.size, kappa.size))
    for k, (start, end) in enumerate(ties.segments):
        for sign in (-1, 1):
            phase = kx*start[0]+sign*ky*start[1]
            turn = 0.5*(kx*(end[0]-start[0])+sign*ky*(end[1]-start[1]))
            edge[k] -= 0.5*sign*np.cos(phase+turn)*np.sinc(turn/np.pi)
    # The lower end of a strip is left by the current that goes up.
    edge *= -ties.up[:, None]
    expected = np.zeros(found.shape, dtype=complex)
    for b, terminal in enumerate(prepared.terminals):
        ends = ((prepared.branch_planes[b], terminal.start_faces,
                 -terminal.start_weights),
                (prepared.branch_end_planes[b], terminal.end_faces,
                 terminal.end_weights))
        for plane_id, faces, weights in ends:
            p = ids.index(plane_id)
            charge = sum(w*face_average(prepared.meshes[plane_id], f-1, kx,
                                        ky, 24) for f, w in zip(faces,
                                                                weights))
            expected[b] += edge @ (alpha*charge*(G[p, 0]-G[p, 1])/kappa**2)
    scale = np.abs(expected).max(axis=1)
    assert np.all(scale > 1e-6*np.abs(with_G[N:, ties.lower]).max())
    assert np.all(np.abs(found-expected).max(axis=1) < 1e-8*scale)

