"""T8: a bump between two metal planes, as a lumped branch from plane to
plane.

The branch takes its current from terminal faces of the lower plane and
returns it to terminal faces of the upper plane. It has no field of its
own beyond its series impedance.

Structure of the new columns:
* identities with branches inside the planes (two bumps and two such
  branches close a loop), mirror symmetry, reversal;
* the entries against a direct evaluation of the modal series
  (reference_modal), and against the uncompleted series (brute force).

Physics: two full planes in a box close the gap cavity of T7. A post
from plane to plane at the antinode of TM_110 raises that mode by 15 to
30%. The field of the gap modes does not depend on z, so the post is a
Dirichlet boundary of a two-dimensional eigenproblem (reference_post),
at any gap. The chips are vacuum here: no chip mode and no pole of the
box falls near the bump mode, and the reactance seen in series with the
bump grows monotonically through its zero, the resonance.

* Thin gap: the system tends to mixed elements with one more column,
  the terminal face (derivation, section 9). Solved against the post, a
  terminal face of area A is a post of radius 0.314 sqrt(A) on these
  meshes (0.3122, 0.3140, 0.3141 for cells of 75, 37.5 and 18.8 um).
* A post of radius r is the branch in series with the inductance of the
  flux between r and the equivalent radius r_eq of the terminal,
  (mu0 d/(2 pi)) ln(r_eq/r).
* The equivalent radius grows with the gap (the charge of a terminal
  face fringes): from 0.31 sqrt(A) to about sqrt(A) when the gap equals
  the cell. At a given mesh and gap it is one number, found from the
  bump without inductance, and posts of other radii follow from it.
"""

import logging

import numpy as np
import pytest
from scipy.constants import c as C0
from scipy.constants import mu_0 as MU0
from scipy.optimize import brentq

import metal_aperture_ie.core as ie

import reference_modal
from flipchip_cases import UM, TinyFlipChip, TwoPlateBox
from reference_cavity import mixed_element_wavenumbers
from reference_post import post_mesh, post_wavenumbers

logging.getLogger('skfem').setLevel(logging.ERROR)

CUTOFF = 24
THIN_GAP_RADIUS = 0.314             # of a terminal face, in sqrt(area)


class BumpedBox:
    """TwoPlateBox with a bump at the face nearest to the centre."""

    def __init__(self, cells=(8, 7), gap=1*UM, inductance=0.0,
                 reverse=False, eps=(1.0, 1.0, 1.0), chips=(120*UM, 80*UM)):
        self.case = TwoPlateBox(gap=gap, cells=cells, eps=eps, chips=chips)
        self.meshes = self.case.meshes()
        mesh = self.meshes[0]
        centres = mesh.P[mesh.FP-1][:, :, :2].mean(axis=1)
        middle = 0.5*np.array(self.case.box)
        self.face = int(np.argmin(np.hypot(*(centres-middle).T)))
        self.xy = centres[self.face]
        self.area = mesh.face_areas[self.face]
        self.inductance = inductance
        z1, z2 = self.case.stack.z_planes
        ends = [(*self.xy, z1), (*self.xy, z2)]
        if reverse:
            ends.reverse()
        self.branch = ie.LumpedBranch('bump', *ends, L=inductance)

    def prepare(self, num_threads):
        return ie.prepare_metal_planes(
            self.meshes, self.case.stack, [self.branch], m_max=CUTOFF,
            n_max=CUTOFF, num_threads=num_threads)

    def frequency_of(self, kt):
        return C0*kt/(2*np.pi)          # vacuum gap

    @property
    def plain_mode(self):
        a, b = self.case.box
        return self.frequency_of(np.pi*np.hypot(1/a, 1/b))

    def bump_mode(self, num_threads, f_min=1.04, f_max=1.46, points=15):
        """Zero of the reactance in series with the bump, between
        f_min and f_max times TM_110 (one zero: the reactance grows
        from its pole at TM_110 to the next one at TM_310)."""
        prepared = self.prepare(num_threads)

        def impedance(frequency):
            return 1/ie.solve_metal_planes(
                prepared, frequency, port_branches=['bump'],
                reconstruct_current=False).port_admittance[0, 0]

        def reactance(frequency):
            return impedance(frequency).imag
        grid = np.linspace(f_min, f_max, points)*self.plain_mode
        values = np.array([impedance(f) for f in grid])
        assert np.abs(values.real).max() < 1e-6*np.abs(values).max()
        values = values.imag
        assert np.all(np.diff(values) > 0)
        index, = [i for i in range(points-1) if values[i] < 0 < values[i+1]]
        return brentq(reactance, grid[index], grid[index+1], rtol=1e-10)


def thin_gap_mode(box):
    """The bump mode by mixed elements with the terminal column."""
    values = mixed_element_wavenumbers(
        box.meshes[0], terminal=([box.face], [1.0]),
        branch_length=box.inductance/(MU0*box.case.gap))
    floor = 0.5*(2*np.pi*box.plain_mode/C0)**2
    return box.frequency_of(np.sqrt(values[values > floor][0]))


def post_mode(box, radius):
    a, b = box.case.box
    mesh = post_mesh(a, b, box.xy, radius, far_size=20*UM)
    return box.frequency_of(post_wavenumbers(a, b, mesh=mesh, count=1)[0][0])


def post_radius(box, frequency):
    """Radius of the post whose mode is at `frequency`."""
    side = np.sqrt(box.area)
    return np.exp(brentq(
        lambda log_radius: post_mode(box, np.exp(log_radius))-frequency,
        np.log(0.05*side), np.log(1.5*side), xtol=1e-5))


def post_inductance(gap, radius, equivalent_radius):
    return MU0*gap/(2*np.pi)*np.log(equivalent_radius/radius)


# -- references ----------------------------------------------------------

def test_post_reference_without_and_with_refinement():
    """The rectangle alone to 2e-5 of the analytic modes, and the mode
    with a post settled to 2e-4 against a finer mesh."""
    a, b = 600*UM, 500*UM
    exact = np.pi*np.sqrt([1/a**2+1/b**2, 4/a**2+1/b**2, 1/a**2+4/b**2])
    plain, _ = post_wavenumbers(a, b, far_size=25*UM)
    assert np.abs(plain/exact-1).max() < 2e-5
    centre = (0.5*a, 0.5*b)
    coarse = post_wavenumbers(
        a, b, mesh=post_mesh(a, b, centre, 10*UM, 20*UM), count=1)[0][0]
    fine = post_wavenumbers(
        a, b, mesh=post_mesh(a, b, centre, 10*UM, 10*UM, sectors=128),
        count=1)[0][0]
    assert abs(coarse/fine-1) < 2e-4
    assert 1.22 < fine/exact[0] < 1.24         # the post raises TM_110


def test_mixed_elements_with_a_terminal_follow_the_post():
    """The terminal column of the mixed-element reference: a face of
    area A is a post of radius 0.314 sqrt(A), on two meshes."""
    for cells, expected in (((8, 7), 0.3122), ((16, 14), 0.3140)):
        box = BumpedBox(cells=cells)
        radius = post_radius(box, thin_gap_mode(box))
        assert abs(radius/np.sqrt(box.area)-expected) < 5e-4


# -- structure of the bump columns --------------------------------------

def tiny_with_bumps(cutoff, num_threads, **options):
    """TinyFlipChip with two bumps between pad B and pad D and the two
    branches that close the loop inside the planes."""
    case = TinyFlipChip()
    z1, z2 = case.z_planes
    first, second = (36*UM, 21*UM), (46*UM, 30*UM)
    branches = case.branches()+[
        ie.LumpedBranch('bump 1', (*first, z1), (*first, z2)),
        ie.LumpedBranch('bump 2', (*second, z1), (*second, z2)),
        ie.LumpedBranch('lower', (*first, z1), (*second, z1)),
        ie.LumpedBranch('upper', (*first, z2), (*second, z2))]
    cutoff = np.broadcast_to(cutoff, 2)
    prepared = ie.prepare_metal_planes(
        case.meshes(), case.stack, branches, m_max=int(cutoff[0]),
        n_max=int(cutoff[1]), num_threads=num_threads, **options)
    return case, prepared


@pytest.mark.parametrize('static_model', ['layered', 'half_space'])
def test_two_bumps_and_two_branches_close_a_loop(static_model, num_threads):
    """Charges: bump 1 - bump 2 = lower - upper, column by column, so
    the same holds for the columns of the system (no series impedance)."""
    _, prepared = tiny_with_bumps(15, num_threads, static_model=static_model)
    Z, _ = ie.assemble_metal_planes_system(prepared, 5e9)
    N = prepared.num_bases
    bump_1, bump_2, lower, upper = (N+k for k in range(2, 6))
    loop = Z[:, bump_1]-Z[:, bump_2]-Z[:, lower]+Z[:, upper]
    assert np.abs(Z[:N, bump_1]).max() > 0.1*np.abs(Z[:N, lower]).max()
    assert np.abs(loop).max() < 1e-11*np.abs(Z[:, bump_1]).max()
    assert np.abs(Z-Z.T).max() < 1e-12*np.abs(Z).max()


def test_bump_columns_do_not_depend_on_the_cutoff(num_threads):
    """Layered completion at cutoff 15 against the uncompleted series
    across the gap at (64, 54), as in T4, bump rows and columns
    included."""
    _, brute = tiny_with_bumps((64, 54), num_threads,
                               static_model='half_space',
                               near_field='adaptive')
    _, layered = tiny_with_bumps(15, num_threads, static_model='layered')
    reference, _ = ie.assemble_metal_planes_system(brute, 5e9)
    Z, _ = ie.assemble_metal_planes_system(layered, 5e9)
    N = layered.num_bases
    bumps = slice(N+2, N+4)
    for block in (Z[:N, bumps], Z[N:, bumps]):
        assert np.abs(block).max() > 0
    assert np.abs(Z[:, bumps]-reference[:, bumps]).max() < 1e-6*np.abs(
        reference[:, bumps]).max()


def test_branch_columns_against_the_modal_series(num_threads):
    """Entries between RWGs and a bump against the modal series summed
    directly (Gauss rules on the triangles, arbitrary-precision transfer
    impedances). On the plane of a terminal the series converges as the
    inverse square of the cutoff, so it is taken at 48 and 96 and
    extrapolated. The branch inside the lower plane fixes the sign
    convention against upstream."""
    case, prepared = tiny_with_bumps(15, num_threads)
    Z, _ = ie.assemble_metal_planes_system(prepared, 5e9)
    N = prepared.num_bases
    low, high = prepared.plane_slices
    layers = [(layer.z_bot, layer.z_top, layer.eps_r)
              for layer in case.stack.layers]
    for branch, planes in ((2, (0, 1)), (4, (0, 0))):
        terminal = prepared.terminals[branch]
        column = Z[:N, N+branch]
        series = reference_modal.BranchSeries(
            layers, case.stack.dim_x, case.stack.dim_y, 96, 5e9,
            prepared.meshes, case.z_planes,
            (planes[0], terminal.start_face-1),
            (planes[1], terminal.end_face-1))
        picks = [(0, int(np.argmax(np.abs(column[low])))),
                 (1, int(np.argmax(np.abs(column[high])))), (0, 3), (1, 5)]
        scale = np.abs(column).max()
        for plane, basis in picks:
            value = column[(low, high)[plane]][basis]
            coarse = series.entry(plane, basis, cutoff=48)
            fine = series.entry(plane, basis)
            assert abs(fine-value) < 6e-3*scale
            assert abs((4*fine-coarse)/3-value) < 3e-4*scale


def test_mirror_symmetric_stack_gives_opposite_columns(num_threads):
    """Equal chips: the upper plane is the mirror image of the lower
    one and the bump leaves one where it enters the other."""
    box = BumpedBox(eps=(4.0, 1.0, 4.0), chips=(100*UM, 100*UM))
    prepared = box.prepare(num_threads)
    assert prepared.num_branches == 1
    assert prepared.branch_planes[0] != prepared.branch_end_planes[0]
    Z, _ = ie.assemble_metal_planes_system(prepared, 100e9)
    N = prepared.num_bases
    low, high = prepared.plane_slices
    assert np.abs(Z[low, N]).max() > 0
    assert np.abs(Z[low, N]+Z[high, N]).max() < 1e-9*np.abs(Z[low, N]).max()


def test_reversed_bump_is_the_same_element(num_threads):
    """1 V in series with the bump, 100 GHz: source and reference
    direction turn together."""
    currents = []
    for reverse in (False, True):
        box = BumpedBox(reverse=reverse)
        source = ie.LumpedBranch('bump', box.branch.start, box.branch.end,
                                 source_voltage=1.0)
        prepared = ie.prepare_metal_planes(
            box.meshes, box.case.stack, [source], m_max=CUTOFF,
            n_max=CUTOFF, num_threads=num_threads)
        solution = ie.solve_metal_planes(prepared, 100e9,
                                         reconstruct_current=False)
        currents.append(solution.branch_current[0])
    assert abs(currents[0]-currents[1]) < 1e-9*abs(currents[0])
    assert abs(currents[0].real) < 1e-9*abs(currents[0].imag)


def test_distributed_terminals_of_a_bump(num_threads):
    """Terminals spread along a segment: the faces it crosses, weighted
    by the fractions of its length in each. The column of the bump and
    its own entry are the same combinations of those of bumps at the
    single faces."""
    case = TwoPlateBox(gap=10*UM)
    meshes = case.meshes()
    z1, z2 = case.z_planes
    segment = ((250*UM, 230*UM), (330*UM, 262*UM))
    spread = ie.LumpedBranch('spread', (*segment[0], z1), (*segment[0], z2),
                             start_segment=segment, end_segment=segment)

    def system(branches):
        prepared = ie.prepare_metal_planes(
            meshes, case.stack, branches, m_max=12, n_max=12,
            num_threads=num_threads)
        return prepared, ie.assemble_metal_planes_system(prepared, 150e9)[0]
    prepared, Z = system([spread])
    N = prepared.num_bases
    terminal = prepared.terminals[0]
    faces, weights = terminal.start_faces, terminal.start_weights
    assert faces.size >= 3 and abs(weights.sum()-1) < 1e-12
    assert np.array_equal(faces, terminal.end_faces)
    centres = meshes[0].P[meshes[0].FP[faces-1]-1][:, :, :2].mean(axis=1)
    _, single = system([ie.LumpedBranch(f'bump {k}', (*xy, z1), (*xy, z2))
                        for k, xy in enumerate(centres)])
    scale = np.abs(Z[:, N]).max()
    assert np.abs(Z[:N, N]-single[:N, N:] @ weights).max() < 1e-10*scale
    assert abs(Z[N, N]-weights @ single[N:, N:] @ weights) < 1e-10*scale


def test_bump_terminals_must_lie_on_the_metal(num_threads):
    case = TinyFlipChip()
    z1, z2 = case.z_planes
    off = ie.LumpedBranch('bump', (25*UM, 25*UM, z1), (25*UM, 25*UM, z2))
    with pytest.raises(ValueError, match='TerminalTooFar'):
        ie.prepare_metal_planes(
            case.meshes(), case.stack, case.branches()+[off], m_max=6,
            n_max=6, num_threads=num_threads,
            maximum_terminal_distance=1*UM)
    with pytest.raises(ValueError, match='InvalidBranch'):
        ie.LumpedBranch('bump', (25*UM, 25*UM, z1), (25*UM, 25*UM, z1))


# -- physics --------------------------------------------------------------

def test_thin_gap_bump_tends_to_the_mixed_element_one(num_threads):
    """No series inductance, cells of 75 um. The bump mode (26% above
    TM_110) approaches the mixed-element one from above as the gap
    closes."""
    errors = []
    for gap in (1*UM, 0.25*UM, 0.0625*UM):
        box = BumpedBox(gap=gap)
        reference = thin_gap_mode(box)
        assert reference/box.plain_mode > 1.15
        errors.append(box.bump_mode(num_threads)/reference-1)
    assert errors[0] > errors[1] > errors[2] > 0
    assert errors[1] < 0.4*errors[0] and errors[2] < 0.4*errors[1]
    assert errors[2] < 1e-3


def test_thin_gap_bump_of_a_given_radius(num_threads):
    """Gap of 1 um, cells of 75 um, post of 5 um: the branch with the
    inductance from the thin-gap equivalent radius against the post."""
    box = BumpedBox(gap=1*UM)
    equivalent = THIN_GAP_RADIUS*np.sqrt(box.area)
    box = BumpedBox(gap=1*UM,
                    inductance=post_inductance(1*UM, 5*UM, equivalent))
    error = box.bump_mode(num_threads)/post_mode(box, 5*UM)-1
    assert 0 < error < 6e-3


def test_equivalent_radius_of_a_terminal_grows_with_the_gap(num_threads):
    """Bump without inductance on cells of 37.5 um: the radius of the
    post with the same mode, in sqrt(A). This is why a post is not
    modelled by a branch (see test_metal_planes_post)."""
    radii = []
    for gap in (1*UM, 10*UM, 37.5*UM):
        box = BumpedBox(cells=(16, 14), gap=gap)
        radii.append(post_radius(box, box.bump_mode(num_threads))
                     / np.sqrt(box.area))
    assert THIN_GAP_RADIUS < radii[0] < 0.37
    assert 0.52 < radii[1] < 0.62
    assert 0.95 < radii[2] < 1.10
