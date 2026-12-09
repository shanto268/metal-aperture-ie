"""Metal (PEC) solver for several metal planes of a layered cavity, at one
frequency.

The planes of a :class:`~metal_aperture_ie.core.planes.PlaneStack` carry
zero-thickness metallizations, one TriMesh per plane (or None for a plane
without metal). The unknowns are the RWG currents of every plane, in
plane order, followed by the branch currents:

    [ Z_11   Z_12   Z_c1          ] [I_1]   [0  ]
    [ Z_21   Z_22   Z_c2          ] [I_2] = [0  ]
    [ Z_c1^T Z_c2^T Z_l + Z_circ  ] [i  ]   [V_s]

Block (p, q) of the RWG part is the Galerkin matrix of the tangential
electric field at plane p radiated by the currents of plane q,

    Z_pq = B_p^T diag(alpha W_TE[p, q], alpha W_TM[p, q]) B_q,

with B_p the TE/TM rows of the RWGs of plane p (projection) and W the
transfer impedances of planes.plane_impedance. The diagonal blocks are
those of the single-plane solver (metal.py): the high-kt asymptote of the
two half-spaces adjacent to the plane is subtracted from W[p, p] and
restored in closed form by the static completion of that plane. The
off-diagonal blocks are plain modal sums. Their terms decay as
exp(-kt |z_p - z_q|): the sum converges, slowly when the planes are close
(static model 'half_space').

Two metallized planes across one homogeneous layer (a flip-chip gap) use
the static model 'layered' instead: the high-kt asymptote of the
two-plane network (gap_static) is subtracted from every block, cross
blocks included, and restored in closed form: the z images of the
charges in the two interfaces of the gap and the cross-plane direct
terms (static_gap). The modal remainders then decay beyond the scale of
the gap, and the cutoff no longer has to resolve it. With this model the
direct kernels of each plane and its nearest wall images use the
adaptive outer rule of static_gap (near_field 'adaptive'): the
capacitance and the inductance between the
planes are differences between same-plane and cross-plane terms, and
the 7-point outer rule is not accurate enough for them.

The branches couple to the field through the charges of their terminal
faces, as in metal.py; the charge kernel between planes p and q has the
modal weights alpha (W_TM[p, q] - W_TE[p, q])/kt^2. A branch has its
terminals on one plane, or one on each of two planes (a bump: the
current leaves the terminal faces of the first plane and enters those of
the second, with no field of its own beyond its series impedance).

With one metal plane the system is that of metal.py.
"""

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from . import kernels
from . import bumps as bump_model
from .assembly import (ASSEMBLY_TIMINGS, SOLVE_TIMINGS, Stopwatch,
                       symmetrize_in_place)
from .cavity import enumerate_cavity_modes
from .constants import DEFAULT_MODE_CUTOFF, EPS0, MU0
from .excitation import (BranchTerminals, LumpedBranch, _nearest_face,
                         _segment_faces, branch_incidence, check_branch_names,
                         select_terminal_faces, series_impedance)
from .fields import reconstruct_face_density
from .gap_static import gap_image_series, layered_asymptote
from .metal import _port_indices
from .planes import plane_impedance, prepare_plane_modal
from .projection import face_mode_averages, prepare_metal_projection
from .static_direct import MU0_OVER_4PI, prepare_static_direct
from .static_gap import (prepare_gap_static, prepare_static_direct_adaptive,
                         prepare_static_images_adaptive)
from .static_images import add_static, combine_static, prepare_static_images

__all__ = ['MetalPlanesPrepared', 'MetalPlanesSolution',
           'prepare_metal_planes', 'assemble_metal_planes_system',
           'solve_metal_planes']

#: Relative tolerance (of dim_z) to match the height of a branch terminal
#: with a plane.
TERMINAL_PLANE_TOLERANCE = 1e-9
#: Models of the static completion (None: 'layered' for two metallized
#: planes across one layer, otherwise 'half_space').
STATIC_MODELS = (None, 'half_space', 'layered')
#: Direct kernels of each plane (None: 'adaptive' with the layered model,
#: otherwise 'upstream', the kernels of the single-plane solver).
NEAR_FIELDS = (None, 'upstream', 'adaptive')


@dataclass
class PlaneData:
    """Frequency-independent data of one metallized plane.

    charge: [C_a, A_l]^T <psi>, (N + Nbranch)-by-K, the branch rows zero
    for the branches without a terminal on the plane. static: the
    single-plane static kernels over the bases and the columns of
    static_branches (ids of the branches with terminals on the plane).
    """
    index: int                  # position of the plane in the stack
    mesh: object
    rows: slice                 # RWG unknowns of the plane in the system
    projection: object          # MetalProjection
    charge: np.ndarray
    static: object              # StaticCombined
    static_branches: np.ndarray
    eps_below: complex
    eps_above: complex
    incidence: object = None    # [C_a, A_l of static_branches], sparse

    @property
    def num_bases(self):
        return self.mesh.num_active_edges


@dataclass
class MetalPlanesPrepared:
    """Frequency-independent data of a multi-plane metal problem."""
    meshes: tuple
    stack: object
    branches: tuple
    modal: object               # PlaneModal
    planes: tuple               # PlaneData of the metallized planes
    terminals: list
    branch_planes: np.ndarray   # stack index of the plane of every start
    branch_end_planes: np.ndarray           # and of every end terminal
    bump_ties: object           # bumps.BumpTies, None without bumps
    num_threads: int
    timings: dict = field(default_factory=dict)
    static_model: str = 'half_space'
    near_field: str = 'upstream'
    gap_static: object = None   # GapStatic of the layered model

    @property
    def num_bases(self):
        return sum(plane.num_bases for plane in self.planes)

    @property
    def num_branches(self):
        return len(self.branches)

    @property
    def plane_slices(self):
        """Slices of the RWG unknowns of the metallized planes."""
        return tuple(plane.rows for plane in self.planes)


@dataclass
class MetalPlanesSolution:
    frequency: float
    # Electric RWG coefficients [A] of every metallized plane, in plane
    # order (plane_slices of the preparation).
    rwg_electric_current: np.ndarray
    # Branch currents and voltages, with the conventions of MetalSolution.
    branch_current: np.ndarray
    branch_voltage: np.ndarray
    source_branch_ids: np.ndarray
    input_impedance: np.ndarray
    port_admittance: object = None
    # Per metallized plane: Nface-by-3 [A/m], norms and face centres.
    electric_current_density: object = None
    electric_current_density_norm: object = None
    face_centres: object = None
    relative_residual: float = float('nan')
    reciprocal_condition: float = float('nan')
    symmetry_error: float = float('nan')
    timings: dict = field(default_factory=dict)


def _terminal_plane(point, stack, metallized, name):
    """Stack index of the plane of a terminal point (x, y) or (x, y, z)."""
    if point.size == 2:
        if len(metallized) != 1:
            raise ValueError(f'AmbiguousTerminal: branch {name} needs '
                             'terminals (x, y, z) when several planes carry '
                             'metal.')
        return metallized[0]
    distance = np.abs(np.asarray(stack.z_planes)[metallized]-point[2])
    nearest = int(np.argmin(distance))
    if distance[nearest] > TERMINAL_PLANE_TOLERANCE*stack.dim_z:
        raise ValueError(f'TerminalOffPlane: branch {name} has a terminal '
                         'that is not on a metallized plane.')
    return metallized[nearest]


def _on_plane(branch, z):
    """The branch with its terminals at the exact height of the plane."""
    def lift(point):
        return (point[0], point[1], z)

    def lift_segment(segment):
        return None if segment is None else tuple(lift(p) for p in segment)
    return LumpedBranch(
        branch.name, lift(branch.start), lift(branch.end), R=branch.R,
        L=branch.L, invC=branch.invC, source_voltage=branch.source_voltage,
        role=branch.role, start_segment=lift_segment(branch.start_segment),
        end_segment=lift_segment(branch.end_segment))


def prepare_metal_planes(meshes, stack, branches, m_max=DEFAULT_MODE_CUTOFF,
                         n_max=DEFAULT_MODE_CUTOFF, num_threads=None,
                         integration_method='hybrid_analytic',
                         integration_order=12, phase_threshold=1.0,
                         image_tolerance=1e-8,
                         maximum_terminal_distance=0.0, static_model=None,
                         near_field=None, bumps=None):
    """Frequency-independent preparation of the multi-plane metal solver.

    meshes: one TriMesh per plane of the stack, at stack.z_planes (None
    for a plane without metal; wall_box for the contact with the side
    walls); branches: LumpedBranch list, terminals given as (x, y, z)
    when several planes carry metal (start and end on different planes:
    a branch without a field of its own, which may be vertical).
    bumps: Bump list, round posts between the two metallized planes,
    each cut along the same polygon at the post (bump_polygon).
    static_model, near_field: see STATIC_MODELS and NEAR_FIELDS. The other
    options are those of prepare_metal; image_tolerance also truncates
    the z-image series of the layered model.
    """
    num_threads = kernels.resolve_num_threads(num_threads)
    if static_model not in STATIC_MODELS:
        raise ValueError('InvalidOption: static_model must be one of '
                         f'{STATIC_MODELS}.')
    if near_field not in NEAR_FIELDS:
        raise ValueError('InvalidOption: near_field must be one of '
                         f'{NEAR_FIELDS}.')
    branches = tuple(branches)
    if not branches:
        raise ValueError('InvalidBranches: at least one branch is required.')
    check_branch_names(branches)
    meshes = tuple(meshes)
    if len(meshes) != stack.num_planes:
        raise ValueError('InvalidMeshes: one mesh (or None) per plane of '
                         'the stack is required.')
    metallized = [p for p, mesh in enumerate(meshes) if mesh is not None]
    if not metallized:
        raise ValueError('InvalidMeshes: at least one plane must carry '
                         'metal.')
    for p in metallized:
        if abs(meshes[p].plane_coordinate-stack.z_planes[p]) > stack.tolerance:
            raise ValueError('MeshNotOnMetalPlane: mesh '
                             f'{p} must lie at stack.z_planes[{p}].')
    timings = dict.fromkeys(('projection_seconds', 'charge_seconds',
                             'static_direct_seconds',
                             'static_images_seconds',
                             'static_combine_seconds',
                             'static_gap_seconds'), 0.0)
    watch = Stopwatch(timings)
    modes = enumerate_cavity_modes(stack.dim_x, stack.dim_y, m_max, n_max)
    modal = prepare_plane_modal(stack, modes)
    across_one_layer = (len(metallized) == 2 and
                        modal.plane_interfaces[metallized[1]]
                        - modal.plane_interfaces[metallized[0]] == 1)
    if static_model is None:
        static_model = 'layered' if across_one_layer else 'half_space'
    if static_model == 'layered' and not across_one_layer:
        raise ValueError('InvalidOption: the layered static model needs two '
                         'metallized planes across one layer.')
    if near_field is None:
        near_field = 'adaptive' if static_model == 'layered' else 'upstream'
    direct_kernels = (prepare_static_direct_adaptive
                      if near_field == 'adaptive' else prepare_static_direct)

    # Planes of the terminals of every branch. A branch from one plane
    # to another (a bump) has one terminal on each.
    branch_planes = np.empty(len(branches), dtype=np.int64)
    branch_end_planes = np.empty(len(branches), dtype=np.int64)
    for k, branch in enumerate(branches):
        branch_planes[k] = _terminal_plane(branch.start, stack, metallized,
                                           branch.name)
        branch_end_planes[k] = _terminal_plane(branch.end, stack, metallized,
                                               branch.name)
    between = branch_planes != branch_end_planes

    bumps = list(bumps or ())
    if bumps and not across_one_layer:
        raise ValueError('InvalidOption: bumps need two metallized planes '
                         'across one layer.')
    planes, terminals, first = [], [None]*len(branches), 0
    bump_ends, rims, caps = {}, [], []
    for p in metallized:
        mesh = meshes[p]
        if bumps:
            mesh, rim, cap = bump_model.activate_rims(mesh, bumps)
            rims.append(rim)
            caps.append(cap)
        z = stack.z_planes[p]
        background = stack.single_plane(p)
        projection = prepare_metal_projection(
            mesh, modes, num_threads, integration_method, integration_order,
            phase_threshold)
        watch.lap('projection_seconds')
        own = np.flatnonzero((branch_planes == p) | (branch_end_planes == p))
        inside = own[~between[own]]
        own_terminals = select_terminal_faces(
            mesh, [_on_plane(branches[k], z) for k in inside],
            maximum_terminal_distance)
        for k, terminal in zip(inside, own_terminals):
            terminals[k] = terminal
        A_own = None
        if own.size and not np.any(between[own]):
            A_own = branch_incidence(mesh.num_faces, own_terminals)
        elif own.size:
            columns = {k: branch_incidence(mesh.num_faces, [terminal])
                       for k, terminal in zip(inside, own_terminals)}
            for k in own[between[own]]:
                at_start = branch_planes[k] == p
                faces, weights, distance = _bump_terminal(
                    mesh, branches[k], z, at_start, maximum_terminal_distance)
                bump_ends[(k, at_start)] = (faces, weights, distance)
                columns[k] = sp.csc_matrix(
                    ((-1.0 if at_start else 1.0)*weights,
                     (faces-1, np.zeros(faces.size, dtype=np.int64))),
                    shape=(mesh.num_faces, 1))
            A_own = sp.hstack([columns[k] for k in own], format='csc')
        charge = _charge_projection(mesh, modes, A_own, own, len(branches),
                                    num_threads)
        watch.lap('charge_seconds')
        direct = direct_kernels(mesh, num_threads, extra_incidence=A_own)
        watch.lap('static_direct_seconds')
        if near_field == 'adaptive':
            images = prepare_static_images_adaptive(
                mesh, stack.dim_x, stack.dim_y, num_threads,
                image_tolerance, extra_incidence=A_own)
        else:
            images = prepare_static_images(
                mesh, stack.dim_x, stack.dim_y, 'electric', num_threads,
                image_tolerance, extra_incidence=A_own)
        watch.lap('static_images_seconds')
        static = combine_static(direct, images, num_threads)
        del direct, images
        watch.lap('static_combine_seconds')
        below, above = _adjacent_eps_r(background)
        incidence = mesh.Matrix_C[:, mesh.active_edges-1]
        if A_own is not None:
            incidence = sp.hstack([incidence, sp.csc_matrix(A_own)])
        planes.append(PlaneData(
            index=p, mesh=mesh,
            rows=slice(first, first+mesh.num_active_edges),
            projection=projection, charge=charge, static=static,
            static_branches=own, eps_below=EPS0*below, eps_above=EPS0*above,
            incidence=sp.csc_matrix(incidence)))
        first += mesh.num_active_edges
    gap_static = None
    if static_model == 'layered':
        layer = modal.plane_interfaces[metallized[0]]
        images = gap_image_series(
            planes[0].eps_below/EPS0, modal.eps_r[layer],
            planes[1].eps_above/EPS0, modal.thickness[layer],
            tolerance=image_tolerance)
        gap_static = prepare_gap_static(
            [plane.mesh for plane in planes],
            [plane.incidence for plane in planes], stack.dim_x, stack.dim_y,
            images, num_threads, image_tolerance)
        watch.lap('static_gap_seconds')
    for k in np.flatnonzero(between):
        start_faces, start_weights, start_distance = bump_ends[(k, True)]
        end_faces, end_weights, end_distance = bump_ends[(k, False)]
        terminals[k] = BranchTerminals(
            name=branches[k].name,
            start_face=int(start_faces[np.argmax(start_weights)]),
            end_face=int(end_faces[np.argmax(end_weights)]),
            start_distance=start_distance, end_distance=end_distance,
            start_faces=start_faces, start_weights=start_weights,
            end_faces=end_faces, end_weights=end_weights)
    bump_ties = None
    if bumps:
        low, high = planes
        meshes = list(meshes)
        meshes[low.index], meshes[high.index] = low.mesh, high.mesh
        bump_ties = bump_model.tie_rims(
            bumps, (low.mesh, high.mesh), rims, caps,
            (low.rows.start, high.rows.start),
            stack.z_planes[high.index]-stack.z_planes[low.index],
            (stack.dim_x, stack.dim_y))
        bump_ties = dataclasses.replace(bump_ties, lines=bump_model.rim_lines(
            bump_ties, planes, modal.modes.kappa))
    return MetalPlanesPrepared(
        meshes=meshes, stack=stack, branches=branches, modal=modal,
        planes=tuple(planes), terminals=terminals,
        branch_planes=branch_planes, branch_end_planes=branch_end_planes,
        bump_ties=bump_ties, num_threads=num_threads,
        timings=timings, static_model=static_model, near_field=near_field,
        gap_static=gap_static)


def _bump_terminal(mesh, branch, z, at_start, maximum_distance):
    """One-based faces, weights and distance from the metal of the
    terminal of a branch between two planes that lies on this mesh."""
    point, segment = ((branch.start, branch.start_segment) if at_start
                      else (branch.end, branch.end_segment))
    if segment is not None:
        faces, weights = _segment_faces(mesh, segment, branch.name)
        return faces, weights, 0.0
    face, distance = _nearest_face(mesh, np.array([point[0], point[1], z]))
    if distance > maximum_distance:
        raise ValueError(f'TerminalTooFar: branch {branch.name} has a '
                         'terminal farther than maximum_distance from the '
                         'metal.')
    return np.array([face]), np.array([1.0]), distance


def _adjacent_eps_r(background):
    """Relative permittivities of the layers just below and above the
    plane of a LayeredBackground."""
    z = background.z_metal
    tolerance = background.tolerance
    below = [layer.eps_r for layer in background.layers
             if abs(layer.z_top-z) <= tolerance]
    above = [layer.eps_r for layer in background.layers
             if abs(layer.z_bot-z) <= tolerance]
    return below[0], above[0]


def _charge_projection(mesh, modes, A_own, own, num_branches, num_threads,
                       mode_block_size=64):
    """[C_a, A_l]^T <psi> of one plane, (N + Nbranch)-by-K: the branch
    rows of the branches `own` from their incidence columns A_own, the
    other branch rows zero."""
    N = mesh.num_active_edges
    incidence = mesh.Matrix_C[:, mesh.active_edges-1]
    if A_own is not None:
        incidence = sp.hstack([incidence, sp.csc_matrix(A_own)],
                              format='csc')
    incidence_T = sp.csc_matrix(incidence).T.tocsr()
    target = np.concatenate([np.arange(N), N+np.asarray(own)])
    out = np.zeros((N+num_branches, modes.num_modes))
    for first in range(0, modes.num_modes, mode_block_size):
        block = np.arange(first, min(first+mode_block_size, modes.num_modes))
        out[np.ix_(target, block)] = np.asarray(
            incidence_T @ face_mode_averages(mesh, modes, num_threads, block))
    return out


def _half_space_asymptote(plane, kappa, omega):
    """High-kt asymptote of the self impedance of a plane (the model of
    cavity.high_kt_impedance): the two half-spaces adjacent to it."""
    vector_term = 1j*omega*MU0/(2*kappa)
    scalar_term = kappa/(1j*omega*(plane.eps_below+plane.eps_above))
    return vector_term, vector_term+scalar_term


def _modal_remainders(prepared, frequency):
    """W_TE, W_TM over (metallized plane, metallized plane, mode): the
    transfer impedances, minus the asymptote restored by the static
    completion."""
    omega = 2*np.pi*frequency
    Z_TE, Z_TM = plane_impedance(prepared.modal, frequency)
    ids = [plane.index for plane in prepared.planes]
    W_TE = Z_TE[np.ix_(ids, ids)]
    W_TM = Z_TM[np.ix_(ids, ids)]
    kappa = prepared.modal.modes.kappa
    if prepared.static_model == 'layered':
        asymptote_TE, asymptote_TM = layered_asymptote(
            prepared.gap_static.images, kappa, omega)
        return W_TE-asymptote_TE, W_TM-asymptote_TM
    for k, plane in enumerate(prepared.planes):
        asymptote_TE, asymptote_TM = _half_space_asymptote(plane, kappa,
                                                           omega)
        W_TE[k, k] -= asymptote_TE
        W_TM[k, k] -= asymptote_TM
    return W_TE, W_TM


def _gap_charge_blocks(prepared, omega):
    """Charge kernels of the layered model in impedance units, with their
    factors s_pq/(j omega): {(p, q): block over [RWGs, own branches] of
    planes p and q}, p <= q."""
    gap = prepared.gap_static
    factor = 1/(1j*omega*4*np.pi*EPS0)
    return {pair: factor*gap.images.scales[pair]*gap.charge[pair]
            for pair in gap.charge}


def _modal_block(target, rows_p, rows_q, weights):
    """target[...] = rows_p^T diag(weights) rows_q (real rows, complex
    weights): two real GEMMs, as assembly.modal_congruence_into."""
    target.real = rows_p.T @ (weights.real[:, None]*rows_q)
    target.imag = rows_p.T @ (weights.imag[:, None]*rows_q)
    return target


def _charge_block(charge_p, charge_q, weights, columns, mode_block_size=64):
    """charge_p diag(weights) charge_q[columns]^T, by blocks of modes."""
    out = np.zeros((charge_p.shape[0], columns.size), dtype=np.complex128)
    for first in range(0, weights.size, mode_block_size):
        block = slice(first, min(first+mode_block_size, weights.size))
        out += charge_p[:, block] @ (weights[block, None]
                                     * charge_q[columns, block].T)
    return out


def _bump_modal(prepared, frequency):
    """(Z_TE, Z_TM) between the two metallized planes and k^2 of the gap
    at a frequency, for the modal terms of the bumps."""
    ids = [plane.index for plane in prepared.planes]
    Z_TE, Z_TM = plane_impedance(prepared.modal, frequency)
    k2_gap = (2*np.pi*frequency)**2*MU0*prepared.planes[0].eps_above
    return (Z_TE[np.ix_(ids, ids)], Z_TM[np.ix_(ids, ids)]), k2_gap


def bump_inductance(prepared, frequency):
    """Partial inductances [H] of the strips of the bumps at a frequency,
    K-by-K in the order of prepared.bump_ties: those of free space, the
    images in the side walls and the modal remainder of the box."""
    ties = prepared.bump_ties
    modes = prepared.modal.modes
    impedances, k2_gap = _bump_modal(prepared, frequency)
    z = prepared.stack.z_planes
    gap = z[prepared.planes[1].index]-z[prepared.planes[0].index]
    return ties.inductance+bump_model.strip_modal_inductance(
        ties, modes.alpha, modes.kappa, impedances, 2*np.pi*frequency,
        k2_gap, gap)


def assemble_metal_planes_system(prepared, frequency, timings=None,
                                 symmetrize=True, tie=True):
    """System matrix (Fortran order) and right-hand side [0; V_s] of the
    multi-plane metal problem at one frequency.

    symmetrize=True (the solver): the plane blocks (p, q), p < q, are
    computed once and mirrored, and the matrix is symmetrized as in
    metal.assemble_metal_system. symmetrize=False: every block is
    computed on its own and nothing is symmetrized (a check of the
    reciprocity of the assembly). tie=False: the half-RWGs of the rims
    of the bumps are left untied, without the strips (a check of their
    entries). timings: as in assemble_metal_system.
    """
    watch = Stopwatch(timings)
    N, Nb = prepared.num_bases, prepared.num_branches
    modes = prepared.modal.modes
    omega = 2*np.pi*frequency
    W_TE, W_TM = _modal_remainders(prepared, frequency)
    watch.lap('modal_weights_seconds')
    Z = np.zeros((N+Nb, N+Nb), dtype=np.complex128, order='F')
    planes = prepared.planes
    # RWG blocks: modal congruences.
    for p, plane_p in enumerate(planes):
        for q, plane_q in enumerate(planes):
            if symmetrize and q < p:
                Z[plane_p.rows, plane_q.rows] = Z[plane_q.rows,
                                                  plane_p.rows].T
                continue
            _modal_block(Z[plane_p.rows, plane_q.rows],
                         plane_p.projection.rows, plane_q.projection.rows,
                         np.concatenate([modes.alpha*W_TE[p, q],
                                         modes.alpha*W_TM[p, q]]))
    ties = prepared.bump_ties
    if ties is not None:
        bump_model.rim_face_charges(Z, planes, ties, modes.alpha,
                                    modes.kappa, W_TE, W_TM)
    watch.lap('modal_congruence_seconds')
    # Static completion of every plane (the two half-spaces adjacent to
    # it), then the z images and the cross-plane terms of the layered
    # model.
    factors = []
    for plane in planes:
        s = 2*EPS0/(plane.eps_below+plane.eps_above)
        a, b = s/(1j*omega), 1j*omega
        factors.append(a)
        add_static(Z[plane.rows, plane.rows], plane.static, a, b,
                   prepared.num_threads)
    layered = prepared.static_model == 'layered'
    if layered:
        gap_charge = _gap_charge_blocks(prepared, omega)
        sizes = [plane.num_bases for plane in planes]
        for p, plane in enumerate(planes):
            Z[plane.rows, plane.rows] += gap_charge[(p, p)][:sizes[p],
                                                            :sizes[p]]
        cross = (gap_charge[(0, 1)][:sizes[0], :sizes[1]]
                 + 1j*omega*MU0_OVER_4PI*prepared.gap_static.vector)
        Z[planes[0].rows, planes[1].rows] += cross
        Z[planes[1].rows, planes[0].rows] += cross.T
    watch.lap('static_seconds')
    # Branch columns of the charge block: modal remainder + static.
    branch_ids = np.arange(Nb)
    kt2 = modes.kx**2+modes.ky**2
    columns = np.zeros((N+Nb, Nb), dtype=np.complex128)
    for p, plane_p in enumerate(planes):
        Np = plane_p.num_bases
        target = np.concatenate([np.arange(plane_p.rows.start,
                                           plane_p.rows.stop), N+branch_ids])
        for q, plane_q in enumerate(planes):
            weights = modes.alpha*(W_TM[p, q]-W_TE[p, q])/kt2
            columns[target] += _charge_block(
                plane_p.charge, plane_q.charge, weights,
                plane_q.num_bases+branch_ids)
        own = plane_p.static_branches
        if own.size:
            static_columns = factors[p]*plane_p.static.C
            if layered:
                static_columns = static_columns+gap_charge[(p, p)][:, Np:]
            columns[np.ix_(np.arange(plane_p.rows.start, plane_p.rows.stop),
                           own)] += static_columns[:Np]
            columns[np.ix_(N+own, own)] += static_columns[Np:]
    if layered:
        # Terminal charges of the branches against the other plane.
        block = gap_charge[(0, 1)]
        own_0, own_1 = (plane.static_branches for plane in planes)
        rows_0 = np.arange(planes[0].rows.start, planes[0].rows.stop)
        rows_1 = np.arange(planes[1].rows.start, planes[1].rows.stop)
        columns[np.ix_(rows_0, own_1)] += block[:sizes[0], sizes[1]:]
        columns[np.ix_(rows_1, own_0)] += block[sizes[0]:, :sizes[1]].T
        columns[np.ix_(N+own_0, own_1)] += block[sizes[0]:, sizes[1]:]
        columns[np.ix_(N+own_1, own_0)] += block[sizes[0]:, sizes[1]:].T
    Z[:N, N:] = columns[:N]
    Z[N:, :N] = columns[:N].T
    Z[N:, N:] = (0.5*(columns[N:]+columns[N:].T) if symmetrize
                 else columns[N:])
    Z[N:, N:] += np.diag(series_impedance(prepared.branches, frequency))
    if ties is not None and tie:
        impedances, k2_gap = _bump_modal(prepared, frequency)
        z = prepared.stack.z_planes
        bump_model.tie_system(
            Z, ties, omega,
            bump_model.strip_modal_inductance(
                ties, modes.alpha, modes.kappa, impedances, omega, k2_gap,
                z[planes[1].index]-z[planes[0].index]),
            bump_model.strip_charge_coupling(
                planes, ties, modes.alpha, modes.kappa, impedances, omega,
                k2_gap, z[planes[1].index]-z[planes[0].index], N,
                Z.shape[0]))
    watch.lap('branch_seconds')
    if symmetrize:
        symmetrize_in_place(Z, prepared.num_threads)
    watch.lap('symmetrize_seconds')
    rhs = np.concatenate([np.zeros(N, dtype=np.complex128),
                          np.array([b.source_voltage for b in
                                    prepared.branches], dtype=np.complex128)])
    watch.lap('branch_seconds')
    return Z, rhs


def solve_metal_planes(prepared, frequency, port_branches=None,
                       reconstruct_current=True, diagnostic_level=1):
    """Solve the multi-plane metal problem at one frequency (dense LU).

    The options and the conventions of the result are those of
    metal.solve_metal; the current densities are lists with one entry per
    metallized plane.
    """
    if diagnostic_level not in (0, 1, 2):
        raise ValueError('InvalidDiagnosticLevel: diagnostic_level must be '
                         '0, 1 or 2.')
    timings = dict.fromkeys(ASSEMBLY_TIMINGS+SOLVE_TIMINGS, 0.0)
    start = time.perf_counter()
    Z, rhs = assemble_metal_planes_system(prepared, frequency, timings)
    timings['assembly_seconds'] = time.perf_counter()-start
    N = prepared.num_bases
    port_ids = (None if port_branches is None
                else _port_indices(prepared.branches, port_branches))
    source_voltage = rhs[N:]
    source_ids = np.flatnonzero(source_voltage != 0)
    if source_ids.size == 0 and port_ids is None:
        raise ValueError('NoExcitation: no branch has a source voltage and '
                         'no port is requested.')
    symmetry_error = reciprocal_condition = float('nan')
    watch = Stopwatch(timings)
    if diagnostic_level >= 2:
        norm_1 = np.linalg.norm(Z, 1)
        symmetry_error = float(np.linalg.norm(Z-Z.T)
                               / max(np.linalg.norm(Z), np.finfo(float).tiny))
    watch.lap('diagnostics_seconds')
    start = time.perf_counter()
    lu, pivots = scipy.linalg.lu_factor(Z, overwrite_a=diagnostic_level == 0,
                                        check_finite=False)
    watch.lap('factorization_seconds')
    right = rhs[:, None]
    if port_ids is not None:
        unit = np.zeros((rhs.size, port_ids.size), dtype=np.complex128)
        unit[N+port_ids, np.arange(port_ids.size)] = 1
        right = np.column_stack([rhs, unit])
    columns = scipy.linalg.lu_solve((lu, pivots), right, check_finite=False)
    watch.lap('substitution_seconds')
    timings['solve_seconds'] = time.perf_counter()-start
    solution = columns[:, 0]
    port_admittance = (columns[N+port_ids, 1:] if port_ids is not None
                       else None)
    if diagnostic_level >= 2:
        reciprocal_condition = float(scipy.linalg.lapack.zgecon(
            lu, norm_1, norm='1')[0])
    del lu
    relative_residual = float('nan')
    if diagnostic_level >= 1:
        relative_residual = float(np.linalg.norm(Z @ solution-rhs)
                                  / max(np.linalg.norm(rhs),
                                        np.finfo(float).tiny))
    del Z
    watch.lap('diagnostics_seconds')
    ties = prepared.bump_ties
    if ties is not None:
        bump_model.expand_ties(solution, ties)
    branch_current = solution[N:]
    branch_voltage = source_voltage-series_impedance(
        prepared.branches, frequency)*branch_current
    result = MetalPlanesSolution(
        frequency=float(frequency), rwg_electric_current=solution[:N],
        branch_current=branch_current, branch_voltage=branch_voltage,
        source_branch_ids=source_ids,
        input_impedance=source_voltage[source_ids]/branch_current[source_ids],
        port_admittance=port_admittance, relative_residual=relative_residual,
        reciprocal_condition=reciprocal_condition,
        symmetry_error=symmetry_error, timings=timings)
    if reconstruct_current:
        densities = [reconstruct_face_density(plane.mesh,
                                              solution[plane.rows])
                     for plane in prepared.planes]
        result.electric_current_density = [d[0] for d in densities]
        result.electric_current_density_norm = [d[1] for d in densities]
        result.face_centres = [d[2] for d in densities]
    return result
