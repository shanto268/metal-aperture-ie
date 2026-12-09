"""Aperture solver on several metal planes (magnetic currents in the slots
of each plane), at one frequency.

Every plane of the PlaneStack is metal, except for the apertures of its
mesh (None: no apertures). The planes split the cavity into cavities
that communicate through the apertures only. Unknowns: the magnetic RWG
coefficients c_p of every plane with apertures, with the convention of
the single-plane solver on each (E = z x M in the apertures), and the
branch currents i:

    [ K      -Q   ] [c]   [ 0   ]
    [ -Q^T   -Z_l ] [i] = [ -V_s]

K is block tridiagonal over the planes. For each cavity mode the block
(p, q) has the weights of planes.aperture_admittance: on the diagonal the
admittances of the two cavities next to the plane, off the diagonal the
transfer admittance of the cavity between two adjacent planes. Each
branch crosses a slot of one plane (Q, Z_l as in aperture.py).

Static completion. 'half_space': that of the single-plane solver on each
plane, with the permittivities next to it (planes far apart compared
with the mesh). 'gap_images' (two planes across one layer): on the side
of the gap the images of the two metal planes are added, coth(kappa d)
and csch(kappa d) expanded in exponentials and truncated where the modal
sum takes over (gap_static.aperture_gap_images), with the static kernels
of static_gap.prepare_aperture_gap_static. A plane without apertures
still images the other one. With it the modal cutoff does not have to
resolve the gap.

near_field 'adaptive' (default with 'gap_images'): the direct kernels of
each plane and its nearest wall images by the adaptive outer rule, as in
metal_planes. Across a thin gap equal aperture fields on the two planes
nearly cancel, and the same-plane terms must be as accurate as the
cross-plane ones.

One plane with the half-space model and the upstream kernels is the
single-plane solver of aperture.py.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from . import kernels
from .aperture import _port_indices
from .assembly import (ASSEMBLY_TIMINGS, SOLVE_TIMINGS, Stopwatch,
                       symmetrize_in_place)
from .cavity import _adjacent_permittivities, enumerate_cavity_modes
from .constants import DEFAULT_MODE_CUTOFF, EPS0, MU0
from .excitation import (branch_voltage_functionals, check_branch_names,
                         series_impedance)
from .gap_static import aperture_asymptote, aperture_gap_images
from .metal_planes import _modal_block, _on_plane, _terminal_plane
from .planes import PlaneStack, aperture_admittance, prepare_plane_modal
from .projection import prepare_aperture_projection
from .static_direct import prepare_static_direct
from .static_gap import (prepare_aperture_gap_static,
                         prepare_static_direct_adaptive,
                         prepare_static_images_adaptive)
from .static_images import add_static, combine_static, prepare_static_images

__all__ = ['AperturePlanesPrepared', 'AperturePlanesSolution',
           'prepare_aperture_planes', 'assemble_aperture_planes_system',
           'solve_aperture_planes']

STATIC_MODELS = (None, 'half_space', 'gap_images')
NEAR_FIELDS = (None, 'upstream', 'adaptive')


@dataclass
class AperturePlane:
    """One plane with apertures."""
    index: int                  # position in stack.z_planes
    mesh: object
    rows: slice                 # its unknowns in the system
    projection: object          # ApertureProjection
    static: object              # StaticCombined (magnetic parities)
    eps_below: complex          # absolute permittivities next to the plane
    eps_above: complex

    @property
    def num_bases(self):
        return self.mesh.num_active_edges


@dataclass
class AperturePlanesPrepared:
    """Frequency-independent data of an aperture problem on several
    planes."""
    stack: object
    planes: tuple               # AperturePlane, those with apertures
    branches: tuple
    branch_planes: np.ndarray   # stack index of the plane of every branch
    modal: object               # PlaneModal
    Q: np.ndarray               # voltage functionals, N-by-Nb
    functional_info: list
    static_model: str
    near_field: str
    gap_images: object          # ApertureGapImages or None
    gap_static: object          # ApertureGapStatic or None
    num_threads: int
    timings: dict = field(default_factory=dict)

    @property
    def num_bases(self):
        return sum(plane.num_bases for plane in self.planes)

    @property
    def num_branches(self):
        return len(self.branches)


@dataclass
class AperturePlanesSolution:
    frequency: float
    # Magnetic RWG coefficients [V] of the planes with apertures, in
    # order (prepared.planes[k].rows).
    rwg_magnetic_current: np.ndarray
    branch_current: np.ndarray          # [A], from start to end
    branch_voltage: np.ndarray          # [V], phi_end - phi_start = Q^T c
    source_branch_ids: np.ndarray
    input_impedance: np.ndarray
    port_admittance: object = None
    relative_residual: float = float('nan')
    reciprocal_condition: float = float('nan')
    symmetry_error: float = float('nan')
    timings: dict = field(default_factory=dict)


def prepare_aperture_planes(meshes, stack, branches,
                            m_max=DEFAULT_MODE_CUTOFF,
                            n_max=DEFAULT_MODE_CUTOFF, num_threads=None,
                            integration_method='hybrid_analytic',
                            integration_order=12, phase_threshold=1.0,
                            image_tolerance=1e-8, static_model=None,
                            near_field=None, gap_tolerance=1e-8):
    """Frequency-independent preparation of the aperture solver on the
    planes of a PlaneStack.

    meshes: one entry per plane of the stack, the TriMesh of its
    apertures at stack.z_planes[p] (built without wall_box) or None for
    a plane without apertures. branches: LumpedBranch list, each crossing
    an aperture of one plane (terminals (x, y, z), or (x, y) when a
    single plane has apertures). static_model: 'half_space' or
    'gap_images' (default for two planes across one layer); near_field:
    'upstream' or 'adaptive' (default with 'gap_images'). gap_tolerance:
    relative truncation of the image series of the gap at the modal
    cutoff.
    """
    num_threads = kernels.resolve_num_threads(num_threads)
    if not isinstance(stack, PlaneStack):
        raise TypeError('stack must be a PlaneStack.')
    if static_model not in STATIC_MODELS or near_field not in NEAR_FIELDS:
        raise ValueError('InvalidOption: static_model must be half_space or '
                         'gap_images, near_field upstream or adaptive.')
    meshes = list(meshes)
    if len(meshes) != stack.num_planes:
        raise ValueError('InvalidMeshes: one mesh (or None) per plane of '
                         'the stack is required.')
    open_planes = [p for p, mesh in enumerate(meshes) if mesh is not None]
    if not open_planes:
        raise ValueError('InvalidMeshes: at least one plane must have '
                         'apertures.')
    for p in open_planes:
        if abs(meshes[p].plane_coordinate-stack.z_planes[p]) > stack.tolerance:
            raise ValueError('MeshNotOnMetalPlane: mesh '
                             f'{p} must lie at stack.z_planes[{p}].')
        if meshes[p].num_wall_edges > 0:
            raise ValueError('WallEdges: an aperture mesh has no RWGs on '
                             'the side walls (build it without wall_box).')
    branches = tuple(branches)
    if not branches:
        raise ValueError('InvalidBranches: at least one branch is required.')
    check_branch_names(branches)
    timings = dict.fromkeys(('functional_seconds', 'projection_seconds',
                             'static_direct_seconds',
                             'static_images_seconds',
                             'static_combine_seconds',
                             'static_gap_seconds'), 0.0)
    watch = Stopwatch(timings)
    modes = enumerate_cavity_modes(stack.dim_x, stack.dim_y, m_max, n_max)
    modal = prepare_plane_modal(stack, modes)
    across_one_layer = (stack.num_planes == 2 and
                        modal.plane_interfaces[1]
                        - modal.plane_interfaces[0] == 1)
    if static_model is None:
        static_model = 'gap_images' if across_one_layer else 'half_space'
    if static_model == 'gap_images' and not across_one_layer:
        raise ValueError('InvalidOption: the gap images need a stack of two '
                         'planes across one layer.')
    if near_field is None:
        near_field = 'adaptive' if static_model == 'gap_images' else 'upstream'

    planes = []
    first = 0
    for p in open_planes:
        mesh = meshes[p]
        watch.lap('functional_seconds')
        projection = prepare_aperture_projection(
            mesh, modes, num_threads, integration_method, integration_order,
            phase_threshold)
        watch.lap('projection_seconds')
        if near_field == 'adaptive':
            direct = prepare_static_direct_adaptive(mesh, num_threads)
            watch.lap('static_direct_seconds')
            images = prepare_static_images_adaptive(
                mesh, stack.dim_x, stack.dim_y, num_threads, image_tolerance,
                parity='magnetic')
        else:
            direct = prepare_static_direct(mesh, num_threads)
            watch.lap('static_direct_seconds')
            images = prepare_static_images(
                mesh, stack.dim_x, stack.dim_y, 'magnetic', num_threads,
                image_tolerance)
        watch.lap('static_images_seconds')
        static = combine_static(direct, images, num_threads)
        del direct, images
        watch.lap('static_combine_seconds')
        eps_below, eps_above = _adjacent_permittivities(stack.single_plane(p))
        planes.append(AperturePlane(
            index=p, mesh=mesh, rows=slice(first, first+mesh.num_active_edges),
            projection=projection, static=static, eps_below=eps_below,
            eps_above=eps_above))
        first += mesh.num_active_edges

    # Voltage functional of every branch on the apertures of its plane.
    Q = np.zeros((first, len(branches)))
    branch_planes = np.empty(len(branches), dtype=np.int64)
    info = []
    by_index = {plane.index: plane for plane in planes}
    for k, branch in enumerate(branches):
        start = _terminal_plane(branch.start, stack, open_planes, branch.name)
        end = _terminal_plane(branch.end, stack, open_planes, branch.name)
        if start != end:
            raise ValueError(f'CrossPlaneBranch: branch {branch.name} joins '
                             'two planes.')
        plane = by_index[start]
        column, details = branch_voltage_functionals(
            plane.mesh, [_on_plane(branch, stack.z_planes[start])])
        Q[plane.rows, k] = column[:, 0]
        branch_planes[k] = start
        info.extend(details)
    watch.lap('functional_seconds')

    gap_images = gap_static = None
    if static_model == 'gap_images':
        kappa_cutoff = min((m_max+1)*np.pi/stack.dim_x,
                           (n_max+1)*np.pi/stack.dim_y)
        gap_images = aperture_gap_images(
            stack.z_planes[1]-stack.z_planes[0], kappa_cutoff, gap_tolerance)
        if gap_images.same_offsets.size or gap_images.cross_offsets.size:
            gap_static = prepare_aperture_gap_static(
                meshes, stack.dim_x, stack.dim_y, gap_images, num_threads,
                image_tolerance)
        watch.lap('static_gap_seconds')
    return AperturePlanesPrepared(
        stack=stack, planes=tuple(planes), branches=branches,
        branch_planes=branch_planes, modal=modal, Q=Q, functional_info=info,
        static_model=static_model, near_field=near_field,
        gap_images=gap_images, gap_static=gap_static,
        num_threads=num_threads, timings=timings)


def _asymptote(prepared, omega):
    """(A_TE, A_TM) over (plane of the stack, plane of the stack, mode):
    the modal weights of the static completion."""
    kappa = prepared.modal.modes.kappa
    size = prepared.stack.num_planes
    if prepared.static_model == 'gap_images':
        return aperture_asymptote(
            prepared.gap_images, kappa, omega,
            *_gap_permittivities(prepared.stack))
    A_TE = np.zeros((size, size, kappa.size), dtype=np.complex128)
    A_TM = np.zeros_like(A_TE)
    for plane in prepared.planes:
        weak = 1j*omega*(plane.eps_below+plane.eps_above)/kappa
        A_TE[plane.index, plane.index] = 2*kappa/(1j*omega*MU0)+weak
        A_TM[plane.index, plane.index] = weak
    return A_TE, A_TM


def _gap_permittivities(stack):
    """Absolute permittivities below plane 0, in the gap and above plane
    1 of a stack of two planes across one layer."""
    eps_below, eps_gap = _adjacent_permittivities(stack.single_plane(0))
    _, eps_above = _adjacent_permittivities(stack.single_plane(1))
    return eps_below, eps_gap, eps_above


def assemble_aperture_planes_system(prepared, frequency, timings=None):
    """System matrix (Fortran order, symmetric) and right-hand side
    [0; -V_s] at one frequency."""
    watch = Stopwatch(timings)
    N, Nb = prepared.num_bases, prepared.num_branches
    omega = 2*np.pi*frequency
    modes = prepared.modal.modes
    Y_TE, Y_TM = aperture_admittance(prepared.modal, frequency)
    A_TE, A_TM = _asymptote(prepared, omega)
    watch.lap('modal_weights_seconds')
    K = np.zeros((N+Nb, N+Nb), dtype=np.complex128, order='F')
    for k, plane_p in enumerate(prepared.planes):
        for plane_q in prepared.planes[k:]:
            p, q = plane_p.index, plane_q.index
            if q-p > 1:
                continue
            weights = np.concatenate([
                Y_TE[p, q]-A_TE[p, q],
                (Y_TM[p, q]-A_TM[p, q])[modes.is_tm]])
            block = np.empty((plane_p.num_bases, plane_q.num_bases),
                             dtype=np.complex128)
            _modal_block(block, plane_p.projection.rows,
                         plane_q.projection.rows, weights)
            K[plane_p.rows, plane_q.rows] = block
            if q != p:
                K[plane_q.rows, plane_p.rows] = block.T
    watch.lap('modal_congruence_seconds')
    for plane in prepared.planes:
        add_static(K[plane.rows, plane.rows], plane.static,
                   4*EPS0/(1j*omega*MU0),
                   1j*omega*2*(plane.eps_below+plane.eps_above)/MU0,
                   prepared.num_threads)
    if prepared.gap_static is not None:
        eps_gap = _gap_permittivities(prepared.stack)[1]
        charge_factor = 1/(2j*np.pi*omega*MU0)
        vector_factor = 1j*omega*eps_gap/(2*np.pi)
        static = prepared.gap_static
        by_index = {plane.index: plane for plane in prepared.planes}
        for (p, q), charge in static.charge.items():
            block = charge_factor*charge+vector_factor*static.vector[(p, q)]
            rows_p, rows_q = by_index[p].rows, by_index[q].rows
            if p == q:
                K[rows_p, rows_p] += block
            else:
                K[rows_p, rows_q] -= block
                K[rows_q, rows_p] -= block.T
    watch.lap('static_seconds')
    K[:N, N:] = -prepared.Q
    K[N:, :N] = -prepared.Q.T
    K[N:, N:] = -np.diag(series_impedance(prepared.branches, frequency))
    watch.lap('branch_seconds')
    symmetrize_in_place(K, prepared.num_threads)
    watch.lap('symmetrize_seconds')
    rhs = np.concatenate([np.zeros(N, dtype=np.complex128),
                          -np.array([b.source_voltage for b in
                                     prepared.branches],
                                    dtype=np.complex128)])
    return K, rhs


def solve_aperture_planes(prepared, frequency, port_branches=None,
                          diagnostic_level=1):
    """Solve the aperture problem on the planes at one frequency (dense
    LU). port_branches and diagnostic_level as in aperture.solve_aperture.
    """
    if diagnostic_level not in (0, 1, 2):
        raise ValueError('InvalidDiagnosticLevel: diagnostic_level must be '
                         '0, 1 or 2.')
    timings = dict.fromkeys(ASSEMBLY_TIMINGS+SOLVE_TIMINGS, 0.0)
    start = time.perf_counter()
    K, rhs = assemble_aperture_planes_system(prepared, frequency, timings)
    timings['assembly_seconds'] = time.perf_counter()-start
    N = prepared.num_bases
    port_ids = (None if port_branches is None
                else _port_indices(prepared.branches, port_branches))
    source_voltage = -rhs[N:]
    source_ids = np.flatnonzero(source_voltage != 0)
    if source_ids.size == 0 and port_ids is None:
        raise ValueError('NoExcitation: no branch has a source voltage and '
                         'no port is requested.')
    symmetry_error = reciprocal_condition = float('nan')
    watch = Stopwatch(timings)
    if diagnostic_level >= 2:
        norm_1 = np.linalg.norm(K, 1)
        symmetry_error = float(np.linalg.norm(K-K.T)
                               / max(np.linalg.norm(K), np.finfo(float).tiny))
    watch.lap('diagnostics_seconds')
    start = time.perf_counter()
    lu, pivots = scipy.linalg.lu_factor(K, overwrite_a=diagnostic_level == 0,
                                        check_finite=False)
    watch.lap('factorization_seconds')
    right = rhs[:, None]
    if port_ids is not None:
        unit = np.zeros((rhs.size, port_ids.size), dtype=np.complex128)
        unit[N+port_ids, np.arange(port_ids.size)] = -1     # -V_s = -1 V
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
        relative_residual = float(np.linalg.norm(K @ solution-rhs)
                                  / max(np.linalg.norm(rhs),
                                        np.finfo(float).tiny))
    del K
    watch.lap('diagnostics_seconds')
    coefficients = solution[:N]
    branch_current = solution[N:]
    with np.errstate(divide='ignore', invalid='ignore'):
        input_impedance = source_voltage[source_ids]/branch_current[source_ids]
    return AperturePlanesSolution(
        frequency=float(frequency), rwg_magnetic_current=coefficients,
        branch_current=branch_current,
        branch_voltage=prepared.Q.T @ coefficients,
        source_branch_ids=source_ids, input_impedance=input_impedance,
        port_admittance=port_admittance, relative_residual=relative_residual,
        reciprocal_condition=reciprocal_condition,
        symmetry_error=symmetry_error, timings=timings)
