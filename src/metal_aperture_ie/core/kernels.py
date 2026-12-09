"""Python entry points of the Fortran/OpenMP kernels.

Every call into the compiled module ``metal_aperture_ie.core._fortran`` goes
through this module, with an explicit positive number of threads. The number
is chosen once at the entry of a solver by :func:`resolve_num_threads` and
then passed to every kernel and Python thread pool.

The Fortran kernels set the number of OpenMP threads with
``omp_set_num_threads``, a global setting of the OpenMP runtime that persists
after the call; since every call passes its number explicitly, no call
depends on the previous one. BLAS/LAPACK threads (NumPy, SciPy) are not
controlled here: they follow the library defaults and environment variables
(OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS).
"""

import operator
import os

import numpy as np

from . import _fortran

__all__ = ['resolve_num_threads', 'omp_max_threads', 'project_rwg_modes',
           'evaluate_static_ewald_real_block', 'p_tri_num_an',
           'l_tri_num_an']

_INT32_MAX = np.iinfo(np.int32).max


def resolve_num_threads(num_threads=None):
    """Number of threads of a solver call.

    None gives the number of logical CPUs available to the process
    (os.process_cpu_count, which respects the CPU affinity); otherwise a
    positive integer is required.
    """
    if num_threads is None:
        count = getattr(os, 'process_cpu_count', os.cpu_count)()
        return max(1, int(count or 1))
    return _check_num_threads(num_threads)


def _check_num_threads(num_threads):
    if isinstance(num_threads, (bool, np.bool_)):
        raise ValueError('InvalidNumThreads: num_threads must be a positive '
                         'integer.')
    try:
        value = operator.index(num_threads)
    except TypeError:
        raise ValueError('InvalidNumThreads: num_threads must be a positive '
                         'integer.') from None
    if value < 1:
        raise ValueError('InvalidNumThreads: num_threads must be a positive '
                         'integer.')
    return value


def _one_based_ids(ids, name):
    ids = np.asarray(ids)
    if ids.size and (ids.min() < 0 or ids.max() > _INT32_MAX):
        raise ValueError(f'{name}: IDs outside the int32 range.')
    return np.asfortranarray(ids, dtype=np.int32)


def omp_max_threads():
    """omp_get_max_threads() of the OpenMP runtime of the kernels."""
    return _fortran.omp_max_threads()


def project_rwg_modes(triangle_x, triangle_y, opposite_xy, basis_signs, kx,
                      ky, quad_u, quad_v, quad_weights, method_code,
                      phase_threshold, num_threads, crossed=False):
    """RWG-mode projections (project_rwg_modes_openmp): (bx, by, counts),
    bx, by of shape (n_edges, n_modes): bx = int f_x cos(kx x) sin(ky y),
    by = int f_y sin(kx x) cos(ky y); crossed=True (aperture): bx = int f_y
    cos(kx x) sin(ky y), by = int f_x sin(kx x) cos(ky y)."""
    return _fortran.project_rwg_modes(
        triangle_x, triangle_y, opposite_xy, basis_signs, kx, ky, quad_u,
        quad_v, quad_weights, int(method_code), float(phase_threshold),
        1 if crossed else 0, _check_num_threads(num_threads))


def evaluate_static_ewald_real_block(xy, first_target, n_targets, dim_x,
                                     dim_y, alpha, image_p, image_q,
                                     image_sx, image_sy, num_threads,
                                     with_nn=False):
    """Screened real-space Ewald block
    (evaluate_static_ewald_real_block_openmp): (Kdd, Knd, Kdn, Knn,
    seconds); first_target is one-based. Kdd, Knd, Kdn weigh the images by
    sx sy, sy, sx; Knn (with_nn only, otherwise None) by +1, from the same
    evaluations of erfc."""
    return _fortran.evaluate_static_ewald_real_block(
        xy, int(first_target), int(n_targets), float(dim_x), float(dim_y),
        float(alpha), image_p, image_q, image_sx, image_sy,
        _check_num_threads(num_threads), bool(with_nn))


def p_tri_num_an(NN, FP, num_threads):
    """Vacuum scalar-potential matrix between triangles (P_tri_num_an).
    NN: 3-by-nNodes coordinates; FP: 3-by-nFaces one-based node IDs."""
    return _fortran.P_tri_num_an(NN, _one_based_ids(FP, 'FP'),
                                 _check_num_threads(num_threads))


def l_tri_num_an(NN, EP, eps, num_threads):
    """Vacuum vector-potential matrix between full RWGs and half-RWGs
    (L_tri_num_an). NN: 3-by-nNodes coordinates; EP: 4-by-nEdges one-based
    IDs (edge nodes, free node of the first and of the second triangle;
    EP[3] = 0 for a half-RWG, i.e. a single triangle)."""
    return _fortran.L_tri_num_an(NN, _one_based_ids(EP, 'EP'),
                                 _check_num_threads(num_threads), float(eps))


#: Defaults of offset_face_moments. Pairs farther apart than
#: OFFSET_FAR_FACTOR sizes use the 7-by-7 point rule (relative error below
#: 1e-8 there). Nearer pairs: analytic inner integral, outer sub-triangles
#: no larger than OFFSET_REFINEMENT times their distance to the edges of
#: the inner triangle (error below 1e-8 of the parallel-plate term
#: 2 pi zeta A). Coplanar pairs (zeta = 0) are refined
#: OFFSET_COPLANAR_DEPTH times at most, which sets their accuracy (self
#: term: 1.5e-6 at depth 6, 16 times less per two levels).
OFFSET_FAR_FACTOR = 4.0
OFFSET_REFINEMENT = 0.5
OFFSET_MAX_DEPTH = 24
OFFSET_COPLANAR_DEPTH = 6


def offset_face_moments(triangles_t, triangles_s, offsets, weights,
                        num_threads, far_factor=OFFSET_FAR_FACTOR,
                        refinement=OFFSET_REFINEMENT,
                        coplanar_depth=OFFSET_COPLANAR_DEPTH):
    """Moments of 1/R between the faces of two parallel planes
    (offset_face_moments), summed over the vertical offsets (>= 0) with
    the (real) weights: (m00, m10, m01, m11) of shapes (n_t, n_s),
    (n_t, n_s, 2), (n_t, n_s, 2), (n_t, n_s).

    triangles_t, triangles_s: (n, 3, 2) xy of the vertices of the target
    and source faces. m00 = int int 1/R; m10, m01: first moments about the
    centroid of the target and of the source face; m11: of the dot
    product of the two."""
    tri_t = np.asfortranarray(
        np.asarray(triangles_t, dtype=float).transpose(2, 1, 0))
    tri_s = np.asfortranarray(
        np.asarray(triangles_s, dtype=float).transpose(2, 1, 0))
    offsets = np.ascontiguousarray(offsets, dtype=float).ravel()
    weights = np.ascontiguousarray(weights, dtype=float).ravel()
    if np.any(offsets < 0):
        raise ValueError('InvalidOffset: the vertical offsets must be '
                         '>= 0.')
    num_threads = _check_num_threads(num_threads)
    total = None
    coplanar = offsets == 0
    for select, depth in ((coplanar, int(coplanar_depth)),
                          (~coplanar, OFFSET_MAX_DEPTH)):
        if not select.any():
            continue
        part = _fortran.offset_face_moments(
            tri_t, tri_s, offsets[select], weights[select],
            float(far_factor), float(refinement), depth, num_threads)
        total = part if total is None else tuple(
            a+b for a, b in zip(total, part))
    m00, m10, m01, m11 = total
    return m00, m10.transpose(1, 2, 0), m01.transpose(1, 2, 0), m11


def evaluate_offset_lattice_block(xy_t, xy_s, dim_x, dim_y, image_p, image_q,
                                  image_sx, image_sy, step, direct_table,
                                  image_table, num_threads):
    """Radial lattice kernels between two sets of points
    (evaluate_offset_lattice_block): (Kdd, Knd, Kdn, Knn) of shape
    (n_t, n_s), each D(rho) of the pair plus the images weighted by
    sx sy, sy, sx, 1 times F(rho_image). D and F: tables (2, n) of value and slope on the
    grid step*arange(n), cubic Hermite interpolation, zero beyond."""
    return _fortran.evaluate_offset_lattice_block(
        np.asfortranarray(np.asarray(xy_t, dtype=float).T),
        np.asfortranarray(np.asarray(xy_s, dtype=float).T), float(dim_x),
        float(dim_y), image_p, image_q, image_sx, image_sy, float(step),
        np.asfortranarray(direct_table, dtype=float),
        np.asfortranarray(image_table, dtype=float),
        _check_num_threads(num_threads))
