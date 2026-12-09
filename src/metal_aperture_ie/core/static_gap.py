"""Static kernels of two metal planes across a homogeneous gap: z images
of the charges and cross-plane terms of the static completion.

The auxiliary kernels of gap_static (docs/flipchip-derivation.md,
sections 4 to 7) are, for each pair of planes (p, q), sums over vertical
offsets zeta_n of w_n/R_n, R_n = sqrt(rho^2 + zeta_n^2), with the images
of every source in the four side walls. Three parts:

* direct cell, sum_n w_n/R_n between the faces: Fortran kernel
  offset_face_moments (analytic inner integral, outer rule refined
  towards the projected edges of the inner triangle). The two choices of
  the outer triangle are averaged, so a block and its transpose come from
  the same numbers;
* real-space lattice, on the 7-point samples of the faces: the wall
  images of F(rho) = sum_n w_n erfc(eta R_n)/R_n and, in the direct cell,
  -sum_n w_n erf(eta R_n)/R_n, both from radial tables (Fortran kernel
  evaluate_offset_lattice_block). The faces close to a wall get the
  accurate integrals against their nearest images instead of the samples
  (near-wall corrections);
* reciprocal space: Gram matrices over the Ewald modes of static_images
  with the weights sum_n w_n E(g, zeta_n) (gap_static.screened_spectrum).

Parities as in static_images: charges DD, x currents ND, y currents DN.
Units as there: the kernels lack 1/(4 pi eps0) (charges) and mu0/(4 pi)
(currents).

prepare_static_direct_adaptive gives the direct kernels of one plane
(static_direct.StaticDirect) from the same face integrals at zero offset.
The 7-point outer rule of the upstream kernels errs by 0.5% on the self
term of a face and by 0.2 to 0.4% on adjacent faces; across a gap thinner
than the mesh this error is amplified by (mesh size)/(gap) in the
capacitance and the inductance between the planes, which are differences
between same-plane and cross-plane terms.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.special import erf, erfc, erfcinv

from . import kernels
from .constants import EPS0
from .gap_static import screened_spectrum
from .static_direct import MU0_OVER_4PI, StaticDirect
from .static_images import (MODE_BLOCK, POINT_BLOCK, _evaluate_modes,
                            prepare_ewald_data, prepare_static_images,
                            prepare_static_quadrature)

__all__ = ['GapStatic', 'prepare_gap_static', 'plane_incidences',
           'prepare_static_direct_adaptive', 'face_potential',
           'radial_tables', 'ApertureGapStatic',
           'prepare_aperture_gap_static']

#: Parities of the wall images: 'electric' (current and charge on metal:
#: charges DD, x ND, y DN) or 'magnetic' (magnetic current of an
#: aperture: charges NN, x DN, y ND), as in static_images.
PARITIES = ('electric', 'magnetic')

#: Nodes of the radial tables per smallest vertical offset (cubic Hermite
#: interpolation: relative error about 1e-10).
RADIAL_RESOLUTION = 128
#: The image table ends where erfc(eta rho) falls below this fraction of
#: the image tolerance.
IMAGE_TABLE_MARGIN = 1e-2

_PAIRS = ((0, 0), (0, 1), (1, 1))
#: Lattice cells next to the cavity: (p, q, sx, sy) of the mirror images
#: in the walls x = 0, x = a, y = 0, y = b and in the four corners.
_NEAR_CELLS = ((0, 0, -1, 1), (1, 0, -1, 1), (0, 0, 1, -1), (0, 1, 1, -1),
               (0, 0, -1, -1), (1, 0, -1, -1), (0, 1, -1, -1),
               (1, 1, -1, -1))


@dataclass(frozen=True)
class GapStatic:
    """Static kernels of two planes across a gap, vacuum units.

    charge[(p, q)]: over [RWGs, extra columns] of planes p and q, without
    1/(4 pi eps0); for p = q the z images only (the in-plane direct term
    is the single-plane static completion). vector: cross-plane kernel
    over the RWGs of planes 0 and 1, without mu0/(4 pi).
    """
    charge: dict
    vector: np.ndarray
    images: object              # GapImages
    ewald: object               # EwaldData
    timings: dict = field(default_factory=dict)


# --- geometry of a plane ----------------------------------------------------

@dataclass(frozen=True)
class _PlaneGeometry:
    """Faces, incidence and samples of one plane.

    triangles: Nface-by-3-by-2; G0, G1x, G1y: Nface-by-N maps of the RWG
    halves, f = G0 (rho - g) - G1 on a face with centroid g (G0 =
    sigma/(2 A), G1 = sigma (v - g)/(2 A), v the opposite vertex).
    """
    mesh: object
    triangles: np.ndarray
    areas: np.ndarray
    incidence: sp.csc_matrix
    num_bases: int
    G0: sp.csc_matrix
    G1x: sp.csc_matrix
    G1y: sp.csc_matrix
    quadrature: object          # StaticQuadrature


def _half_maps(mesh, triangles):
    present = mesh.support_faces > 0
    basis, _ = np.nonzero(present)
    faces = mesh.support_faces[present]-1
    sigma = mesh.support_signs[present]
    opposite = mesh.P[mesh.support_opposite[present]-1][:, :2]
    local = opposite-triangles[faces].mean(axis=1)
    scale = sigma/(2*mesh.face_areas[faces])
    shape = (mesh.num_faces, mesh.num_active_edges)
    return tuple(sp.csc_matrix((values, (faces, basis)), shape=shape)
                 for values in (scale, scale*local[:, 0], scale*local[:, 1]))


def _plane_geometry(mesh, incidence=None):
    triangles = np.ascontiguousarray(mesh.P[mesh.FP-1][:, :, :2])
    rwg_incidence = mesh.Matrix_C[:, mesh.active_edges-1]
    if incidence is None:
        incidence = rwg_incidence
    incidence = sp.csc_matrix(incidence)
    if incidence.shape[0] != mesh.num_faces:
        raise ValueError('InvalidIncidence: one row per face is required.')
    G0, G1x, G1y = _half_maps(mesh, triangles)
    return _PlaneGeometry(
        mesh=mesh, triangles=triangles, areas=mesh.face_areas,
        incidence=incidence, num_bases=mesh.num_active_edges, G0=G0,
        G1x=G1x, G1y=G1y,
        quadrature=prepare_static_quadrature(mesh, incidence))


def plane_incidences(prepared):
    """Face incidences [C_a, A_l] of the metallized planes of a
    MetalPlanesPrepared (RWG charges and terminal charges of the branches
    of each plane)."""
    return [plane.incidence for plane in prepared.planes]


def _congruence(left, matrix, right):
    """left^T matrix right for sparse left, right and a dense matrix."""
    half = np.asarray(left.T @ matrix)
    return np.asarray(right.T @ half.T).T


def _vector_from_moments(target, source, moments, mirror=(1.0, 1.0)):
    """int int f_i . f_j/R over the RWGs of two planes from the face
    moments. mirror = (sx, sy): the source faces passed to the kernel were
    mirrored, and so are their opposite vertices."""
    m00, m10, m01, m11 = moments
    S1x, S1y = mirror[0]*source.G1x, mirror[1]*source.G1y
    return (_congruence(target.G0, m11, source.G0)
            - _congruence(target.G1x, m01[..., 0], source.G0)
            - _congruence(target.G1y, m01[..., 1], source.G0)
            - _congruence(target.G0, m10[..., 0], S1x)
            - _congruence(target.G0, m10[..., 1], S1y)
            + _congruence(target.G1x, m00, S1x)
            + _congruence(target.G1y, m00, S1y))


# --- direct kernels of one plane --------------------------------------------

def face_potential(mesh_t, mesh_s, offsets, weights, num_threads,
                   **options):
    """sum_n w_n int int dS dS'/(4 pi eps0 A A' R_n) between the faces of
    two meshes (potential coefficients; real weights)."""
    tri_t = mesh_t.P[mesh_t.FP-1][:, :, :2]
    tri_s = mesh_s.P[mesh_s.FP-1][:, :, :2]
    m00 = kernels.offset_face_moments(tri_t, tri_s, offsets, weights,
                                      num_threads, **options)[0]
    return m00/(4*np.pi*EPS0*np.outer(mesh_t.face_areas, mesh_s.face_areas))


def _full_incidence(mesh, extra_incidence):
    """([C_a, extra], number of extra columns)."""
    incidence = mesh.Matrix_C[:, mesh.active_edges-1]
    if extra_incidence is None:
        return incidence, 0
    extra_incidence = sp.csc_matrix(extra_incidence)
    if extra_incidence.shape[0] != mesh.num_faces:
        raise ValueError('InvalidIncidence: extra_incidence must have one '
                         'row per face.')
    return sp.hstack([incidence, extra_incidence]), extra_incidence.shape[1]


def prepare_static_images_adaptive(mesh, dim_x, dim_y, num_threads,
                                   image_tolerance=1e-8,
                                   extra_incidence=None, parity='electric',
                                   **options):
    """Side-wall image kernels of a TriMesh, as
    static_images.prepare_static_images, with the
    near-wall corrections by the adaptive rule: for the faces close to a
    wall the images in the eight cells around the box are integrated by
    offset_face_moments instead of the 7-point outer rule. A face in
    contact with a wall shares an edge with its image, and the two rules
    differ there as on adjacent faces of the plane."""
    num_threads = kernels._check_num_threads(num_threads)
    images = prepare_static_images(
        mesh, dim_x, dim_y, parity, num_threads, image_tolerance,
        extra_incidence=extra_incidence, _near_wall='off')
    start = time.perf_counter()
    plane = _plane_geometry(mesh, _full_incidence(mesh, extra_incidence)[0])
    charge, vector = _near_wall(plane, plane, np.zeros(1), np.ones(1),
                                dim_x, dim_y, num_threads, True, options,
                                parity)
    images.I[...] += charge
    images.V[...] += vector
    images.timings['near_wall_seconds'] = time.perf_counter()-start
    return images


def prepare_static_direct_adaptive(mesh, num_threads, extra_incidence=None,
                                   **options):
    """Direct static kernels of a TriMesh, as
    static_direct.prepare_static_direct, with the adaptive outer rule of
    offset_face_moments on the near pairs of faces (options: its
    far_factor, refinement, coplanar_depth)."""
    num_threads = kernels._check_num_threads(num_threads)
    timings = {}
    start = time.perf_counter()
    incidence, num_extra = _full_incidence(mesh, extra_incidence)
    plane = _plane_geometry(mesh, incidence)
    moments = kernels.offset_face_moments(
        plane.triangles, plane.triangles, [0.0], [1.0], num_threads,
        **options)
    timings['moments_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    P = moments[0]/(4*np.pi*EPS0*np.outer(plane.areas, plane.areas))
    S = _congruence(plane.incidence, P, plane.incidence)
    S = np.asfortranarray(0.5*(S+S.T))
    L = MU0_OVER_4PI*_vector_from_moments(plane, plane, moments)
    L = np.asfortranarray(0.5*(L+L.T))
    timings['congruence_seconds'] = time.perf_counter()-start
    return StaticDirect(S=S, L=L, num_bases=mesh.num_active_edges,
                        num_extra=num_extra, timings=timings)


# --- radial tables ------------------------------------------------------------

def radial_tables(offsets, weights, eta, direct_extent, image_extent,
                  resolution=RADIAL_RESOLUTION):
    """Tables of the two radial functions of the Ewald split,

        D(rho) = -sum_n w_n erf(eta R_n)/R_n,
        F(rho) =  sum_n w_n erfc(eta R_n)/R_n,

    R_n = sqrt(rho^2 + zeta_n^2), zeta_n > 0, real weights: (step,
    direct_table, image_table), each table (2, n) of value and slope on
    step*arange(n), up to direct_extent and image_extent."""
    offsets = np.asarray(offsets, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if offsets.size == 0 or np.any(offsets <= 0):
        raise ValueError('InvalidOffset: positive vertical offsets are '
                         'required.')
    step = min(offsets.min(), 1/eta)/resolution
    tables = []
    for extent, screened in ((direct_extent, False), (image_extent, True)):
        rho = step*np.arange(int(np.ceil(extent/step))+2)
        value = np.zeros(rho.size)
        slope = np.zeros(rho.size)
        gaussian_factor = 2*eta/np.sqrt(np.pi)
        for offset, weight in zip(offsets, weights):
            R = np.sqrt(rho*rho+offset*offset)
            gaussian = gaussian_factor*np.exp(-(eta*R)**2)
            if screened:
                part = erfc(eta*R)/R
                value += weight*part
                slope += weight*rho/R*(-gaussian/R-part/R)
            else:
                part = erf(eta*R)/R
                value -= weight*part
                slope -= weight*rho/R*(gaussian/R-part/R)
        tables.append(np.asfortranarray(np.vstack([value, slope])))
    return step, tables[0], tables[1]


# --- kernels of one pair of planes ------------------------------------------

def _apply_weights(function, weights):
    """function(real weights) for complex weights, part by part."""
    weights = np.asarray(weights)
    if not np.iscomplexobj(weights) or not np.any(weights.imag):
        return function(np.ascontiguousarray(weights.real))
    real = function(np.ascontiguousarray(weights.real))
    imag = function(np.ascontiguousarray(weights.imag))
    return tuple(a+1j*b for a, b in zip(real, imag))


def _mirrored(triangles, cell, dim_x, dim_y):
    p, q, sx, sy = cell
    out = np.empty_like(triangles)
    out[..., 0] = 2*p*dim_x+sx*triangles[..., 0]
    out[..., 1] = 2*q*dim_y+sy*triangles[..., 1]
    return out


def _near_wall(plane_t, plane_s, offsets, weights, dim_x, dim_y,
               num_threads, vector, options, parity='electric'):
    """Corrections of the wall images nearest to the cavity: accurate face
    integrals minus the 7-by-7 point rule that the lattice kernel applies
    to them, for the faces within reach of a wall. (charge, vector).

    The image of a basis function is its mirror image, times sx sy for
    the electric parity (the component of the current along a wall is
    reversed in it) and times 1 for the magnetic one (the component
    across it is)."""
    far_factor = options.get('far_factor', kernels.OFFSET_FAR_FACTOR)
    size = max(np.ptp(plane.triangles, axis=1).max()
               for plane in (plane_t, plane_s))
    reach = far_factor*np.sqrt(2)*size
    charge = np.zeros((plane_t.incidence.shape[1], plane_s.incidence.shape[1]))
    current = (np.zeros((plane_t.num_bases, plane_s.num_bases)) if vector
               else None)
    point_rule = dict(options, far_factor=0.0)
    for cell in _NEAR_CELLS:
        p, q, sx, sy = cell
        walls = []
        if sx < 0:
            walls.append((0, p*dim_x))
        if sy < 0:
            walls.append((1, q*dim_y))

        def close(plane):
            keep = np.ones(plane.triangles.shape[0], dtype=bool)
            for axis, position in walls:
                distance = np.abs(plane.triangles[..., axis]-position)
                keep &= distance.min(axis=1) < reach
            return np.flatnonzero(keep)
        rows, columns = close(plane_t), close(plane_s)
        if rows.size == 0 or columns.size == 0:
            continue
        images = _mirrored(plane_s.triangles[columns], cell, dim_x, dim_y)
        accurate = kernels.offset_face_moments(
            plane_t.triangles[rows], images, offsets, weights, num_threads,
            **options)
        sampled = kernels.offset_face_moments(
            plane_t.triangles[rows], images, offsets, weights, num_threads,
            **point_rule)
        delta = [a-b for a, b in zip(accurate, sampled)]
        sign = sx*sy if parity == 'electric' else 1.0
        areas = np.outer(plane_t.areas[rows], plane_s.areas[columns])
        charge += sign*_congruence(plane_t.incidence[rows], delta[0]/areas,
                                   plane_s.incidence[columns])
        if vector:
            sub_t = _restricted(plane_t, rows)
            sub_s = _restricted(plane_s, columns)
            current += sign*_vector_from_moments(sub_t, sub_s, delta,
                                                 mirror=(sx, sy))
    return charge, current


def _restricted(plane, faces):
    """The half maps of a plane on a subset of its faces."""
    return _PlaneGeometry(
        mesh=plane.mesh, triangles=plane.triangles[faces],
        areas=plane.areas[faces], incidence=plane.incidence[faces],
        num_bases=plane.num_bases, G0=plane.G0[faces], G1x=plane.G1x[faces],
        G1y=plane.G1y[faces], quadrature=None)


def _lattice(plane_t, plane_s, offsets, weights, dim_x, dim_y, ewald,
             num_threads, vector, parity='electric'):
    """Real-space lattice and reciprocal parts on the 7-point samples."""
    magnetic = parity == 'magnetic'
    quad_t, quad_s = plane_t.quadrature, plane_s.quadrature
    xy_t = np.ascontiguousarray(quad_t.points[:, :2])
    xy_s = np.ascontiguousarray(quad_s.points[:, :2])
    eta = ewald.alpha
    threshold = max(min(ewald.tolerance, 0.1), np.finfo(float).tiny)
    step, direct_table, image_table = radial_tables(
        offsets, weights, eta, direct_extent=np.hypot(dim_x, dim_y),
        image_extent=erfcinv(IMAGE_TABLE_MARGIN*threshold)/eta)
    images = ewald.images
    charge = np.zeros((quad_t.Q.shape[1], quad_s.Q.shape[1]))
    current = (np.zeros((plane_t.num_bases, plane_s.num_bases)) if vector
               else None)
    Q_t, Fx_t, Fy_t = quad_t.Q.tocsr(), quad_t.Fx.tocsr(), quad_t.Fy.tocsr()
    for first in range(0, quad_t.num_points, POINT_BLOCK):
        rows = slice(first, min(first+POINT_BLOCK, quad_t.num_points))
        Kdd, Knd, Kdn, Knn = kernels.evaluate_offset_lattice_block(
            xy_t[rows], xy_s, dim_x, dim_y, images['p'], images['q'],
            images['sx'], images['sy'], step, direct_table, image_table,
            num_threads)
        Kcharge, Kx, Ky = (Knn, Kdn, Knd) if magnetic else (Kdd, Knd, Kdn)
        charge += _congruence(Q_t[rows], Kcharge, quad_s.Q)
        if vector:
            current += _congruence(Fx_t[rows], Kx, quad_s.Fx)
            current += _congruence(Fy_t[rows], Ky, quad_s.Fy)
    # Reciprocal space (the uniform mode of the magnetic charges is left
    # out: the charge of an RWG sums to zero).
    names = ('nn', 'dn', 'nd') if magnetic else ('dd', 'nd', 'dn')
    families = [(name, getattr(ewald, name+'_modes')) for name in names]
    parts = [(*families[0], quad_t.Q, quad_s.Q, charge)]
    if vector:
        parts += [(*families[1], quad_t.Fx, quad_s.Fx, current),
                  (*families[2], quad_t.Fy, quad_s.Fy, current)]
    for parity, modes, samples_t, samples_s, target in parts:
        g = np.hypot(modes.gx, modes.gy)
        spectrum = sum(weight*screened_spectrum(g, eta, offset)
                       for offset, weight in zip(offsets, weights))
        coefficient = modes.coefficient/erfc(g/(2*eta))*spectrum
        left, right = samples_t.T.tocsr(), samples_s.T.tocsr()
        for first in range(0, coefficient.size, MODE_BLOCK):
            mode_rows = slice(first, min(first+MODE_BLOCK, coefficient.size))
            phi_t = _evaluate_modes(xy_t, modes, mode_rows, parity)
            phi_s = _evaluate_modes(xy_s, modes, mode_rows, parity)
            target += ((np.asarray(left @ phi_t)*coefficient[mode_rows])
                       @ np.asarray(right @ phi_s).T)
    return charge, current


def _pair_kernels(plane_t, plane_s, offsets, weights, dim_x, dim_y, ewald,
                  num_threads, vector, options, parity='electric'):
    """(charge, vector) kernels of an ordered pair of planes, real
    weights, with the outer triangle of the direct cell on plane_t."""
    moments = kernels.offset_face_moments(
        plane_t.triangles, plane_s.triangles, offsets, weights, num_threads,
        **options)
    areas = np.outer(plane_t.areas, plane_s.areas)
    charge = _congruence(plane_t.incidence, moments[0]/areas,
                         plane_s.incidence)
    current = (_vector_from_moments(plane_t, plane_s, moments) if vector
               else None)
    for part in (_lattice(plane_t, plane_s, offsets, weights, dim_x, dim_y,
                          ewald, num_threads, vector, parity),
                 _near_wall(plane_t, plane_s, offsets, weights, dim_x, dim_y,
                            num_threads, vector, options, parity)):
        charge += part[0]
        if vector:
            current += part[1]
    return (charge, current) if vector else (charge,)


def prepare_gap_static(meshes, incidences, dim_x, dim_y, images, num_threads,
                       image_tolerance=1e-8, _alpha=None, **options):
    """Static kernels of two planes across a gap.

    meshes: the TriMesh of plane 0 (lower) and of plane 1; incidences:
    their face incidences [C_a, extra columns] (plane_incidences);
    images: GapImages of the gap; options: far_factor, refinement,
    coplanar_depth of kernels.offset_face_moments. Private option _alpha:
    Ewald splitting parameter (default that of static_images).
    """
    num_threads = kernels._check_num_threads(num_threads)
    if len(meshes) != 2 or len(incidences) != 2:
        raise ValueError('InvalidPlanes: two meshes and two incidences are '
                         'required.')
    timings = {}
    start = time.perf_counter()
    planes = [_plane_geometry(mesh, incidence)
              for mesh, incidence in zip(meshes, incidences)]
    xy = np.vstack([plane.quadrature.points[:, :2] for plane in planes])
    ewald = prepare_ewald_data(xy, dim_x, dim_y, image_tolerance, _alpha)
    timings['setup_seconds'] = time.perf_counter()-start
    charge = {}
    vector = None
    for pair in _PAIRS:
        start = time.perf_counter()
        p, q = pair
        offsets, weights = images.offsets[pair], images.weights[pair]
        cross = p != q
        if offsets.size == 0:
            size = planes[p].incidence.shape[1]
            charge[pair] = np.zeros((size, size))
            continue

        def forward(real_weights):
            return _pair_kernels(planes[p], planes[q], offsets, real_weights,
                                 dim_x, dim_y, ewald, num_threads, False,
                                 options)

        def backward(real_weights):
            return _pair_kernels(planes[q], planes[p], offsets, real_weights,
                                 dim_x, dim_y, ewald, num_threads, False,
                                 options)
        first = _apply_weights(forward, weights)[0]
        if cross:
            second = _apply_weights(backward, weights)[0]
            charge[pair] = 0.5*(first+second.T)
        else:
            charge[pair] = 0.5*(first+first.T)
        timings[f'charge_{p}{q}_seconds'] = time.perf_counter()-start
    # Cross-plane vector kernel: one offset (the gap), no z images.
    start = time.perf_counter()
    gap = np.array([images.gap])
    one = np.array([1.0])
    forward = _pair_kernels(planes[0], planes[1], gap, one, dim_x, dim_y,
                            ewald, num_threads, True, options)[1]
    backward = _pair_kernels(planes[1], planes[0], gap, one, dim_x, dim_y,
                             ewald, num_threads, True, options)[1]
    vector = 0.5*(forward+backward.T)
    timings['vector_seconds'] = time.perf_counter()-start
    return GapStatic(charge=charge, vector=vector, images=images,
                     ewald=ewald, timings=timings)


# --- apertures of two metal planes ------------------------------------------

@dataclass(frozen=True)
class ApertureGapStatic:
    """Static kernels of the apertures of two metal planes across a gap,
    vacuum units, summed over the z images with their weights.

    charge[(p, q)], vector[(p, q)]: <div f, div f/R> and <f, f/R> over
    the RWGs of planes p and q, without 1/(4 pi eps0) and mu0/(4 pi), with
    the wall images of the magnetic parity. For p = q the z images only
    (the direct term is the single-plane static completion). A plane
    without apertures has no entries.
    """
    charge: dict
    vector: dict
    images: object              # ApertureGapImages
    ewald: object               # EwaldData
    timings: dict = field(default_factory=dict)


def prepare_aperture_gap_static(meshes, dim_x, dim_y, images, num_threads,
                                image_tolerance=1e-8, _alpha=None,
                                **options):
    """Static kernels of the apertures of two metal planes across a gap.

    meshes: the aperture TriMesh of plane 0 (lower) and of plane 1, None
    for a plane without apertures; images: ApertureGapImages of the gap;
    options: far_factor, refinement, coplanar_depth of
    kernels.offset_face_moments. Private option _alpha: Ewald splitting
    parameter (default that of static_images).
    """
    num_threads = kernels._check_num_threads(num_threads)
    if len(meshes) != 2 or all(mesh is None for mesh in meshes):
        raise ValueError('InvalidPlanes: two planes are required, at least '
                         'one with apertures.')
    timings = {}
    start = time.perf_counter()
    planes = [None if mesh is None else _plane_geometry(mesh)
              for mesh in meshes]
    xy = np.vstack([plane.quadrature.points[:, :2] for plane in planes
                    if plane is not None])
    ewald = prepare_ewald_data(xy, dim_x, dim_y, image_tolerance, _alpha)
    timings['setup_seconds'] = time.perf_counter()-start
    charge, vector = {}, {}
    for p, q in _PAIRS:
        if planes[p] is None or planes[q] is None:
            continue
        start = time.perf_counter()
        offsets = images.cross_offsets if p != q else images.same_offsets
        if offsets.size == 0:
            shape = (planes[p].num_bases, planes[q].num_bases)
            charge[(p, q)], vector[(p, q)] = np.zeros(shape), np.zeros(shape)
            continue
        weights = np.full(offsets.size, float(images.weight))

        def kernels_of(target, source):
            return _pair_kernels(planes[target], planes[source], offsets,
                                 weights, dim_x, dim_y, ewald, num_threads,
                                 True, options, 'magnetic')
        forward = kernels_of(p, q)
        backward = forward if p == q else kernels_of(q, p)
        charge[(p, q)] = 0.5*(forward[0]+backward[0].T)
        vector[(p, q)] = 0.5*(forward[1]+backward[1].T)
        timings[f'pair_{p}{q}_seconds'] = time.perf_counter()-start
    return ApertureGapStatic(charge=charge, vector=vector, images=images,
                             ewald=ewald, timings=timings)
