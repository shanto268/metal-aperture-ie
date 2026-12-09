"""Round posts (bumps) between two metal planes.

Each plane is cut along a polygon, the footprint of the post; the inside
of the polygon (the cap) stays metal, a patch of faces with its own
nodes on the polygon. The edges of the polygon carry half-RWGs on both
sides, as edges in contact with a side wall do. On every edge and each
plane one unknown is the current that crosses the edge between the
plane and its cap. One more unknown, the tie, is the current that
leaves the lower plane through the edge, runs up a vertical strip of
the post and enters the upper plane through the same edge. The strips
carry a uniform vertical current and no charge, and the current is
continuous at the edges, so the half-RWGs have no line charge on their
open edge (docs/flipchip-derivation.md, section 11). For every mode of
the box, with l the projection of the open edge of a half-RWG (the
average of psi on it, signed), Q the charge of the faces and gamma^2 =
kt^2 - k^2 of the gap:

* the modal remainder of the scalar part takes Q, not kt times the TM
  projection of the current, which holds the line charge too
  (rim_face_charges);
* the strips act on the TM line as shunt sources at the two planes.
  What is left of them next to the scalar part is the coupling
  G = Z_TM k^2/gamma^2 + Z_TE of l to Q, zero in a homogeneous box
  (vertical_kernels, strip_charge_coupling);
* the strips couple to each other through
  mu0 d/gamma^2 - (Z_TE,11 + Z_TE,22 - 2 Z_TE,12)/(j omega gamma^2)
  and G k^2/gamma^2: the partial inductances of free space in closed
  form (strip_inductance), their images in the side walls
  (strip_wall_images) and a modal remainder (strip_modal_inductance).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.special import gamma

from .constants import MU0
from .mesh import topology

RIM_REACH = 1.25        # rim nodes lie within RIM_REACH radii of the centre


@dataclass(frozen=True)
class Bump:
    """Round post of radius [m] between the planes at centre (x, y)."""
    name: str
    centre: tuple
    radius: float

    def __post_init__(self):
        centre = np.asarray(self.centre, dtype=float)
        if centre.shape != (2,) or not np.all(np.isfinite(centre)):
            raise ValueError(f'InvalidBump: {self.name}.centre must be '
                             '(x, y).')
        if not (np.isscalar(self.radius) and np.isfinite(self.radius)
                and self.radius > 0):
            raise ValueError(f'InvalidBump: {self.name}.radius must be a '
                             'finite positive scalar [m].')
        object.__setattr__(self, 'centre', (float(centre[0]),
                                            float(centre[1])))
        object.__setattr__(self, 'radius', float(self.radius))


@dataclass(frozen=True)
class BumpTies:
    """Ties of the half-RWGs on the edges of the footprints.

    lower, upper: indices in the system of the half-RWGs of the lower
    and of the upper plane outside the footprint, one per edge; caps:
    those of the caps of the two planes. The unknown lower[k] is the
    current of the tie: the coefficient of upper[k] is signs[k] times
    it, and the current up the strip is up[k] times it. The unknown
    caps[p][k] is the current that crosses the edge within plane p: the
    half-RWG of the plane outside takes cap_signs[p][k] times it. bump:
    index of the bump of every tie; segments: K-by-2-by-2 end points of
    the edges; inductance: K-by-K static partial inductances of the
    strips [H] (free space and the images in the side walls); lines:
    projections of the open edges of the half-RWGs `rims` of the two
    planes on the modes (rim_lines).
    """
    lower: np.ndarray
    upper: np.ndarray
    signs: np.ndarray
    up: np.ndarray
    bump: np.ndarray
    segments: np.ndarray
    inductance: np.ndarray
    caps: tuple
    cap_signs: tuple
    lines: tuple = None

    @property
    def rims(self):
        """Indices of the half-RWGs on the footprints, per plane: those
        of the plane outside, then those of the cap."""
        return (np.concatenate([self.lower, self.caps[0]]),
                np.concatenate([self.upper, self.caps[1]]))


def polygon_capacity(sides):
    """Logarithmic capacity of the regular polygon of unit circumradius
    (Polya and Szego): the radius of the circle that the polygon stands
    for in a two-dimensional potential problem."""
    side = 2*np.sin(np.pi/sides)
    return side*gamma(1/sides)/(2**(1+2/sides)*np.sqrt(np.pi)
                                * gamma(0.5+1/sides))


def bump_polygon(centre, radius, sides=8, turn=0.0):
    """Vertices (sides-by-2, counterclockwise) of the regular polygon
    with the logarithmic capacity of the circle of `radius`."""
    if not (isinstance(sides, (int, np.integer)) and sides >= 4):
        raise ValueError('InvalidBump: sides must be an integer >= 4.')
    angles = turn+2*np.pi*np.arange(sides)/sides
    return np.asarray(centre, dtype=float)+radius/polygon_capacity(
        sides)*np.column_stack([np.cos(angles), np.sin(angles)])


def _filament(distance, gap):
    """Mutual partial inductance over mu0/(2 pi) of two parallel
    filaments of length gap."""
    root = np.hypot(distance, gap)
    return gap*np.arcsinh(gap/distance)-root+distance


def strip_inductance(segments, gap, order=48):
    """Partial inductances [H] of vertical strips of height gap that
    stand on the segments (K-by-2-by-2 end points), each with a current
    uniform over its width: the filament formula averaged over the two
    widths (Gauss rule; the logarithm and the kink of the self term are
    integrated in closed form)."""
    segments = np.asarray(segments, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = 0.5*(nodes+1), 0.5*weights
    start, span = segments[:, 0], segments[:, 1]-segments[:, 0]
    points = start[:, None, :]+nodes[None, :, None]*span[:, None, :]
    width = np.hypot(span[:, 0], span[:, 1])
    count = len(segments)
    L = np.empty((count, count))
    pair = weights[:, None]*weights[None, :]
    for i in range(count):
        for j in range(i, count):
            distance = np.hypot(*(points[i][:, None, :]
                                  - points[j][None, :, :]).transpose(2, 0, 1))
            if i == j:
                root = np.hypot(distance, gap)
                smooth = np.sum(pair*(gap*np.log(gap+root)-root))
                L[i, i] = smooth-gap*(np.log(width[i])-1.5)+width[i]/3
            else:
                L[i, j] = L[j, i] = np.sum(pair*_filament(distance, gap))
    return MU0/(2*np.pi)*L


def strip_wall_images(segments, gap, dim_x, dim_y, shells=10):
    """Partial inductances [H] between the strips and the images of the
    strips in the four side walls (opposite currents), with the strips
    as filaments through the middle of their segments. The cells
    (2 m dim_x, 2 n dim_y) of four images have no charge and no dipole;
    they are summed over square shells."""
    middle = np.asarray(segments, dtype=float).mean(axis=1)
    cells = 2*np.arange(-shells, shells+1)
    shift_x, shift_y = (s.ravel() for s in np.meshgrid(
        cells*dim_x, cells*dim_y, indexing='ij'))
    total = np.zeros((len(middle), len(middle)))
    for sign_x, sign_y in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        keep = np.ones(shift_x.size, dtype=bool)
        if sign_x == 1 and sign_y == 1:
            keep = (shift_x != 0) | (shift_y != 0)
        dx = (middle[:, None, None, 0]-sign_x*middle[None, :, None, 0]
              - shift_x[keep])
        dy = (middle[:, None, None, 1]-sign_y*middle[None, :, None, 1]
              - shift_y[keep])
        total += sign_x*sign_y*_filament(np.hypot(dx, dy), gap).sum(axis=2)
    return MU0/(2*np.pi)*total


def activate_rims(mesh, bumps):
    """Copy of mesh with the edges of the footprint of every bump as
    active half-RWGs, and those edges (one-based edge ids, by angle) of
    every bump on the side of the plane and on the side of the cap."""
    ends = mesh.G[:, mesh.boundary_edges-1]-1
    xy = mesh.P[:, :2]
    incidence = mesh.Matrix_C.tocsc()
    rims, caps = [], []
    for bump in bumps:
        centre = np.asarray(bump.centre)
        reach = np.hypot(*(xy[ends]-centre).transpose(2, 0, 1))
        on_rim = np.all(reach <= RIM_REACH*bump.radius, axis=0)
        edges, nodes = mesh.boundary_edges[on_rim], ends[:, on_rim]
        middle = xy[nodes].mean(axis=0)-centre
        # The face of a boundary edge lies inside the polygon (cap) or
        # outside it (plane).
        faces = incidence[:, edges-1].indices
        inside = np.hypot(*(mesh.face_barycentres[faces, :2]
                            - centre).T) < np.hypot(*middle.T)
        order = np.argsort(np.arctan2(middle[:, 1], middle[:, 0]))
        rim, cap = (edges[order][side[order]] for side in (~inside, inside))
        closed = rim.size >= 3 and rim.size == cap.size and np.all(
            np.unique(nodes, return_counts=True)[1] == 2)
        if not closed:
            raise ValueError(f'InvalidBump: the mesh is not cut along a '
                             f'closed polygon with its cap at the bump '
                             f'{bump.name}.')
        rims.append(rim)
        caps.append(cap)
    added = np.concatenate(rims+caps)
    if np.unique(added).size != added.size:
        raise ValueError('InvalidBump: two bumps share rim edges.')
    result = dataclasses.replace(
        mesh, active_edges=np.concatenate([mesh.active_edges, added]),
        boundary_edges=mesh.boundary_edges[~np.isin(mesh.boundary_edges,
                                                    added)],
        wall_edges=np.concatenate([mesh.wall_edges, added]),
        num_active_edges=mesh.num_active_edges+added.size,
        num_wall_edges=mesh.num_wall_edges+added.size,
        num_boundary_edges=mesh.num_boundary_edges-added.size)
    topology._fill_active_tables(result)
    return result, rims, caps


def _edge_middles(mesh, edges):
    return mesh.P[mesh.G[:, edges-1]-1, :2].mean(axis=0)


def tie_rims(bumps, meshes, rims, caps, offsets, gap, box):
    """BumpTies of the footprints on two planes: meshes, rims and caps
    of the lower and of the upper plane (activate_rims), offsets of
    their unknowns in the system, gap between them [m], box = (dim_x,
    dim_y)."""
    lower, upper, signs, up, owner, segments = [], [], [], [], [], []
    cap_ids, cap_signs = ([], []), ([], [])
    for index, bump in enumerate(bumps):
        edges = [rims[0][index], rims[1][index]]
        middles = [_edge_middles(mesh, edge)
                   for mesh, edge in zip(meshes, edges)]
        mismatch = edges[0].size != edges[1].size or np.abs(
            middles[0]-middles[1]).max() > 1e-6*bump.radius
        if not mismatch:
            mismatch = any(
                np.abs(_edge_middles(mesh, caps[p][index])
                       - middles[p]).max() > 1e-6*bump.radius
                for p, mesh in enumerate(meshes))
        if mismatch:
            raise ValueError(f'BumpMismatch: the two planes and their '
                             f'caps are not cut along the same polygon '
                             f'at the bump {bump.name}.')
        out = []
        for p, mesh in enumerate(meshes):
            active = mesh.full_to_active[edges[p]-1]-1
            active_cap = mesh.full_to_active[caps[p][index]-1]-1
            out.append(mesh.support_signs[active, 0])
            (lower, upper)[p].append(offsets[p]+active)
            cap_ids[p].append(offsets[p]+active_cap)
            cap_signs[p].append(-out[p]*mesh.support_signs[active_cap, 0])
        signs.append(-out[0]*out[1])
        up.append(out[0])
        owner.append(np.full(edges[0].size, index))
        low = meshes[0]
        segments.append(low.P[low.G[:, edges[0]-1]-1, :2].transpose(1, 0, 2))
    segments = np.concatenate(segments)
    return BumpTies(
        lower=np.concatenate(lower), upper=np.concatenate(upper),
        signs=np.concatenate(signs).astype(float),
        up=np.concatenate(up).astype(float), bump=np.concatenate(owner),
        segments=segments, inductance=strip_inductance(segments, gap)
        + strip_wall_images(segments, gap, *box),
        caps=tuple(np.concatenate(ids) for ids in cap_ids),
        cap_signs=tuple(np.concatenate(sign).astype(float)
                        for sign in cap_signs))


def rim_lines(ties, planes, kappa):
    """Projections of the open edges of the half-RWGs `ties.rims` of
    the two planes on the modes: the charge of the faces minus kt times
    the TM projection of the current."""
    lines = []
    for plane, tied in zip(planes, ties.rims):
        rim = tied-plane.rows.start
        lines.append(plane.charge[rim]
                     - kappa*plane.projection.tm_rows[:, rim].T)
    return tuple(lines)


def rim_face_charges(Z, planes, ties, alpha, kappa, W_TE, W_TM):
    """Add to Z what turns the scalar part of the modal remainder of the
    half-RWGs on the footprints, built by the congruence of the
    projections, into that of the charge of their faces. W_TE, W_TM:
    remainders over (plane, plane, mode)."""
    rims = ties.rims
    for p, plane_p in enumerate(planes):
        charge_p = plane_p.charge[:plane_p.num_bases]
        for q, plane_q in enumerate(planes):
            scalar = alpha*(W_TM[p, q]-W_TE[p, q])/kappa**2
            Z[plane_p.rows, rims[q]] += charge_p @ (scalar[:, None]
                                                    * ties.lines[q].T)
            Z[rims[p], plane_q.rows] += (
                ties.lines[p]*scalar) @ plane_q.charge[:plane_q.num_bases].T
            Z[np.ix_(rims[p], rims[q])] -= (
                ties.lines[p]*scalar) @ ties.lines[q].T


def vertical_kernels(kappa, impedances, omega, k2_gap, gap):
    """Kernels of a uniform vertical current across the gap, per mode.

    G over (plane, plane, mode): coupling of the vertical current
    (projection l over kt at its upper end, minus that at the lower
    one) to the charges Q over kt of the planes, next to the scalar
    part Z_TM - Z_TE. vertical over (mode): what multiplies l l between
    two vertical currents next to the scalar part and G of their ends,
    j omega mu0 d/gamma^2 + (G k^2/gamma^2 - Z_TE kt^2/gamma^2)/kt^2
    summed over the ends with their signs.
    impedances = (Z_TE, Z_TM) over (plane, plane, mode); k2_gap: k^2 of
    the gap.
    """
    Z_TE, Z_TM = impedances
    gamma2 = kappa**2-k2_gap
    excess = k2_gap/gamma2
    G = Z_TM*excess+Z_TE
    ends = excess*G-(1+excess)*Z_TE
    vertical = 1j*omega*MU0*gap/gamma2+(
        ends[0, 0]+ends[1, 1]-ends[0, 1]-ends[1, 0])/kappa**2
    return G, vertical


def strip_charge_coupling(planes, ties, alpha, kappa, impedances, omega,
                          k2_gap, gap, num_bases, num_rows):
    """Coupling of the currents of the ties, through their strips, to
    the charges of the planes (RWGs, then the terminals of the branches):
    num_rows-by-K. impedances = (Z_TE, Z_TM) over (plane, plane, mode);
    k2_gap: k^2 of the gap."""
    G, _ = vertical_kernels(kappa, impedances, omega, k2_gap, gap)
    edge = ties.lines[0][:ties.lower.size]
    V = np.zeros((num_rows, ties.lower.size), dtype=np.complex128)
    for p, plane in enumerate(planes):
        weight = alpha*(G[p, 0]-G[p, 1])/kappa**2
        block = plane.charge @ (weight[:, None]*edge.T)
        V[plane.rows] += block[:plane.num_bases]
        V[num_bases:] += block[plane.num_bases:]
    return V


def strip_modal_inductance(ties, alpha, kappa, impedances, omega, k2_gap,
                           gap):
    """Partial inductances [H] of the strips at a frequency, minus the
    static ones of free space, between the currents up the strips: sum
    over the modes of the kernel of the vertical currents over j omega,
    minus mu0 F, F = (kt d - 1 + exp(-kt d))/kt^3 the transform of the
    filament formula."""
    _, vertical = vertical_kernels(kappa, impedances, omega, k2_gap, gap)
    free = (kappa*gap-1+np.exp(-kappa*gap))/kappa**3
    edge = ties.up[:, None]*ties.lines[0][:ties.lower.size]
    return (edge*(alpha*(vertical/(1j*omega)-MU0*free))) @ edge.T


def _tie_rows(M, ties):
    """Rows of M (a matrix over the unknowns) for the unknowns of the
    ties, in place: transpose of the map from them to the half-RWGs."""
    for cap, sign, outer in zip(ties.caps, ties.cap_signs,
                                (ties.lower, ties.upper)):
        M[cap] += sign[:, None]*M[outer]
    M[ties.lower] += ties.signs[:, None]*M[ties.upper]
    M[ties.upper] = 0


def tie_system(Z, ties, omega, modal_inductance=0.0, charge_coupling=None):
    """Impose the ties on the system matrix in place. The unknown
    lower[k] becomes the current of the tie, with the partial
    inductances of the strips (static + modal_inductance, between the
    currents up the strips) and their coupling to the charges
    (strip_charge_coupling); caps[p][k] becomes the current across the
    edge within plane p; upper[k] is set aside (unit row)."""
    lower, upper = ties.lower, ties.upper
    _tie_rows(Z, ties)
    _tie_rows(Z.T, ties)
    strips = 1j*omega*np.outer(ties.up, ties.up)*(ties.inductance
                                                  + modal_inductance)
    if charge_coupling is not None:
        V = charge_coupling.copy()
        _tie_rows(V, ties)
        Z[:, lower] += V
        Z[lower, :] += V.T
    Z[np.ix_(lower, lower)] += strips
    Z[upper, upper] = 1j*np.abs(Z[lower, lower]).mean()


def expand_ties(solution, ties):
    """Coefficients of the half-RWGs from the unknowns of the ties, in
    place (the first axis of solution runs over the unknowns)."""
    solution[ties.upper] = (ties.signs*solution[ties.lower].T).T
    for cap, sign, outer in zip(ties.caps, ties.cap_signs,
                                (ties.lower, ties.upper)):
        solution[outer] += (sign*solution[cap].T).T
