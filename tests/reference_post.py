"""Reference for the bump test: modes of the gap between two metal
planes shorted by a round post.

Between two full metal planes in a box the modes TM_mn0 of the gap have
a vertical field E_z(x, y) that does not depend on z. A metal post from
plane to plane forces E_z = 0 on its surface, as the side walls do:

    laplace(E_z) + kt^2 E_z = 0,   E_z = 0 on the walls and on the post,

a two-dimensional eigenproblem, solved by second-degree finite elements
on a mesh fitted to the post (rings of nodes around it, Delaunay).

Also the partial inductance of two vertical strips of the post by
direct integration of the formula for two parallel filaments.
"""

import numpy as np
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay
from skfem import Basis, BilinearForm, ElementTriP2, MeshTri
from skfem.helpers import dot, grad


def post_mesh(dim_x, dim_y, centre, radius, far_size, sectors=64,
              growth=1.25):
    """Triangles of the rectangle minus the disk: rings of `sectors`
    nodes from the post outwards, radii growing by `growth` until their
    spacing reaches far_size, that of the background grid, or the rings
    reach halfway to the nearest wall."""
    centre = np.asarray(centre, dtype=float)
    limit = 0.5*min(centre[0], dim_x-centre[0], centre[1], dim_y-centre[1])
    if not radius < limit:
        raise ValueError('the post is too close to a wall')
    points = []
    ring_radius, turn = radius, 0.0
    while True:
        angles = turn+2*np.pi*np.arange(sectors)/sectors
        points.append(centre+ring_radius*np.column_stack(
            [np.cos(angles), np.sin(angles)]))
        if (2*np.pi*ring_radius/sectors >= far_size
                or ring_radius*growth > limit):
            break
        ring_radius *= growth
        turn += np.pi/sectors
    reach = ring_radius+0.6*far_size
    nx = int(np.ceil(dim_x/far_size))
    ny = int(np.ceil(dim_y/far_size))
    X, Y = np.meshgrid(np.linspace(0, dim_x, nx+1), np.linspace(0, dim_y, ny+1),
                       indexing='ij')
    grid = np.column_stack([X.ravel(), Y.ravel()])
    grid = grid[np.hypot(*(grid-centre).T) > reach]
    points = np.vstack(points+[grid])
    if np.any(points[:, 0] < 0) or np.any(points[:, 0] > dim_x) or np.any(
            points[:, 1] < 0) or np.any(points[:, 1] > dim_y):
        raise ValueError('the rings of the post leave the box')
    triangles = Delaunay(points).simplices
    centroids = points[triangles].mean(axis=1)
    keep = np.hypot(*(centroids-centre).T) > radius
    return MeshTri(points.T.copy(), triangles[keep].T.copy())


def post_wavenumbers(dim_x, dim_y, centre=None, radius=None, far_size=None,
                     count=3, mesh=None):
    """Smallest transverse wavenumbers kt [rad/m] of the gap with a post
    (or without, radius None), and the number of unknowns."""
    if mesh is None:
        if radius is None:
            nx = int(np.ceil(dim_x/far_size))
            ny = int(np.ceil(dim_y/far_size))
            mesh = MeshTri.init_tensor(np.linspace(0, dim_x, nx+1),
                                       np.linspace(0, dim_y, ny+1))
        else:
            mesh = post_mesh(dim_x, dim_y, centre, radius, far_size)
    basis = Basis(mesh, ElementTriP2())

    @BilinearForm
    def stiffness(u, v, _):
        return dot(grad(u), grad(v))

    @BilinearForm
    def mass(u, v, _):
        return u*v
    K, M = stiffness.assemble(basis), mass.assemble(basis)
    free = basis.complement_dofs(basis.get_dofs())
    scale = dim_x*dim_y
    values = spla.eigsh((K[free][:, free]*scale).tocsc(), k=count,
                        M=M[free][:, free].tocsc(), sigma=0.0, which='LM',
                        return_eigenvectors=False)
    return np.sqrt(np.sort(values)/scale), free.size


def polygon_post_mesh(dim_x, dim_y, vertices, far_size, per_edge=8,
                      growth=1.25):
    """Triangles of the rectangle minus a convex polygon (vertices
    counterclockwise): per_edge nodes on every side, then circles as in
    post_mesh."""
    vertices = np.asarray(vertices, dtype=float)
    centre = vertices.mean(axis=0)
    fractions = np.arange(per_edge)/per_edge
    rim = np.vstack([a+np.outer(fractions, b-a) for a, b in zip(
        vertices, np.roll(vertices, -1, axis=0))])
    sectors = len(rim)
    limit = 0.5*min(centre[0], dim_x-centre[0], centre[1], dim_y-centre[1])
    points = [rim]
    ring_radius = np.hypot(*(vertices-centre).T).max()*(1+2*np.pi/sectors)
    turn = 0.0
    while True:
        angles = turn+2*np.pi*np.arange(sectors)/sectors
        points.append(centre+ring_radius*np.column_stack(
            [np.cos(angles), np.sin(angles)]))
        if (2*np.pi*ring_radius/sectors >= far_size
                or ring_radius*growth > limit):
            break
        ring_radius *= growth
        turn += np.pi/sectors
    reach = ring_radius+0.6*far_size
    nx = int(np.ceil(dim_x/far_size))
    ny = int(np.ceil(dim_y/far_size))
    X, Y = np.meshgrid(np.linspace(0, dim_x, nx+1), np.linspace(0, dim_y, ny+1),
                       indexing='ij')
    grid = np.column_stack([X.ravel(), Y.ravel()])
    grid = grid[np.hypot(*(grid-centre).T) > reach]
    points = np.vstack(points+[grid])
    triangles = Delaunay(points).simplices
    centroids = points[triangles].mean(axis=1)
    edges = np.roll(vertices, -1, axis=0)-vertices
    offsets = centroids[:, None, :]-vertices[None, :, :]
    inside = np.all(edges[None, :, 0]*offsets[:, :, 1]
                    - edges[None, :, 1]*offsets[:, :, 0] > 0, axis=1)
    return MeshTri(points.T.copy(), triangles[~inside].T.copy())


def strip_inductance_reference(segment_a, segment_b, gap):
    """Partial inductance [H] of two vertical strips of height gap on
    two segments (2-by-2 end points), uniform current over the widths:
    adaptive quadrature (mpmath) of the mutual inductance of two
    parallel filaments of length gap at the distance s,
    (mu0/(2 pi)) (gap asinh(gap/s) - sqrt(gap^2 + s^2) + s)."""
    import mpmath as mp
    from scipy.constants import mu_0

    a0, a1 = (np.asarray(p, dtype=float) for p in segment_a)
    b0, b1 = (np.asarray(p, dtype=float) for p in segment_b)
    same = np.allclose(a0, b0) and np.allclose(a1, b1)

    def filament(s, t):
        point = a0+float(s)*(a1-a0)-b0-float(t)*(b1-b0)
        distance = mp.mpf(float(np.hypot(*point)))
        if distance == 0:
            return mp.mpf(0)
        return gap*mp.asinh(gap/distance)-mp.sqrt(gap**2+distance**2)+distance

    def inner(s):
        breaks = [0, s, 1] if same else [0, 1]
        return mp.quad(lambda t: filament(s, t), breaks)
    with mp.workdps(15):
        return float(mu_0/(2*mp.pi)*mp.quad(inner, [0, 1]))


def _filament(distance, gap):
    return gap*np.arcsinh(gap/distance)-np.hypot(distance, gap)+distance


def strip_images_reference(segments, gap, dim_x, dim_y, shells=40, order=4):
    """Partial inductances [H] between vertical strips and the images of
    the strips in the four side walls of the box: the image of a
    vertical current in a wall is the opposite current. Sum over
    the cells (2 m dim_x, 2 n dim_y) of four images, by square shells,
    each pair averaged over the two widths."""
    from scipy.constants import mu_0
    segments = np.asarray(segments, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = 0.5*(nodes+1), 0.5*weights
    points = segments[:, 0][:, None, :]+nodes[None, :, None]*(
        segments[:, 1]-segments[:, 0])[:, None, :]
    count = len(segments)
    total = np.zeros((count, count))
    for m in range(-shells, shells+1):
        for n in range(-shells, shells+1):
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                if (m, n, sx, sy) == (0, 0, 1, 1):
                    continue
                image = points*np.array([sx, sy])+np.array([2*m*dim_x,
                                                            2*n*dim_y])
                distance = np.hypot(
                    points[:, None, :, None, 0]-image[None, :, None, :, 0],
                    points[:, None, :, None, 1]-image[None, :, None, :, 1])
                total += sx*sy*np.einsum('a,b,ijab->ij', weights, weights,
                                         _filament(distance, gap))
    return mu_0/(2*np.pi)*total


def box_strip_inductance(segments, z_planes, dims, frequency, cutoff,
                         p_max=2000, eps_r=1.0):
    """Partial inductances [H] of vertical strips from z_planes[0] to
    z_planes[1] in a homogeneous box dims = (dim_x, dim_y, dim_z), at a
    frequency, from the triple series of the vertical vector potential
    (cosines in z, the modes psi_mn averaged over the width of each
    strip in closed form):

    L_ij = mu0 sum_mn (4/(a b)) <psi>_i <psi>_j
           sum_p e_p c_p^2/(dim_z (kt^2 + (p pi/dim_z)^2 - k^2)),

    c_p the integral of cos(p pi z/dim_z) over the strip, e_0 = 1,
    e_p = 2.
    """
    from scipy.constants import c, mu_0
    dim_x, dim_y, dim_z = dims
    z1, z2 = z_planes
    segments = np.asarray(segments, dtype=float)
    m, n = np.meshgrid(np.arange(1, cutoff+1), np.arange(1, cutoff+1),
                       indexing='ij')
    kx, ky = m.ravel()*np.pi/dim_x, n.ravel()*np.pi/dim_y
    psi = np.zeros((len(segments), kx.size))
    for k, (start, end) in enumerate(segments):
        # sin sin = (cos(kx x - ky y) - cos(kx x + ky y))/2 along the edge.
        for sign in (-1, 1):
            phase = kx*start[0]+sign*ky*start[1]
            turn = 0.5*(kx*(end[0]-start[0])+sign*ky*(end[1]-start[1]))
            psi[k] -= 0.5*sign*np.cos(phase+turn)*np.sinc(turn/np.pi)
    shifted = kx**2+ky**2-eps_r*(2*np.pi*frequency/c)**2
    weight = (z2-z1)**2/(dim_z*shifted)
    for p in range(1, p_max+1):
        kz = p*np.pi/dim_z
        c_p = (np.sin(kz*z2)-np.sin(kz*z1))/kz
        weight += 2*c_p**2/(dim_z*(shifted+kz**2))
    return mu_0*4/(dim_x*dim_y)*(psi*weight) @ psi.T
