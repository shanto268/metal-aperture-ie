"""Finite-element references of the electrostatic tests (scikit-fem).

Zero-thickness conductors in a grounded box filled by layers. The
potential is discretized with nodal elements on a tetrahedral mesh that
contains the conductors as unions of faces, refined towards their edges,
where the field diverges as the inverse square root of the distance. The
capacitance matrix follows from the energy, C_ij = eps0 int eps_r grad
phi_i . grad phi_j dV. The discrete potentials are admissible in the
Dirichlet principle, so the self-capacitances and every quadratic form
v^T C v are upper bounds of the exact ones.
"""

import numpy as np
import scipy.sparse.linalg as spla
from scipy.constants import epsilon_0 as EPS0
from scipy.special import ellipk
from skfem import (Basis, BilinearForm, ElementTetP1, ElementTetP2,
                   ElementTriP1, ElementTriP2, MeshTet, MeshTri)
from skfem.helpers import dot, grad


def grid_lines(length, breaks, step):
    """Sorted grid lines over [0, length] through the breaks, spaced by at
    most step."""
    knots = np.unique(np.concatenate([[0.0, length], np.asarray(breaks,
                                                                dtype=float)]))
    lines = [np.linspace(a, b, max(1, int(np.ceil((b-a)/step-1e-9)))+1)[:-1]
             for a, b in zip(knots[:-1], knots[1:])]
    return np.append(np.concatenate(lines), length)


def rectangle_edges(rectangle, box):
    """The edges (2 x 3 arrays of end points) of the rectangle
    (x0, x1, y0, y1, z) that do not lie on a side wall of the box."""
    x0, x1, y0, y1, z = rectangle
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    edges = []
    for (xa, ya), (xb, yb) in zip(corners, corners[1:]+corners[:1]):
        on_wall = ((xa == xb and xa in (0.0, box[0]))
                   or (ya == yb and ya in (0.0, box[1])))
        if not on_wall:
            edges.append(np.array([[xa, ya, z], [xb, yb, z]]))
    return edges


def distance_to_segments(points, segments):
    """Distance from the points (3 x n) to the nearest of the segments."""
    best = np.full(points.shape[1], np.inf)
    for start, end in segments:
        axis = end-start
        s = np.clip((points.T-start) @ axis/(axis @ axis), 0.0, 1.0)
        nearest = start[:, None]+axis[:, None]*s
        best = np.minimum(best, np.linalg.norm(points-nearest, axis=0))
    return best


def graded_box_mesh(box, z_breaks, conductors, far_size, edge_size,
                    grading=0.75, zone=None, max_rounds=80):
    """Tetrahedral mesh of the box with the rectangles of the conductors
    on faces, of size far_size away from their edges and

        h(r) = max(edge_size, far_size (r/zone)^grading),   r < zone,

    at the distance r from them (zone: far_size by default). Tensor grid
    through all the edges, then bisection of the elements above h(r).
    """
    zone = far_size if zone is None else zone
    rectangles = [r for conductor in conductors for r in conductor]
    x = grid_lines(box[0], [v for r in rectangles for v in r[:2]], far_size)
    y = grid_lines(box[1], [v for r in rectangles for v in r[2:4]], far_size)
    z = grid_lines(box[2], list(z_breaks)+[r[4] for r in rectangles],
                   far_size)
    mesh = MeshTet.init_tensor(x, y, z)
    segments = [edge for r in rectangles for edge in rectangle_edges(r, box)]
    for _ in range(max_rounds):
        corners = mesh.p[:, mesh.t]                     # 3 x 4 x n
        size = np.zeros(mesh.t.shape[1])
        for i in range(4):
            for j in range(i+1, 4):
                size = np.maximum(size, np.linalg.norm(
                    corners[:, i]-corners[:, j], axis=0))
        r = distance_to_segments(corners.mean(axis=1), segments)
        target = np.maximum(edge_size, far_size*np.minimum(
            1.0, r/zone)**grading)
        marked = np.flatnonzero(size > 1.5*target)
        if marked.size == 0:
            return mesh
        mesh = mesh.refined(marked)
    raise RuntimeError('graded_box_mesh: refinement did not finish.')


def capacitance_matrix(box, layers, conductors, grounded=(), far_size=None,
                       edge_size=None, order=2, side_walls='ground',
                       mesh=None, tolerance=1e-11, direct_limit=20000,
                       **mesh_options):
    """Maxwell capacitance matrix [F] of the conductors in the box.

    box: (a, b, c) [m]; layers: (z_bot, z_top, eps_r) filling [0, c];
    conductors, grounded: lists of conductors, each a list of rectangles
    (x0, x1, y0, y1, z); the grounded ones are held at zero with the
    walls. side_walls: 'ground', or 'open' (natural condition on the four
    side walls: for the plate-capacitor check). Returns (C, info).
    """
    if mesh is None:
        mesh = graded_box_mesh(box, [layer[1] for layer in layers[:-1]],
                               list(conductors)+list(grounded), far_size,
                               edge_size, **mesh_options)
    element = {1: ElementTetP1, 2: ElementTetP2}[order]()
    stiffness = None

    @BilinearForm
    def laplace(u, v, _):
        return dot(grad(u), grad(v))

    mid_z = mesh.p[2, mesh.t].mean(axis=0)
    for z_bot, z_top, eps_r in layers:
        inside = np.flatnonzero((mid_z > z_bot) & (mid_z < z_top))
        part = eps_r*laplace.assemble(Basis(mesh, element, elements=inside))
        stiffness = part if stiffness is None else stiffness+part
    basis = Basis(mesh, element)
    X, Y, Z = basis.doflocs
    scale = max(box)
    near = 1e-9*scale

    def on(rectangles):
        mask = np.zeros(X.size, dtype=bool)
        for x0, x1, y0, y1, z in rectangles:
            mask |= ((np.abs(Z-z) < near) & (X > x0-near) & (X < x1+near)
                     & (Y > y0-near) & (Y < y1+near))
        return mask

    fixed = (Z < near) | (Z > box[2]-near)
    if side_walls == 'ground':
        fixed |= ((X < near) | (X > box[0]-near) | (Y < near)
                  | (Y > box[1]-near))
    masks = [on(conductor) for conductor in conductors]
    for conductor in grounded:
        fixed |= on(conductor)
    for mask in masks:
        fixed |= mask
    free = np.flatnonzero(~fixed)
    stiffness = stiffness.tocsr()
    A = stiffness[free][:, free].tocsc()
    direct = free.size <= direct_limit
    if direct:
        solve = spla.splu(A).solve
    else:
        # Incomplete factorization as preconditioner. Its dropping breaks
        # the symmetry, so GMRES rather than conjugate gradients.
        ilu = spla.spilu(A, drop_tol=1e-5, fill_factor=30,
                         permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                         options=dict(SymmetricMode=True))
        preconditioner = spla.LinearOperator(A.shape, ilu.solve)
    potentials, iterations = [], []
    for mask in masks:
        phi = mask.astype(float)
        right = -(stiffness[free] @ phi)
        if direct:
            solution = solve(right)
            iterations.append(0)
        else:
            count = [0]

            def callback(_):
                count[0] += 1
            solution, flag = spla.gmres(A, right, rtol=tolerance,
                                        M=preconditioner, restart=80,
                                        maxiter=10, callback=callback,
                                        callback_type='pr_norm')
            if flag != 0:
                raise RuntimeError('capacitance_matrix: GMRES stopped '
                                   f'({flag}).')
            iterations.append(count[0])
        residual = np.linalg.norm(A @ solution-right)/np.linalg.norm(right)
        if residual > 1e-8:
            raise RuntimeError('capacitance_matrix: residual '
                               f'{residual:.1e}.')
        phi[free] = solution
        potentials.append(phi)
    C = EPS0*np.array([[a @ (stiffness @ b) for b in potentials]
                       for a in potentials])
    info = dict(dofs=int(free.size), elements=int(mesh.t.shape[1]),
                iterations=iterations)
    return C, info


def graded_section_mesh(width, height, z_breaks, strips, far_size,
                        grading=0.75, zone=None, max_rounds=200):
    """Triangular mesh of the cross-section [0, width] x [0, height] with
    the strips (y0, y1, z) on edges, of size far_size away from their end
    points and far_size (r/zone)^grading at the distance r from them."""
    zone = far_size if zone is None else zone
    y = grid_lines(width, [v for s in strips for v in s[:2]], far_size)
    z = grid_lines(height, list(z_breaks)+[s[2] for s in strips], far_size)
    mesh = MeshTri.init_tensor(y, z)
    tips = np.array([(v, s[2]) for s in strips for v in s[:2]
                     if 0.0 < v < width]).T
    for _ in range(max_rounds):
        corners = mesh.p[:, mesh.t]                     # 2 x 3 x n
        size = np.zeros(mesh.t.shape[1])
        for i in range(3):
            size = np.maximum(size, np.linalg.norm(
                corners[:, i]-corners[:, (i+1) % 3], axis=0))
        centre = corners.mean(axis=1)
        r = np.linalg.norm(centre[:, :, None]-tips[:, None, :],
                           axis=0).min(axis=1)
        target = far_size*np.minimum(1.0, r/zone)**grading
        marked = np.flatnonzero(size > 1.5*target)
        if marked.size == 0:
            return mesh
        mesh = mesh.refined(marked)
    raise RuntimeError('graded_section_mesh: refinement did not finish.')


def line_capacitance(width, layers, strips, grounded=(), far_size=None,
                     order=2, **mesh_options):
    """Maxwell capacitance matrix per unit length [F/m] of the strips in
    the cross-section of a grounded box.

    width: of the box [m]; layers: (z_bot, z_top, eps_r) from the floor
    to the lid; strips, grounded: lists of conductors, each a list of
    segments (y0, y1, z). Returns (C, info).
    """
    height = layers[-1][1]
    mesh = graded_section_mesh(
        width, height, [layer[1] for layer in layers[:-1]],
        [s for conductor in list(strips)+list(grounded) for s in conductor],
        far_size, **mesh_options)
    element = {1: ElementTriP1, 2: ElementTriP2}[order]()

    @BilinearForm
    def laplace(u, v, _):
        return dot(grad(u), grad(v))

    stiffness = None
    mid_z = mesh.p[1, mesh.t].mean(axis=0)
    for z_bot, z_top, eps_r in layers:
        inside = np.flatnonzero((mid_z > z_bot) & (mid_z < z_top))
        part = eps_r*laplace.assemble(Basis(mesh, element, elements=inside))
        stiffness = part if stiffness is None else stiffness+part
    Y, Z = Basis(mesh, element).doflocs
    near = 1e-9*max(width, height)

    def on(segments):
        mask = np.zeros(Y.size, dtype=bool)
        for y0, y1, z in segments:
            mask |= (np.abs(Z-z) < near) & (Y > y0-near) & (Y < y1+near)
        return mask

    fixed = ((Z < near) | (Z > height-near) | (Y < near)
             | (Y > width-near))
    masks = [on(conductor) for conductor in strips]
    for conductor in grounded:
        fixed |= on(conductor)
    for mask in masks:
        fixed |= mask
    free = np.flatnonzero(~fixed)
    stiffness = stiffness.tocsr()
    solve = spla.splu(stiffness[free][:, free].tocsc()).solve
    potentials = []
    for mask in masks:
        phi = mask.astype(float)
        phi[free] = solve(-(stiffness[free] @ phi))
        potentials.append(phi)
    C = EPS0*np.array([[a @ (stiffness @ b) for b in potentials]
                       for a in potentials])
    return C, dict(dofs=int(free.size), elements=int(mesh.t.shape[1]))


def covered_cpw_capacitance(strip, slot, heights, eps_r):
    """Capacitance per unit length [F/m] of a coplanar waveguide (strip
    width, slot width) between two ground planes at the distances heights
    = (below, above), in the media eps_r = (below, above), by conformal
    mapping with infinite lateral grounds (partial capacitances):

        C = 2 eps0 sum_i eps_i K(k_i)/K(k_i'),
        k_i = tanh(pi S/(4 h_i))/tanh(pi (S + 2 W)/(4 h_i)).

    Exact when the two heights are equal (the slots are then magnetic
    walls by symmetry), an approximation otherwise.
    """
    total = 0.0
    for height, eps in zip(heights, eps_r):
        k = (np.tanh(np.pi*strip/(4*height))
             / np.tanh(np.pi*(strip+2*slot)/(4*height)))
        total += eps*ellipk(k**2)/ellipk(1-k**2)
    return 2*EPS0*total
