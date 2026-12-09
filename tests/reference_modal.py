"""Independent slow reference of the modal Galerkin entries between RWGs
of two planes.

Z_ij = sum_mn alpha_mn [Z_TE (v.B_i)(v.B_j) + Z_TM (u.B_i)(u.B_j)],
u = k/|k|, v = z x u, with B = (int f_x cos(kx x) sin(ky y),
int f_y sin(kx x) cos(ky y)) the projections of the RWGs (eqs. (9)-(15) of
the paper with the transfer impedances between the two planes).

Nothing of the package is used except the mesh arrays: the projections
are integrated by a tensor Gauss rule on every triangle and the transfer
impedances come from the arbitrary-precision ABCD cascade of
reference_tl.

BranchSeries: the entries between RWGs and a lumped branch, whose unit
current takes the charge 1/(j omega) from its start faces to its end
faces (possibly on another plane). With psi = sin(kx x) sin(ky y),

Z_ik = sum_mn alpha_mn (Z_TM - Z_TE)/kt^2 Q_i (P_end - P_start),

Q_i = -int div f_i psi = kx Bx_i + ky By_i, P = average of psi on the
terminal face, the transfer impedances taken between the plane of the
RWG and that of each terminal.
"""

import numpy as np

import reference_tl


def _triangle_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = 0.5*(nodes+1), 0.5*weights
    u, v = np.meshgrid(nodes, nodes, indexing='ij')
    wu, wv = np.meshgrid(weights, weights, indexing='ij')
    # Duffy map of the unit square onto the reference triangle.
    return (u.ravel(), ((1-u)*v).ravel(), ((1-u)*wu*wv).ravel())


def rwg_projections(mesh, basis, kx, ky, order=10):
    """(Bx, By) over the modes for the RWG `basis` (zero-based active
    id) of a TriMesh."""
    a, b, w = _triangle_rule(order)
    Bx = np.zeros(kx.shape)
    By = np.zeros(kx.shape)
    for half in range(2):
        face = mesh.support_faces[basis, half]
        if face == 0:
            continue
        sign = mesh.support_signs[basis, half]
        vertices = mesh.P[mesh.FP[face-1]-1]
        opposite = mesh.P[mesh.support_opposite[basis, half]-1]
        area = mesh.face_areas[face-1]
        points = (vertices[0]+np.outer(a, vertices[1]-vertices[0])
                  + np.outer(b, vertices[2]-vertices[0]))
        f = sign*(points-opposite)/(2*area)
        weights = 2*area*w
        x, y = points[:, 0][:, None], points[:, 1][:, None]
        Bx += np.sum((weights*f[:, 0])[:, None]
                     * np.cos(kx*x)*np.sin(ky*y), axis=0)
        By += np.sum((weights*f[:, 1])[:, None]
                     * np.sin(kx*x)*np.cos(ky*y), axis=0)
    return Bx, By


def modal_entry(layers, dim_x, dim_y, cutoff, frequency, mesh_i, basis_i,
                z_i, mesh_j, basis_j, z_j):
    """Modal Galerkin entry between RWG basis_i at height z_i and RWG
    basis_j at height z_j, modes 0 <= m, n <= cutoff."""
    m, n = np.meshgrid(np.arange(cutoff+1), np.arange(cutoff+1),
                       indexing='ij')
    m, n = m.ravel()[1:], n.ravel()[1:]
    kx, ky = m*np.pi/dim_x, n*np.pi/dim_y
    kappa = np.hypot(kx, ky)
    alpha = (1+(m > 0))*(1+(n > 0))/(dim_x*dim_y)
    Bx_i, By_i = rwg_projections(mesh_i, basis_i, kx, ky)
    Bx_j, By_j = rwg_projections(mesh_j, basis_j, kx, ky)
    z_low, z_high = min(z_i, z_j), max(z_i, z_j)
    total = 0.0
    for k in range(kappa.size):
        te_i = (-ky[k]*Bx_i[k]+kx[k]*By_i[k])/kappa[k]
        te_j = (-ky[k]*Bx_j[k]+kx[k]*By_j[k])/kappa[k]
        tm_i = (kx[k]*Bx_i[k]+ky[k]*By_i[k])/kappa[k]
        tm_j = (kx[k]*Bx_j[k]+ky[k]*By_j[k])/kappa[k]
        Z_TE = reference_tl.transfer_impedance(
            layers, z_low, z_high, frequency, kappa[k], 'TE')[1]
        Z_TM = reference_tl.transfer_impedance(
            layers, z_low, z_high, frequency, kappa[k], 'TM')[1]
        total += alpha[k]*(Z_TE*te_i*te_j+Z_TM*tm_i*tm_j)
    return total


def face_average(mesh, face, kx, ky, order=10):
    """Average of sin(kx x) sin(ky y) on a face (zero-based)."""
    a, b, w = _triangle_rule(order)
    vertices = mesh.P[mesh.FP[face]-1]
    points = (vertices[0]+np.outer(a, vertices[1]-vertices[0])
              + np.outer(b, vertices[2]-vertices[0]))
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    return np.sum((2*w)[:, None]*np.sin(kx*x)*np.sin(ky*y), axis=0)


class BranchSeries:
    """Modal series of the entries between the RWGs of two planes and
    one branch from start = (plane, face) to end = (plane, face),
    zero-based, modes 1 <= m, n <= cutoff. order: points per direction
    of the Gauss rule on a triangle (several per period of the highest
    mode across a cell)."""

    def __init__(self, layers, dim_x, dim_y, cutoff, frequency, meshes,
                 z_planes, start, end, order=40):
        m, n = np.meshgrid(np.arange(1, cutoff+1), np.arange(1, cutoff+1),
                           indexing='ij')
        self.m, self.n = m.ravel(), n.ravel()
        self.kx, self.ky = self.m*np.pi/dim_x, self.n*np.pi/dim_y
        self.kappa = np.hypot(self.kx, self.ky)
        self.alpha = 4/(dim_x*dim_y)
        self.meshes, self.order = meshes, order
        # (Z_TM - Z_TE) between the two planes and on each of them.
        low, high = z_planes
        values = np.empty((3, self.kappa.size), dtype=complex)
        for k, kappa in enumerate(self.kappa):
            te = reference_tl.transfer_impedance(layers, low, high,
                                                 frequency, kappa, 'TE')
            tm = reference_tl.transfer_impedance(layers, low, high,
                                                 frequency, kappa, 'TM')
            values[:, k] = np.subtract(tm, te)
        self.W = {(0, 0): values[0], (0, 1): values[1], (1, 0): values[1],
                  (1, 1): values[2]}
        self.terminals = [
            (plane, sign*face_average(meshes[plane], face, self.kx, self.ky,
                                      order))
            for sign, (plane, face) in ((-1.0, start), (1.0, end))]

    def entry(self, plane, basis, cutoff=None):
        """Entry with the RWG `basis` (zero-based) of `plane`, modes up
        to `cutoff` (default: all)."""
        Bx, By = rwg_projections(self.meshes[plane], basis, self.kx, self.ky,
                                 self.order)
        Q = self.kx*Bx+self.ky*By
        keep = (np.ones(self.kappa.size, dtype=bool) if cutoff is None
                else (self.m <= cutoff) & (self.n <= cutoff))
        total = 0.0
        for terminal_plane, P in self.terminals:
            total += np.sum((self.alpha*self.W[(plane, terminal_plane)]
                             / self.kappa**2*Q*P)[keep])
        return total


def homogeneous_entry(dims, eps_r, cutoff, frequency, mesh_i, basis_i, z_i,
                      mesh_j, basis_j, z_j, order=10):
    """Entry between two RWGs or half-RWGs of a homogeneous box
    dims = (dim_x, dim_y, dim_z), with the charge of their faces only (a
    half-RWG has no line charge on its open edge):

    Z_ij = sum_mn alpha_mn g [j omega mu0 B_i.B_j + Q_i Q_j/(j omega eps)],

    g = sinh(gamma z<) sinh(gamma (dim_z - z>))/(gamma sinh(gamma dim_z)),
    gamma^2 = kt^2 - k^2, the Green's function of the short-circuited
    line, and Q_i = -sum over the faces of i of sign <psi>. order: points
    per direction of the rule on the faces (large faces need more than
    the default across a thin gap).
    """
    from scipy.constants import c, epsilon_0, mu_0
    dim_x, dim_y, dim_z = dims
    m, n = np.meshgrid(np.arange(cutoff+1), np.arange(cutoff+1),
                       indexing='ij')
    m, n = m.ravel()[1:], n.ravel()[1:]
    kx, ky = m*np.pi/dim_x, n*np.pi/dim_y
    alpha = (1+(m > 0))*(1+(n > 0))/(dim_x*dim_y)
    omega = 2*np.pi*frequency
    gamma = np.sqrt((kx**2+ky**2-eps_r*(omega/c)**2).astype(complex))
    low, high = min(z_i, z_j), max(z_i, z_j)
    g = (np.exp(-gamma*(high-low))-np.exp(-gamma*(high+low))
         - np.exp(-gamma*(2*dim_z-high-low))
         + np.exp(-gamma*(2*dim_z-high+low)))/(
             2*gamma*(1-np.exp(-2*gamma*dim_z)))

    def moments(mesh, basis):
        Bx, By = rwg_projections(mesh, basis, kx, ky, order)
        Q = np.zeros(kx.shape)
        for half in range(2):
            face = mesh.support_faces[basis, half]
            if face:
                Q -= mesh.support_signs[basis, half]*face_average(
                    mesh, face-1, kx, ky, order)
        return Bx, By, Q
    Bx_i, By_i, Q_i = moments(mesh_i, basis_i)
    Bx_j, By_j, Q_j = moments(mesh_j, basis_j)
    return np.sum(alpha*g*(1j*omega*mu_0*(Bx_i*Bx_j+By_i*By_j)
                           + Q_i*Q_j/(1j*omega*eps_r*epsilon_0)))
