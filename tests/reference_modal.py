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
