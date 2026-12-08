"""Slow independent references of the integrals between two triangles in
parallel planes a vertical distance zeta apart (kernel 1/R,
R = sqrt(|rho - rho'|^2 + zeta^2)).

* line_integral_m00: the two area integrals reduced to line integrals over
  the edges (docs/flipchip-derivation.md, section 7), by adaptive
  quadrature (QUADPACK). Shares nothing with the package kernels.
* subdivided_moments: both triangles cut in m^2 congruent pieces, 6-point
  degree-4 rule on each, kernel sampled point to point. Converges once
  the pieces are small against zeta.
* screened_sum: direct evaluation of the radial sums of the Ewald split.
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import erf, erfc


def _potential(rho, zeta):
    """H with (1/rho)(rho H')' = 1/sqrt(rho^2 + zeta^2)."""
    R = np.sqrt(rho*rho+zeta*zeta)
    if zeta == 0.0:
        return R
    return R-zeta*np.log(R+zeta)


def _edges(triangle):
    a, b, c = triangle
    orientation = np.sign((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    out = []
    for i in range(3):
        start, end = triangle[i], triangle[(i+1) % 3]
        tangent = end-start
        length = np.hypot(*tangent)
        normal = orientation*np.array([tangent[1], -tangent[0]])/length
        out.append((start, tangent, length, normal))
    return out


def line_integral_m00(triangle_k, triangle_h, zeta, tolerance=1e-12):
    """int_k int_h dS dS'/R from the edge-edge integrals of H."""
    triangle_k = np.asarray(triangle_k, dtype=float)
    triangle_h = np.asarray(triangle_h, dtype=float)
    scale = max(np.ptp(triangle_k, axis=0).max(),
                np.ptp(triangle_h, axis=0).max())
    tk, th, z = triangle_k/scale, triangle_h/scale, zeta/scale
    total = 0.0
    for start_k, tangent_k, length_k, normal_k in _edges(tk):
        for start_h, tangent_h, length_h, normal_h in _edges(th):
            weight = float(normal_k @ normal_h)
            if weight == 0.0:
                continue

            def inner(s):
                point = start_k+s*tangent_k
                closest = float(np.clip(((point-start_h) @ tangent_h)
                                        / length_h**2, 0.0, 1.0))

                def integrand(t):
                    delta = point-start_h-t*tangent_h
                    return _potential(np.hypot(delta[0], delta[1]), z)
                breaks = [closest] if 0.0 < closest < 1.0 else None
                return quad(integrand, 0.0, 1.0, points=breaks,
                            epsabs=0.0, epsrel=tolerance, limit=400)[0]
            # Parameters of the outer edge closest to the ends and to the
            # line of the inner edge: where the outer integrand varies.
            marks = set()
            for end in (start_h, start_h+tangent_h):
                marks.add(float(((end-start_k) @ tangent_k)/length_k**2))
            cross = tangent_k[0]*tangent_h[1]-tangent_k[1]*tangent_h[0]
            if cross != 0.0:
                offset = start_h-start_k
                marks.add(float((offset[0]*tangent_h[1]
                                 - offset[1]*tangent_h[0])/cross))
            breaks = sorted(m for m in marks if 0.0 < m < 1.0) or None
            value = quad(inner, 0.0, 1.0, points=breaks, epsabs=0.0,
                         epsrel=tolerance, limit=400)[0]
            total -= weight*length_k*length_h*value
    return total*scale**3


# Dunavant 6-point rule of degree 4 (barycentric points, weights).
_A, _B = 0.445948490915965, 0.091576213509771
_RULE_POINTS = np.array([[_A, _A, 1-2*_A], [_A, 1-2*_A, _A],
                         [1-2*_A, _A, _A], [_B, _B, 1-2*_B],
                         [_B, 1-2*_B, _B], [1-2*_B, _B, _B]])
_RULE_WEIGHTS = np.array([0.223381589678011]*3+[0.109951743655322]*3)


def _subdivided_rule(triangle, pieces):
    """Points (N-by-2) and weights of the composite rule."""
    triangle = np.asarray(triangle, dtype=float)
    a, b, c = triangle
    area = 0.5*abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    corners = []
    for i in range(pieces):
        for j in range(pieces-i):
            corners.append([(i, j), (i+1, j), (i, j+1)])
            if j < pieces-i-1:
                corners.append([(i+1, j), (i+1, j+1), (i, j+1)])
    corners = np.array(corners, dtype=float)/pieces       # (T, 3, 2)
    vertices = (a[None, None, :]
                + corners[..., 0:1]*(b-a)[None, None, :]
                + corners[..., 1:2]*(c-a)[None, None, :])
    points = np.einsum('qv,tvd->tqd', _RULE_POINTS, vertices).reshape(-1, 2)
    weights = np.tile(_RULE_WEIGHTS*area/pieces**2, corners.shape[0])
    return points, weights


def subdivided_moments(triangle_k, triangle_h, zeta, pieces):
    """(m00, m10, m01, m11) of 1/R, the moments about the centroids g:
    weights 1, u = rho - g_k, u' = rho' - g_h and u . u'."""
    points_k, weights_k = _subdivided_rule(triangle_k, pieces)
    points_h, weights_h = _subdivided_rule(triangle_h, pieces)
    u_k = points_k-np.mean(np.asarray(triangle_k, dtype=float), axis=0)
    u_h = points_h-np.mean(np.asarray(triangle_h, dtype=float), axis=0)
    m00, m10, m01, m11 = 0.0, np.zeros(2), np.zeros(2), 0.0
    for first in range(0, points_k.shape[0], 512):
        rows = slice(first, first+512)
        delta = points_k[rows, None, :]-points_h[None, :, :]
        kernel = 1/np.sqrt(delta[..., 0]**2+delta[..., 1]**2+zeta**2)
        kernel *= weights_k[rows, None]*weights_h[None, :]
        row_sum = kernel.sum(axis=1)
        column_sum = kernel.sum(axis=0)
        m00 += row_sum.sum()
        m10 += u_k[rows].T @ row_sum
        m01 += u_h.T @ column_sum
        m11 += np.einsum('id,ij,jd->', u_k[rows], kernel, u_h)
    return m00, m10, m01, m11


def screened_sum(rho, offsets, weights, eta, kind):
    """sum_n w_n erfc(eta R_n)/R_n ('erfc') or sum_n w_n erf(eta R_n)/R_n
    ('erf'), R_n = sqrt(rho^2 + zeta_n^2), term by term."""
    rho = np.asarray(rho, dtype=float)
    function = {'erfc': erfc, 'erf': erf}[kind]
    total = np.zeros(rho.shape, dtype=np.result_type(weights, float))
    for offset, weight in zip(offsets, weights):
        R = np.sqrt(rho**2+offset**2)
        total += weight*function(eta*R)/R
    return total
