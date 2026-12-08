"""Quasi-static model of two metal planes across a thin gap: asymptote of
the transfer impedances and its expansion in z images.

Planes 0 and 1 lie at the two faces of a homogeneous gap of thickness d
and permittivity eps_g; the layers adjacent to them outside the gap have
permittivities eps_1 (below plane 0) and eps_2 (above plane 1). For high
transverse wavenumber kappa every line is evanescent with kz = -j kappa,
the far walls and interfaces drop out, and the two-node network of
planes.plane_impedance tends to (docs/flipchip-derivation.md, section 3)

    A_TE[p, q] = j omega mu0/(2 kappa) exp(-kappa |z_p - z_q|),
    A_TM[p, q] = A_TE[p, q] + kappa/(j omega) phi[p, q],

    phi[0, 0] = (1 + K2 t)/((eps_1 + eps_g)(1 - q t)),
    phi[1, 1] = (1 + K1 t)/((eps_2 + eps_g)(1 - q t)),
    phi[0, 1] = 2 eps_g exp(-kappa d)/((eps_1 + eps_g)(eps_2 + eps_g)
                                       (1 - q t)),

t = exp(-2 kappa d), K_i = (eps_g - eps_i)/(eps_g + eps_i), q = K1 K2.
Expanding 1/(1 - q t) gives sums of exp(-kappa zeta_n)/kappa, the
transforms of 1/(2 pi sqrt(rho^2 + zeta_n^2)): point charges seen at the
z offsets zeta_n = 2 n d (same plane) and (2 n + 1) d (other plane),
the images of the source in the two dielectric interfaces of the gap.

The static completion subtracts a finite number of these images from the
modal series and restores them in closed form; the decomposition is exact
for any number of images, which only sets how fast the remainder decays.
With vacuum units as in static_images (kernel 1/R, scale s/(4 pi eps0)):

    pair (p, p): 1/rho + sum_n w_n/sqrt(rho^2 + zeta_n^2),
                 s = 2 eps0/(eps_p' + eps_g), eps_p' outside the gap;
    pair (0, 1): sum_n w_n/sqrt(rho^2 + zeta_n^2),
                 s = 4 eps0 eps_g/((eps_1 + eps_g)(eps_2 + eps_g)).

The vector-potential (TE) part has the single offset |z_p - z_q| and no
images: the layers are non-magnetic.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc, erfcx

from .constants import EPS0, MU0

__all__ = ['GapImages', 'gap_image_series', 'layered_asymptote',
           'screened_spectrum',
           'ApertureGapImages', 'aperture_gap_images',
           'aperture_asymptote']

PAIRS = ((0, 0), (0, 1), (1, 1))


@dataclass(frozen=True)
class GapImages:
    """z images of the charge kernels of two planes across a gap.

    offsets[(p, q)], weights[(p, q)]: z offsets [m] and weights of the
    images of pair (p, q), p <= q; the in-plane direct term (offset 0,
    weight 1) of the pairs (p, p) is not listed. scales[(p, q)]: s of the
    pair, so that the kernel in SI units is s/(4 pi eps0) times the sum.
    eps_*: absolute permittivities. num_images: orders retained.
    """
    gap: float
    eps_below: complex
    eps_gap: complex
    eps_above: complex
    num_images: int
    offsets: dict
    weights: dict
    scales: dict


def gap_image_series(eps_r_below, eps_r_gap, eps_r_above, gap,
                     tolerance=1e-8, max_images=2000):
    """Image series of the gap, truncated where |q|^n <= tolerance.

    eps_r_*: relative permittivities below plane 0, in the gap and above
    plane 1; gap: thickness d [m]. At least the direct term of the pair
    (0, 1) is kept; images of zero weight are dropped.
    """
    if not (np.isscalar(gap) and np.isfinite(gap) and gap > 0):
        raise ValueError('InvalidGap: gap must be a finite positive '
                         'scalar [m].')
    if not (np.isscalar(tolerance) and 0 < tolerance < 1):
        raise ValueError('InvalidTolerance: tolerance must lie in (0, 1).')
    e_1, e_g, e_2 = (EPS0*complex(v) for v in (eps_r_below, eps_r_gap,
                                               eps_r_above))
    K1, K2 = (e_g-e_1)/(e_g+e_1), (e_g-e_2)/(e_g+e_2)
    q = K1*K2
    num_images = 1
    if abs(q) > 0:
        num_images = max(1, int(np.ceil(np.log(tolerance)/np.log(abs(q)))))
    if num_images > max_images:
        raise ValueError('TooManyImages: the image series of the gap needs '
                         f'{num_images} terms (|q| = {abs(q):.6f}).')
    cross = np.arange(num_images)
    same = np.arange(1, num_images+1)
    offsets = {(0, 1): (2*cross+1)*float(gap)}
    weights = {(0, 1): q**cross}
    for pair, K in (((0, 0), K2), ((1, 1), K1)):
        w = q**same+K*q**(same-1)
        keep = w != 0
        offsets[pair] = 2*same[keep]*float(gap)
        weights[pair] = w[keep]
    if all(np.all(w.imag == 0) for w in weights.values()):
        weights = {pair: w.real for pair, w in weights.items()}
    scales = {(0, 0): 2*EPS0/(e_1+e_g), (1, 1): 2*EPS0/(e_2+e_g),
              (0, 1): 4*EPS0*e_g/((e_1+e_g)*(e_2+e_g))}
    return GapImages(gap=float(gap), eps_below=e_1, eps_gap=e_g,
                     eps_above=e_2, num_images=num_images, offsets=offsets,
                     weights=weights, scales=scales)


def layered_asymptote(images, kappa, omega):
    """Auxiliary modal weights (A_TE, A_TM), each of shape (2, 2, K): the
    transforms of the static kernels restored by the completion, with
    exactly the images of `images`."""
    kappa = np.asarray(kappa, dtype=float)
    vector = 1j*omega*MU0/(2*kappa)
    A_TE = np.empty((2, 2, kappa.size), dtype=np.complex128)
    A_TE[0, 0] = A_TE[1, 1] = vector
    A_TE[0, 1] = A_TE[1, 0] = vector*np.exp(-kappa*images.gap)
    A_TM = A_TE.copy()
    for (p, q) in PAIRS:
        total = np.full(kappa.size, 1.0 if p == q else 0.0,
                        dtype=np.complex128)
        for offset, weight in zip(images.offsets[(p, q)],
                                  images.weights[(p, q)]):
            total += weight*np.exp(-kappa*offset)
        scalar = kappa/(1j*omega)*images.scales[(p, q)]/(2*EPS0)*total
        A_TM[p, q] += scalar
        if p != q:
            A_TM[q, p] += scalar
    return A_TE, A_TM


def screened_spectrum(g, eta, zeta):
    """E(g, zeta) = [exp(-g zeta) erfc(g/(2 eta) - eta zeta)
    + exp(g zeta) erfc(g/(2 eta) + eta zeta)]/2, without overflow.

    (2 pi/g) E is the 2D Fourier transform of erf(eta R)/R at the z
    offset zeta, R = sqrt(rho^2 + zeta^2): the reciprocal-space weight of
    the Ewald sum of the wall images. E(g, 0) = erfc(g/(2 eta)).
    """
    g = np.asarray(g, dtype=float)
    plus = g/(2*eta)+eta*zeta
    minus = g/(2*eta)-eta*zeta
    gaussian = np.exp(-(g/(2*eta))**2-(eta*zeta)**2)
    with np.errstate(over='ignore', invalid='ignore'):
        first = np.where(minus >= 0, erfcx(np.maximum(minus, 0))*gaussian,
                         np.exp(-g*zeta)*erfc(minus))
    return 0.5*(first+erfcx(plus)*gaussian)


# --- aperture formulation: gap between two metal planes ---------------------

@dataclass(frozen=True)
class ApertureGapImages:
    """z images of the aperture kernels of a gap between two metal
    planes: same_offsets 2 n d (n >= 1, a plane with itself) and
    cross_offsets (2 n + 1) d (n >= 0, across the gap), all of weight
    `weight` relative to the half-space kernel of one side."""
    gap: float
    kappa_cutoff: float
    same_offsets: np.ndarray
    cross_offsets: np.ndarray
    weight: float = 2.0


def aperture_gap_images(gap, kappa_cutoff, tolerance=1e-8, max_images=2000):
    """Image series of a gap of thickness `gap` [m] between two metal
    planes, coth and csch of kappa d expanded in exponentials. An image at
    the offset zeta is kept while 2 exp(-kappa_cutoff zeta)/(1 -
    exp(-2 kappa_cutoff gap)), the bound of its term and of those beyond
    at the first transverse wavenumber left out of the modal sum
    [rad/m], exceeds the tolerance: the modal sum of the remainder is
    then truncated with that relative error."""
    if not (np.isscalar(gap) and np.isfinite(gap) and gap > 0):
        raise ValueError('InvalidGap: gap must be a finite positive '
                         'scalar [m].')
    if not (np.isscalar(kappa_cutoff) and np.isfinite(kappa_cutoff)
            and kappa_cutoff > 0):
        raise ValueError('InvalidCutoff: kappa_cutoff must be a finite '
                         'positive scalar [rad/m].')
    if not (np.isscalar(tolerance) and 0 < tolerance < 1):
        raise ValueError('InvalidTolerance: tolerance must lie in (0, 1).')
    gap = float(gap)
    reach = -np.log(0.5*tolerance*(-np.expm1(-2*kappa_cutoff*gap)))
    reach /= kappa_cutoff
    count = int(np.ceil(reach/gap))+1
    if count > 2*max_images:
        raise ValueError('TooManyImages: the image series of the gap needs '
                         f'{count} terms (kappa_cutoff gap = '
                         f'{kappa_cutoff*gap:.3g}).')
    offsets = gap*np.arange(1, count+1)
    offsets = offsets[2*np.exp(-kappa_cutoff*offsets)
                      > tolerance*(-np.expm1(-2*kappa_cutoff*gap))]
    order = np.rint(offsets/gap).astype(int)
    return ApertureGapImages(gap=gap, kappa_cutoff=float(kappa_cutoff),
                             same_offsets=offsets[order % 2 == 0],
                             cross_offsets=offsets[order % 2 == 1])


def aperture_asymptote(images, kappa, omega, eps_below, eps_gap, eps_above):
    """Auxiliary modal weights (A_TE, A_TM) of the apertures of two
    planes, each of shape (2, 2, K): the static form of each side,
    s = kappa/(j omega mu0) + j omega eps/kappa (TE) and j omega
    eps/kappa (TM), with exactly the images of `images` on the side of
    the gap. eps_*: absolute permittivities of the layers below plane 0,
    in the gap and above plane 1."""
    kappa = np.asarray(kappa, dtype=float)
    same = np.ones(kappa.size)
    for offset in images.same_offsets:
        same += images.weight*np.exp(-kappa*offset)
    cross = np.zeros(kappa.size)
    for offset in images.cross_offsets:
        cross += images.weight*np.exp(-kappa*offset)
    strong = kappa/(1j*omega*MU0)
    result = []
    for te in (True, False):
        def side(eps):
            weak = 1j*omega*eps/kappa
            return strong+weak if te else weak
        A = np.empty((2, 2, kappa.size), dtype=np.complex128)
        A[0, 0] = side(eps_below)+side(eps_gap)*same
        A[1, 1] = side(eps_above)+side(eps_gap)*same
        A[0, 1] = A[1, 0] = -side(eps_gap)*cross
        result.append(A)
    return tuple(result)
