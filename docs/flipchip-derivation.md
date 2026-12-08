# Two metal planes in the shielded layered cavity: derivation

Working notes for the `flipchip` branch. They extend the single-plane
formulation of the package (the Metal IE of the reference paper,
arXiv:2612.07521, sections II to IV) to metal planes at several layer
interfaces. Every formula used by the code is listed in section 10 with the
test that checks it.

Conventions are those of the package: time dependence exp(j omega t),
cavity [0, a] x [0, b] x [0, c] with PEC walls, modes (m, n) with transverse
wavenumber kappa = sqrt(kx^2 + ky^2), kx = m pi/a, ky = n pi/b, and the
normalisation alpha of `cavity.enumerate_cavity_modes`.

## 1. Setting

Metal planes lie at heights z_1 < z_2 < ... < z_P, each at an interface
between two layers. Plane p carries a surface current J_p expanded in RWG
functions. The electric field integral equation on plane p reads

    sum_q  E_tan[p <- q](J_q) = -E_inc,tan    on the metal of plane p,

and Galerkin testing gives the block system of `metal_planes.py`, with
blocks Z_pq between the RWGs of planes p and q.

## 2. Spectral Green's function between two planes

For one mode and one polarization (TE or TM) the stack is a cascade of
transmission lines along z, shorted at z = 0 and z = c. A surface current
on plane q is a shunt current source at the node z_q. The tangential field
at plane p is the voltage at the node z_p. So the single-plane modal
impedance (paper eq. (13)) becomes a transfer impedance,

    Z[p, q] = V(z_p)/I(z_q),

and the dyadic Green's function keeps the form of paper eq. (14) with these
weights: D_pq = Z_TM[p, q] u u^T + Z_TE[p, q] v v^T.

A layer of thickness t, propagation constant kz (Im kz <= 0) and
characteristic admittance Y0 (TE: kz/(omega mu0), TM: omega eps/kz) is the
two-port

    y11 = y22 = -j Y0 cot(kz t) = Y0 (1 + E)/(1 - E),
    y12 = y21 =  j Y0/sin(kz t) = -2 Y0 exp(-j kz t)/(1 - E),

E = exp(-2 j kz t). The exponential forms do not overflow for evanescent
modes. Nodal analysis on the layer interfaces:

* admittance seen from an interface towards a wall, through one more
  layer backed by Y: Y' = y11 - y12^2/(y11 + Y); a layer on a wall has
  Y' = y11;
* self impedance Z[q, q] = 1/(Y_down + Y_up), which is paper eq. (13);
* voltage ratio across a source-free layer, away from the source:
  V_far/V_near = -y12/(y11 + Y_beyond);
* Z[p, q] = Z[q, q] times the ratios of the layers between q and p.

Reciprocity (Z[p, q] = Z[q, p]) is a property of the network. The code
computes the two entries by separate chains and the tests compare them.

Charge kernel. A branch couples to the field through the charge of its
terminal faces. As in the single-plane solver the scalar kernel between
planes p and q has the modal weights alpha (Z_TM[p, q] - Z_TE[p, q])/kappa^2.

## 3. Quasi-static asymptote of two planes across a gap

Planes 0 and 1 at the two faces of a homogeneous gap of thickness d and
permittivity eps_g. Outside the gap: eps_1 below plane 0, eps_2 above
plane 1. For kappa -> infinity, kz -> -j kappa in every layer, the layers
outside the gap look semi-infinite (E -> 0 there), and with
c = coth(kappa d), s = sinh(kappa d) the two node equations are

    TE:  kappa/(j omega mu0) [1 + c, -1/s; -1/s, 1 + c] V = I,
    TM:  (j omega/kappa) [eps_1 + eps_g c, -eps_g/s;
                          -eps_g/s, eps_2 + eps_g c] V = I.

TE. det = (1 + c)^2 - 1/s^2 = 2 (1 + c), so

    A_TE[p, p] = j omega mu0/(2 kappa),
    A_TE[0, 1] = j omega mu0/(2 kappa) exp(-kappa d).

TM. det = eps_1 eps_2 + eps_g (eps_1 + eps_2) c + eps_g^2. With
t = exp(-2 kappa d), c = (1 + t)/(1 - t), and the reflection coefficients
K_i = (eps_g - eps_i)/(eps_g + eps_i), q = K_1 K_2:

    det (1 - t) = (eps_1 + eps_g)(eps_2 + eps_g)(1 - q t),

    phi[0, 0] = (1 + K_2 t)/((eps_1 + eps_g)(1 - q t)),
    phi[1, 1] = (1 + K_1 t)/((eps_2 + eps_g)(1 - q t)),
    phi[0, 1] = 2 eps_g exp(-kappa d)/((eps_1 + eps_g)(eps_2 + eps_g)(1 - q t)),

and the TM asymptote of the scalar (charge) part is (kappa/(j omega)) phi.

Auxiliary weights of the Kummer transformation (`gap_static.layered_asymptote`):

    A_TE as above,    A_TM = A_TE + (kappa/(j omega)) phi.

As in the single-plane solver, the TM weight carries the vector term of
the TE weight, so that the TE and TM parts combine into one
vector-potential kernel. For unequal permittivities the exact O(1/kappa)
term of Z_TM differs from it. The difference stays in the modal remainder,
as upstream.

Limits. d -> infinity: t -> 0, phi[p, p] -> 1/(eps_p' + eps_g), the two
half-spaces of the single-plane solver, and phi[0, 1] -> 0. eps_1 = eps_2 =
eps_g: K = 0, phi[0, 1] = exp(-kappa d)/(2 eps_g), a homogeneous medium.

## 4. Image expansion

1/(1 - q t) = sum_n q^n t^n, |q| < 1. Each term is exp(-kappa zeta)/kappa
times a constant, and

    exp(-kappa zeta)/(2 kappa)  <->  1/(4 pi sqrt(rho^2 + zeta^2))

under the 2D Fourier transform. So the scalar kernels are sums of point
charges at vertical offsets zeta_n: the images of the source in the two
dielectric interfaces of the gap.

    pair (p, p):  (s_pp/(4 pi eps0)) [1/rho + sum_{n >= 1} w_n/R_n],
                  zeta_n = 2 n d,  w_n = q^n + K q^(n-1),
                  K = K_2 for plane 0 and K_1 for plane 1,
                  s_pp = 2 eps0/(eps_p' + eps_g);
    pair (0, 1):  (s_01/(4 pi eps0)) sum_{n >= 0} w_n/R_n,
                  zeta_n = (2 n + 1) d,  w_n = q^n,
                  s_01 = 4 eps0 eps_g/((eps_1 + eps_g)(eps_2 + eps_g)),

R_n = sqrt(rho^2 + zeta_n^2). The vector kernel has no images (non-magnetic
layers): mu0/(4 pi R) at the offset |z_p - z_q|.

Truncation. The series is cut at N terms with |q|^N <= tolerance. The
Kummer decomposition is exact for any N, because the same N images are
subtracted in the modal sum and restored in space. N only sets the decay
of the remainder. For Si / vacuum / Si, q = 0.704 and a tolerance 1e-8
keeps 53 images.

Far field. Summing all images, s_pp (1 + sum_n w_n) = s_01 sum_n w_n =
2 eps0/(eps_1 + eps_2): far from the source (rho >> d) both kernels are
that of a charge at an interface between eps_1 and eps_2. The gap
disappears, as it must (checked symbolically in the tests).

## 5. Spatial form of the auxiliary kernel in the cavity

The modal sum of exp(-kappa zeta)/(2 kappa) over the cavity modes is the
free-space kernel 1/(4 pi R) summed over the images of the source in the
four side walls. The images form a lattice in the 2a-by-2b cell with
reflection parities (sx, sy), exactly as in the single-plane static
completion, with R measured at the vertical offset zeta. Parities for the
electric current: charges DD, x component ND, y component DN.

So the operator restored in closed form is, for each pair of planes,

    Z_static[p, q] = (s_pq/(j omega)) S[p, q] + j omega L[p, q],

    S[p, q] = B_p^T P[p, q] B_q,
    P[p, q](k, h) = 1/(4 pi eps0 A_k A_h) int_k int_h
                    sum_n w_n sum_lattice (sx sy)/R_n,
    L[p, q](i, j) = mu0/(4 pi) int int f_i . diag(sy, sx)-parity lattice sum
                    of 1/R at the offset |z_p - z_q| . f_j,

with B_p = [C_a, A_l] the face incidence of the RWG charges and of the
terminal charges of the branches of plane p. For p = q the n = 0 direct
term and its lattice are the single-plane static completion, unchanged.

## 6. Ewald sum with a vertical offset

1/R = erfc(eta R)/R + erf(eta R)/R. The first part is summed over the
lattice in real space. The second is smooth and is summed over the cavity
modes. Its 2D Fourier transform at the offset zeta is (2 pi/g) E(g, zeta),

    E(g, zeta) = [exp(-g zeta) erfc(g/(2 eta) - eta zeta)
                  + exp(g zeta) erfc(g/(2 eta) + eta zeta)]/2,

which reduces to erfc(g/(2 eta)) at zeta = 0 (the single-plane weight).
At the reciprocal cutoff of the single-plane sum E stays at the level of
erfc(g/(2 eta)) for every zeta, so the same cutoff is used. The code evaluates E with erfcx to avoid
exp(g zeta) overflow (`gap_static.screened_spectrum`).

Reciprocal coefficients: those of `static_images._make_modes` with
erfc(g/(2 eta)) replaced by sum_n w_n E(g, zeta_n).

Real space, after the split, with F(rho) = sum_n w_n erfc(eta R_n)/R_n:

    direct cell:   sum_n w_n/R_n  -  sum_n w_n erf(eta R_n)/R_n,
    other cells:   parity times F(rho_cell).

The first term of the direct cell is the only part that is not smooth on
the scale of the mesh. It gets the accurate integration of section 7. The
erf term and the other cells are sampled on the 7-point rule of the faces,
as upstream does for the wall images, through radial tables of
-sum_n w_n erf(eta R_n)/R_n and of F.

## 7. Galerkin integrals of the direct cell

I(k, h; zeta) = int_k int_h 1/sqrt(|rho - rho'|^2 + zeta^2) dS dS', and
the same with the linear RWG weights.

The inner integral is analytic (upstream `intG_Fabbri` and the edge terms
of `integral_1_R_tri_RWG`): Phi(rho) = int_h dS'/R is the potential of a
uniformly charged triangle seen at height zeta. Since d Phi/d zeta =
-Omega, the solid angle of the triangle, Phi drops by 2 pi zeta inside the
projection of h and not outside. Phi therefore has a kink along the
projected edges of h, smoothed over a width zeta. The capacitance of an
overlap and the inductance of a plate pair come from the difference
I(k, h; 0) - I(k, h; zeta) = 2 pi zeta (overlap area) + ..., so an error of
the outer rule near these edges is an error of the parallel-plate term
itself.

Outer rule. The outer triangle is subdivided recursively (4 congruent
children) until every sub-triangle T satisfies

    size(T) <= theta delta(T),
    delta(T) = sqrt(max(0, dist2D(centre of T, edges of h) - radius(T))^2
                    + zeta^2),

a lower bound of the 3D distance from T to the edges of h. Each accepted
sub-triangle uses the 7-point rule. Sub-triangles deep inside or far
outside the projection are accepted early. The depth is bounded by
log2(size/(theta zeta)).

Far pairs and far images. When the 3D distance between the two triangles
exceeds a fixed multiple of their size the 7-by-7 point rule is used
instead (measured relative error 5e-9 at 4 sizes, the default, and
6e-10 at 6 sizes).

Coplanar pairs (zeta = 0). The same rule serves the direct kernels of a
plane, with the depth of the subdivision limited: the outer integrand
has only a logarithmic derivative singularity at the edges of the inner
triangle, and the error of the self term falls 16 times per two levels
(5e-3 with no subdivision, which is the 7-point outer rule of the
single-plane solver, 1.5e-6 at the default depth 6). The layered model
uses these kernels for the planes: the capacitance and the inductance
between two planes across a gap d are differences between same-plane
and cross-plane terms, and an error e of the near same-plane terms
becomes about e h/(2 pi d) in them, h the mesh size.

Moments. With u = rho - g_k and u' = rho' - g_h (g: centroids) the kernel
routine returns, per pair of faces,

    m00 = int int 1/R,  m10 = int int u/R,  m01 = int int u'/R,
    m11 = int int u . u'/R,

and an RWG half c (rho - v) on face k against c' (rho' - v') on face h
contributes c c' [m11 - (v - g_k) . m01 - (v' - g_h) . m10
+ (v - g_k) . (v' - g_h) m00]. Centroid-relative moments avoid the
cancellation of absolute coordinates.

Independent check of m00 (tests only). For a radial kernel g(rho) with
(1/rho)(rho H')' = g the two area integrals reduce to line integrals over
the edges,

    int_k int_h g dS dS' = - sum_ij (n_i . n'_j) int_{e_i} int_{e'_j} H dl dl',

n the outward in-plane normals. For g = 1/R: H = R - zeta ln(R + zeta),
smooth for zeta > 0.

## 8. Remainder and assembly

W[p, q] = Z[p, q] - A[p, q] for both polarizations, with A of section 3
truncated as in section 4.

    Z_pq = B_p^T diag(alpha W_TE[p, q], alpha W_TM[p, q]) B_q
           + (s_pq/(j omega)) S[p, q] + j omega L[p, q].

The remainder decays as exp(-2 kappa (distance to the nearest interface
beyond the gap model)) and as |q|^N exp(-2 N kappa d).

Branch columns. A branch injects its current at two terminals of its
plane, so its charge is a pair of point charges (their modal
projection: the extra columns C_l of the charge matrix). The same
decomposition applies with the face potentials of the terminals' faces
in place of the RWG charge: the static kernels carry the extra columns
[C_a, A_l], for the same-plane images and for the cross-plane terms.

## 9. Thin-gap limit

Take the same mesh on both planes and opposite currents, J on plane 0
and -J on plane 1. The field on the planes follows from the combination
Z_a = Z_00 - Z_01 - Z_10 + Z_11. In the quasi-static asymptote of
section 3, with t = exp(-2 kappa d) and kappa d -> 0,

    phi_00 + phi_11 - 2 phi_01 -> kappa d/eps_g,
    A_TE: (j omega mu0/(2 kappa)) 2 (1 - exp(-kappa d)) -> j omega mu0 d,

since (eps_1 + eps_g)(eps_2 + eps_g)(1 - q) = 2 eps_g (eps_1 + eps_2).
Both are independent of kappa: the coupling is local. The potential
difference between the plates is the local charge times d/eps_g and the
tangential field the local current times j omega mu0 d, whatever the
chips. On the mesh,

    Z_a -> d [ (1/(j omega eps_g)) C^T A^-1 C + j omega mu0 M ],

C the face-edge incidence of the RWGs, A the face areas and M the Gram
matrix of the RWGs: lowest-order mixed finite elements of the plate
cavity. Its resonances solve C^T A^-1 C x = k^2 M x with k^2 = omega^2 mu0 eps_g: the modes kt of
the plate cavity lie at f = c kt/(2 pi sqrt(eps_g/eps0)). The corrections are of first order in d_eff/h,
with d_eff = d (1 + q)/(1 - q) the reach of the images and h the mesh
size.

What this demands of the static kernels. The local terms are small
differences between same-plane and cross-plane integrals: 2 pi d A of a
face against a self term of about 2.2 h A. An error delta of the
same-plane terms, relative to the self term, that does not scale with d
becomes delta 2.2 h/(2 pi d) in the plate capacitance and inductance.
Every part of the same-plane kernel therefore has to be integrated as
accurately as the cross-plane one: the direct cell (section 7) and also
the wall images of the faces close to a wall. A face in contact with a
wall shares an edge with its image, and the 7-point outer rule errs
there as on adjacent faces (0.2 to 0.4%). The layered model replaces
both (near_field 'adaptive').

## 10. Aperture formulation on two planes

Every plane of the stack is now metal except for its apertures A_p, and
the unknown of plane p is the magnetic current M_p of the single-plane
solver, E = z x M_p in A_p, expanded in RWGs with coefficients c_p. The
metal planes split the box into cavities (below plane 0, between the
planes, above the last plane) that communicate through the apertures
only. Continuity of the tangential magnetic field across each aperture,
tested with the RWGs, gives

    [ K      -Q   ] [c]   [ 0   ]
    [ -Q^T   -Z_l ] [i] = [ -V_s]

with the branch terms of the single plane (each branch crosses a slot
of one plane).

**Modal weights.** For each cavity mode and polarization the aperture
field of plane p is a voltage V_p and the tangential H a current. The
cavity below plane 0 loads it with the input admittance Y_b of its
layers shorted by the floor, the cavity above the last plane with Y_a,
and a cavity between two planes is the two-port of its layers. For one
layer (kz, Y_c = kz/(omega mu0) for TE and omega eps_g/kz for TM,
thickness d), with the currents into the layer at both ends,

    y11 = y22 = -j Y_c cot(kz d),      y12 = j Y_c/sin(kz d),

and for two planes

    K_pq = P_p^T diag(Y_pq) P_q,
    Y = [ Y_b + y11    y12       ]
        [ y12          y22 + Y_a ].

P_p are the aperture projections of the single-plane solver. Several
layers between two planes are cascaded by eliminating the interfaces
(planes.aperture_admittance). Planes that are not adjacent do not
couple. One plane gives back the single-plane weights 1/Z_TE, 1/Z_TM.
The sign of y12 follows from using the same convention E = z x M on
both planes: with equal aperture fields V_0 = V_1 a thin gap carries
almost no field (y11 + y12 = Y_c tanh(kappa d/2) below cutoff).

**Asymptote.** Below cutoff, kz = -j kappa_g, the two-port is Y_c
coth(kappa_g d) and -Y_c csch(kappa_g d) with Y_c the admittance of
the half space. The single-plane solver completes each side with the
static form s(kappa) = kappa/(j omega mu0) + j omega eps/kappa (TE) and
j omega eps/kappa (TM), whose space-domain counterpart is the static
kernel doubled by the image in the metal plane,

    (1/(j omega mu0)) <div f, div f/(2 pi R)> + j omega eps <f, f/(2 pi R)>.

On the side of the gap the same form is multiplied by coth(kappa d) and
csch(kappa d), expanded in the images of the two metal planes,

    coth(kappa d) = 1 + 2 sum_{n >= 1} exp(-2 n kappa d),
    csch(kappa d) = 2 sum_{n >= 0} exp(-(2 n + 1) kappa d).

Each term is the half-space kernel at the vertical offset zeta = 2 n d
(same plane) or (2 n + 1) d (across), all with weight 2 (section 5:
exp(-kappa zeta)/kappa is the transform of 1/sqrt(rho^2 + zeta^2)).
Unlike the dielectric images of section 4 these do not decay: the
series is truncated at P terms and the remainder,

    coth - (P terms) = 2 exp(-2 (P + 1) kappa d)/(1 - exp(-2 kappa d)),

stays in the modal sum, where it is exact for the modes kept. For the
modes left out (kappa >= kappa_c, the smallest transverse wavenumber
beyond the cutoff) it is below 2 exp(-kappa_c zeta)/(1 - exp(-2 kappa_c
d)) for the first image zeta left out. Images are kept while this bound
exceeds the tolerance (gap_static.aperture_gap_images): none for a gap
that the cutoff resolves, about ln(2/tol)/(2 kappa_c d) for a thin one.
The asymptote subtracted from the modal weights is

    A_00 = s_1 + s_g (1 + 2 sum exp(-2 n kappa d)),
    A_11 = s_2 + s_g (1 + 2 sum exp(-2 n kappa d)),
    A_01 = -s_g 2 sum exp(-(2 n + 1) kappa d),

and the static kernels restored are those of the single plane on each
plane, with (eps_1 + eps_g) and (eps_2 + eps_g), plus

    K_pp += c_1 S_pp + c_2 L_pp,      K_01 -= c_1 S_01 + c_2 L_01,
    c_1 = 1/(2 pi j omega mu0),       c_2 = j omega eps_g/(2 pi),

S and L the sums over the images of <div f, div f/R> and <f, f/R> with
their weights (static_gap.prepare_aperture_gap_static). A plane without
apertures still images the other one (S_pp, L_pp of the open plane).

**Wall images.** In the cavity each kernel carries the images in the
side walls with the magnetic parities: the image of a basis function is
its mirror image (the component of M across a wall is reversed), so the
charges have even images in both directions (NN) and the components DN
and ND, against DD, ND, DN for the electric current. The Ewald sum of
section 6 holds with these mode families. The uniform NN mode is left
out: it adds a constant to the charge kernel, and the charge of an RWG
sums to zero.

**Thin gap.** With equal fields on the two planes the gap contributes
s_g tanh(kappa d/2), of order kappa d: where both planes are open the
fields above and below a thin gap are nearly equal, and the same-plane
and cross-plane static terms cancel to that order. As in section 9 the
same-plane terms must then be integrated as accurately as the
cross-plane ones (near_field 'adaptive': direct cell and nearest wall
images by the adaptive rule). With opposite fields the gap gives s_g
coth(kappa d/2) -> 2/(j omega mu0 d): the inductance of the gap, local.

**Bounds.** The aperture solution is stationary in the tangential
electric field of the slots: a capacitance comes out from above and an
inductance from below, opposite to the metal formulation (charges and
currents on the metal). The two bracket the exact value.

## 11. Limitations (current)

* The layered model covers two metallized planes across one homogeneous
  gap layer. Other stacks keep the half-space model per plane and plain
  modal cross blocks.
* The wall images of the z-offset terms use the 7-point samples. For
  the eight cells around the box the difference between the accurate
  moments and that point rule is added for faces close to a wall
  (mirrored source triangles, parity sx sy). Farther cells are not
  corrected.
* Far pairs are evaluated image by image. A radial table of the summed
  images would remove the factor of the number of images. Not done.
* Branches join points of one plane. A branch between the planes (a
  bump) is not modelled yet.
* At the exact cutoff of a mode in a layer between two planes (kz = 0,
  f = c kt/(2 pi sqrt(eps_r))) the admittances of that layer diverge and
  the nodal solution loses its digits. The loss is about eps/delta at
  the relative distance delta from the cutoff. These are the
  resonances of the gap closed by two full planes.

## 12. Checks

| formula | check |
|---|---|
| y11, y12, nodal recursion (section 2) | `tests/test_plane_spectral.py`: 60-digit ABCD cascade (mpmath), reciprocity, single-plane limit, vanishing gap |
| A_TE, A_TM, phi (section 3) | `tests/test_gap_static_derivation.py`: sympy solution of the two-node network; high-kt limit of `plane_impedance` |
| image weights, scales, truncation (section 4) | same file: sympy series coefficients; closed form vs truncated sum |
| E(g, zeta) (section 6) | same file: mpmath Hankel transform of erf(eta R)/R |
| H (section 7) | `tests/test_offset_kernels.py`: sympy radial Laplacian; kernels vs the line-integral form |
| moments and the static operators (sections 5 to 7) | `tests/test_offset_kernels.py`, `tests/test_static_gap.py`: subdivided quadrature and brute-force modal sums |
| Kummer decomposition (section 8) | `tests/test_metal_planes_static.py`: cutoff independence and agreement with the uncompleted series at large cutoff (T4) |
