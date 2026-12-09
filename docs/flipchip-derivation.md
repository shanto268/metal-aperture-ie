# Two metal planes in the shielded layered cavity: derivation

Working notes for the `flipchip` branch. They extend the single-plane
formulation of the package (the Metal IE of the reference paper,
arXiv:2612.07521, sections II to IV) to metal planes at several layer
interfaces. Every formula used by the code is listed in section 13 with the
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

At low frequency the magnetic currents are loops, M = z x grad(phi),
with phi the potential in the apertures, linear on each face and
constant on each conductor. Every cavity carries the exact field of
that potential on its boundary, so the Galerkin solution minimizes the
electrostatic energy over these potentials. The metal solver minimizes
the dual energy over the charges.

**Cutoff (T4).** Two planes with pads and non-matching grids in a box
of 60 x 50 um, seen from their apertures (cells of about 10 um, 6 GHz,
`tests/aperture_cases.py`). With the images the port admittance changes by
less than 3e-9 between the cutoffs 15 and 60, at gaps of 10, 2 and
0.5 um. With the half-space completion on each plane the change is
1e-9, 1.3e-5 and 3.3e-4: the remainder of the gap side, coth(kappa d) - 1,
still decays as exp(-2 kappa d). The apertures need the images less
than the metal does, and need them once the gap is far below the cell.

**Overlap capacitor (T5).** Error of the three entries of the Maxwell
matrix against the finite elements, cells of 5 and 2.5 um on both
solvers:

| gap [um] | cells [um] | metal | apertures | middle |
|---|---|---|---|---|
| 10 | 5 | -3.8, -4.0, -4.1 % | +6.7, +8.1, +6.5 % | +1.5, +2.1, +1.2 % |
| 10 | 2.5 | -1.9, -2.2, -2.1 % | +3.1, +3.7, +3.3 % | +0.6, +0.8, +0.6 % |
| 2 | 5 | -3.7, -4.1, -3.9 % | +7.3, +9.2, +7.1 % | +1.8, +2.6, +1.6 % |
| 2 | 2.5 | -2.0, -2.3, -2.1 % | +3.3, +4.1, +3.5 % | +0.7, +0.9, +0.7 % |

(lower plate to ground, between the plates, upper plate to ground.) The
bracket holds entry by entry, and the differences of the matrices are
positive definite. Both errors are of first order in the cell. That of
the apertures is 1.6 to 2.2 times that of the metal on the same cells
(why has not been looked into). Over the six entries at 2.5 um: MAE 0.24 fF and RMSE 0.27 fF
(metal), 0.40 and 0.45 fF (apertures), 0.08 and 0.09 fF (middle of the
bracket), on capacitances of 1.0 to 18.7 fF.

**Covered line (T6).** Coplanar line on the silicon chip (strip of
12 um, slots of 6 um) under the solid upper plane, 10 um above. The
upper plane has no unknowns and enters as the lid of the gap. Error against the
cross-section by finite elements (C = 181.2 pF/m, L = 331.7 nH/m,
Z0 = 42.79 ohm):

| cells at the edges | solver | C | L | Z0 | eps_eff |
|---|---|---|---|---|---|
| 3 um (uniform) | metal | -4.0 % | +4.8 % | +4.5 % | +0.6 % |
| 3 um (uniform) | apertures | +4.8 % | -3.8 % | -4.2 % | +0.8 % |
| 0.75 um | metal | -1.1 % | +1.7 % | +1.4 % | +0.5 % |
| 0.75 um | apertures | +1.1 % | -1.0 % | -1.0 % | +0.1 % |

C from above and L from below, as expected, and first order in the
cell at the edges of the slots (+2.2 % and +0.6 % in C with 1.5 and
0.375 um). The geometric mean of the two solvers is within 0.5 % of
the reference for C and L on both meshes. With the conformal mapping
of the symmetric line: C +4.5 %, L -3.8 % on the uniform cells.

**Open planes (T7).** A plane that is open over the whole cross-section
is not there. The matrix is singular at the modes of the layers that
the apertures join, which are analytic (transverse resonance): the
three layers with both planes open, two layers under a lid with one
plane solid. Box of 600 x 500 um, layers of 120, d and 80 um with
eps_r = 5, 1, 2, modes between 156 and 406 GHz:

| planes open | d [um] | cells | modes | lowest | largest | MAE [GHz] | RMSE [GHz] |
|---|---|---|---|---|---|---|---|
| both | 10 | 8 x 7 | 5 | -4.3e-4 | -1.9e-3 | 0.45 | 0.49 |
| both | 10 | 16 x 14 | 5 | -5.4e-5 | -2.2e-4 | 0.055 | 0.059 |
| both | 1 | 8 x 7 | 6 | -3.3e-4 | -3.4e-3 | 0.55 | 0.68 |
| both | 1 | 16 x 14 | 6 | -4.1e-5 | -3.8e-4 | 0.063 | 0.077 |
| lower | 10 | 8 x 7 | 5 | -1.4e-4 | -1.7e-3 | 0.33 | 0.41 |
| lower | 10 | 16 x 14 | 5 | -1.6e-5 | -1.7e-4 | 0.034 | 0.041 |
| lower | 1 | 8 x 7 | 5 | -7.4e-6 | -1.3e-4 | 0.022 | 0.029 |
| lower | 1 | 16 x 14 | 5 | -5.6e-7 | -8.8e-6 | 0.0015 | 0.0019 |
| upper | 10 | 8 x 7 | 1 | -2.2e-5 | | 0.006 | 0.006 |

All from below. Halving the cells lowers the error of the lowest mode
by 8 to 13. The poles of the matrix are
the modes of the cavities closed by the planes, to 3e-9. These modes
test the admittances of the cavities, the block structure, and that
the image terms and the asymptote taken out of the modal sum are the
same thing (a wrong sign or weight in either moves the modes). They do
not show that the images are needed: with the half-space completion on
each plane the lid at 1 um gives the same error (-7.4e-6).

**Low frequency.** The charge term of K is larger than the term of the
loops by 1/(k h)^2, h the cell. The capacitances above are taken at
100 MHz. With cells of 5 um they change by 1.6e-7 between 50 and
100 MHz and by 5.1e-7 between 100 and 200 MHz (a term in f^2, 1.6e-7
with the metal solver), and at 20 MHz the roundoff shows at 1.2e-6
(metal: none at 5e-8). This is the single-plane formulation,
unchanged.

## 11. Bumps

A bump joins the two planes through the gap. Two models: a lumped
branch between the planes (11.1), which has no field of its own, and a
post with its vertical current (11.2 to 11.6), which has no free
number.

### 11.1 A branch between the planes

The current I_k of the branch leaves terminal faces T_0 of the lower
plane and enters terminal faces T_1 of the upper one.

**Charges.** The column of the branch in the charge incidence is -w on
the faces of T_0 and +w on those of T_1, the weights adding to one on
each plane. The column of one plane alone is not neutral. The pair is.
With q_i the charge column of an RWG or of a branch,

    Z_ik = (1/(j omega)) <q_i, G_phi q_k>,

with the scalar kernel on and between the planes, so the two halves of
the column go through the blocks of sections 3 to 8 unchanged (modal
remainder, static completion of each plane, images of the gap and
cross-plane terms). The branch equation is that of a branch inside a
plane: sum_j Z_kj I_j + (Z_kk + Z_s) I_k = V_s, with Z_s the series
impedance.

**What is left out.** The vertical current of the branch: its vector
potential, the line integral of E_z along it and, in a layered stack,
its coupling G to the charges (11.3). In a homogeneous box the first
two are the inductance of the path, which belongs to Z_s, and G
vanishes. With dielectric chips the terminal charges alone are not the
field of a current that is closed: between two full planes they drive
the modes of the chips, which a vertical current in the gap cannot do.
A branch between the planes is then good for the static capacitance
(G is of the order of an inductance) and not for the inductive part of
the response.

**Thin-gap limit.** By section 9 the opposite currents of two planes
obey the mixed elements of the plate cavity. One bump adds one column e
(the terminal weights) to the incidence:

    K = E^T A^-1 E,   E = [C, e],   mass of the new unknown L_s/(mu0 d).

With L_s = 0 its equation says that the voltage between the planes,
averaged over the terminal faces, vanishes. In the continuum a post of
radius r between two full planes imposes E_z = 0 on its surface. The
gap modes TM_mn0 do not depend on z, so this is a Dirichlet condition
on a circle for the two-dimensional Helmholtz equation, at any gap.
Solving both for the same mode gives the radius of the post that a
terminal stands for. One face of area A of the right-triangle meshes
used here: r_0 = 0.314 sqrt(A) (0.3122, 0.3140, 0.3141 for cells of 75,
37.5 and 18.8 um in a box of 600 x 500 um). The geometric mean distance
of such a triangle from itself is 0.487 sqrt(A). The lowest-order
elements cannot follow the 1/rho current around the terminal and
account for the rest.

**Finite gap.** The charge of a terminal face fringes, its potential
coefficient falls below d/(eps A), and the terminal acts as a wider
post. With L_s = 0, in vacuum, one face at the centre of a box of 600 x
500 um, r_eq/sqrt(A) at gaps of 1, 10 and 37.5 um: 0.354, 0.570 and
1.023 on cells of 37.5 um, 0.333, 0.436 and 0.637 on cells of 75 um.
The radius that a terminal stands for depends on the mesh and on the
gap. It is a calibration, not a model, and the reason for the post of
11.2.

### 11.2 A post: geometry and unknowns

**Footprint.** Each plane is cut along a regular polygon of n sides
around the axis of the post. Its circumradius is r/c_n, with c_n the
logarithmic capacity of the polygon of unit circumradius
(Polya and Szego),

    c_n = 2 sin(pi/n) Gamma(1/n) / (2^(1 + 2/n) sqrt(pi) Gamma(1/2 + 1/n)),

so that the polygon and the circle of radius r have the same
two-dimensional potential far from them (c_8 = 0.9535, c_16 = 0.9878).
The lowest mode of the box with a Dirichlet polygon differs from that
with the circle by 6e-5 (n = 8) and 5e-5 (n = 16) in the test geometry.
The inside of the polygon stays metal: the cap, a patch of faces with
its own nodes on the polygon. Without it the chips would see each
other through the post.

**Strips.** The post is n vertical strips, one on every edge of the
polygon, from one plane to the other. A strip carries a current that is
uniform over its width and its height, and no charge. This is the
current of a post between full planes, whose field does not depend on
z. The charge that the surface of a post carries next to the edge of a
pad is left out.

**Unknowns.** On every edge of the polygon and on each plane p there
are two half-RWGs, as on an edge in contact with a side wall: a_p on
the face outside and b_p on the face of the cap. With s the sign of a
half-RWG on its face (the current that leaves the face through the
edge, per unit coefficient), Kirchhoff on the edge reads

    s_a0 x_a0 + s_b0 x_b0 = I,     s_a1 x_a1 + s_b1 x_b1 = -I,

with I the current up the strip. Three unknowns per edge are left:

    c_p:  x_bp = 1,  x_ap = -s_ap s_bp       (across the edge, within plane p)
    j:    x_a0 = 1,  x_a1 = -s_a0 s_a1,  I = s_a0   (the tie: up the strip).

None of them ends on the edge, so none has a line charge there. With T
the map from (j, c_0, c_1) to the half-RWGs the system is T^T Z T plus
the terms of the strips on the unknowns j.

### 11.3 The field of a vertical current

Take one mode psi of the box, of transverse wavenumber kt, and a
current density K psi z, uniform in z across the gap layer (permittivity
eps_g, gamma^2 = kt^2 - k_g^2). Its field is TM with a vertical vector
potential a(z) psi,

    a'' - gamma_l^2 a = -mu0 K  in the gap (0 in the other layers),
    a and a'/eps continuous, a' = 0 on the covers,
    E_t = grad_t(a')/(j omega mu0 eps),   E_z = (kt^2 a - mu0 K) psi/(j omega mu0 eps).

On the TM line of the mode the vertical current is a uniform series
source in the gap section. The change of variable I -> I + (j omega
eps_g/gamma^2) v moves a uniform series source v to the two ends of the
section as shunt sources of opposite signs, and leaves a local term.
In the units of section 2, with u the TM projection of an in-plane
current and lambda = -/+ K/kt at the lower and upper plane (the charge
that the end of the vertical current would leave there, over kt):

    E_t on plane p:  that of the in-plane TM sources eta lambda_r,
                     eta = kt^2/gamma^2,
    reaction of the vertical current on itself:
                     sum_pr Z_TM,pr eta^2 lambda_p lambda_r
                     + j omega mu0 (d/gamma^2) K K.

`tests/test_bump_derivation.py` solves the equation for a(z) in the
three layers and compares both statements with Z_TM of section 2, mode
by mode, to 1e-9.

**Entry between two bases.** A basis has an in-plane part (projections
te and u) and may have a vertical part (lambda at its two ends). For
one mode, summed over the planes,

    X = Z_TE te te' + Z_TM (u + eta lambda)(u' + eta lambda')
        + j omega mu0 (d kt^2/gamma^2) lambda_0 lambda_0'.

Let q = u + lambda. For the tie, kt u is the charge of the faces plus
the line charge on the edge, and kt lambda takes the line charge away:
kt q is the charge of the faces alone. With E = eta - 1 = k_g^2/gamma^2,
u + eta lambda = q + E lambda, and

    X = Z_TE (te te' + u u')                      vector part, in plane
        + (Z_TM - Z_TE) q q'                      scalar part, faces only
        + G (q lambda' + lambda q')               charges and vertical current
        + (G E - eta Z_TE) lambda lambda'
        + j omega mu0 (d kt^2/gamma^2) lambda_0 lambda_0',
    G = Z_TM E + Z_TE.

**G.** In a homogeneous box Z_TE = j omega mu0 g and Z_TM = gamma^2
g/(j omega eps) with the same g(z, z'), so G = (k^2/(j omega eps) + j
omega mu0) g = 0: the vertical vector potential does not act on the
planes and the charges do not act on the vertical current beyond their
scalar potential. With chips of permittivity eps_c the same-plane term
tends to

    G_pp -> j omega mu0 Gamma_p/(2 kt),   Gamma_p = (eps_c,p - eps_g)/(eps_c,p + eps_g),

at large kt d (0.8425 for silicon on vacuum, checked numerically), and
the cross term vanishes. G is of the order of the vector part. Without
it the post drives the modes of the chips (T8 with silicon chips).

**The vertical current on itself.** In a homogeneous box the last two
lines are j omega mu0 N, with N the double integral over the gap of
the Green's function of the box with Neumann conditions on the covers,

    N = (d - D)/gamma^2,   D = g(z1, z1) - 2 g(z1, z2) + g(z2, z2),

g the Dirichlet one of section 2 (Z_TE = j omega mu0 g). In a series
in z,

    N = sum_p e_p c_p^2/(H (kt^2 + (p pi/H)^2 - k^2)),

c_p the integral of cos(p pi z/H) over the gap, e_0 = 1, e_p = 2. The
term p = 0, d^2/(H (kt^2 - k^2)), is the coupling of the post to the
modes of the box that do not depend on z. It is not small next to a
mode and no static formula holds it.

### 11.4 Kummer decomposition for the post

* Vector part and scalar part of the half-RWGs: sections 3 to 8, with
  the charge of the faces. The static completion already takes the
  faces. The modal remainder is built by the congruence of the
  projections, which holds (W_TM - W_TE) u u. The difference,
  (W_TM - W_TE)(q lambda' + lambda q' - lambda lambda') with kt lambda
  the projection of the open edge, is added for the half-RWGs of the
  footprints (`rim_face_charges`). Left as it was, the line charge
  would sit in the remainder only: an error that does not fall with the
  cutoff and grows with the gap (2 to 13 % of the entries between two
  rims at 10 um).
* G: summed over the modes up to the cutoff (`strip_charge_coupling`).
  Its weight falls as 1/kt^3 and the low modes carry it.
* Vertical current on itself: at large kt it tends to j omega mu0 F,
  F = (kt d - 1 + exp(-kt d))/kt^3, the transform of the mutual partial
  inductance of two parallel filaments of length d at distance s,

      M(s) = (mu0/(2 pi)) [d asinh(d/s) - sqrt(d^2 + s^2) + s].

  The sum of F over the modes of the box is M between the strips plus M
  to their images in the side walls (opposite currents, signs sx sy).
  So: M averaged over the widths of two strips in closed form
  (`strip_inductance`, the logarithm of the self term integrated
  analytically), the images as filaments (`strip_wall_images`), and the
  modal sum of the kernel minus F up to the cutoff
  (`strip_modal_inductance`).

Beyond the cutoff the terms dropped are of relative order (k/kt)^2, as
for the planes.

### 11.5 T8: the mode of a gap with a post

Two full planes in a box of 600 x 500 um, a post of radius r at the
centre. The gap modes do not depend on z and the post is a Dirichlet
circle of the two-dimensional Helmholtz problem at any gap (P2
elements, `tests/reference_post.py`). The lowest mode moves from
390.24 GHz (TM_110) to 461.85, 479.28 and 506.99 GHz with r = 5, 10 and
20 um. Relative error of the mode of the model, read from a voltage in
series with the post (cutoff 24; the planes have 8 x 7, 12 x 10,
16 x 14 and 24 x 21 cells with 8, 12, 16 and 24 sides):

| r [um] | gap [um] | chips | 8 sides | 12 | 16 | 24 |
|---|---|---|---|---|---|---|
| 10 | 1 | vacuum | -8.50e-3 | -5.70e-3 | -2.92e-3 | -1.29e-3 |
| 10 | 10 | vacuum | -2.95e-3 | -2.18e-3 | -8.83e-4 | -2.86e-4 |
| 10 | 20 | vacuum | -1.65e-3 | -1.32e-3 | -4.81e-4 | -1.27e-4 |
| 10 | 40 | vacuum | -8.66e-4 | -7.16e-4 | -2.31e-4 | -3.79e-5 |
| 10 | 10 | silicon, silicon | -8.08e-3 | -4.22e-3 | -1.81e-3 | -6.24e-4 |
| 10 | 10 | silicon, vacuum | -4.68e-3 | -2.99e-3 | -1.28e-3 | -4.45e-4 |
| 5 | 10 | vacuum | -1.31e-3 | | -5.22e-4 | |
| 20 | 10 | vacuum | -8.99e-3 | | -1.47e-3 | |

Over these cases the error is at most 0.90 % with 8 sides (MAE 2.25
GHz, RMSE 2.75 GHz), 0.29 % with 16 (MAE 0.58 GHz, RMSE 0.70 GHz) and
0.13 % with 24 (MAE 0.22 GHz, RMSE 0.30 GHz, six cases). It falls with
the mesh, towards zero, and it is largest where the gap is thin. There
the strips drop out and the model is the mixed elements of section 9
with E_z = 0 on the polygon: at a gap of 0.0625 um the two agree to
3.8e-4 (8 sides) and 2.3e-4 (16), and the lowest-order elements
themselves are 1.11e-2 and 4.2e-3 from the circle. The modal cutoff
moves the mode by 1.3e-5 at most (24, 48, 96). With silicon chips the
mode stays where it is: full planes shield the gap. That needs G:
without it the reactance seen from the post has no zero within 3 % of
the reference.

### 11.6 Limits of the post

* The current of a strip is uniform in z and the post has no charge:
  exact between full planes, an approximation where the planes end
  near the post.
* The footprint is a polygon of the same logarithmic capacity as the
  circle. A post is seen as a circle from a few radii away.
* The mesh must be cut along the polygon on both planes, with the cap
  as a patch of its own.
* The aperture formulation has no post: a post is metal in the gap,
  where that formulation has only the two-port of the gap layer.
  Structures with bumps use the metal formulation.

## 12. Limitations (current)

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
* A branch between the planes has no vertical current (11.1). With
  dielectric chips its inductive response is wrong, and its admittance
  shows the modes of the chips. Bumps are posts (11.2).
* Posts: see 11.6. Posts need two metallized planes across one layer.
* The aperture solver on several planes has no bump, and its image
  series covers two planes across one layer (other stacks: half-space
  model per plane). Its low-frequency limit is that of the single-plane
  formulation (section 10).
* At the exact cutoff of a mode in a layer between two planes (kz = 0,
  f = c kt/(2 pi sqrt(eps_r))) the admittances of that layer diverge and
  the nodal solution loses its digits. The loss is about eps/delta at
  the relative distance delta from the cutoff. These are the
  resonances of the gap closed by two full planes.

## 13. Checks

| formula | check |
|---|---|
| y11, y12, nodal recursion (section 2) | `tests/test_plane_spectral.py`: 60-digit ABCD cascade (mpmath), reciprocity, single-plane limit, vanishing gap |
| A_TE, A_TM, phi (section 3) | `tests/test_gap_static_derivation.py`: sympy solution of the two-node network; high-kt limit of `plane_impedance` |
| image weights, scales, truncation (section 4) | same file: sympy series coefficients; closed form vs truncated sum |
| E(g, zeta) (section 6) | same file: mpmath Hankel transform of erf(eta R)/R |
| H (section 7) | `tests/test_offset_kernels.py`: sympy radial Laplacian; kernels vs the line-integral form |
| moments and the static operators (sections 5 to 7) | `tests/test_offset_kernels.py`, `tests/test_static_gap.py`: subdivided quadrature and brute-force modal sums |
| Kummer decomposition (section 8) | `tests/test_metal_planes_static.py`: cutoff independence and agreement with the uncompleted series at large cutoff (T4) |
| thin-gap limit (section 9) | `tests/test_metal_planes_cavity.py`: the gap modes against the mixed elements of the plate cavity on the same mesh (T7) |
| two planes, capacitance and line (sections 3 to 9) | `tests/test_metal_planes_capacitor.py`: overlap capacitor against 3D finite elements (T5); `tests/test_metal_planes_cpw.py`: covered CPW against a 2D cross-section (T6) |
| magnetic parity of the gap kernels (section 10) | `tests/test_offset_kernels.py`: lattice block with the NN parity against the direct sum; `tests/test_static_gap_magnetic.py`: kernels of the apertures of two planes against modal sums |
| aperture solver on two planes (section 10) | `tests/test_aperture_planes.py`: one plane against the single-plane solver, a solid plane as a lid, three planes, cross block against the uncompleted modal sum, cutoff independence (T4) |
| bounds of the two formulations (section 10) | `tests/test_aperture_planes_capacitor.py` (T5), `tests/test_aperture_planes_cpw.py` (T6): the references between the metal and the aperture solver; `tests/test_aperture_planes_cavity.py` (T7): modes of the layered box |
| branch between the planes (11.1) | `tests/test_metal_planes_bump.py`: columns against the modal series, thin-gap limit against mixed elements with a terminal, equivalent radius against the eigenproblem with a post |
| logarithmic capacity, partial inductances of the strips (11.2, 11.4) | `tests/test_metal_planes_post.py`: Dirichlet polygon against the circle (P2 elements); closed form against direct integration; images against a longer sum; closed form, images and modal remainder against the triple series of the vertical vector potential |
| vertical current on the TM line, G (11.3) | `tests/test_bump_derivation.py`: solution of the equation for a(z) in the three layers, mode by mode; G = 0 in a homogeneous box |
| charge of the faces for half-RWGs (11.4) | `tests/test_metal_planes_post.py`: entries of rim, cap and wall half-RWGs against a slow modal sum with the charge of the faces |
| post (11.2 to 11.5) | `tests/test_metal_planes_post.py`: Kirchhoff on the edges, mode against the eigenproblem with a Dirichlet circle (T8), thin-gap limit, silicon chips |
