"""Layered cavity with several metal planes: TE/TM transfer impedances
between the planes.

A :class:`PlaneStack` is the shielded layered cavity of
:class:`~metal_aperture_ie.core.cavity.LayeredBackground` with metal (or
aperture) planes at several layer interfaces z_p. For every cavity mode
(m, n) and polarization the stack is a cascade of transmission lines
shorted by the bottom and top walls; a unit shunt current source at plane
q gives the voltage Z[p, q] at plane p (transfer impedance, p != q) or the
impedance seen by the source (p = q), which is the single-plane modal
impedance of ``cavity.modal_impedance``: the parallel of the two shorted
stacks.

Formulation: nodal analysis on the layer interfaces. A layer of thickness
t, propagation constant kz and characteristic admittance Y0 is a
two-port with

    y11 = y22 = -j Y0 cot(kz t) = Y0 (1 + E)/(1 - E),
    y12 = y21 = j Y0/sin(kz t)  = -2 Y0 exp(-j kz t)/(1 - E),

E = exp(-2 j kz t). With Im kz <= 0 these forms neither overflow nor
cancel for evanescent modes of any order. The admittances seen from an
interface towards the bottom and the top walls follow from the recursion
Y' = y11 - y12^2/(y11 + Y), the self impedance of an interface is
1/(Y_down + Y_up), and the voltage ratio across a source-free layer is
-y12/(y11 + Y) with Y the admittance beyond the layer.

The Green's function of the tangential electric field between two planes
has the spectral form of the single plane (eq. (14) of the paper) with
these weights: D_pq = Z_TM[p, q] u u^T + Z_TE[p, q] v v^T.

Work split as in cavity: :func:`prepare_plane_modal` holds what does not
depend on the frequency, :func:`plane_impedance` evaluates one frequency,
vectorized over the modes.
"""

from dataclasses import dataclass

import numpy as np

from .cavity import Layer, LayeredBackground, _angular_frequency
from .constants import EPS0, MU0

__all__ = ['PlaneStack', 'PlaneModal', 'prepare_plane_modal',
           'plane_impedance', 'aperture_admittance']


@dataclass(frozen=True)
class PlaneStack:
    """Rectangular PEC cavity [0, dim_x] x [0, dim_y] x [0, dim_z] filled
    by layers, with metal planes at the heights z_planes.

    The layers obey the rules of LayeredBackground; z_planes must be
    strictly increasing and each must coincide with an interface between
    two layers (tolerance 1e-12 dim_z). Checked on construction.
    """
    dim_x: float
    dim_y: float
    dim_z: float
    z_planes: tuple
    layers: tuple
    name: str = ''

    def __post_init__(self):
        layers = tuple(Layer(float(layer.z_bot), float(layer.z_top),
                             complex(layer.eps_r), str(layer.label))
                       for layer in self.layers)
        object.__setattr__(self, 'layers', layers)
        for field in ('dim_x', 'dim_y', 'dim_z'):
            object.__setattr__(self, field, float(getattr(self, field)))
        z_planes = tuple(float(z) for z in np.atleast_1d(self.z_planes))
        object.__setattr__(self, 'z_planes', z_planes)
        if not z_planes:
            raise ValueError('InvalidPlanes: at least one plane is '
                             'required.')
        for index in range(len(z_planes)):
            self.single_plane(index)        # validates layers and z_p
        if np.any(np.diff(z_planes) <= self.tolerance):
            raise ValueError('InvalidPlanes: z_planes must be strictly '
                             'increasing.')

    @property
    def tolerance(self):
        """Geometric tolerance of the layer stack [m]."""
        return 1e-12*self.dim_z

    @property
    def num_planes(self):
        return len(self.z_planes)

    def single_plane(self, index):
        """LayeredBackground of the same cavity with its metal plane at
        z_planes[index]."""
        return LayeredBackground(dim_x=self.dim_x, dim_y=self.dim_y,
                                 dim_z=self.dim_z,
                                 z_metal=self.z_planes[index],
                                 layers=self.layers, name=self.name)


@dataclass(frozen=True)
class PlaneModal:
    """Frequency-independent data of the transfer impedances.

    eps_r, thickness: one entry per layer, from the bottom wall up.
    plane_interfaces: for every plane, the number of layers below it
    (interface i separates layers i - 1 and i).
    """
    stack: PlaneStack
    modes: object               # CavityModes
    kt2: np.ndarray
    eps_r: np.ndarray
    thickness: np.ndarray
    plane_interfaces: tuple

    @property
    def num_planes(self):
        return len(self.plane_interfaces)


def prepare_plane_modal(stack, modes):
    """Collect the frequency-independent data of stack and modes."""
    if not isinstance(stack, PlaneStack):
        raise TypeError('stack must be a PlaneStack.')
    if (modes.dim_x, modes.dim_y) != (stack.dim_x, stack.dim_y):
        raise ValueError('ModesMismatch: the modes were enumerated for '
                         'another cross-section.')
    z_top = np.array([layer.z_top for layer in stack.layers])
    interfaces = tuple(int(np.argmin(np.abs(z_top-z)))+1
                       for z in stack.z_planes)
    return PlaneModal(
        stack=stack, modes=modes, kt2=modes.kx**2+modes.ky**2,
        eps_r=np.array([layer.eps_r for layer in stack.layers]),
        thickness=np.array([layer.z_top-layer.z_bot
                            for layer in stack.layers]),
        plane_interfaces=interfaces)


def _layer_two_ports(prepared, omega):
    """y11 and y12 of every layer, TE and TM: four lists of arrays over
    the modes."""
    k0_squared = omega**2*MU0*EPS0
    y11_TE, y12_TE, y11_TM, y12_TM = [], [], [], []
    for eps_r, thickness in zip(prepared.eps_r, prepared.thickness):
        kz = np.sqrt((k0_squared*eps_r-prepared.kt2).astype(np.complex128))
        kz = np.where(kz.imag > 0, -kz, kz)
        decay = np.expm1(-2j*kz*thickness)          # E - 1
        self_factor = -(2+decay)/decay              # (1 + E)/(1 - E)
        mutual_factor = 2*np.exp(-1j*kz*thickness)/decay
        Y0_TE = kz/(omega*MU0)
        Y0_TM = omega*EPS0*eps_r/kz
        y11_TE.append(Y0_TE*self_factor)
        y12_TE.append(Y0_TE*mutual_factor)
        y11_TM.append(Y0_TM*self_factor)
        y12_TM.append(Y0_TM*mutual_factor)
    return y11_TE, y12_TE, y11_TM, y12_TM


def _nodal_impedance(y11, y12, plane_interfaces):
    """Z[p, q] over the modes from the two-ports of the layers."""
    num_layers = len(y11)
    # Admittance seen from interface i (1..L-1) towards each wall.
    down = [None]*(num_layers+1)
    up = [None]*(num_layers+1)
    down[1] = y11[0]
    for i in range(1, num_layers-1):
        down[i+1] = y11[i]-y12[i]**2/(y11[i]+down[i])
    up[num_layers-1] = y11[num_layers-1]
    for i in range(num_layers-2, 0, -1):
        up[i] = y11[i]-y12[i]**2/(y11[i]+up[i+1])
    # Voltage ratios across layer i (between interfaces i and i + 1), for
    # a source below (V_{i+1}/V_i) and above (V_i/V_{i+1}).
    ratio_up = [None]*num_layers
    ratio_down = [None]*num_layers
    for i in range(1, num_layers-1):
        ratio_up[i] = -y12[i]/(y11[i]+up[i+1])
        ratio_down[i] = -y12[i]/(y11[i]+down[i])
    num_planes = len(plane_interfaces)
    Z = np.empty((num_planes, num_planes, y11[0].size), dtype=np.complex128)
    for q, source in enumerate(plane_interfaces):
        Z[q, q] = 1/(down[source]+up[source])
        value = Z[q, q]
        position = source
        for p in range(q+1, num_planes):
            for i in range(position, plane_interfaces[p]):
                value = value*ratio_up[i]
            position = plane_interfaces[p]
            Z[p, q] = value
        value = Z[q, q]
        position = source
        for p in range(q-1, -1, -1):
            for i in range(position-1, plane_interfaces[p]-1, -1):
                value = value*ratio_down[i]
            position = plane_interfaces[p]
            Z[p, q] = value
    return Z


def plane_impedance(prepared, frequency):
    """Exact TE/TM impedances (Z_TE, Z_TM) between the planes, each of
    shape (num_planes, num_planes, num_modes): Z[p, q, k] is the voltage
    of mode k at plane p for a unit shunt current source at plane q.
    Raises ValueError at a cavity resonance (non-finite impedance)."""
    omega = _angular_frequency(frequency)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        y11_TE, y12_TE, y11_TM, y12_TM = _layer_two_ports(prepared, omega)
        Z_TE = _nodal_impedance(y11_TE, y12_TE, prepared.plane_interfaces)
        Z_TM = _nodal_impedance(y11_TM, y12_TM, prepared.plane_interfaces)
    if not (np.all(np.isfinite(Z_TE)) and np.all(np.isfinite(Z_TM))):
        raise ValueError('SingularModalImpedance: a cavity mode resonates at '
                         f'{frequency} Hz (non-finite modal impedance).')
    return Z_TE, Z_TM


def _cascade(y11, y12, first, last):
    """(Y11, Y12, Y22) of the layers first..last-1 in cascade, between
    the lower interface of the first and the upper one of the last."""
    Y11, Y12, Y22 = y11[first], y12[first], y11[first]
    for layer in range(first+1, last):
        total = Y22+y11[layer]
        Y11 = Y11-Y12**2/total
        Y22 = y11[layer]-y12[layer]**2/total
        Y12 = -Y12*y12[layer]/total
    return Y11, Y12, Y22


def aperture_admittance(prepared, frequency):
    """TE/TM admittance matrices of the apertures of the planes, the
    planes being metal elsewhere: (Y_TE, Y_TM), each of shape
    (P, P, modes), TM meaningful where modes.is_tm.

    The planes split the cavity into P + 1 cavities. The two outer ones
    load their plane with the input admittance of the layers shorted by
    the wall (cavity.modal_admittance, one side). An inner one is the
    two-port of its layers between the planes p - 1 and p. Planes that
    are not adjacent do not couple. Raises ValueError where a cavity
    resonates (non-finite admittance).
    """
    omega = _angular_frequency(frequency)
    y11_TE, y12_TE, y11_TM, y12_TM = _layer_two_ports(prepared, omega)
    bounds = (0, *prepared.plane_interfaces, len(prepared.thickness))
    size = prepared.num_planes
    result = []
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for y11, y12 in ((y11_TE, y12_TE), (y11_TM, y12_TM)):
            Y = np.zeros((size, size, prepared.kt2.size),
                         dtype=np.complex128)
            for index in range(size+1):
                Y11, Y12, Y22 = _cascade(y11, y12, bounds[index],
                                         bounds[index+1])
                if index > 0:
                    Y[index-1, index-1] += Y11
                if index < size:
                    Y[index, index] += Y22
                if 0 < index < size:
                    Y[index-1, index] = Y[index, index-1] = Y12
            result.append(Y)
    Y_TE, Y_TM = result
    if not (np.all(np.isfinite(Y_TE))
            and np.all(np.isfinite(Y_TM[..., prepared.modes.is_tm]))):
        raise ValueError('SingularModalAdmittance: a cavity between the '
                         f'planes resonates at {frequency} Hz (non-finite '
                         'modal admittance).')
    return Y_TE, Y_TM
