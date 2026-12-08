"""Reduced versions of the upstream benchmarks B1 and B2, shared by the
regression tests.

The geometries and meshers are those of examples/ (loaded by path, without
changing sys.path); the mesh parameters are coarser than the tutorials so
that every case solves in seconds. The cases are deterministic: the same
nodes and triangles on every run.
"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import metal_aperture_ie.core as ie

EXAMPLES = Path(__file__).resolve().parent.parent/'examples'
UM = 1e-6
MODAL_CUTOFF = 9
FREQUENCIES = (1e9, 5e9)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Case:
    """One benchmark: stack (z limits and eps_r of every layer), the
    height of the metal plane, node/triangle arrays of the two meshes and
    the branch definitions (name, start, end, keyword arguments)."""
    name: str
    box: tuple                  # (dim_x, dim_y, dim_z)
    layers: tuple               # ((z_bot, z_top, eps_r), ...)
    z_metal: float
    metal_nodes: object
    metal_faces: object
    slot_nodes: object
    slot_faces: object
    branch_data: tuple
    maximum_terminal_distance: float

    def background(self, dim_z=None, layers=None):
        layers = self.layers if layers is None else layers
        return ie.LayeredBackground(
            dim_x=self.box[0], dim_y=self.box[1],
            dim_z=self.box[2] if dim_z is None else dim_z,
            z_metal=self.z_metal, name=self.name,
            layers=[ie.Layer(*layer) for layer in layers])

    def branches(self):
        return [ie.LumpedBranch(name, start, end, **options)
                for name, start, end, options in self.branch_data]

    def metal_mesh(self):
        return ie.build_tri_mesh(self.metal_nodes, self.metal_faces,
                                 wall_box=self.box[:2])

    def slot_mesh(self):
        return ie.build_tri_mesh(self.slot_nodes, self.slot_faces)


def b1_case():
    """B1 (two pads, 1 mm box): coarse layers at the pad edges and a
    coarse slot lattice."""
    mesher = _load('b1_mesh', EXAMPLES/'b1_two_pads'/'b1_mesh.py')
    g = mesher.geometry()
    stack = g['stack']
    z_metal = stack['below_metal']
    z_substrate = z_metal-stack['substrate_thickness']
    dim_z = z_metal+stack['vacuum_above']
    P, F_slot, F_metal = mesher.build(
        g, z=z_metal, h0=2.0*UM, ratio=4.0, h_along=40.0*UM,
        coarse=(4.0*UM, 4.0, 120.0*UM), dmax=20.0*UM,
        metal=dict(h0=2.0*UM, ratio=4.0, coarse=(4.0*UM, 4.0),
                   dmax=20.0*UM, interior=60.0*UM),
        slot_interior=(16.0*UM, 0.5, 128.0*UM),
        along_boxes=mesher.corner_boxes(g, 20.0*UM, 20.0*UM))
    (P_slot, F_slot), (P_metal, F_metal) = (mesher.compact(P, F_slot),
                                            mesher.compact(P, F_metal))
    start, end = g['branches']['feed']
    return Case(
        name='B1', box=(g['box'][0], g['box'][1], dim_z),
        layers=((z_substrate, z_metal, stack['substrate_eps_r']),
                (z_metal, dim_z, 1.0)),
        z_metal=z_metal, metal_nodes=P_metal, metal_faces=F_metal,
        slot_nodes=P_slot, slot_faces=F_slot,
        branch_data=(('feed', start, end, dict(source_voltage=1.0)),),
        maximum_terminal_distance=1.5e-6)


def b2_case():
    """Reduced B2 (qubit cell WM1): coarse layers and a 2 um polygon
    simplification; junction source and two 50 ohm loads."""
    mesher = _load('b2_mesh', EXAMPLES/'b2_wm1_cell'/'b2_mesh.py')
    g = mesher.geometry()
    stack = g['stack']
    z_metal = stack['below_metal']
    z_substrate = z_metal-stack['substrate_thickness']
    dim_z = z_metal+stack['vacuum_above']
    P, F_slot, F_metal = mesher.build(
        g, z=z_metal, h0=6.0*UM, ratio=4.0, h_along=150.0*UM,
        coarse=(6.0*UM, 4.0, 300.0*UM), dmax=20.0*UM, tol=2.0*UM,
        metal=dict(h0=6.0*UM, ratio=4.0, coarse=(6.0*UM, 4.0),
                   dmax=20.0*UM, interior=300.0*UM))
    (P_slot, F_slot), (P_metal, F_metal) = (mesher.compact(P, F_slot),
                                            mesher.compact(P, F_metal))
    branch_data = tuple(
        (name, start, end,
         dict(source_voltage=1.0) if name == 'junction'
         else dict(R=g['load_resistance']))
        for name, (start, end) in g['branches'].items())
    return Case(
        name='B2', box=(g['box'][0], g['box'][1], dim_z),
        layers=((0.0, z_substrate, 1.0),
                (z_substrate, z_metal, stack['substrate_eps_r']),
                (z_metal, dim_z, 1.0)),
        z_metal=z_metal, metal_nodes=P_metal, metal_faces=F_metal,
        slot_nodes=P_slot, slot_faces=F_slot, branch_data=branch_data,
        maximum_terminal_distance=5e-6)


CASES = {'B1': b1_case, 'B2': b2_case}
