"""Integral-equation solvers for planar conductors and apertures in a
shielded layered cavity (metal/PEC and aperture formulations)."""

from .cavity import (CavityModes, Layer, LayeredBackground, ModalBackground,
                     enumerate_cavity_modes, high_kt_admittance,
                     high_kt_impedance, modal_admittance,
                     modal_admittance_remainder, modal_impedance,
                     modal_impedance_remainder, prepare_modal_background)
from .constants import DEFAULT_MODE_CUTOFF, EPS0, MU0
from .gap_static import (GapImages, gap_image_series, layered_asymptote,
                         screened_spectrum)
from .planes import (PlaneModal, PlaneStack, plane_impedance,
                     prepare_plane_modal)
from .static_gap import (GapStatic, plane_incidences, prepare_gap_static,
                         prepare_static_direct_adaptive)
from .excitation import (LumpedBranch, branch_incidence,
                         branch_voltage_functionals,
                         port_voltage_functional, prepare_charge_projection,
                         select_terminal_faces, series_impedance,
                         validate_port_patch)
from .projection import (ApertureProjection, MetalProjection,
                         face_mode_averages, prepare_aperture_projection,
                         prepare_metal_projection)
from .static_direct import StaticDirect, prepare_static_direct
from .static_images import (StaticCombined, StaticImages, add_static,
                            combine_static, prepare_static_images,
                            static_factors)
from .metal import (MetalPrepared, MetalSolution, assemble_metal_system,
                    prepare_metal, solve_metal)
from .aperture import (AperturePrepared, ApertureSolution,
                       assemble_aperture_system, prepare_aperture,
                       solve_aperture)
from .bumps import (Bump, BumpTies, bump_polygon, polygon_capacity,
                    strip_inductance, strip_wall_images)
from .aperture_planes import (AperturePlanesPrepared, AperturePlanesSolution,
                              assemble_aperture_planes_system,
                              prepare_aperture_planes, solve_aperture_planes)
from .metal_planes import (MetalPlanesPrepared, MetalPlanesSolution,
                           assemble_metal_planes_system,
                           bump_inductance, prepare_metal_planes,
                           solve_metal_planes)
from .sweep import SweepResult, solve_sweep
from .fields import reconstruct_face_density
from .mesh import (StlInfo, TriMesh, add_wall_edges, build_tri_mesh,
                   find_wall_edges, load_planar_stl, read_stl)

__all__ = ['MetalPrepared', 'MetalSolution', 'assemble_metal_system',
           'prepare_metal', 'solve_metal', 'AperturePrepared',
           'ApertureSolution', 'assemble_aperture_system', 'prepare_aperture',
           'solve_aperture', 'SweepResult', 'solve_sweep',
           'reconstruct_face_density',
           'LumpedBranch', 'branch_incidence', 'branch_voltage_functionals',
           'port_voltage_functional', 'prepare_charge_projection',
           'select_terminal_faces', 'series_impedance',
           'validate_port_patch', 'ApertureProjection', 'CavityModes', 'DEFAULT_MODE_CUTOFF',
           'EPS0', 'Layer', 'MetalProjection', 'face_mode_averages',
           'prepare_aperture_projection', 'prepare_metal_projection',
           'StaticDirect', 'prepare_static_direct', 'StaticCombined',
           'StaticImages', 'add_static', 'combine_static',
           'prepare_static_images', 'static_factors',
           'LayeredBackground', 'MU0', 'ModalBackground', 'StlInfo',
           'TriMesh', 'add_wall_edges', 'build_tri_mesh',
           'enumerate_cavity_modes', 'find_wall_edges', 'high_kt_admittance',
           'high_kt_impedance', 'load_planar_stl', 'modal_admittance',
           'modal_admittance_remainder', 'modal_impedance',
           'modal_impedance_remainder', 'prepare_modal_background',
           'read_stl', 'PlaneModal', 'PlaneStack', 'plane_impedance',
           'prepare_plane_modal', 'MetalPlanesPrepared',
           'MetalPlanesSolution', 'assemble_metal_planes_system',
           'GapStatic', 'plane_incidences', 'prepare_gap_static',
           'prepare_static_direct_adaptive',
           'bump_inductance', 'prepare_metal_planes', 'solve_metal_planes',
           'AperturePlanesPrepared', 'AperturePlanesSolution',
           'assemble_aperture_planes_system', 'prepare_aperture_planes',
           'solve_aperture_planes',
           'GapImages',
           'Bump', 'BumpTies', 'bump_polygon', 'polygon_capacity',
           'strip_inductance', 'strip_wall_images',
           'gap_image_series', 'layered_asymptote', 'screened_spectrum']
