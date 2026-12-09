"""Flip-chip test cases seen from their apertures: the mesh of a plane
covers everything that is not metal."""

import numpy as np

import metal_aperture_ie.core as ie

from flipchip_cases import (SILICON, UM, CoveredCPW, OverlapCapacitor,
                            TinyFlipChip, TwoPlateBox, cells_mesh,
                            graded_lines, rectangle_grid)


def complement_mesh(xs, ys, rectangles, z):
    """TriMesh of the cells of the grid xs x ys outside the rectangles
    (x0, x1, y0, y1), which must end on grid lines."""
    def keep(x, y):
        return not any(x0 < x < x1 and y0 < y < y1
                       for x0, x1, y0, y1 in rectangles)
    return cells_mesh(np.asarray(xs), np.asarray(ys), keep, z)


class TinySlots(TinyFlipChip):
    """TinyFlipChip seen from its apertures: both planes are metal on the
    pads only... the other way round, each plane is a metal sheet whose
    apertures are everything but the pads, in contact with the four
    walls. The grids of the two planes do not match. The branches 'feed'
    and 'top' cross the slots between the pads of each plane through the
    middle of a cell.

    flipped: the same structure upside down (patterns, branches and
    chips exchanged).
    """
    lower_lines = (np.arange(0, 61, 10)*UM,
                   np.array([0, 7.5, 15, 20, 30, 35, 42.5, 50])*UM)
    upper_lines = (np.array([0, 8, 17.5, 27, 33, 42.5, 52, 60])*UM,
                   np.array([0, 8, 16.5, 21, 29, 33.5, 42, 50])*UM)

    def __init__(self, gap=10*UM, eps_below=SILICON, eps_gap=1.0,
                 eps_above=4.0, flipped=False):
        if flipped:
            eps_below, eps_above = eps_above, eps_below
        super().__init__(gap=gap, eps_below=eps_below, eps_gap=eps_gap,
                         eps_above=eps_above)
        self.flipped = flipped

    def aperture_meshes(self):
        patterns = [(self.lower_lines, self.lower_pads),
                    (self.upper_lines, self.upper_pads)]
        if self.flipped:
            patterns.reverse()
        return [complement_mesh(*lines, pads, z)
                for (lines, pads), z in zip(patterns, self.z_planes)]

    def branches(self):
        """'feed' (1 V source) across the slot of the lower pattern,
        'top' (50 ohm) across that of the upper one."""
        z_feed, z_top = self.z_planes[::-1] if self.flipped else self.z_planes
        return [ie.LumpedBranch('feed', (20*UM, 25*UM, z_feed),
                                (30*UM, 25*UM, z_feed), source_voltage=1.0,
                                role='feed'),
                ie.LumpedBranch('top', (27*UM, 25*UM, z_top),
                                (33*UM, 25*UM, z_top), R=50.0, role='load')]


class OverlapSlots(OverlapCapacitor):
    """OverlapCapacitor seen from its apertures: each plane is open
    everywhere but on its two pads, on a grid of the step of the pads.
    The branches cross the slots between the grounded pads and the
    plates."""

    def aperture_meshes(self):
        xs, ys = (np.linspace(0.0, size, round(size/self.step)+1)
                  for size in self.box)
        return [complement_mesh(xs, ys, pads, z) for pads, z in (
            ((self.lower_ground, self.lower_plate), self.z_planes[0]),
            ((self.upper_ground, self.upper_plate), self.z_planes[1]))]


class CoveredSlots(CoveredCPW):
    """CoveredCPW seen from its apertures: the slots and the end gaps of
    the lower plane on the grid of the metal, and a solid upper plane.
    slot_edge: cells of that size at the two edges of each slot,
    doubling towards its middle (default: the uniform cells of the
    metal grid)."""

    def __init__(self, length, slot_edge=None, **options):
        super().__init__(length, **options)
        self.slot_edge = slot_edge

    def _lines(self):
        xs, ys = super()._lines()
        if self.slot_edge is None:
            return xs, ys
        fine = self.strip/self.strip_cells
        parts = [ys]
        for low, high in ((self.y_ground[0], self.y_strip[0]),
                          (self.y_strip[1], self.y_ground[1])):
            half = graded_lines(low, 0.5*(low+high), self.slot_edge, fine)
            parts += [half, low+high-half]
        ys = np.sort(np.concatenate(parts))
        return xs, ys[np.concatenate([[True], np.diff(ys) > 1e-6*fine])]

    def aperture_meshes(self):
        xs, ys = self._lines()
        x0, x1 = self.x_strip
        end = self.cell_x

        def slots(x, y):
            in_window = (x0-end < x < x1+end
                         and self.y_ground[0] < y < self.y_ground[1])
            on_strip = (x0 < x < x1
                        and self.y_strip[0] < y < self.y_strip[1])
            return in_window and not on_strip
        return [cells_mesh(xs, ys, slots, self.z_planes[0]), None]


class OpenPlanes(TwoPlateBox):
    """The box of TwoPlateBox with planes that are open over the whole
    cross-section (open: one flag per plane, a closed plane is solid
    metal). With both open there is no metal left and the modes are
    those of the layered box. With one open the other one is a lid: the
    modes of the two layers on its near side, and those of the cavity
    behind it, which the apertures do not see."""

    def __init__(self, open=(True, True), **options):
        super().__init__(**options)
        self.open = open

    def aperture_meshes(self):
        nx, ny = self.cells
        return [ie.build_tri_mesh(*rectangle_grid(
            0.0, self.box[0], 0.0, self.box[1], nx, ny, z)) if is_open
            else None for is_open, z in zip(self.open, self.z_planes)]

    def branches(self):
        """The solver needs a branch. The tests use the block of the
        aperture currents, which does not depend on it."""
        index = self.open.index(True)
        z = self.z_planes[index]
        return [ie.LumpedBranch('probe', (0.25*self.box[0], 0.5*self.box[1],
                                          z),
                                (0.75*self.box[0], 0.5*self.box[1], z),
                                source_voltage=1.0, role='feed')]

    def layered_box(self):
        """(dim_z, layers) of the part of the box that the apertures
        see, as (z_bottom, z_top, eps_r) from its floor."""
        z1, z2 = self.z_planes
        top = self.stack.dim_z
        layers = [(0.0, z1, self.eps[0]), (z1, z2, self.eps[1]),
                  (z2, top, self.eps[2])]
        if self.open == (True, True):
            return layers
        if self.open == (True, False):
            return layers[:2]
        return [(0.0, self.gap, self.eps[1]),
                (self.gap, top-z1, self.eps[2])]

