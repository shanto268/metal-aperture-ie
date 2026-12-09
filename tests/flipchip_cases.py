"""Small two-plane (flip-chip) cases of the multi-plane tests.

Rectangular pads on structured triangular grids: deterministic, a few
hundred unknowns, solved in a fraction of a second.
"""

import numpy as np

import metal_aperture_ie.core as ie

UM = 1e-6
SILICON = 11.45


def rectangle_grid(x0, x1, y0, y1, nx, ny, z):
    """Nodes (n x 3) and one-based triangles of an nx-by-ny grid of the
    rectangle, every cell split along alternating diagonals."""
    xs, ys = np.linspace(x0, x1, nx+1), np.linspace(y0, y1, ny+1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    nodes = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    faces = []
    for i in range(nx):
        for j in range(ny):
            a, b = i*(ny+1)+j, (i+1)*(ny+1)+j
            c, d = b+1, a+1
            if (i+j) % 2 == 0:
                faces += [(a, b, c), (a, c, d)]
            else:
                faces += [(a, b, d), (b, c, d)]
    return nodes, np.array(faces)+1


def merge(parts):
    """One node/triangle pair from disjoint parts."""
    nodes, faces, offset = [], [], 0
    for part_nodes, part_faces in parts:
        nodes.append(part_nodes)
        faces.append(part_faces+offset)
        offset += part_nodes.shape[0]
    return np.vstack(nodes), np.vstack(faces)


def pads_mesh(rectangles, z, step, wall_box=None):
    """TriMesh of rectangular pads (x0, x1, y0, y1) at height z with a
    grid of about step."""
    parts = [rectangle_grid(x0, x1, y0, y1,
                            max(1, round((x1-x0)/step)),
                            max(1, round((y1-y0)/step)), z)
             for x0, x1, y0, y1 in rectangles]
    return ie.build_tri_mesh(*merge(parts), wall_box=wall_box)


class MiniFlipChip:
    """Mirror-symmetric stack silicon / vacuum gap / silicon in a
    300 x 240 um box, with two pads and a branch on each plane.

    Lower plane: pads A, B and the source branch 'feed' across their gap;
    upper plane: pads C, D, facing A and B, and the 50 ohm branch 'top'.
    swapped=True mirrors the structure in z (C, D below; A, B above).
    """
    box = (300*UM, 240*UM)
    chip = 100*UM
    lower_pads = ((60*UM, 140*UM, 80*UM, 160*UM),
                  (160*UM, 240*UM, 80*UM, 160*UM))
    upper_pads = ((70*UM, 145*UM, 90*UM, 150*UM),
                  (155*UM, 230*UM, 90*UM, 150*UM))

    def __init__(self, gap=8*UM, step=10*UM, swapped=False, eps_chip=SILICON,
                 eps_gap=1.0):
        self.gap, self.step, self.swapped = gap, step, swapped
        z1, z2 = self.chip, self.chip+gap
        self.z_planes = (z1, z2)
        self.stack = ie.PlaneStack(
            dim_x=self.box[0], dim_y=self.box[1], dim_z=z2+self.chip,
            z_planes=self.z_planes,
            layers=[ie.Layer(0.0, z1, eps_chip, 'lower chip'),
                    ie.Layer(z1, z2, eps_gap, 'gap'),
                    ie.Layer(z2, z2+self.chip, eps_chip, 'upper chip')])
        self.z_feed, self.z_top = (z2, z1) if swapped else (z1, z2)

    def meshes(self):
        feed_side = pads_mesh(self.lower_pads, self.z_feed, self.step)
        top_side = pads_mesh(self.upper_pads, self.z_top, self.step)
        return [top_side, feed_side] if self.swapped else [feed_side,
                                                           top_side]

    def branches(self):
        y = 120*UM
        return [ie.LumpedBranch('feed', (135*UM, y+2*UM, self.z_feed),
                                (165*UM, y+2*UM, self.z_feed),
                                source_voltage=1.0, role='feed'),
                ie.LumpedBranch('top', (140*UM, y-2*UM, self.z_top),
                                (160*UM, y-2*UM, self.z_top), R=50.0,
                                role='load')]


class TinyFlipChip:
    """Two planes with non-matching grids in a 60 x 50 um box, small
    enough for brute-force modal sums that converge across the gap.

    Lower plane: pad A in contact with the wall x = 0, pad B, and the
    source branch 'feed' between them. Upper plane: pads C and D on a
    different grid and the 50 ohm branch 'top'.
    """
    box = (60*UM, 50*UM)
    chip = 30*UM
    lower_pads = ((0.0, 20*UM, 15*UM, 35*UM), (30*UM, 50*UM, 15*UM, 35*UM))
    upper_pads = ((8*UM, 27*UM, 8*UM, 42*UM), (33*UM, 52*UM, 8*UM, 42*UM))

    def __init__(self, gap=10*UM, eps_below=SILICON, eps_gap=1.0,
                 eps_above=SILICON, lower_step=10*UM, upper_step=6.5*UM):
        self.gap = gap
        self.lower_step, self.upper_step = lower_step, upper_step
        z1, z2 = self.chip, self.chip+gap
        self.z_planes = (z1, z2)
        self.eps = (eps_below, eps_gap, eps_above)
        self.stack = ie.PlaneStack(
            dim_x=self.box[0], dim_y=self.box[1], dim_z=z2+self.chip,
            z_planes=self.z_planes,
            layers=[ie.Layer(0.0, z1, eps_below, 'lower chip'),
                    ie.Layer(z1, z2, eps_gap, 'gap'),
                    ie.Layer(z2, z2+self.chip, eps_above, 'upper chip')])

    def meshes(self):
        return [pads_mesh(self.lower_pads, self.z_planes[0], self.lower_step,
                          wall_box=self.box),
                pads_mesh(self.upper_pads, self.z_planes[1],
                          self.upper_step)]

    def branches(self):
        z1, z2 = self.z_planes
        return [ie.LumpedBranch('feed', (20*UM, 25*UM, z1),
                                (30*UM, 25*UM, z1), source_voltage=1.0,
                                role='feed'),
                ie.LumpedBranch('top', (27*UM, 25*UM, z2),
                                (33*UM, 25*UM, z2), R=50.0, role='load')]


class TwoPlateBox:
    """Two full metal planes across a gap, each in contact with the four
    walls: three closed cavities (lower chip, gap, upper chip) with
    analytic resonances."""

    def __init__(self, gap=10*UM, eps=(5.0, 1.0, 2.0),
                 chips=(120*UM, 80*UM), box=(600*UM, 500*UM), cells=(8, 7)):
        self.gap, self.eps, self.chips, self.box = gap, eps, chips, box
        self.cells = cells
        z1 = chips[0]
        z2 = z1+gap
        self.z_planes = (z1, z2)
        self.stack = ie.PlaneStack(
            dim_x=box[0], dim_y=box[1], dim_z=z2+chips[1],
            z_planes=self.z_planes,
            layers=[ie.Layer(0.0, z1, eps[0], 'lower chip'),
                    ie.Layer(z1, z2, eps[1], 'gap'),
                    ie.Layer(z2, z2+chips[1], eps[2], 'upper chip')])

    @property
    def cavities(self):
        """(thickness, relative permittivity) of the three cavities."""
        return ((self.chips[0], self.eps[0]), (self.gap, self.eps[1]),
                (self.chips[1], self.eps[2]))

    def meshes(self):
        nx, ny = self.cells
        return [ie.build_tri_mesh(*rectangle_grid(0.0, self.box[0], 0.0,
                                                  self.box[1], nx, ny, z),
                                  wall_box=self.box)
                for z in self.z_planes]

    def branches(self):
        """The solver needs a branch. The tests use the block of the
        plane currents, which does not depend on it."""
        z1 = self.z_planes[0]
        return [ie.LumpedBranch('probe', (0.25*self.box[0], 0.5*self.box[1],
                                          z1),
                                (0.75*self.box[0], 0.5*self.box[1], z1),
                                source_voltage=1.0, role='feed')]


class OverlapCapacitor:
    """Two plates that overlap across the gap, each fed against a pad of
    its own plane in contact with a wall (ground). At low frequency the
    port admittance of the two branches is j omega times the Maxwell
    capacitance matrix of the plates, the pads and the walls at zero.

    Overlap of the plates: 20 x 30 um.
    """
    box = (100*UM, 60*UM)
    chip = 30*UM
    lower_ground = (0.0, 15*UM, 20*UM, 40*UM)
    lower_plate = (25*UM, 65*UM, 15*UM, 45*UM)
    upper_ground = (85*UM, 100*UM, 20*UM, 40*UM)
    upper_plate = (45*UM, 75*UM, 10*UM, 50*UM)
    ports = ('lower', 'upper')

    def __init__(self, gap=10*UM, eps=(SILICON, 1.0, SILICON), step=5*UM):
        self.gap, self.eps, self.step = gap, eps, step
        z1, z2 = self.chip, self.chip+gap
        self.z_planes = (z1, z2)
        self.layers = ((0.0, z1, eps[0]), (z1, z2, eps[1]),
                       (z2, z2+self.chip, eps[2]))
        self.stack = ie.PlaneStack(
            dim_x=self.box[0], dim_y=self.box[1], dim_z=z2+self.chip,
            z_planes=self.z_planes,
            layers=[ie.Layer(*layer, label) for layer, label in zip(
                self.layers, ('lower chip', 'gap', 'upper chip'))])

    def meshes(self):
        return [pads_mesh(pads, z, self.step, wall_box=self.box)
                for pads, z in (((self.lower_ground, self.lower_plate),
                                 self.z_planes[0]),
                                ((self.upper_ground, self.upper_plate),
                                 self.z_planes[1]))]

    def branches(self):
        z1, z2 = self.z_planes
        middle = 30*UM
        return [ie.LumpedBranch('lower', (15*UM, middle, z1),
                                (25*UM, middle, z1), source_voltage=1.0,
                                role='feed'),
                ie.LumpedBranch('upper', (85*UM, middle, z2),
                                (75*UM, middle, z2), role='feed')]

    def conductors(self):
        """(plates, grounded pads) as lists of rectangles
        (x0, x1, y0, y1, z) for the finite-element reference."""
        z1, z2 = self.z_planes
        return ([[self.lower_plate+(z1,)], [self.upper_plate+(z2,)]],
                [[self.lower_ground+(z1,)], [self.upper_ground+(z2,)]])


def cells_mesh(xs, ys, keep, z, wall_box=None):
    """TriMesh of the cells of the tensor grid xs x ys whose centre
    (x, y) satisfies keep(x, y); alternating diagonals."""
    index = {}
    nodes, faces = [], []

    def node(i, j):
        if (i, j) not in index:
            index[(i, j)] = len(nodes)
            nodes.append((xs[i], ys[j], z))
        return index[(i, j)]

    for i in range(len(xs)-1):
        for j in range(len(ys)-1):
            if not keep(0.5*(xs[i]+xs[i+1]), 0.5*(ys[j]+ys[j+1])):
                continue
            a, b = node(i, j), node(i+1, j)
            c, d = node(i+1, j+1), node(i, j+1)
            if (i+j) % 2 == 0:
                faces += [(a, b, c), (a, c, d)]
            else:
                faces += [(a, b, d), (b, c, d)]
    return ie.build_tri_mesh(np.array(nodes), np.array(faces)+1,
                             wall_box=wall_box)


def graded_lines(start, stop, fine, coarse, ratio=2.0):
    """Lines from start to stop: cells of size fine at start that grow by
    ratio up to coarse, then equal cells."""
    lines, size = [start], fine
    sign = np.sign(stop-start)
    while abs(stop-lines[-1]) > 1.5*size:
        lines.append(lines[-1]+sign*size)
        size = min(coarse, ratio*size)
    count = max(1, round(abs(stop-lines[-1])/size))
    lines += list(np.linspace(lines[-1], stop, count+1)[1:])
    return np.array(lines)


class CoveredCPW:
    """Coplanar waveguide on the lower chip under the ground plane of the
    upper chip (flip-chip covered line).

    Lower plane: a strip of the given length along x, slots around it,
    ground everywhere else (in contact with the four walls). Upper plane:
    metal over the whole cross-section. Branches 'near' and 'far' join
    the ground to the two ends of the strip across the end gaps.

    The box is longer than the strip by margin at each end. With the
    default (two cells: one of ground, one of gap) the line runs from
    wall to wall and the return current of the upper plane closes
    through the end walls next to the ports. With a strip that ends far
    from the walls it has to turn towards the side walls instead, and
    the ends are felt over a distance of width/pi along the line.
    """
    ports = ('near', 'far')

    def __init__(self, length, gap=10*UM, strip=12*UM, slot=6*UM,
                 width=160*UM, chips=(60*UM, 30*UM),
                 eps=(SILICON, 1.0, SILICON), cell_x=12*UM, strip_cells=4,
                 coarse=20*UM, margin=None, edge=None):
        margin = 2*cell_x if margin is None else margin
        box = (length+2*margin, width)
        self.length, self.gap, self.strip, self.slot = length, gap, strip, slot
        self.box, self.chips, self.eps = box, chips, eps
        self.cell_x, self.strip_cells, self.coarse = cell_x, strip_cells, coarse
        # Cells of size edge at the four edges of the slots, doubling
        # away from them (default: uniform cells strip/strip_cells).
        self.edge = edge
        z1 = chips[0]
        z2 = z1+gap
        self.z_planes = (z1, z2)
        self.layers = ((0.0, z1, eps[0]), (z1, z2, eps[1]),
                       (z2, z2+chips[1], eps[2]))
        self.stack = ie.PlaneStack(
            dim_x=box[0], dim_y=box[1], dim_z=z2+chips[1],
            z_planes=self.z_planes,
            layers=[ie.Layer(*layer, label) for layer, label in zip(
                self.layers, ('lower chip', 'gap', 'upper chip'))])
        centre = 0.5*box[1]
        self.y_strip = (centre-0.5*strip, centre+0.5*strip)
        self.y_ground = (self.y_strip[0]-slot, self.y_strip[1]+slot)
        self.x_strip = (0.5*(box[0]-length), 0.5*(box[0]+length))

    def _lines(self):
        a, b = self.box
        xs = np.linspace(0.0, a, round(a/self.cell_x)+1)
        fine = self.strip/self.strip_cells
        slot_cells = max(1, round(self.slot/fine))
        slot_low = np.linspace(self.y_ground[0], self.y_strip[0],
                               slot_cells+1)[1:]
        strip = np.linspace(*self.y_strip, self.strip_cells+1)[1:]
        slot_high = np.linspace(self.y_strip[1], self.y_ground[1],
                                slot_cells+1)[1:-1]
        if self.edge is not None:
            centre = 0.5*b
            half = graded_lines(self.y_strip[0], centre, self.edge, fine)
            strip = np.concatenate([half[1:], (2*centre-half[::-1])[1:]])
            fine = self.edge
        left = graded_lines(self.y_ground[0], 0.0, fine, self.coarse)[::-1]
        right = graded_lines(self.y_ground[1], b, fine, self.coarse)
        ys = np.concatenate([left, slot_low, strip, slot_high, right])
        return xs, ys

    def meshes(self):
        xs, ys = self._lines()
        x0, x1 = self.x_strip
        end = self.cell_x

        def lower(x, y):
            in_window = (x0-end < x < x1+end
                         and self.y_ground[0] < y < self.y_ground[1])
            on_strip = (x0 < x < x1
                        and self.y_strip[0] < y < self.y_strip[1])
            return on_strip or not in_window
        return [cells_mesh(xs, ys, lower, self.z_planes[0],
                           wall_box=self.box),
                cells_mesh(xs, ys, lambda x, y: True, self.z_planes[1],
                           wall_box=self.box)]

    def branches(self):
        z1 = self.z_planes[0]
        y = 0.5*self.box[1]
        x0, x1 = self.x_strip
        end = self.cell_x
        return [ie.LumpedBranch('near', (x0-end, y, z1), (x0, y, z1),
                                source_voltage=1.0, role='feed'),
                ie.LumpedBranch('far', (x1+end, y, z1), (x1, y, z1),
                                role='feed')]

    def section(self):
        """(width, layers up to the upper ground, strip, grounds) of the
        cross-section for the two-dimensional references."""
        z1 = self.z_planes[0]
        return (self.box[1], self.layers[:2],
                [[self.y_strip+(z1,)]],
                [[(0.0, self.y_ground[0], z1),
                  (self.y_ground[1], self.box[1], z1)]])


def holed_plane(box, cells, polygon, z, cap=True):
    """TriMesh of the rectangle in contact with the walls, cut along a
    polygon (vertices n x 2, counterclockwise): rings of n nodes around
    the polygon, each wider by 1 + 2 pi/n and turned by half a sector,
    then the nodes of the nx-by-ny grid. cap=True: the inside of the
    polygon is a patch of its own (a fan of n faces with its own nodes
    on the polygon); cap=False: a hole."""
    from scipy.spatial import Delaunay

    polygon = np.asarray(polygon, dtype=float)
    n = len(polygon)
    centre = polygon.mean(axis=0)
    spokes = polygon-centre
    spacing = min(box[0]/cells[0], box[1]/cells[1])
    rings, radius, turn = [polygon], np.hypot(*spokes[0]), 0.0
    angles = np.arctan2(spokes[:, 1], spokes[:, 0])
    while 2*np.pi*radius/n < 0.7*spacing:
        radius *= 1+2*np.pi/n
        turn += np.pi/n
        rings.append(centre+radius*np.column_stack(
            [np.cos(angles+turn), np.sin(angles+turn)]))
    xs = np.linspace(0, box[0], cells[0]+1)
    ys = np.linspace(0, box[1], cells[1]+1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    grid = np.column_stack([X.ravel(), Y.ravel()])
    grid = grid[np.hypot(*(grid-centre).T) > radius+0.6*spacing]
    points = np.vstack(rings+[grid])
    triangles = Delaunay(points).simplices
    triangles = triangles[~np.all(triangles < n, axis=1)]
    if cap:
        first = len(points)
        fan = [(first+k, first+(k+1) % n, first+n) for k in range(n)]
        points = np.vstack([points, polygon, centre])
        triangles = np.vstack([triangles, fan])
    nodes = np.column_stack([points, np.full(len(points), z)])
    return ie.build_tri_mesh(nodes, triangles+1, wall_box=box)


class PostedPlates(TwoPlateBox):
    """TwoPlateBox with a round post between the planes, each plane cut
    along the polygon that stands for its footprint (the inside is a
    patch of its own, the cap; cap=False leaves a hole), and a probe
    branch between the planes to look at the modes of the gap."""

    def __init__(self, radius, sides=8, centre=(300*UM, 250*UM),
                 probe=(140*UM, 250*UM), **options):
        options.setdefault('eps', (1.0, 1.0, 1.0))
        super().__init__(**options)
        self.radius, self.centre, self.probe = radius, centre, probe
        self.polygon = ie.bump_polygon(centre, radius, sides)
        self.bump = ie.Bump('post', centre, radius)

    def meshes(self, cap=True):
        return [holed_plane(self.box, self.cells, self.polygon, z, cap)
                for z in self.z_planes]

    def branches(self):
        z1, z2 = self.z_planes
        return [ie.LumpedBranch('probe', (*self.probe, z1), (*self.probe, z2),
                                source_voltage=1.0)]
