"""Finite-element reference of the overlap capacitor (T5).

Run from the repository root (about 40 minutes, 12 GB):

    python tests/data/make_overlap_reference.py

Writes tests/data/overlap_capacitor_fem.json: for each gap the Maxwell
capacitance matrix of the two plates [fF] on a family of meshes and its
extrapolation.

The error of the elements is governed by the edges of the plates. The
mesh size follows h(r) = max(edge, far (r/zone)^0.75) at the distance r
from them. For far fixed the capacitance is linear in the floor `edge`
(measured ratio of successive differences 2.04 to 2.07), so the three
floors are extrapolated by Aitken's formula. The two values of `far`
(ratio sqrt(2)) then differ by the error of the graded part, between
second order in `far` (the remaining error equals the difference) and
fourth order, expected for second-degree elements (one third of it).
The value quoted is the middle of the two. The uncertainty is a third of
the difference plus the distance between Aitken's limit and the linear
one in the floor.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flipchip_cases import UM, OverlapCapacitor          # noqa: E402
from reference_fem import capacitance_matrix             # noqa: E402

GAPS = (10.0, 2.0)                  # um
FAR = (5.0, 3.54)                   # um
FLOORS = (0.6, 0.3, 0.15)           # um
ZONE = 10.0                         # um
COARSE = dict(far_size=5*UM, edge_size=0.01*UM)     # zone = far: the test


def entries(C):
    return [C[0, 0]*1e15, C[0, 1]*1e15, C[1, 1]*1e15]


def aitken(values):
    a, b, c = values
    return c-(b-c)**2/((a-b)-(b-c))


def linear(values):
    a, b, c = values
    return 2*c-b


def extrapolate(raw):
    """raw[far][floor] -> value, uncertainty, limits in the floor."""
    def limit(rule, far):
        return np.array([rule([raw[far][floor][k] for floor in FLOORS])
                         for k in range(3)])
    limits = {far: limit(aitken, far) for far in FAR}
    difference = limits[FAR[0]]-limits[FAR[1]]
    value = limits[FAR[1]]-2*difference/3
    uncertainty = (np.abs(difference)/3
                   + np.abs(limits[FAR[1]]-limit(linear, FAR[1])))
    return (value.tolist(), uncertainty.tolist(),
            {far: limits[far].tolist() for far in FAR})


def main():
    logging.getLogger('skfem').setLevel(logging.ERROR)
    result = {'units': 'fF', 'entries': ['BB', 'BC', 'CC'],
              'zone_um': ZONE, 'gaps': {}}
    for gap in GAPS:
        case = OverlapCapacitor(gap=gap*UM)
        plates, grounded = case.conductors()
        box = case.box+(case.stack.dim_z,)
        raw = {}
        for far in FAR:
            raw[far] = {}
            for floor in FLOORS:
                C, info = capacitance_matrix(
                    box, case.layers, plates, grounded, far_size=far*UM,
                    edge_size=floor*UM, zone=ZONE*UM)
                raw[far][floor] = entries(C)
                print(gap, far, floor, raw[far][floor], info, flush=True)
        value, uncertainty, limits = extrapolate(raw)
        coarse, info = capacitance_matrix(box, case.layers, plates, grounded,
                                          **COARSE)
        result['gaps'][f'{gap:g}'] = {
            'raw': {f'{far:g}': {f'{floor:g}': raw[far][floor]
                                 for floor in FLOORS} for far in FAR},
            'floor_limits': {f'{far:g}': limits[far] for far in FAR},
            'value': value, 'uncertainty': uncertainty,
            'coarse': entries(coarse), 'coarse_dofs': info['dofs']}
    path = Path(__file__).resolve().parent/'overlap_capacitor_fem.json'
    path.write_text(json.dumps(result, indent=1)+'\n')


if __name__ == '__main__':
    main()
