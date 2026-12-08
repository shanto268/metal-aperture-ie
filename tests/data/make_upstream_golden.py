"""Golden values of the upstream single-plane solvers on the reduced
benchmarks (tests/benchmarks.py).

Run once at the upstream base commit (96475fc) to freeze the reference:

    python tests/data/make_upstream_golden.py

The values are written to upstream_golden.json next to this file and are
compared by tests/test_upstream_regression.py, which guards the backward
compatibility of the single-plane API.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import benchmarks  # noqa: E402
import metal_aperture_ie.core as ie  # noqa: E402


def pair(value):
    value = complex(value)
    return [value.real, value.imag]


def main():
    golden = {'base_commit': '96475fc', 'modal_cutoff': benchmarks.MODAL_CUTOFF,
              'frequencies': list(benchmarks.FREQUENCIES), 'cases': {}}
    cutoff = dict(m_max=benchmarks.MODAL_CUTOFF, n_max=benchmarks.MODAL_CUTOFF,
                  num_threads=1)
    for name, make in benchmarks.CASES.items():
        case = make()
        background, branches = case.background(), case.branches()
        ports = [b.name for b in branches]
        metal_mesh, slot_mesh = case.metal_mesh(), case.slot_mesh()
        entry = {'metal_unknowns': metal_mesh.num_active_edges,
                 'slot_unknowns': slot_mesh.num_active_edges,
                 'metal': [], 'aperture': []}
        prepared = ie.prepare_metal(
            metal_mesh, background, branches,
            maximum_terminal_distance=case.maximum_terminal_distance,
            **cutoff)
        for frequency in benchmarks.FREQUENCIES:
            solution = ie.solve_metal(prepared, frequency,
                                      port_branches=ports)
            entry['metal'].append({
                'input_impedance': pair(solution.input_impedance[0]),
                'port_admittance': [[pair(v) for v in row]
                                    for row in solution.port_admittance]})
        prepared = ie.prepare_aperture(slot_mesh, background, branches,
                                       **cutoff)
        for frequency in benchmarks.FREQUENCIES:
            solution = ie.solve_aperture(prepared, frequency,
                                         port_branches=ports)
            entry['aperture'].append({
                'input_impedance': pair(solution.input_impedance[0]),
                'port_admittance': [[pair(v) for v in row]
                                    for row in solution.port_admittance]})
        golden['cases'][name] = entry
        print(name, entry['metal_unknowns'], entry['slot_unknowns'],
              np.round(entry['metal'][0]['input_impedance'], 6),
              np.round(entry['aperture'][0]['input_impedance'], 6))
    (HERE/'upstream_golden.json').write_text(json.dumps(golden, indent=1))


if __name__ == '__main__':
    main()
