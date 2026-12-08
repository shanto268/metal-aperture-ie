"""Backward compatibility of the single-plane solvers.

The upstream API (prepare_metal/solve_metal, prepare_aperture/
solve_aperture) must keep the results of the upstream base commit on the
reduced benchmarks B1 and B2: tests/data/upstream_golden.json, written by
tests/data/make_upstream_golden.py.
"""

import numpy as np
import pytest

TOLERANCE = 1e-10


def _complex(pairs):
    array = np.asarray(pairs, dtype=float)
    return array[..., 0]+1j*array[..., 1]


@pytest.mark.parametrize('solver', ['metal', 'aperture'])
def test_upstream_solver_keeps_golden_values(solver, case, golden, request):
    solutions = request.getfixturevalue(f'upstream_{solver}')
    reference = golden['cases'][case.name][solver]
    assert len(solutions) == len(reference)
    for solution, expected in zip(solutions, reference):
        impedance = _complex(expected['input_impedance'])
        assert abs(solution.input_impedance[0]-impedance) <= (
            TOLERANCE*abs(impedance))
        admittance = _complex(expected['port_admittance'])
        assert np.linalg.norm(solution.port_admittance-admittance) <= (
            TOLERANCE*np.linalg.norm(admittance))
