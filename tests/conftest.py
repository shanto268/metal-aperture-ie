"""Shared fixtures: the reduced benchmarks and their upstream solutions."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmarks  # noqa: E402
import metal_aperture_ie.core as ie  # noqa: E402

NUM_THREADS = min(8, os.cpu_count() or 1)


@pytest.fixture(scope='session')
def num_threads():
    return NUM_THREADS


@pytest.fixture(scope='session')
def golden():
    path = Path(__file__).resolve().parent/'data'/'upstream_golden.json'
    return json.loads(path.read_text())


@pytest.fixture(scope='session', params=sorted(benchmarks.CASES))
def case(request):
    return benchmarks.CASES[request.param]()


@pytest.fixture(scope='session')
def upstream_metal(case):
    """Upstream single-plane metal solutions of the case, one per
    benchmark frequency."""
    branches = case.branches()
    prepared = ie.prepare_metal(
        case.metal_mesh(), case.background(), branches,
        maximum_terminal_distance=case.maximum_terminal_distance,
        m_max=benchmarks.MODAL_CUTOFF, n_max=benchmarks.MODAL_CUTOFF,
        num_threads=NUM_THREADS)
    ports = [b.name for b in branches]
    return [ie.solve_metal(prepared, frequency, port_branches=ports)
            for frequency in benchmarks.FREQUENCIES]


@pytest.fixture(scope='session')
def upstream_aperture(case):
    """Upstream single-plane aperture solutions of the case."""
    branches = case.branches()
    prepared = ie.prepare_aperture(
        case.slot_mesh(), case.background(), branches,
        m_max=benchmarks.MODAL_CUTOFF, n_max=benchmarks.MODAL_CUTOFF,
        num_threads=NUM_THREADS)
    ports = [b.name for b in branches]
    return [ie.solve_aperture(prepared, frequency, port_branches=ports)
            for frequency in benchmarks.FREQUENCIES]
