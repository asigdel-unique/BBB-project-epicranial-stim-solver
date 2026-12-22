"""Tests for export module."""

import json
from pathlib import Path

import numpy as np
import pytest

from epicranial_stim.geometry import build_concentric_4plus1, build_bipolar
from epicranial_stim.solver import solve_field, solve_thermal, check_safety, ThermalResult
from epicranial_stim.export import (
    safety_summary_csv,
    safety_summary_json,
    safety_summary_table,
    write_report,
)


@pytest.fixture
def analysis_results(tmp_path):
    layouts, verdicts, thermals = [], [], []
    for builder in (build_concentric_4plus1, build_bipolar):
        if builder == build_bipolar:
            layout = builder(anode_radius=0.5e-3, cathode_radius=0.5e-3,
                             separation=10e-3, total_current=1e-3, duration=300.0)
        else:
            layout = builder(center_radius=0.5e-3, ring_radius=5e-3,
                             total_current=1e-3, duration=300.0)
        field = solve_field(layout, Nr=30, Nz=20, Nk=64)
        thermal = solve_thermal(field, duration=300.0, Nt=5)
        verdict = check_safety(layout, field, thermal)
        layouts.append(layout)
        verdicts.append(verdict)
        thermals.append(thermal)
    return layouts, verdicts, thermals


def test_csv_output(analysis_results):
    layouts, verdicts, thermals = analysis_results
    csv_str = safety_summary_csv(layouts, verdicts, thermals)
    lines = csv_str.strip().split("\n")
    assert len(lines) == 3  # header + 2 rows
    assert "concentric" in lines[1]
    assert "bipolar" in lines[2]


def test_json_output(analysis_results):
    layouts, verdicts, thermals = analysis_results
    json_str = safety_summary_json(layouts, verdicts, thermals)
    data = json.loads(json_str)
    assert len(data) == 2
    assert "charge_density_max_C_m2" in data[0]


def test_latex_output(analysis_results):
    layouts, verdicts, thermals = analysis_results
    tex = safety_summary_table(layouts, verdicts, thermals)
    assert r"\begin{tabular}" in tex
    assert r"\end{tabular}" in tex


def test_write_report(analysis_results, tmp_path):
    layouts, verdicts, thermals = analysis_results
    written = write_report(tmp_path, layouts, verdicts, thermals)
    assert len(written) == 3
    for p in written:
        assert p.exists()
        assert p.stat().st_size > 0
