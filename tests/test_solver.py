"""Tests for solver module."""

import numpy as np
import pytest

from epicranial_stim.geometry import build_concentric_4plus1, build_bipolar
from epicranial_stim.solver import (
    solve_field,
    solve_thermal,
    check_safety,
    DEFAULT_LAYERS,
    SafetyVerdict,
)


@pytest.fixture
def concentric_field():
    layout = build_concentric_4plus1(
        center_radius=0.5e-3, ring_radius=5e-3,
        total_current=1e-3, duration=300.0,
    )
    field = solve_field(layout, Nr=50, Nz=30, Nk=128)
    return layout, field


def test_field_shape(concentric_field):
    layout, field = concentric_field
    assert field.V.shape == (50, 30)
    assert field.J_mag.shape == (50, 30)


def test_field_decays_with_depth(concentric_field):
    layout, field = concentric_field
    j_surface = field.J_mag[0, 0]
    j_deep = field.J_mag[0, -1]
    assert j_surface > j_deep


def test_field_decays_radially(concentric_field):
    layout, field = concentric_field
    j_center = field.J_mag[0, 5]
    j_far = field.J_mag[-1, 5]
    assert j_center > j_far


def test_thermal_nonnegative(concentric_field):
    layout, field = concentric_field
    thermal = solve_thermal(field, duration=300.0, Nt=10)
    assert thermal.dT_max >= 0


def test_thermal_time_monotonic(concentric_field):
    layout, field = concentric_field
    thermal = solve_thermal(field, duration=300.0, Nt=20)
    peak_vs_time = np.max(thermal.dT, axis=0)
    assert np.all(np.diff(peak_vs_time) >= -1e-12)


def test_safety_verdict_structure(concentric_field):
    layout, field = concentric_field
    thermal = solve_thermal(field, duration=300.0, Nt=10)
    verdict = check_safety(layout, field, thermal)
    assert isinstance(verdict, SafetyVerdict)
    assert isinstance(verdict.all_pass, bool)


def test_sigma_profile_matches_layers():
    from epicranial_stim.solver import _sigma_profile
    z = np.array([0.001, 0.005, 0.008, 0.012])
    sigma = _sigma_profile(z, DEFAULT_LAYERS)
    assert sigma[0] == 0.010  # skull
    assert sigma[1] == 0.010  # skull
    assert sigma[2] == 1.650  # CSF (at 8 mm, past 7 mm skull)
    assert sigma[3] == 0.330  # cortex (at 12 mm, past 9 mm skull+CSF)
