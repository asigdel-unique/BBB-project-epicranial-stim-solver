"""Tests for geometry module."""

import numpy as np
import pytest

from epicranial_stim.geometry import (
    build_bipolar,
    build_concentric_4plus1,
    contact_positions,
    contact_currents,
)


def test_bipolar_current_conservation():
    layout = build_bipolar(total_current=1e-3)
    currents = contact_currents(layout)
    assert abs(currents.sum()) < 1e-15


def test_bipolar_contact_count():
    layout = build_bipolar()
    assert layout.n_contacts == 2


def test_concentric_current_conservation():
    layout = build_concentric_4plus1(total_current=1e-3)
    currents = contact_currents(layout)
    assert abs(currents.sum()) < 1e-15


def test_concentric_contact_count():
    layout = build_concentric_4plus1()
    assert layout.n_contacts == 5


def test_concentric_ring_positions():
    rr = 5e-3
    layout = build_concentric_4plus1(ring_radius=rr)
    pos = contact_positions(layout)
    for i in range(1, 5):
        dist = np.sqrt(pos[i, 0]**2 + pos[i, 1]**2)
        assert abs(dist - rr) < 1e-12


def test_total_charge():
    layout = build_bipolar(total_current=1e-3, duration=300.0)
    assert abs(layout.total_charge - 0.3) < 1e-12


def test_charge_density_positive():
    layout = build_concentric_4plus1()
    qd = layout.charge_density_per_contact()
    assert np.all(qd > 0)


def test_current_density_positive():
    layout = build_concentric_4plus1()
    jd = layout.current_density_per_contact()
    assert np.all(jd > 0)


def test_concentric_equal_sharing():
    layout = build_concentric_4plus1(total_current=1e-3, current_sharing="equal")
    for c in layout.contacts[1:]:
        assert abs(c.current - 0.25e-3) < 1e-15
