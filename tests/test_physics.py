"""Physics validation tests for the layered field solver."""

import numpy as np
import pytest

from epicranial_stim.geometry import Contact, ArrayLayout, build_bipolar
from epicranial_stim.solver import (
    TissueLayer,
    DEFAULT_LAYERS,
    solve_field,
)
from epicranial_stim.optimize import _compute_focality, _cortex_surface_idx, run_sweep


def test_homogeneous_half_space():
    """Uniform medium must reproduce V = I / (2 pi sigma sqrt(r^2 + z^2))."""
    sigma = 0.33
    uniform_layers = (
        TissueLayer("a", sigma=sigma, thickness=7e-3,
                     rho=1040, cp=3650, kappa=0.51, omega_b=0.0),
        TissueLayer("b", sigma=sigma, thickness=2e-3,
                     rho=1040, cp=3650, kappa=0.51, omega_b=0.0),
        TissueLayer("c", sigma=sigma, thickness=np.inf,
                     rho=1040, cp=3650, kappa=0.51, omega_b=0.0),
    )
    a = 0.05e-3
    I = 1e-3
    center = Contact(x=0.0, y=0.0, radius=a, area=np.pi * a**2, current=I)
    ret = Contact(x=10.0, y=0.0, radius=a, area=np.pi * a**2, current=-I)
    layout = ArrayLayout(
        name="test_monopole", contacts=(center, ret),
        total_current=I, duration=300.0, total_charge=I * 300.0,
    )

    field = solve_field(layout, uniform_layers,
                        r_max=20e-3, z_max=15e-3, Nr=40, Nz=40, Nk=1024)

    max_err = 0.0
    for ir in range(len(field.r)):
        for iz in range(len(field.z)):
            rv = field.r[ir]
            zv = field.z[iz]
            if rv < 1e-3 or zv < 1e-3:
                continue
            d1 = np.sqrt(rv**2 + zv**2)
            d2 = np.sqrt((rv - 10.0)**2 + zv**2)
            V_exact = I / (2 * np.pi * sigma) * (1.0 / d1 - 1.0 / d2)
            if abs(V_exact) < 1e-8:
                continue
            err = abs(field.V[ir, iz] - V_exact) / abs(V_exact)
            max_err = max(max_err, err)

    assert max_err < 0.02, f"worst-case relative V error = {max_err:.4f}"


def test_jz_interface_continuity():
    """Jz must be continuous across skull-CSF and CSF-cortex interfaces."""
    layout = build_bipolar(
        anode_radius=2e-3, cathode_radius=2e-3,
        separation=10e-3, total_current=1e-3, duration=300.0,
    )
    field = solve_field(layout, DEFAULT_LAYERS, Nr=60, Nz=200, Nk=512)

    interfaces = [7.0e-3, 9.0e-3]
    for z_if in interfaces:
        idx = int(np.searchsorted(field.z, z_if))
        idx = max(1, min(idx, len(field.z) - 2))
        jz_below = field.Jz[:, idx - 1]
        jz_above = field.Jz[:, idx + 1]
        jz_at = field.Jz[:, idx]
        jump_below = np.max(np.abs(jz_at - jz_below))
        jump_above = np.max(np.abs(jz_at - jz_above))
        scale = max(np.max(np.abs(jz_at)), 1e-12)
        assert jump_below / scale < 0.15, (
            f"Jz discontinuity below interface z={z_if*1e3:.0f} mm: "
            f"{jump_below / scale:.4f}"
        )
        assert jump_above / scale < 0.15, (
            f"Jz discontinuity above interface z={z_if*1e3:.0f} mm: "
            f"{jump_above / scale:.4f}"
        )


def test_bipolar_peak_not_at_origin():
    """Bipolar cortical |J| peak must be near r = separation/2, not r = 0."""
    sep = 10e-3
    layout = build_bipolar(
        anode_radius=2e-3, cathode_radius=2e-3,
        separation=sep, total_current=1e-3, duration=300.0,
    )
    field = solve_field(layout, DEFAULT_LAYERS, Nr=100, Nz=60, Nk=256)

    cortex_idx = _cortex_surface_idx(field.z, DEFAULT_LAYERS)
    J_cortex = field.J_mag[:, cortex_idx]
    peak_idx = int(np.argmax(J_cortex))
    r_peak = field.r[peak_idx]

    assert r_peak > 1e-3, f"bipolar peak at r={r_peak*1e3:.2f} mm, too close to origin"

    foc = _compute_focality(field, cortex_idx)
    assert foc > 0, "focality must be positive for bipolar layout"


def test_bipolar_sweep_nonzero_peak():
    """run_sweep for bipolar must find nonzero cortical peak."""
    result = run_sweep(
        center_radii=np.array([2e-3]),
        ring_radii=np.array([10e-3]),
        layout_type="bipolar",
        Nr=60, Nz=40, Nk=128,
    )
    assert len(result.points) == 1
    assert result.points[0].cortical_J_peak > 0
