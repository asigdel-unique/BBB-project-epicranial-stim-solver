"""Sensitivity analysis: skull thickness, skull conductivity, current amplitude."""

from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

from .geometry import build_concentric_4plus1, build_bipolar
from .solver import (
    DEFAULT_LAYERS, TissueLayer, solve_field, solve_thermal, check_safety,
    FieldResult, ThermalResult, SafetyVerdict,
)
from .optimize import _cortex_surface_idx, _compute_focality


@dataclasses.dataclass
class SingleRunResult:
    layout_name: str
    field: FieldResult
    thermal: ThermalResult
    verdict: SafetyVerdict
    focality_50: float
    cortical_peak_J: float
    cortical_peak_E: float


@dataclasses.dataclass
class SensitivityResult:
    param_name: str
    param_label: str
    param_unit: str
    param_values: np.ndarray
    conc_focality: np.ndarray
    conc_cortical_J: np.ndarray
    conc_cortical_E: np.ndarray
    conc_thermal: np.ndarray
    conc_safe: np.ndarray
    bip_focality: np.ndarray
    bip_cortical_J: np.ndarray
    bip_cortical_E: np.ndarray
    bip_thermal: np.ndarray
    bip_safe: np.ndarray


def _run_single(
    layout,
    layers: Sequence[TissueLayer],
    duration: float,
) -> SingleRunResult:
    field = solve_field(layout, layers, Nr=120, Nz=70, Nk=300)
    thermal = solve_thermal(field, layout=layout, layers=layers, duration=duration, Nt=30)
    verdict = check_safety(layout, field, thermal)
    cortex_idx = _cortex_surface_idx(field.z, layers)
    foc = _compute_focality(field, cortex_idx)
    jp = float(field.J_mag[0, cortex_idx])
    sigma_cortex = field.sigma_at_z[cortex_idx]
    ep = jp / sigma_cortex if sigma_cortex > 0 else 0.0
    return SingleRunResult(
        layout_name=layout.name,
        field=field, thermal=thermal, verdict=verdict,
        focality_50=foc, cortical_peak_J=jp, cortical_peak_E=ep,
    )


def _make_layers(
    base_layers: Sequence[TissueLayer],
    skull_thickness: float | None = None,
    skull_sigma: float | None = None,
) -> tuple[TissueLayer, ...]:
    result = []
    for lay in base_layers:
        kw = dataclasses.asdict(lay)
        if lay.name == "skull":
            if skull_thickness is not None:
                kw["thickness"] = skull_thickness
            if skull_sigma is not None:
                kw["sigma"] = skull_sigma
        result.append(TissueLayer(**kw))
    return tuple(result)


def sweep_skull_thickness(
    thicknesses_mm: np.ndarray | None = None,
    center_radius: float = 2.0e-3,
    ring_radius: float = 10.0e-3,
    total_current: float = 1.0e-3,
    duration: float = 300.0,
    base_layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    verbose: bool = True,
) -> SensitivityResult:
    if thicknesses_mm is None:
        thicknesses_mm = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

    n = len(thicknesses_mm)
    conc_foc = np.zeros(n)
    conc_j = np.zeros(n)
    conc_e = np.zeros(n)
    conc_dt = np.zeros(n)
    conc_safe = np.zeros(n, dtype=bool)
    bip_foc = np.zeros(n)
    bip_j = np.zeros(n)
    bip_e = np.zeros(n)
    bip_dt = np.zeros(n)
    bip_safe = np.zeros(n, dtype=bool)

    for i, t_mm in enumerate(thicknesses_mm):
        if verbose:
            print(f"  Skull thickness = {t_mm:.1f} mm [{i+1}/{n}]")
        layers = _make_layers(base_layers, skull_thickness=t_mm * 1e-3)

        conc = build_concentric_4plus1(
            center_radius=center_radius, ring_radius=ring_radius,
            return_contact_radius=center_radius,
            total_current=total_current, duration=duration,
        )
        bip = build_bipolar(
            anode_radius=center_radius, cathode_radius=center_radius,
            separation=ring_radius,
            total_current=total_current, duration=duration,
        )

        rc = _run_single(conc, layers, duration)
        rb = _run_single(bip, layers, duration)

        conc_foc[i] = rc.focality_50
        conc_j[i] = rc.cortical_peak_J
        conc_e[i] = rc.cortical_peak_E
        conc_dt[i] = rc.thermal.dT_max
        conc_safe[i] = rc.verdict.all_pass

        bip_foc[i] = rb.focality_50
        bip_j[i] = rb.cortical_peak_J
        bip_e[i] = rb.cortical_peak_E
        bip_dt[i] = rb.thermal.dT_max
        bip_safe[i] = rb.verdict.all_pass

    return SensitivityResult(
        param_name="skull_thickness", param_label="Skull thickness",
        param_unit="mm", param_values=thicknesses_mm,
        conc_focality=conc_foc, conc_cortical_J=conc_j,
        conc_cortical_E=conc_e, conc_thermal=conc_dt, conc_safe=conc_safe,
        bip_focality=bip_foc, bip_cortical_J=bip_j,
        bip_cortical_E=bip_e, bip_thermal=bip_dt, bip_safe=bip_safe,
    )


def sweep_skull_conductivity(
    conductivities: np.ndarray | None = None,
    center_radius: float = 2.0e-3,
    ring_radius: float = 10.0e-3,
    total_current: float = 1.0e-3,
    duration: float = 300.0,
    base_layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    verbose: bool = True,
) -> SensitivityResult:
    if conductivities is None:
        conductivities = np.array([0.004, 0.006, 0.008, 0.010, 0.013, 0.016, 0.020])

    n = len(conductivities)
    conc_foc = np.zeros(n)
    conc_j = np.zeros(n)
    conc_e = np.zeros(n)
    conc_dt = np.zeros(n)
    conc_safe = np.zeros(n, dtype=bool)
    bip_foc = np.zeros(n)
    bip_j = np.zeros(n)
    bip_e = np.zeros(n)
    bip_dt = np.zeros(n)
    bip_safe = np.zeros(n, dtype=bool)

    for i, sigma in enumerate(conductivities):
        if verbose:
            print(f"  Skull sigma = {sigma:.4f} S/m [{i+1}/{n}]")
        layers = _make_layers(base_layers, skull_sigma=sigma)

        conc = build_concentric_4plus1(
            center_radius=center_radius, ring_radius=ring_radius,
            return_contact_radius=center_radius,
            total_current=total_current, duration=duration,
        )
        bip = build_bipolar(
            anode_radius=center_radius, cathode_radius=center_radius,
            separation=ring_radius,
            total_current=total_current, duration=duration,
        )

        rc = _run_single(conc, layers, duration)
        rb = _run_single(bip, layers, duration)

        conc_foc[i] = rc.focality_50
        conc_j[i] = rc.cortical_peak_J
        conc_e[i] = rc.cortical_peak_E
        conc_dt[i] = rc.thermal.dT_max
        conc_safe[i] = rc.verdict.all_pass

        bip_foc[i] = rb.focality_50
        bip_j[i] = rb.cortical_peak_J
        bip_e[i] = rb.cortical_peak_E
        bip_dt[i] = rb.thermal.dT_max
        bip_safe[i] = rb.verdict.all_pass

    return SensitivityResult(
        param_name="skull_conductivity", param_label="Skull conductivity",
        param_unit="S/m", param_values=conductivities,
        conc_focality=conc_foc, conc_cortical_J=conc_j,
        conc_cortical_E=conc_e, conc_thermal=conc_dt, conc_safe=conc_safe,
        bip_focality=bip_foc, bip_cortical_J=bip_j,
        bip_cortical_E=bip_e, bip_thermal=bip_dt, bip_safe=bip_safe,
    )


def sweep_current_amplitude(
    currents_mA: np.ndarray | None = None,
    center_radius: float = 2.0e-3,
    ring_radius: float = 10.0e-3,
    duration: float = 300.0,
    base_layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    verbose: bool = True,
) -> SensitivityResult:
    if currents_mA is None:
        currents_mA = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

    n = len(currents_mA)
    conc_foc = np.zeros(n)
    conc_j = np.zeros(n)
    conc_e = np.zeros(n)
    conc_dt = np.zeros(n)
    conc_safe = np.zeros(n, dtype=bool)
    bip_foc = np.zeros(n)
    bip_j = np.zeros(n)
    bip_e = np.zeros(n)
    bip_dt = np.zeros(n)
    bip_safe = np.zeros(n, dtype=bool)

    for i, I_mA in enumerate(currents_mA):
        if verbose:
            print(f"  Current = {I_mA:.2f} mA [{i+1}/{n}]")
        I = I_mA * 1e-3

        conc = build_concentric_4plus1(
            center_radius=center_radius, ring_radius=ring_radius,
            return_contact_radius=center_radius,
            total_current=I, duration=duration,
        )
        bip = build_bipolar(
            anode_radius=center_radius, cathode_radius=center_radius,
            separation=ring_radius,
            total_current=I, duration=duration,
        )

        rc = _run_single(conc, base_layers, duration)
        rb = _run_single(bip, base_layers, duration)

        conc_foc[i] = rc.focality_50
        conc_j[i] = rc.cortical_peak_J
        conc_e[i] = rc.cortical_peak_E
        conc_dt[i] = rc.thermal.dT_max
        conc_safe[i] = rc.verdict.all_pass

        bip_foc[i] = rb.focality_50
        bip_j[i] = rb.cortical_peak_J
        bip_e[i] = rb.cortical_peak_E
        bip_dt[i] = rb.thermal.dT_max
        bip_safe[i] = rb.verdict.all_pass

    return SensitivityResult(
        param_name="current_amplitude", param_label="Stimulation current",
        param_unit="mA", param_values=currents_mA,
        conc_focality=conc_foc, conc_cortical_J=conc_j,
        conc_cortical_E=conc_e, conc_thermal=conc_dt, conc_safe=conc_safe,
        bip_focality=bip_foc, bip_cortical_J=bip_j,
        bip_cortical_E=bip_e, bip_thermal=bip_dt, bip_safe=bip_safe,
    )
