"""Pareto design-map generator.

Sweeps contact diameter and ring spacing to identify the feasible design zone
where cortical field exceeds the target while peak current density and
temperature rise stay below safety thresholds.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

from .geometry import build_bipolar, build_concentric_4plus1, ArrayLayout
from .solver import (
    DEFAULT_LAYERS,
    TissueLayer,
    solve_field,
    solve_thermal,
    check_safety,
    SafetyVerdict,
    CHARGE_DENSITY_LIMIT,
    CURRENT_DENSITY_LIMIT,
    THERMAL_LIMIT,
)


@dataclasses.dataclass
class SweepPoint:
    """Single point in the parameter sweep."""
    center_radius: float
    ring_radius: float       # separation for bipolar
    layout_name: str
    verdict: SafetyVerdict
    focality_50: float       # radius at which |J| drops to 50% of peak [m]
    cortical_J_peak: float   # peak |J| at cortex surface [A/m^2]


@dataclasses.dataclass
class SweepResult:
    """Full parameter-sweep result."""
    points: list[SweepPoint]
    center_radii: np.ndarray
    ring_radii: np.ndarray

    def feasible_mask(self) -> np.ndarray:
        """Boolean (Ncr, Nrr) array: True where all safety limits pass."""
        Ncr = len(self.center_radii)
        Nrr = len(self.ring_radii)
        mask = np.zeros((Ncr, Nrr), dtype=bool)
        idx = 0
        for i in range(Ncr):
            for j in range(Nrr):
                mask[i, j] = self.points[idx].verdict.all_pass
                idx += 1
        return mask

    def focality_map(self) -> np.ndarray:
        """Focality (50%-radius) as (Ncr, Nrr) array [m]."""
        Ncr = len(self.center_radii)
        Nrr = len(self.ring_radii)
        foc = np.zeros((Ncr, Nrr))
        idx = 0
        for i in range(Ncr):
            for j in range(Nrr):
                foc[i, j] = self.points[idx].focality_50
                idx += 1
        return foc

    def cortical_peak_map(self) -> np.ndarray:
        Ncr = len(self.center_radii)
        Nrr = len(self.ring_radii)
        jp = np.zeros((Ncr, Nrr))
        idx = 0
        for i in range(Ncr):
            for j in range(Nrr):
                jp[i, j] = self.points[idx].cortical_J_peak
                idx += 1
        return jp


def _compute_focality(field, cortex_z_idx: int) -> float:
    """Half-width at half-maximum of |J| on the cortex surface."""
    J_cortex = field.J_mag[:, cortex_z_idx]
    peak_idx = int(np.argmax(J_cortex))
    peak = J_cortex[peak_idx]
    if peak < 1e-12:
        return field.r[-1]
    above = J_cortex >= 0.5 * peak
    indices = np.where(above)[0]
    if len(indices) == 0:
        return field.r[-1]
    r_left = field.r[indices[0]]
    r_right = field.r[indices[-1]]
    return 0.5 * (r_right - r_left)


def _cortex_surface_idx(z: np.ndarray, layers: Sequence[TissueLayer]) -> int:
    """Index of the first z point inside cortex."""
    z_top = sum(
        lay.thickness for lay in layers[:-1] if np.isfinite(lay.thickness)
    )
    return int(np.searchsorted(z, z_top))


def run_sweep(
    center_radii: np.ndarray | None = None,
    ring_radii: np.ndarray | None = None,
    layout_type: str = "concentric",
    total_current: float = 1e-3,
    duration: float = 300.0,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    Nr: int = 100,
    Nz: int = 60,
    Nk: int = 256,
    charge_density_limit: float = CHARGE_DENSITY_LIMIT,
    current_density_limit: float = CURRENT_DENSITY_LIMIT,
    dT_limit: float = THERMAL_LIMIT,
    verbose: bool = False,
) -> SweepResult:
    """Sweep contact radius and ring spacing.

    Parameters
    ----------
    center_radii : array-like, optional
        Center contact radii to sweep [m].  Default: 0.25 mm to 2.0 mm.
    ring_radii : array-like, optional
        Ring radii (or bipolar separation) to sweep [m].
        Default: 3 mm to 15 mm.
    layout_type : {"concentric", "bipolar"}
    total_current, duration : float
        Stimulation parameters.
    layers : sequence of TissueLayer
    Nr, Nz, Nk : int
        Grid resolution (reduced for speed during sweeps).
    """
    if center_radii is None:
        center_radii = np.linspace(0.5e-3, 4.0e-3, 8)
    if ring_radii is None:
        ring_radii = np.linspace(4.0e-3, 20.0e-3, 9)

    center_radii = np.asarray(center_radii)
    ring_radii = np.asarray(ring_radii)

    points: list[SweepPoint] = []

    total = len(center_radii) * len(ring_radii)
    count = 0

    for cr in center_radii:
        for rr in ring_radii:
            count += 1
            if verbose:
                print(f"  [{count}/{total}] cr={cr*1e3:.2f} mm, rr={rr*1e3:.1f} mm")

            if rr <= 2 * cr:
                points.append(SweepPoint(
                    center_radius=cr, ring_radius=rr,
                    layout_name=layout_type,
                    verdict=SafetyVerdict(
                        charge_density_ok=False, charge_density_max=np.inf,
                        charge_density_limit=charge_density_limit,
                        current_density_ok=False, current_density_max=np.inf,
                        current_density_limit=current_density_limit,
                        thermal_ok=False, dT_max=np.inf, dT_limit=dT_limit,
                    ),
                    focality_50=np.inf, cortical_J_peak=0.0,
                ))
                continue

            if layout_type == "concentric":
                layout = build_concentric_4plus1(
                    center_radius=cr, ring_radius=rr,
                    return_contact_radius=cr,
                    total_current=total_current, duration=duration,
                )
            else:
                layout = build_bipolar(
                    anode_radius=cr, cathode_radius=cr,
                    separation=rr,
                    total_current=total_current, duration=duration,
                )

            field = solve_field(layout, layers, Nr=Nr, Nz=Nz, Nk=Nk)
            thermal = solve_thermal(field, layout=layout, layers=layers, duration=duration, Nt=20)
            verdict = check_safety(
                layout, field, thermal,
                charge_density_limit=charge_density_limit,
                current_density_limit=current_density_limit,
                dT_limit=dT_limit,
            )

            cortex_idx = _cortex_surface_idx(field.z, layers)
            foc = _compute_focality(field, cortex_idx)
            jp = float(np.max(field.J_mag[:, cortex_idx]))

            points.append(SweepPoint(
                center_radius=cr, ring_radius=rr,
                layout_name=layout_type,
                verdict=verdict,
                focality_50=foc,
                cortical_J_peak=jp,
            ))

    return SweepResult(
        points=points,
        center_radii=center_radii,
        ring_radii=ring_radii,
    )
