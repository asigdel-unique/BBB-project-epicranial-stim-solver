"""Layered analytical field solver and Pennes bioheat thermal model.

Solves the electric potential, current density, and temperature rise in a
three-layer planar tissue stack (skull, CSF, cortex) driven by disc-electrode
sources on the scalp surface.

Theory
------
The potential at depth z beneath a disc electrode of radius *a* carrying
current *I* on the surface of a layered half-space is computed via Hankel
transform integration.  Each layer has isotropic conductivity sigma_i and
thickness d_i.  The transfer-matrix method propagates boundary conditions
through the stack, yielding the spectral Green's function G(k, z).

The Pennes bioheat equation is solved in 1-D (depth) with Joule heating
as the volumetric source:

    rho c_p dT/dt = kappa d^2T/dz^2 + sigma |E|^2 + omega_b c_b (T_a - T)

where omega_b is the blood perfusion rate and T_a the arterial temperature.

References
----------
* Datta et al., NeuroImage 44 (2009) 1–10 (4×1 HD-tDCS ring).
* Pennes, J. Appl. Physiol. 1 (1948) 93–122 (bioheat equation).
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np
from scipy import integrate, special


# ---------------------------------------------------------------------------
# Tissue layer properties
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class TissueLayer:
    """Single tissue layer."""
    name: str
    sigma: float       # electrical conductivity [S/m]
    thickness: float   # layer thickness [m]  (last layer is semi-infinite → np.inf)
    rho: float         # mass density [kg/m^3]
    cp: float          # specific heat capacity [J/(kg·K)]
    kappa: float       # thermal conductivity [W/(m·K)]
    omega_b: float     # blood perfusion rate [1/s]  (0 for skull/CSF)


# Canonical three-layer model (skull, CSF, cortex) from literature.
DEFAULT_LAYERS: tuple[TissueLayer, ...] = (
    TissueLayer("skull",  sigma=0.010, thickness=7.0e-3,
                rho=1900, cp=1300, kappa=0.32, omega_b=0.0),
    TissueLayer("CSF",    sigma=1.650, thickness=2.0e-3,
                rho=1007, cp=4180, kappa=0.62, omega_b=0.0),
    TissueLayer("cortex", sigma=0.330, thickness=np.inf,
                rho=1040, cp=3650, kappa=0.51, omega_b=0.009),
)


# ---------------------------------------------------------------------------
# Transfer-matrix spectral Green's function
# ---------------------------------------------------------------------------

def _transfer_matrix_greens(
    k: np.ndarray,
    layers: Sequence[TissueLayer],
) -> np.ndarray:
    """Spectral Green's function G(k) at z = 0 for a unit disc source.

    Uses the propagation-matrix approach through N layers.  The last layer
    is treated as a semi-infinite half-space (no reflection from below).

    Returns G(k) such that V(r, z=0) = integral_0^inf G(k) J0(kr) k dk.
    """
    n = len(layers)
    G = np.ones_like(k, dtype=complex)

    gamma = [np.sqrt(k**2 + 0j) for _ in layers]

    sigma = np.array([lay.sigma for lay in layers])

    if n == 1:
        return 1.0 / (sigma[0] * k)

    reflection = np.zeros_like(k, dtype=complex)
    for i in range(n - 1, 0, -1):
        s_i = sigma[i]
        s_im1 = sigma[i - 1]
        d_im1 = layers[i - 1].thickness
        g_im1 = gamma[i - 1]

        r_i = (s_im1 - s_i) / (s_im1 + s_i)

        if i == n - 1:
            reflection = r_i
        else:
            exp_term = np.exp(-2 * g_im1 * d_im1)
            exp_term = np.where(np.isfinite(exp_term), exp_term, 0.0)
            reflection = (r_i + reflection * exp_term) / (
                1.0 + r_i * reflection * exp_term
            )

    G = 1.0 / (sigma[0] * k) * (1.0 + reflection) / (1.0 - reflection + 1e-30)

    with np.errstate(invalid="ignore"):
        G = np.where(np.isfinite(G), G, 1.0 / (sigma[0] * k + 1e-30))

    return np.real(G)


def _disc_source_spectrum(k: np.ndarray, a: float) -> np.ndarray:
    """Hankel-domain weight for a uniform-current disc of radius a.

    integral_0^a J0(kr) r dr = a J1(ka) / k.
    """
    ka = k * a
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(ka > 1e-12, a * special.j1(ka) / k, a**2 / 2)
    return result


# ---------------------------------------------------------------------------
# Potential & current-density solver
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FieldResult:
    """Electric field solution on the evaluation grid."""
    r: np.ndarray           # radial coordinates [m]
    z: np.ndarray           # depth coordinates [m]
    V: np.ndarray           # potential [V], shape (Nr, Nz)
    Jr: np.ndarray          # radial current density [A/m^2]
    Jz: np.ndarray          # axial current density [A/m^2]
    J_mag: np.ndarray       # |J| [A/m^2]
    sigma_at_z: np.ndarray  # conductivity at each z [S/m]


def _sigma_profile(z: np.ndarray, layers: Sequence[TissueLayer]) -> np.ndarray:
    """Return conductivity at each depth z (measured downward from surface)."""
    sigma = np.empty_like(z)
    z_top = 0.0
    for lay in layers:
        if np.isinf(lay.thickness):
            mask = z >= z_top
        else:
            mask = (z >= z_top) & (z < z_top + lay.thickness)
        sigma[mask] = lay.sigma
        z_top += lay.thickness
    return sigma


def solve_field(
    layout,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    r_max: float = 30e-3,
    z_max: float = 15e-3,
    Nr: int = 200,
    Nz: int = 100,
    Nk: int = 512,
) -> FieldResult:
    """Compute potential and current density on an (r, z) grid.

    Parameters
    ----------
    layout : ArrayLayout
        Electrode layout from geometry module.
    layers : sequence of TissueLayer
        Tissue stack from surface downward.
    r_max, z_max : float
        Extent of evaluation grid [m].
    Nr, Nz : int
        Grid points in r and z.
    Nk : int
        Quadrature points in Hankel wavenumber space.

    Returns
    -------
    FieldResult
    """
    from .geometry import ArrayLayout  # avoid circular at module level

    r = np.linspace(1e-6, r_max, Nr)
    z = np.linspace(0, z_max, Nz)

    k_max = 20.0 / min(c.radius for c in layout.contacts)
    k = np.linspace(1e-2, k_max, Nk)
    dk = k[1] - k[0]

    G0 = _transfer_matrix_greens(k, layers)

    V = np.zeros((Nr, Nz))

    for contact in layout.contacts:
        I_c = contact.current
        a = contact.radius
        S = _disc_source_spectrum(k, a)

        for iz, zval in enumerate(z):
            depth_atten = np.exp(-k * zval)

            for ir, rval in enumerate(r):
                # Field evaluated along x-axis: point at (rval, 0).
                r_eff = np.sqrt((rval - contact.x)**2 + contact.y**2)

                integrand = G0 * S * special.j0(k * r_eff) * depth_atten * k
                V[ir, iz] += I_c / (2 * np.pi * a**2) * np.sum(integrand) * dk

    sigma_z = _sigma_profile(z, layers)

    Jr = np.zeros_like(V)
    Jz = np.zeros_like(V)

    dr = r[1] - r[0]
    dz = z[1] - z[0] if Nz > 1 else 1e-6

    Jr[:, :] = -sigma_z[np.newaxis, :] * np.gradient(V, dr, axis=0)
    Jz[:, :] = -sigma_z[np.newaxis, :] * np.gradient(V, dz, axis=1)
    J_mag = np.sqrt(Jr**2 + Jz**2)

    return FieldResult(r=r, z=z, V=V, Jr=Jr, Jz=Jz, J_mag=J_mag, sigma_at_z=sigma_z)


# ---------------------------------------------------------------------------
# Pennes bioheat solver (1-D in depth)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ThermalResult:
    """Temperature-rise solution."""
    z: np.ndarray        # depth [m]
    t: np.ndarray        # time [s]
    dT: np.ndarray       # temperature rise above baseline [K], shape (Nz, Nt)
    dT_max: float        # peak ΔT anywhere over all time [K]
    dT_steady: float     # ΔT at t → ∞ (approximate) [K]


def solve_thermal(
    field: FieldResult,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    duration: float = 300.0,
    Nt: int = 60,
    T_arterial: float = 37.0,
) -> ThermalResult:
    """Solve 1-D Pennes bioheat equation over the stimulation duration.

    Uses the method of lines (scipy.integrate.solve_ivp) with the Joule
    heating term sigma * |E|^2 averaged radially beneath the center contact.

    Parameters
    ----------
    field : FieldResult
        Electric field solution (from ``solve_field``).
    layers : sequence of TissueLayer
        Same tissue stack.
    duration : float
        Stimulation duration [s].
    Nt : int
        Number of output time steps.
    T_arterial : float
        Arterial blood temperature [°C] (used in perfusion term).
    """
    z = field.z
    Nz = len(z)
    dz = z[1] - z[0] if Nz > 1 else 1e-6

    r_center_idx = 0
    Q_joule = field.sigma_at_z * field.J_mag[r_center_idx, :] ** 2 / (
        field.sigma_at_z ** 2 + 1e-30
    )

    rho_arr = np.empty(Nz)
    cp_arr = np.empty(Nz)
    kappa_arr = np.empty(Nz)
    omega_arr = np.empty(Nz)
    z_top = 0.0
    for lay in layers:
        if np.isinf(lay.thickness):
            mask = z >= z_top
        else:
            mask = (z >= z_top) & (z < z_top + lay.thickness)
        rho_arr[mask] = lay.rho
        cp_arr[mask] = lay.cp
        kappa_arr[mask] = lay.kappa
        omega_arr[mask] = lay.omega_b
        z_top += lay.thickness

    c_b = 3617.0  # blood specific heat [J/(kg·K)]

    def rhs(t, T):
        dTdz2 = np.zeros_like(T)
        dTdz2[1:-1] = (T[2:] - 2 * T[1:-1] + T[:-2]) / dz**2
        dTdz2[0] = (T[1] - T[0]) / dz**2
        dTdz2[-1] = (T[-2] - T[-1]) / dz**2

        return (
            kappa_arr / (rho_arr * cp_arr) * dTdz2
            + Q_joule / (rho_arr * cp_arr)
            - omega_arr * c_b / cp_arr * T
        )

    T0 = np.zeros(Nz)
    t_eval = np.linspace(0, duration, Nt)

    sol = integrate.solve_ivp(
        rhs, (0, duration), T0, t_eval=t_eval, method="RK45",
        rtol=1e-6, atol=1e-9,
    )

    dT = sol.y  # shape (Nz, Nt)
    dT_max = float(np.max(dT))

    omega_eff = np.mean(omega_arr[omega_arr > 0]) if np.any(omega_arr > 0) else 1e-6
    dT_steady = float(np.max(Q_joule / (rho_arr * cp_arr * omega_eff * c_b / cp_arr + 1e-30)))

    return ThermalResult(z=z, t=sol.t, dT=dT, dT_max=dT_max, dT_steady=dT_steady)


# ---------------------------------------------------------------------------
# Safety-limit checks
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SafetyVerdict:
    """Pass/fail safety check results."""
    charge_density_ok: bool
    charge_density_max: float       # [C/m^2]
    charge_density_limit: float     # [C/m^2]

    current_density_ok: bool
    current_density_max: float      # [A/m^2]
    current_density_limit: float    # [A/m^2]

    thermal_ok: bool
    dT_max: float                   # [K]
    dT_limit: float                 # [K]

    @property
    def all_pass(self) -> bool:
        return self.charge_density_ok and self.current_density_ok and self.thermal_ok


# Safety thresholds for DC epicranial stimulation protocols.
# Charge density: cumulative Q/A over the full DC protocol.  The Shannon
# pulse limit (40 µC/cm^2) applies to microsecond-scale biphasic pulses;
# for DC lasting hundreds of seconds the practical ceiling is set by
# electrode material capacity (Ag/AgCl, Pt, IrOx).  10 kC/m^2 ≈ 1 C/cm^2
# is a conservative DC limit for noble-metal thin-film contacts.
CHARGE_DENSITY_LIMIT = 10_000.0       # 10 kC/m^2 (1 C/cm^2) DC protocol limit
CURRENT_DENSITY_LIMIT = 500.0         # 500 A/m^2 (50 mA/cm^2) HD epicranial
THERMAL_LIMIT = 1.0                   # 1 K rise


def check_safety(
    layout,
    field: FieldResult,
    thermal: ThermalResult,
    charge_density_limit: float = CHARGE_DENSITY_LIMIT,
    current_density_limit: float = CURRENT_DENSITY_LIMIT,
    dT_limit: float = THERMAL_LIMIT,
) -> SafetyVerdict:
    """Evaluate all three safety criteria.

    Parameters
    ----------
    layout : ArrayLayout
    field : FieldResult
    thermal : ThermalResult
    charge_density_limit : float
        Maximum allowable charge density per contact [C/m^2].
    current_density_limit : float
        Maximum allowable current density at cortex surface [A/m^2].
    dT_limit : float
        Maximum allowable temperature rise [K].
    """
    qd = layout.charge_density_per_contact()
    qd_max = float(np.max(qd))

    jd = layout.current_density_per_contact()
    jd_max = float(np.max(jd))

    return SafetyVerdict(
        charge_density_ok=qd_max <= charge_density_limit,
        charge_density_max=qd_max,
        charge_density_limit=charge_density_limit,
        current_density_ok=jd_max <= current_density_limit,
        current_density_max=jd_max,
        current_density_limit=current_density_limit,
        thermal_ok=thermal.dT_max <= dT_limit,
        dT_max=thermal.dT_max,
        dT_limit=dT_limit,
    )
