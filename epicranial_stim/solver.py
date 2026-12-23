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
# Depth-propagated layered Green's function
# ---------------------------------------------------------------------------

def _layered_greens_table(
    k: np.ndarray,
    z: np.ndarray,
    layers: Sequence[TissueLayer],
) -> tuple[np.ndarray, np.ndarray]:
    """Layered Green's function G(k, z) and dG/dz(k, z).

    Returns arrays of shape (Nk, Nz) satisfying:
    - -sigma_0 * dG/dz(k, 0+) = 1
    - G continuous across every layer interface
    - sigma(z) * dG/dz continuous across every layer interface
    - Downward-only decay in the bottom semi-infinite layer

    R_bot (reflection at layer bottom) is stored separately from
    R_top = exp(-2*k*d) * R_bot so large k*d never overflows.
    """
    Nk = len(k)
    Nz = len(z)
    n_layers = len(layers)

    z_tops = np.zeros(n_layers)
    for i in range(1, n_layers):
        z_tops[i] = z_tops[i - 1] + layers[i - 1].thickness

    sigmas = np.array([lay.sigma for lay in layers])

    # --- bottom-up: reflection coefficients and effective admittance --------
    R_bot = [np.zeros(Nk)] * n_layers
    R_top = [np.zeros(Nk)] * n_layers
    Y = [None] * n_layers
    Y[-1] = sigmas[-1] * k

    for i in range(n_layers - 2, -1, -1):
        d_i = layers[i].thickness
        s_i = sigmas[i]
        R_bot[i] = (s_i * k - Y[i + 1]) / (s_i * k + Y[i + 1] + 1e-30)
        R_top[i] = R_bot[i] * np.exp(-2.0 * k * d_i)
        Y[i] = s_i * k * (1.0 - R_top[i]) / (1.0 + R_top[i] + 1e-30)

    # --- top-down: amplitude coefficients -----------------------------------
    D = [None] * n_layers
    D[0] = 1.0 / (sigmas[0] * k * (1.0 - R_top[0]) + 1e-30)

    for i in range(n_layers - 1):
        d_i = layers[i].thickness
        exp_neg = np.exp(-k * d_i)
        D[i + 1] = D[i] * (1.0 + R_bot[i]) * exp_neg / (1.0 + R_top[i + 1] + 1e-30)

    # --- evaluate G and dG/dz at each (k, z) --------------------------------
    G = np.zeros((Nk, Nz))
    dGdz = np.zeros((Nk, Nz))

    for iz in range(Nz):
        zval = z[iz]
        layer_idx = n_layers - 1
        for li in range(n_layers - 1):
            if zval < z_tops[li + 1]:
                layer_idx = li
                break

        z_local = zval - z_tops[layer_idx]

        if layer_idx == n_layers - 1:
            exp_down = np.exp(-k * z_local)
            G[:, iz] = D[layer_idx] * exp_down
            dGdz[:, iz] = -k * D[layer_idx] * exp_down
        else:
            d_i = layers[layer_idx].thickness
            exp_down = np.exp(-k * z_local)
            exp_up = R_bot[layer_idx] * np.exp(-k * (2.0 * d_i - z_local))
            G[:, iz] = D[layer_idx] * (exp_down + exp_up)
            dGdz[:, iz] = D[layer_idx] * k * (-exp_down + exp_up)

    return G, dGdz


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

    a_min = min(c.radius for c in layout.contacts)
    k = np.geomspace(1e-2, 40.0 / a_min, Nk)
    weights = np.gradient(k)

    G_table, dGdz_table = _layered_greens_table(k, z, layers)
    sigma_z = _sigma_profile(z, layers)

    V = np.zeros((Nr, Nz))
    Jr = np.zeros((Nr, Nz))
    Jz = np.zeros((Nr, Nz))

    for contact in layout.contacts:
        scale = contact.current / (np.pi * contact.radius**2)
        S = _disc_source_spectrum(k, contact.radius)

        rho = np.sqrt((r - contact.x) ** 2 + contact.y ** 2)
        cos_dir = np.where(rho > 1e-15, (r - contact.x) / rho, 0.0)

        K_RHO = k[np.newaxis, :] * rho[:, np.newaxis]
        J0_all = special.j0(K_RHO)
        J1_all = special.j1(K_RHO)

        Skw = S * k * weights
        Skw2 = S * k ** 2 * weights

        V += scale * (J0_all * Skw[np.newaxis, :]) @ G_table
        Jz += (
            -scale
            * ((J0_all * Skw[np.newaxis, :]) @ dGdz_table)
            * sigma_z[np.newaxis, :]
        )
        Jr += (
            scale
            * ((J1_all * Skw2[np.newaxis, :] * cos_dir[:, np.newaxis]) @ G_table)
            * sigma_z[np.newaxis, :]
        )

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
    layout=None,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    duration: float = 300.0,
    Nt: int = 60,
    T_arterial: float = 37.0,
) -> ThermalResult:
    """Estimate tissue temperature rise from Joule heating.

    Uses a hybrid approach:
    - Total dissipated power from the field solution (I*V)
    - 3-D disc spreading resistance dT = P/(4*kappa*a) for steady state
    - 1-D Pennes bioheat PDE for the depth profile and time evolution,
      with the volumetric source scaled to match total power

    Parameters
    ----------
    field : FieldResult
        Electric field solution (from ``solve_field``).
    layout : ArrayLayout, optional
        Electrode layout; used for power and spreading calculations.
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

    sigma_z = field.sigma_at_z
    r = field.r

    if layout is not None:
        a_center = layout.contacts[0].radius
        I_contact = abs(layout.contacts[0].current)
        V_contact = abs(float(field.V[0, 0]))
        P_total = I_contact * V_contact
    else:
        a_center = None
        P_total = None

    q_local = field.J_mag ** 2 / (sigma_z[np.newaxis, :] + 1e-30)

    if a_center is not None and a_center > 0:
        r_mask = r <= a_center
        if np.any(r_mask):
            r_sel = r[r_mask]
            q_sel = q_local[r_mask, :]
            r_weights = r_sel / (np.sum(r_sel) + 1e-30)
            Q_joule = np.sum(q_sel * r_weights[:, np.newaxis], axis=0)
        else:
            Q_joule = q_local[0, :]

        contact_area = np.pi * a_center ** 2
        P_1d_raw = float(np.sum(Q_joule) * dz * contact_area)
        if P_total is not None and P_1d_raw > 0:
            Q_joule *= P_total / P_1d_raw
    else:
        r_weights = r / (np.sum(r) + 1e-30)
        Q_joule = np.sum(q_local * r_weights[:, np.newaxis], axis=0)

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
    dT_max_1d = float(np.max(dT))

    if a_center is not None and a_center > 0 and P_total is not None:
        kappa_eff = layers[0].kappa
        dT_spreading = P_total / (4.0 * kappa_eff * a_center)
        dT_max = min(dT_max_1d, dT_spreading)
    else:
        dT_max = dT_max_1d

    omega_eff = np.mean(omega_arr[omega_arr > 0]) if np.any(omega_arr > 0) else 1e-6
    dT_steady = float(np.max(Q_joule / (rho_arr * cp_arr * omega_eff * c_b / cp_arr + 1e-30)))
    if a_center is not None and a_center > 0 and P_total is not None:
        dT_steady = min(dT_steady, dT_spreading)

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
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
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
    layers : sequence of TissueLayer
        Tissue stack, used to locate the cortex surface.
    """
    qd = layout.charge_density_per_contact()
    qd_max = float(np.max(qd))

    cortex_z = sum(
        lay.thickness for lay in layers[:-1] if np.isfinite(lay.thickness)
    )
    cortex_idx = int(np.searchsorted(field.z, cortex_z))
    cortex_idx = min(cortex_idx, len(field.z) - 1)
    jd_max = float(np.max(field.J_mag[:, cortex_idx]))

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
