"""Thin-film electrode device survivability model.

Evaluates whether a planar thin-film MEA (SU-8 or polyimide substrate,
Cr/Au/Pt metal traces, SU-8 or polyimide insulation) can safely deliver
the stimulation currents required for epicranial electrical BBB modulation.

Electrode geometry follows Roy, Siwakoti, ... Sigdel, ... Castagnola & Cai,
bioRxiv 2026 (doi:10.64898/2026.07.20.738792): 4x1 HD-tDCS montage with
650 um diameter nano-Pt-coated electrodes, cathode spacing 1-2.25 mm.

Metal stack properties from Sellen, Siwakoti, Sigdel et al., Front. Bioeng.
Biotechnol. 13:1642063 (2025): Cr 15 nm / Au / Pt = 120 nm total,
sheet resistance 2.44 +/- 0.39 ohm/sq.

Charge-injection limits from Cogan, Annu. Rev. Biomed. Eng. 10:275 (2008).
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# Material property database
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class MetalLayer:
    name: str
    thickness: float          # [m]
    resistivity: float        # [ohm m]
    electromigration_Jmax: float  # [A/m^2] DC threshold
    thermal_conductivity: float   # [W/(m K)]

CR = MetalLayer("Cr", 15e-9, 1.25e-7, 1e10, 93.9)
AU = MetalLayer("Au", 85e-9, 2.44e-8, 1e10, 317.0)
PT = MetalLayer("Pt", 20e-9, 1.06e-7, 1e10, 71.6)

# Alternative stack from Frontiers paper Section 3.1 figure caption
AU_ALT = MetalLayer("Au", 20e-9, 2.44e-8, 1e10, 317.0)
PT_ALT = MetalLayer("Pt", 85e-9, 1.06e-7, 1e10, 71.6)


@dataclasses.dataclass(frozen=True)
class InsulationMaterial:
    name: str
    thickness: float              # [m]
    dielectric_strength: float    # [V/m] breakdown field
    thermal_conductivity: float   # [W/(m K)]

SU8 = InsulationMaterial("SU-8", 4e-6, 200e6, 0.2)
POLYIMIDE = InsulationMaterial("Polyimide", 4e-6, 200e6, 0.12)


@dataclasses.dataclass(frozen=True)
class ElectrochemicalLimits:
    """Charge injection and voltage limits for electrode surface material."""
    material: str
    Qinj_min: float    # [C/m^2] minimum CIC (pulsed, cathodic)
    Qinj_max: float    # [C/m^2] maximum CIC (pulsed, cathodic)
    water_window_cathodic: float  # [V] vs Ag/AgCl
    water_window_anodic: float    # [V] vs Ag/AgCl

PT_LIMITS = ElectrochemicalLimits(
    material="Pt",
    Qinj_min=0.5,     # 0.05 mC/cm^2 = 0.5 C/m^2
    Qinj_max=1.5,     # 0.15 mC/cm^2 = 1.5 C/m^2
    water_window_cathodic=-0.6,
    water_window_anodic=0.8,
)

NANO_PT_LIMITS = ElectrochemicalLimits(
    material="nano-Pt",
    Qinj_min=2.0,     # ~4x higher due to roughness factor
    Qinj_max=6.0,     # nano-Pt roughness factor ~4-40x
    water_window_cathodic=-0.6,
    water_window_anodic=0.8,
)


# ---------------------------------------------------------------------------
# Device geometry
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ElectrodeGeometry:
    """Single electrode site geometry matching the eBBB preprint."""
    diameter: float = 650e-6      # [m] silver wire cross-section
    nano_pt_roughness: float = 4.0  # effective area multiplier

    @property
    def radius(self) -> float:
        return self.diameter / 2

    @property
    def geometric_area(self) -> float:
        return np.pi * self.radius**2

    @property
    def electrochemical_area(self) -> float:
        return self.geometric_area * self.nano_pt_roughness


@dataclasses.dataclass(frozen=True)
class TraceGeometry:
    """Interconnect trace geometry."""
    width: float = 100e-6     # [m]
    length: float = 5e-3      # [m] center to pad
    n_traces: int = 5         # total traces (1 center + 4 returns)


@dataclasses.dataclass(frozen=True)
class ArrayGeometry:
    """Full 4x1 array geometry from eBBB preprint."""
    electrode: ElectrodeGeometry = dataclasses.field(
        default_factory=ElectrodeGeometry
    )
    center_to_cathode: float = 2.25e-3  # [m]
    trace: TraceGeometry = dataclasses.field(
        default_factory=TraceGeometry
    )


# ---------------------------------------------------------------------------
# Device stack
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class DeviceStack:
    """Complete thin-film device layer stack."""
    substrate: InsulationMaterial = SU8
    metal_layers: tuple[MetalLayer, ...] = (CR, AU, PT)
    insulation: InsulationMaterial = dataclasses.field(
        default_factory=lambda: InsulationMaterial("SU-8", 5e-6, 200e6, 0.2)
    )
    measured_Rs: float | None = 2.44  # [ohm/sq] from Sellen et al. 2025

    @property
    def total_metal_thickness(self) -> float:
        return sum(m.thickness for m in self.metal_layers)

    @property
    def sheet_resistance(self) -> float:
        """Measured sheet resistance [ohm/sq], or calculated from layers."""
        if self.measured_Rs is not None:
            return self.measured_Rs
        G_total = sum(m.thickness / m.resistivity for m in self.metal_layers)
        return 1.0 / G_total

    @property
    def effective_resistivity(self) -> float:
        return self.sheet_resistance * self.total_metal_thickness

    @property
    def total_device_thickness(self) -> float:
        return (self.substrate.thickness + self.total_metal_thickness
                + self.insulation.thickness)


# ---------------------------------------------------------------------------
# Survivability analysis results
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TraceAnalysis:
    """Results of trace survivability analysis."""
    resistance: float             # [ohm]
    current_density: float        # [A/m^2] in trace cross-section
    joule_power: float            # [W]
    joule_power_per_length: float # [W/m]
    temperature_rise: float       # [K] steady-state estimate
    electromigration_safe: bool
    electromigration_margin: float  # ratio of threshold to actual

    @property
    def resistance_mohm(self) -> float:
        return self.resistance * 1e3


@dataclasses.dataclass
class ElectrodeAnalysis:
    """Results of electrode site analysis."""
    geometric_current_density: float    # [A/m^2]
    electrochemical_current_density: float  # [A/m^2]
    charge_density_geometric: float     # [C/m^2]
    charge_density_electrochemical: float  # [C/m^2]
    cic_utilization: float              # fraction of Qinj_max used
    within_cic: bool                    # for pulsed: Q < Qinj_max
    polarization_voltage_est: float     # [V] rough Butler-Volmer estimate
    within_water_window: bool

    @property
    def geometric_J_mA_cm2(self) -> float:
        return self.geometric_current_density * 0.1  # A/m^2 -> mA/cm^2

    @property
    def charge_density_mC_cm2(self) -> float:
        return self.charge_density_geometric * 0.1   # C/m^2 -> mC/cm^2


@dataclasses.dataclass
class InsulationAnalysis:
    """Results of insulation integrity check."""
    max_voltage_across_insulation: float  # [V]
    electric_field: float                 # [V/m]
    breakdown_margin: float               # dielectric_strength / E_field
    safe: bool


@dataclasses.dataclass
class DeviceSurvivability:
    """Complete device survivability assessment."""
    stack: DeviceStack
    array: ArrayGeometry
    current: float          # [A]
    duration: float         # [s]
    trace_center: TraceAnalysis
    trace_return: TraceAnalysis
    electrode_center: ElectrodeAnalysis
    electrode_return: ElectrodeAnalysis
    insulation: InsulationAnalysis
    echem_limits: ElectrochemicalLimits
    overall_safe: bool
    failure_modes: list[str]

    @property
    def total_charge(self) -> float:
        return self.current * self.duration


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def analyze_trace(
    stack: DeviceStack,
    trace: TraceGeometry,
    current: float,
    is_return: bool = False,
) -> TraceAnalysis:
    """Analyze trace survivability under DC current."""
    I = current / 4 if is_return else current
    Rs = stack.sheet_resistance
    R = Rs * trace.length / trace.width
    t = stack.total_metal_thickness
    J_trace = I / (trace.width * t)

    P = I**2 * R
    P_per_length = P / trace.length

    # Steady-state temperature rise: treat trace as thin heater on
    # insulating substrate. Rough 1-D estimate using substrate thermal
    # conductivity and thickness as heat path to skull/tissue heat sink.
    k_sub = stack.substrate.thermal_conductivity
    t_sub = stack.substrate.thickness
    # Heat flux q = P / (W * L), conducts through substrate thickness
    q = P / (trace.width * trace.length)
    dT = q * t_sub / k_sub

    # Electromigration: find the layer with lowest threshold
    min_em_threshold = min(m.electromigration_Jmax for m in stack.metal_layers)
    em_margin = min_em_threshold / max(J_trace, 1e-10)

    return TraceAnalysis(
        resistance=R,
        current_density=J_trace,
        joule_power=P,
        joule_power_per_length=P_per_length,
        temperature_rise=dT,
        electromigration_safe=(J_trace < min_em_threshold),
        electromigration_margin=em_margin,
    )


def analyze_electrode(
    electrode: ElectrodeGeometry,
    current: float,
    duration: float,
    is_return: bool = False,
    echem_limits: ElectrochemicalLimits = NANO_PT_LIMITS,
) -> ElectrodeAnalysis:
    """Analyze electrode site under DC stimulation."""
    I = current / 4 if is_return else current
    A_geo = electrode.geometric_area
    A_echem = electrode.electrochemical_area
    Q = I * duration

    J_geo = I / A_geo
    J_echem = I / A_echem
    Qd_geo = Q / A_geo
    Qd_echem = Q / A_echem

    cic_util = Qd_echem / echem_limits.Qinj_max

    # DC polarization voltage model
    # Double-layer capacitance for Pt: ~20-40 uF/cm^2 geometric,
    # multiplied by roughness factor for nano-Pt.
    C_dl_specific = 30e-4  # 30 uF/cm^2 = 30e-4 F/m^2 (geometric)
    roughness = A_echem / (A_geo + 1e-30)
    C_dl = C_dl_specific * roughness * A_geo  # total capacitance [F]

    # Charge that fits within the water window capacitively
    ww_anodic = echem_limits.water_window_anodic
    Q_cap_max = C_dl * ww_anodic  # max charge before faradaic onset [C]

    if Q <= Q_cap_max:
        V_pol = Q / (C_dl + 1e-30)
    else:
        # Capacitor saturated: electrode is at the water window edge,
        # excess charge drives faradaic reactions (electrolysis).
        # V_pol stays near the anodic limit; flag as unsafe.
        V_pol = ww_anodic + 0.120 * np.log10(Q / (Q_cap_max + 1e-30))

    within_ww = V_pol < ww_anodic

    return ElectrodeAnalysis(
        geometric_current_density=J_geo,
        electrochemical_current_density=J_echem,
        charge_density_geometric=Qd_geo,
        charge_density_electrochemical=Qd_echem,
        cic_utilization=cic_util,
        within_cic=(Qd_echem <= echem_limits.Qinj_max),
        polarization_voltage_est=V_pol,
        within_water_window=within_ww,
    )


def analyze_insulation(
    stack: DeviceStack,
    total_circuit_voltage: float,
) -> InsulationAnalysis:
    """Check insulation integrity under worst-case voltage."""
    t = stack.insulation.thickness
    E = total_circuit_voltage / t
    margin = stack.insulation.dielectric_strength / max(E, 1e-10)
    return InsulationAnalysis(
        max_voltage_across_insulation=total_circuit_voltage,
        electric_field=E,
        breakdown_margin=margin,
        safe=(E < stack.insulation.dielectric_strength),
    )


def estimate_circuit_voltage(
    stack: DeviceStack,
    array: ArrayGeometry,
    current: float,
    tissue_conductivity: float = 0.01,
) -> float:
    """Estimate total circuit voltage: trace IR + spreading resistance.

    Spreading resistance of a disc electrode on a half-space:
        R_spread = rho / (4a)
    For the 4x1 array, total R ~ R_spread_center + R_spread_returns/4.
    """
    Rs = stack.sheet_resistance
    R_trace_center = Rs * array.trace.length / array.trace.width
    R_trace_return = Rs * array.trace.length / array.trace.width

    rho_tissue = 1.0 / tissue_conductivity
    a = array.electrode.radius
    R_spread = rho_tissue / (4 * a)

    # Center carries full I, each return carries I/4
    # Total = I*(R_trace_center + R_spread) + (I/4)*(R_trace_return + R_spread)
    # Simplify: returns in parallel => R_return_total = (R_trace_return + R_spread)/4
    V = current * (R_trace_center + R_spread + (R_trace_return + R_spread) / 4)
    return V


def assess_survivability(
    current: float = 0.8e-3,
    duration: float = 480.0,
    stack: DeviceStack | None = None,
    array: ArrayGeometry | None = None,
    echem_limits: ElectrochemicalLimits = NANO_PT_LIMITS,
    tissue_conductivity: float = 0.01,
) -> DeviceSurvivability:
    """Full device survivability assessment.

    Parameters
    ----------
    current : float
        Total stimulation current [A]. Default 0.8 mA (eBBB optimized).
    duration : float
        Stimulation duration [s]. Default 480 s = 8 min (eBBB optimized).
    stack : DeviceStack or None
        Device layer stack. Default: SU-8 / Cr-Au-Pt 120nm / SU-8 5um.
    array : ArrayGeometry or None
        Array geometry. Default: 650um electrodes, 2.25mm spacing.
    echem_limits : ElectrochemicalLimits
        Electrode surface electrochemistry. Default: nano-Pt.
    tissue_conductivity : float
        Skull conductivity [S/m] for voltage estimate.
    """
    if stack is None:
        stack = DeviceStack()
    if array is None:
        array = ArrayGeometry()

    trace_center = analyze_trace(stack, array.trace, current, is_return=False)
    trace_return = analyze_trace(stack, array.trace, current, is_return=True)

    elec_center = analyze_electrode(
        array.electrode, current, duration, is_return=False,
        echem_limits=echem_limits,
    )
    elec_return = analyze_electrode(
        array.electrode, current, duration, is_return=True,
        echem_limits=echem_limits,
    )

    V_circuit = estimate_circuit_voltage(stack, array, current, tissue_conductivity)
    insulation = analyze_insulation(stack, V_circuit)

    failures = []
    if not trace_center.electromigration_safe:
        failures.append("Center trace electromigration limit exceeded")
    if not trace_return.electromigration_safe:
        failures.append("Return trace electromigration limit exceeded")
    if trace_center.temperature_rise > 1.0:
        failures.append(f"Center trace dT = {trace_center.temperature_rise:.2f} K > 1 K")
    if not elec_center.within_water_window:
        failures.append("Center electrode exceeds water window")
    if not elec_return.within_water_window:
        failures.append("Return electrode exceeds water window")
    if not insulation.safe:
        failures.append("Insulation dielectric breakdown risk")

    return DeviceSurvivability(
        stack=stack,
        array=array,
        current=current,
        duration=duration,
        trace_center=trace_center,
        trace_return=trace_return,
        electrode_center=elec_center,
        electrode_return=elec_return,
        insulation=insulation,
        echem_limits=echem_limits,
        overall_safe=(len(failures) == 0),
        failure_modes=failures,
    )


def sweep_current(
    currents: np.ndarray | None = None,
    duration: float = 480.0,
    stack: DeviceStack | None = None,
    array: ArrayGeometry | None = None,
) -> dict:
    """Sweep stimulation current and collect survivability metrics."""
    if currents is None:
        currents = np.linspace(0.1e-3, 2.0e-3, 20)
    if stack is None:
        stack = DeviceStack()
    if array is None:
        array = ArrayGeometry()

    results = {
        "currents_mA": currents * 1e3,
        "trace_R_ohm": [],
        "trace_J_center": [],
        "trace_dT_center": [],
        "trace_P_center": [],
        "elec_J_geo_center": [],
        "elec_Qd_geo_center": [],
        "elec_V_pol_center": [],
        "circuit_V": [],
        "safe": [],
    }

    for I in currents:
        s = assess_survivability(I, duration, stack, array)
        results["trace_R_ohm"].append(s.trace_center.resistance)
        results["trace_J_center"].append(s.trace_center.current_density)
        results["trace_dT_center"].append(s.trace_center.temperature_rise)
        results["trace_P_center"].append(s.trace_center.joule_power)
        results["elec_J_geo_center"].append(s.electrode_center.geometric_current_density)
        results["elec_Qd_geo_center"].append(s.electrode_center.charge_density_geometric)
        results["elec_V_pol_center"].append(s.electrode_center.polarization_voltage_est)
        results["circuit_V"].append(
            estimate_circuit_voltage(stack, array, I)
        )
        results["safe"].append(s.overall_safe)

    for k in results:
        if k != "currents_mA":
            results[k] = np.array(results[k])

    return results


def sweep_trace_width(
    widths: np.ndarray | None = None,
    current: float = 0.8e-3,
    duration: float = 480.0,
    stack: DeviceStack | None = None,
    array_base: ArrayGeometry | None = None,
) -> dict:
    """Sweep trace width and collect survivability metrics."""
    if widths is None:
        widths = np.linspace(20e-6, 500e-6, 25)
    if stack is None:
        stack = DeviceStack()
    if array_base is None:
        array_base = ArrayGeometry()

    results = {
        "widths_um": widths * 1e6,
        "trace_R": [],
        "trace_J": [],
        "trace_dT": [],
        "trace_P": [],
        "circuit_V": [],
    }

    for w in widths:
        trace = TraceGeometry(
            width=w,
            length=array_base.trace.length,
            n_traces=array_base.trace.n_traces,
        )
        arr = ArrayGeometry(
            electrode=array_base.electrode,
            center_to_cathode=array_base.center_to_cathode,
            trace=trace,
        )
        s = assess_survivability(current, duration, stack, arr)
        results["trace_R"].append(s.trace_center.resistance)
        results["trace_J"].append(s.trace_center.current_density)
        results["trace_dT"].append(s.trace_center.temperature_rise)
        results["trace_P"].append(s.trace_center.joule_power)
        results["circuit_V"].append(
            estimate_circuit_voltage(stack, arr, current)
        )

    for k in results:
        if k != "widths_um":
            results[k] = np.array(results[k])

    return results


def sweep_electrode_spacing(
    spacings: np.ndarray | None = None,
    current: float = 0.8e-3,
    duration: float = 480.0,
    stack: DeviceStack | None = None,
) -> dict:
    """Sweep center-to-cathode distance, matching preprint 1-2.25 mm range."""
    if spacings is None:
        spacings = np.linspace(0.75e-3, 3.0e-3, 20)
    if stack is None:
        stack = DeviceStack()

    results = {
        "spacings_mm": spacings * 1e3,
        "trace_R": [],
        "circuit_V": [],
        "elec_J_geo": [],
        "safe": [],
    }

    for d in spacings:
        trace = TraceGeometry(
            width=100e-6,
            length=d + 2e-3,  # trace from pad to electrode
            n_traces=5,
        )
        arr = ArrayGeometry(
            electrode=ElectrodeGeometry(),
            center_to_cathode=d,
            trace=trace,
        )
        s = assess_survivability(current, duration, stack, arr)
        results["trace_R"].append(s.trace_center.resistance)
        results["circuit_V"].append(
            estimate_circuit_voltage(stack, arr, current)
        )
        results["elec_J_geo"].append(s.electrode_center.geometric_current_density)
        results["safe"].append(s.overall_safe)

    for k in results:
        if k != "spacings_mm":
            results[k] = np.array(results[k])

    return results


def compare_smooth_vs_nano_pt(
    current: float = 0.8e-3,
    duration: float = 480.0,
) -> tuple[DeviceSurvivability, DeviceSurvivability]:
    """Compare smooth Pt vs nano-Pt electrode coatings."""
    smooth = assess_survivability(
        current, duration,
        echem_limits=PT_LIMITS,
        array=ArrayGeometry(
            electrode=ElectrodeGeometry(nano_pt_roughness=1.0),
        ),
    )
    nano = assess_survivability(
        current, duration,
        echem_limits=NANO_PT_LIMITS,
    )
    return smooth, nano


def format_report(result: DeviceSurvivability) -> str:
    """Format a human-readable survivability report."""
    lines = []
    lines.append("=" * 65)
    lines.append("DEVICE SURVIVABILITY REPORT")
    lines.append("=" * 65)
    lines.append(f"Stimulation: {result.current*1e3:.2f} mA DC for "
                 f"{result.duration:.0f} s ({result.duration/60:.1f} min)")
    lines.append(f"Total charge: {result.total_charge*1e3:.3f} mC")
    lines.append("")

    s = result.stack
    lines.append("Device stack:")
    lines.append(f"  Substrate:  {s.substrate.name}, {s.substrate.thickness*1e6:.1f} um")
    layers = " / ".join(f"{m.name} {m.thickness*1e9:.0f}nm" for m in s.metal_layers)
    lines.append(f"  Metal:      {layers} = {s.total_metal_thickness*1e9:.0f} nm")
    lines.append(f"  Insulation: {s.insulation.name}, {s.insulation.thickness*1e6:.1f} um")
    lines.append(f"  Sheet R:    {s.sheet_resistance:.2f} ohm/sq "
                 f"(measured: 2.44 +/- 0.39 ohm/sq)")
    lines.append("")

    a = result.array
    lines.append("Array geometry (eBBB preprint):")
    lines.append(f"  Electrode D: {a.electrode.diameter*1e6:.0f} um "
                 f"(A = {a.electrode.geometric_area*1e6:.4f} mm^2)")
    lines.append(f"  Spacing:     {a.center_to_cathode*1e3:.2f} mm center-to-cathode")
    lines.append(f"  Trace:       {a.trace.width*1e6:.0f} um wide x "
                 f"{a.trace.length*1e3:.1f} mm long")
    lines.append(f"  Nano-Pt RF:  {a.electrode.nano_pt_roughness:.1f}x "
                 f"(Aeff = {a.electrode.electrochemical_area*1e6:.4f} mm^2)")
    lines.append("")

    lines.append("--- Trace analysis (center electrode, full current) ---")
    tc = result.trace_center
    lines.append(f"  Resistance:    {tc.resistance:.1f} ohm")
    lines.append(f"  J in trace:    {tc.current_density:.2e} A/m^2")
    lines.append(f"  Joule power:   {tc.joule_power*1e6:.2f} uW")
    lines.append(f"  dT estimate:   {tc.temperature_rise*1e3:.3f} mK")
    em_status = "PASS" if tc.electromigration_safe else "FAIL"
    lines.append(f"  Electromigr.:  {em_status} (margin: {tc.electromigration_margin:.0e}x)")
    lines.append("")

    lines.append("--- Trace analysis (return electrode, I/4) ---")
    tr = result.trace_return
    lines.append(f"  Resistance:    {tr.resistance:.1f} ohm")
    lines.append(f"  J in trace:    {tr.current_density:.2e} A/m^2")
    lines.append(f"  dT estimate:   {tr.temperature_rise*1e3:.3f} mK")
    lines.append("")

    lines.append("--- Electrode analysis (center, cathode) ---")
    ec = result.electrode_center
    lines.append(f"  J (geometric): {ec.geometric_J_mA_cm2:.1f} mA/cm^2")
    lines.append(f"  J (electrochem): {ec.electrochemical_current_density:.1f} A/m^2")
    lines.append(f"  Q/A (geo):     {ec.charge_density_mC_cm2:.1f} mC/cm^2")
    lines.append(f"  Q/A (echem):   {ec.charge_density_electrochemical:.2f} C/m^2 "
                 f"= {ec.charge_density_electrochemical*0.1:.2f} mC/cm^2")
    cic_status = "within CIC" if ec.within_cic else "EXCEEDS pulsed CIC (expected for DC)"
    lines.append(f"  CIC util.:     {ec.cic_utilization:.1%} ({cic_status})")
    lines.append(f"  V_pol est.:    {ec.polarization_voltage_est:.3f} V")
    ww_status = "PASS" if ec.within_water_window else "EXCEEDS"
    lines.append(f"  Water window:  {ww_status} (primary DC safety criterion)")
    lines.append("")

    lines.append("--- Insulation analysis ---")
    ins = result.insulation
    lines.append(f"  Max voltage:   {ins.max_voltage_across_insulation:.2f} V")
    lines.append(f"  E-field:       {ins.electric_field:.2e} V/m")
    lines.append(f"  Breakdown margin: {ins.breakdown_margin:.0f}x")
    ins_status = "PASS" if ins.safe else "FAIL"
    lines.append(f"  Status:        {ins_status}")
    lines.append("")

    lines.append("=" * 65)
    if result.overall_safe:
        lines.append("OVERALL: DEVICE SURVIVES STIMULATION PROTOCOL")
    else:
        lines.append("OVERALL: DEVICE AT RISK")
        for f in result.failure_modes:
            lines.append(f"  WARNING: {f}")
    lines.append("=" * 65)

    return "\n".join(lines)
