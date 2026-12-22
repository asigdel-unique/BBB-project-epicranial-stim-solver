#!/usr/bin/env python3
"""Comprehensive analysis: all figures for the epicranial stimulation study.

Generates:
  Fig 1  — Comparison dashboard (layouts, fields, thermals, design map)
  Fig 2  — Depth profiles (|J| and |E| vs depth for both layouts)
  Fig 3  — Lateral profiles at cortex surface (focality comparison)
  Fig 4  — Current flow arrow plots
  Fig 5  — Skull thickness sensitivity
  Fig 6  — Skull conductivity sensitivity
  Fig 7  — Current amplitude sensitivity (J and thermal scaling)
  Fig 8  — Cortical peak J design map
  Fig 9  — Comparative metrics bar chart
  Fig 10 — Device cross-section schematic
  Fig 11 — Device survivability dashboard (0.8 mA, 480 s — eBBB protocol)
  Fig 12 — Device survivability dashboard (1.0 mA, 300 s — solver default)
  Fig 13 — Trace width design sweep
  Fig 14 — Smooth Pt vs nano-Pt electrode comparison
"""

from pathlib import Path
import numpy as np

from epicranial_stim.geometry import build_concentric_4plus1, build_bipolar
from epicranial_stim.solver import solve_field, solve_thermal, check_safety, DEFAULT_LAYERS
from epicranial_stim.optimize import run_sweep
from epicranial_stim.sensitivity import (
    sweep_skull_thickness,
    sweep_skull_conductivity,
    sweep_current_amplitude,
)
from epicranial_stim.plotting import (
    plot_comparison_dashboard,
    plot_depth_profiles,
    plot_lateral_profiles,
    plot_current_flow,
    plot_sensitivity,
    plot_thermal_sensitivity,
    plot_cortical_peak_map,
    plot_metrics_comparison,
    plot_device_cross_section,
    plot_device_survivability_dashboard,
    plot_device_trace_sweep,
    plot_smooth_vs_nano_pt,
)
from epicranial_stim.device import (
    assess_survivability, DeviceStack, ArrayGeometry,
    ElectrodeGeometry, TraceGeometry, format_report,
)
import matplotlib.pyplot as plt


OUTPUT = Path("output_full")
DPI = 600
CR = 2.0e-3
RR = 10.0e-3
I_TOTAL = 1.0e-3
DUR = 300.0


def save(fig, name):
    for ext in ("pdf", "png"):
        p = OUTPUT / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"  {p}")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # --- Base solutions ---
    print("Solving concentric 4+1...")
    conc = build_concentric_4plus1(
        center_radius=CR, ring_radius=RR, return_contact_radius=CR,
        total_current=I_TOTAL, duration=DUR,
    )
    conc_field = solve_field(conc, Nr=200, Nz=100, Nk=512)
    conc_thermal = solve_thermal(conc_field, duration=DUR)
    conc_verdict = check_safety(conc, conc_field, conc_thermal)

    print("Solving bipolar...")
    bip = build_bipolar(
        anode_radius=CR, cathode_radius=CR, separation=RR,
        total_current=I_TOTAL, duration=DUR,
    )
    bip_field = solve_field(bip, Nr=200, Nz=100, Nk=512)
    bip_thermal = solve_thermal(bip_field, duration=DUR)
    bip_verdict = check_safety(bip, bip_field, bip_thermal)

    # --- Parameter sweep ---
    print("Running parameter sweep...")
    sweep = run_sweep(layout_type="concentric", verbose=True)

    # --- Fig 1: Dashboard ---
    print("\nFig 1: Comparison dashboard")
    fig1 = plot_comparison_dashboard(
        conc, conc_field, conc_thermal,
        bip, bip_field, bip_thermal,
        conc_verdict, bip_verdict, sweep,
    )
    save(fig1, "fig1_dashboard")

    # --- Fig 2: Depth profiles ---
    print("Fig 2: Depth profiles")
    fig2 = plot_depth_profiles(conc_field, bip_field)
    save(fig2, "fig2_depth_profiles")

    # --- Fig 3: Lateral profiles ---
    print("Fig 3: Lateral profiles at cortex")
    fig3 = plot_lateral_profiles(conc_field, bip_field)
    save(fig3, "fig3_lateral_profiles")

    # --- Fig 4: Current flow ---
    print("Fig 4: Current flow arrows")
    fig4 = plot_current_flow(conc_field, bip_field)
    save(fig4, "fig4_current_flow")

    # --- Fig 5: Skull thickness sensitivity ---
    print("\nFig 5: Skull thickness sensitivity")
    sens_thick = sweep_skull_thickness(
        center_radius=CR, ring_radius=RR,
        total_current=I_TOTAL, duration=DUR,
    )
    fig5 = plot_sensitivity(sens_thick)
    save(fig5, "fig5_skull_thickness")

    # --- Fig 6: Skull conductivity sensitivity ---
    print("\nFig 6: Skull conductivity sensitivity")
    sens_sigma = sweep_skull_conductivity(
        center_radius=CR, ring_radius=RR,
        total_current=I_TOTAL, duration=DUR,
    )
    fig6 = plot_sensitivity(sens_sigma)
    save(fig6, "fig6_skull_conductivity")

    # --- Fig 7: Current amplitude sensitivity ---
    print("\nFig 7: Current amplitude sensitivity")
    sens_current = sweep_current_amplitude(
        center_radius=CR, ring_radius=RR, duration=DUR,
    )
    fig7a = plot_sensitivity(sens_current)
    save(fig7a, "fig7a_current_sensitivity")
    fig7b = plot_thermal_sensitivity(sens_current)
    save(fig7b, "fig7b_current_thermal")

    # --- Fig 8: Cortical peak J map ---
    print("Fig 8: Cortical peak J design map")
    fig8 = plot_cortical_peak_map(sweep)
    save(fig8, "fig8_cortical_peak_map")

    # --- Fig 9: Metrics bar chart ---
    print("Fig 9: Comparative metrics")
    fig9 = plot_metrics_comparison(
        conc_field, bip_field, conc_thermal, bip_thermal,
    )
    save(fig9, "fig9_metrics_comparison")

    # =================================================================
    # DEVICE SURVIVABILITY ANALYSIS
    # =================================================================
    print("\n" + "=" * 60)
    print("DEVICE SURVIVABILITY ANALYSIS")
    print("Stack: SU-8 4um / Cr 15nm-Au 85nm-Pt 20nm / SU-8 5um")
    print("Electrode: 650 um diameter, 2.25 mm spacing, nano-Pt coated")
    print("=" * 60)

    # --- Fig 10: Device cross-section ---
    print("\nFig 10: Device cross-section schematic")
    fig10 = plot_device_cross_section()
    save(fig10, "fig10_device_cross_section")

    # --- Fig 11: Survivability at eBBB protocol (0.8 mA, 8 min) ---
    print("\nFig 11: Survivability — eBBB protocol (0.8 mA, 480 s)")
    surv_ebbb = assess_survivability(current=0.8e-3, duration=480.0)
    print(format_report(surv_ebbb))
    fig11 = plot_device_survivability_dashboard(surv_ebbb)
    save(fig11, "fig11_survivability_0p8mA_480s")

    # --- Fig 12: Survivability at solver default (1.0 mA, 5 min) ---
    print("\nFig 12: Survivability — solver default (1.0 mA, 300 s)")
    surv_solver = assess_survivability(current=1.0e-3, duration=300.0)
    print(format_report(surv_solver))
    fig12 = plot_device_survivability_dashboard(surv_solver)
    save(fig12, "fig12_survivability_1p0mA_300s")

    # --- Fig 13: Trace width sweep ---
    print("\nFig 13: Trace width design sweep")
    fig13 = plot_device_trace_sweep()
    save(fig13, "fig13_trace_width_sweep")

    # --- Fig 14: Smooth Pt vs nano-Pt ---
    print("\nFig 14: Smooth Pt vs nano-Pt comparison")
    fig14 = plot_smooth_vs_nano_pt()
    save(fig14, "fig14_smooth_vs_nano_pt")

    print(f"\nDone. {len(list(OUTPUT.glob('*.png')))} PNG + "
          f"{len(list(OUTPUT.glob('*.pdf')))} PDF files in {OUTPUT}/")


if __name__ == "__main__":
    main()
