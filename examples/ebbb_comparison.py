"""eBBB preprint electrode comparison: 1 mm vs 2.25 mm spacing.

Uses actual device geometry from:
  Roy, Siwakoti, ... Sigdel, ... Castagnola & Cai, bioRxiv 2026
  - Electrode diameter: 650 um
  - Stimulation: 0.8 mA DC, 480 s (8 min)
  - Spacings tested in vivo: 1.0 mm and 2.25 mm center-to-cathode
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from epicranial_stim.geometry import build_concentric_4plus1
from epicranial_stim.solver import (
    solve_field, solve_thermal, check_safety, DEFAULT_LAYERS,
)
from epicranial_stim.optimize import _cortex_surface_idx

# ── Parameters from preprint ───────────────────────────────────────────────
ELECTRODE_RADIUS = 325e-6      # 650 um diameter
CURRENT = 0.8e-3               # 0.8 mA
DURATION = 480.0               # 8 min
SPACINGS = {
    "1.0 mm": 1.0e-3,
    "2.25 mm": 2.25e-3,
}

# ── IEEE style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]

out = Path("output_ebbb")
out.mkdir(exist_ok=True)

# ── Solve both spacings ───────────────────────────────────────────────────
results = {}
for label, spacing in SPACINGS.items():
    print(f"Solving 4+1 at {label} spacing...")
    layout = build_concentric_4plus1(
        center_radius=ELECTRODE_RADIUS,
        ring_radius=spacing,
        return_contact_radius=ELECTRODE_RADIUS,
        total_current=CURRENT,
        duration=DURATION,
    )
    field = solve_field(layout, Nr=200, Nz=150, Nk=512,
                        r_max=15e-3, z_max=15e-3)
    thermal = solve_thermal(field, layout=layout, duration=DURATION, Nt=60)
    verdict = check_safety(layout, field, thermal)
    cortex_idx = _cortex_surface_idx(field.z, DEFAULT_LAYERS)
    results[label] = {
        "layout": layout, "field": field, "thermal": thermal,
        "verdict": verdict, "cortex_idx": cortex_idx,
    }

# ── Print key numbers ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("eBBB ELECTRODE COMPARISON: 650 um contacts, 0.8 mA, 480 s")
print("=" * 70)
for label in SPACINGS:
    r = results[label]
    f = r["field"]
    ci = r["cortex_idx"]
    J_cortex = f.J_mag[:, ci]
    peak_idx = int(np.argmax(J_cortex))
    peak_J = J_cortex[peak_idx]
    r_peak = f.r[peak_idx]
    above = J_cortex >= 0.5 * peak_J
    indices = np.where(above)[0]
    fwhm = f.r[indices[-1]] - f.r[indices[0]] if len(indices) > 1 else 0
    hwhm = fwhm / 2

    v = r["verdict"]
    t = r["thermal"]
    print(f"\n--- {label} spacing ---")
    print(f"  Cortical peak |J|:  {peak_J:.3f} A/m^2 at r = {r_peak*1e3:.2f} mm")
    print(f"  FWHM focality:      {fwhm*1e3:.2f} mm")
    print(f"  HWHM focality:      {hwhm*1e3:.2f} mm")
    print(f"  Peak dT:            {t.dT_max*1e3:.2f} mK")
    print(f"  Charge density max: {v.charge_density_max:.1f} C/m^2")
    print(f"  Safety:             {'PASS' if v.all_pass else 'FAIL'}")

# ratio
J1 = results["2.25 mm"]["field"].J_mag[:, results["2.25 mm"]["cortex_idx"]]
J2 = results["1.0 mm"]["field"].J_mag[:, results["1.0 mm"]["cortex_idx"]]
print(f"\nPeak J ratio (2.25mm / 1.0mm): {np.max(J1) / np.max(J2):.2f}x")

# ── Fig 1: Field cross-sections side by side ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2), sharey=True)
for ax, (label, spacing) in zip(axes, SPACINGS.items()):
    f = results[label]["field"]
    R, Z = np.meshgrid(f.r * 1e3, f.z * 1e3, indexing="ij")
    J = f.J_mag
    vmin = max(J[J > 0].min(), 1e-3) if np.any(J > 0) else 1e-3
    vmax = J.max()
    im = ax.pcolormesh(R, Z, J, cmap="YlOrRd", shading="gouraud",
                       norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.axhline(7.0, color="k", lw=0.8)
    ax.axhline(9.0, color="k", lw=0.8)
    ax.set_xlabel("r (mm)")
    ax.set_title(f"4+1, {label} spacing")
    ax.set_xlim(0, 10)
    ax.set_ylim(15, 0)
    ax.text(0.3, 3.5, "skull", fontsize=8, fontstyle="italic")
    ax.text(0.3, 8.0, "CSF", fontsize=8, fontstyle="italic")
    ax.text(0.3, 12.0, "cortex", fontsize=8, fontstyle="italic")

axes[0].set_ylabel("Depth (mm)")
fig.colorbar(im, ax=axes, label="|J| (A/m$^2$)", shrink=0.85, pad=0.02)
axes[0].text(-0.12, 1.02, "(a)", transform=axes[0].transAxes,
             fontsize=11, fontweight="bold")
axes[1].text(-0.12, 1.02, "(b)", transform=axes[1].transAxes,
             fontsize=11, fontweight="bold")
fig.savefig(out / "fig1_field_comparison.png")
fig.savefig(out / "fig1_field_comparison.pdf")
plt.close(fig)
print("\nSaved fig1_field_comparison")

# ── Fig 2: Lateral profiles at cortex surface ────────────────────────────
fig, ax = plt.subplots(figsize=(7.16, 3.0))
for i, (label, color) in enumerate(zip(SPACINGS, OKABE_ITO)):
    f = results[label]["field"]
    ci = results[label]["cortex_idx"]
    J_cortex = f.J_mag[:, ci]
    ax.plot(f.r * 1e3, J_cortex, color=color, lw=1.5, label=f"{label} spacing")
    peak = np.max(J_cortex)
    above = J_cortex >= 0.5 * peak
    idx = np.where(above)[0]
    if len(idx) > 1:
        r_left = f.r[idx[0]] * 1e3
        r_right = f.r[idx[-1]] * 1e3
        ax.fill_between(f.r * 1e3, 0, J_cortex, where=above,
                        alpha=0.15, color=color)
        mid_r = (r_left + r_right) / 2
        ax.annotate(f"FWHM = {r_right - r_left:.1f} mm",
                    xy=(mid_r, peak * 0.5),
                    xytext=(1.5 + i * 3.5, peak * (0.35 - i * 0.12)),
                    fontsize=8, color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.7))
ax.axhline(0, color="k", lw=0.3)
ax.set_xlabel("r (mm)")
ax.set_ylabel("|J| at cortex surface (A/m$^2$)")
ax.set_xlim(0, 12)
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(out / "fig2_lateral_focality.png")
fig.savefig(out / "fig2_lateral_focality.pdf")
plt.close(fig)
print("Saved fig2_lateral_focality")

# ── Fig 3: Depth profiles comparison (log scale) ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
for i, (label, color) in enumerate(zip(SPACINGS, OKABE_ITO)):
    f = results[label]["field"]
    peak_r_idx = int(np.argmax(f.J_mag[:, results[label]["cortex_idx"]]))
    J_depth = f.J_mag[peak_r_idx, :]
    E_depth = J_depth / (f.sigma_at_z + 1e-30)
    axes[0].semilogx(np.maximum(J_depth, 1e-6), f.z * 1e3,
                     color=color, lw=1.5, label=f"{label}")
    axes[1].semilogx(np.maximum(E_depth, 1e-6), f.z * 1e3,
                     color=color, lw=1.5, label=f"{label}")

for ax in axes:
    ax.axhline(7.0, color="k", lw=0.8)
    ax.axhline(9.0, color="k", lw=0.8)
    ax.axhspan(0, 7.0, color="#f5f0eb", alpha=0.5)
    ax.axhspan(7.0, 9.0, color="#ebe0d5", alpha=0.5)
    ax.axhspan(9.0, 15.0, color="#f5f0eb", alpha=0.5)
    ax.set_ylim(15, 0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.text(0.03, 3.5, "skull", fontsize=8, fontstyle="italic",
            transform=ax.get_yaxis_transform())
    ax.text(0.03, 8.0, "CSF", fontsize=8, fontstyle="italic",
            transform=ax.get_yaxis_transform())
    ax.text(0.03, 12.0, "cortex", fontsize=8, fontstyle="italic",
            transform=ax.get_yaxis_transform())

axes[0].set_xlabel("|J| (A/m$^2$)")
axes[0].set_ylabel("Depth (mm)")
axes[1].set_xlabel("|E| (V/m)")
axes[0].text(-0.15, 1.02, "(a)", transform=axes[0].transAxes,
             fontsize=11, fontweight="bold")
axes[1].text(-0.15, 1.02, "(b)", transform=axes[1].transAxes,
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "fig3_depth_profiles.png")
fig.savefig(out / "fig3_depth_profiles.pdf")
plt.close(fig)
print("Saved fig3_depth_profiles")

# ── Fig 4: Thermal comparison ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))
for i, (label, color) in enumerate(zip(SPACINGS, OKABE_ITO)):
    t = results[label]["thermal"]
    peak_vs_time = np.max(t.dT, axis=0) * 1e3
    axes[0].plot(t.t, peak_vs_time, color=color, lw=1.5, label=f"{label}")
    axes[1].plot(t.dT[:, -1] * 1e3, t.z * 1e3, color=color, lw=1.5,
                 label=f"{label}")

axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Peak $\\Delta$T (mK)")
axes[0].legend(frameon=False, fontsize=8)
axes[1].set_xlabel("$\\Delta$T at t = 480 s (mK)")
axes[1].set_ylabel("Depth (mm)")
axes[1].set_ylim(15, 0)
axes[1].axhline(7.0, color="k", lw=0.5)
axes[1].axhline(9.0, color="k", lw=0.5)
axes[1].legend(frameon=False, fontsize=8)
axes[0].text(-0.15, 1.02, "(a)", transform=axes[0].transAxes,
             fontsize=11, fontweight="bold")
axes[1].text(-0.15, 1.02, "(b)", transform=axes[1].transAxes,
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "fig4_thermal_comparison.png")
fig.savefig(out / "fig4_thermal_comparison.pdf")
plt.close(fig)
print("Saved fig4_thermal_comparison")

# ── Fig 5: Current flow quiver comparison ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2), sharey=True)
for ax, (label, spacing) in zip(axes, SPACINGS.items()):
    f = results[label]["field"]
    R, Z = np.meshgrid(f.r * 1e3, f.z * 1e3, indexing="ij")
    J = f.J_mag
    vmin = max(J[J > 0].min(), 1e-3)
    ax.pcolormesh(R, Z, J, cmap="YlOrRd", shading="gouraud",
                  norm=LogNorm(vmin=vmin, vmax=J.max()), alpha=0.6)
    skip_r, skip_z = max(1, len(f.r) // 20), max(1, len(f.z) // 15)
    rs = slice(0, None, skip_r)
    zs = slice(0, None, skip_z)
    mag = np.sqrt(f.Jr[rs, zs]**2 + f.Jz[rs, zs]**2) + 1e-30
    ax.quiver(R[rs, zs], Z[rs, zs],
              f.Jr[rs, zs] / mag, f.Jz[rs, zs] / mag,
              color="k", scale=35, width=0.004, headwidth=3, alpha=0.7)
    ax.axhline(7.0, color="k", lw=0.8)
    ax.axhline(9.0, color="k", lw=0.8)
    ax.set_xlabel("r (mm)")
    ax.set_title(f"4+1, {label} spacing")
    ax.set_xlim(0, 8)
    ax.set_ylim(15, 0)

axes[0].set_ylabel("Depth (mm)")
axes[0].text(-0.12, 1.02, "(a)", transform=axes[0].transAxes,
             fontsize=11, fontweight="bold")
axes[1].text(-0.12, 1.02, "(b)", transform=axes[1].transAxes,
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "fig5_current_flow.png")
fig.savefig(out / "fig5_current_flow.pdf")
plt.close(fig)
print("Saved fig5_current_flow")

print(f"\nAll figures saved to {out.resolve()}/")
