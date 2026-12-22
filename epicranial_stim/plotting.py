"""IEEE Transactions–style figures for epicranial stimulation comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker

from .geometry import ArrayLayout
from .solver import FieldResult, ThermalResult, DEFAULT_LAYERS, TissueLayer
from .optimize import SweepResult
from .sensitivity import SensitivityResult
from .device import (
    DeviceSurvivability, DeviceStack, ArrayGeometry,
    sweep_current as device_sweep_current,
    sweep_trace_width as device_sweep_trace_width,
    assess_survivability, compare_smooth_vs_nano_pt,
    NANO_PT_LIMITS, PT_LIMITS,
)


# ---------------------------------------------------------------------------
# IEEE style constants
# ---------------------------------------------------------------------------

_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "lines.linewidth": 0.8,
    "patch.linewidth": 0.5,
}

# Okabe-Ito palette + linestyles for thermal curves
_OI = ["#000000", "#E69F00", "#009E73", "#D55E00", "#0072B2"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

# Field cross-section: YlOrRd (white-to-red, Bikson-style), log-scaled
_FIELD_CMAP = "YlOrRd"
_FIELD_VMIN = 0.005
_FIELD_VMAX = 2.0

# Contour levels: clean lines only, NO inline labels
_J_CONTOUR_LEVELS = [0.1, 0.5]

_DIM_COLOR = "#333333"


def _apply_style():
    mpl.rcParams.update(_STYLE)


def _panel_label(ax, label: str):
    ax.text(
        -0.12, 1.04, label,
        transform=ax.transAxes,
        fontsize=9, fontweight="bold", va="top", ha="left",
    )


# ---------------------------------------------------------------------------
# Dimension arrow helper (layout panels only)
# ---------------------------------------------------------------------------

def _dim_arrow(ax, xy_a, xy_b, label, offset=(0, 0), fontsize=6.5):
    ax.annotate(
        "", xy=xy_b, xytext=xy_a,
        arrowprops=dict(arrowstyle="<->", color=_DIM_COLOR,
                        linewidth=0.7, mutation_scale=6),
        zorder=8,
    )
    mx = (xy_a[0] + xy_b[0]) / 2 + offset[0]
    my = (xy_a[1] + xy_b[1]) / 2 + offset[1]
    ax.text(
        mx, my, label,
        fontsize=fontsize, ha="center", va="center",
        color=_DIM_COLOR,
        bbox=dict(boxstyle="square,pad=0.15", facecolor="white",
                  edgecolor="none", alpha=0.85),
        zorder=9,
    )


# ---------------------------------------------------------------------------
# Tissue layer boundaries — solid black lines, small italic labels at edge
# ---------------------------------------------------------------------------

def _layer_boundaries_mm(layers: Sequence[TissueLayer] = DEFAULT_LAYERS):
    bounds = []
    z_top = 0.0
    for lay in layers:
        z_bot_mm = 999.0 if np.isinf(lay.thickness) else (z_top + lay.thickness) * 1e3
        bounds.append((lay.name, z_top * 1e3, z_bot_mm))
        z_top += lay.thickness if np.isfinite(lay.thickness) else 0
    return bounds


def _draw_layer_boundaries(ax, layers: Sequence[TissueLayer] = DEFAULT_LAYERS):
    bounds = _layer_boundaries_mm(layers)
    for name, z_top, z_bot in bounds:
        if z_top > 0:
            ax.axhline(z_top, color="k", linewidth=0.8, linestyle="-", zorder=5)
        z_bot_clipped = min(z_bot, 15.0)
        mid = (z_top + min(z_bot_clipped, z_top + 5)) / 2
        ax.text(
            1.5, mid, name,
            ha="left", va="center", fontsize=6.5,
            color="k", fontstyle="italic",
            zorder=6,
        )


# ---------------------------------------------------------------------------
# Layout panel — technical schematic
# ---------------------------------------------------------------------------

def _plot_layout(layout: ArrayLayout, ax: plt.Axes):
    ax.set_facecolor("white")

    cathode_contacts = [c for c in layout.contacts if c.current < 0]
    return_contacts = [c for c in layout.contacts if c.current >= 0]

    for c in layout.contacts:
        is_cathode = c.current < 0
        if is_cathode:
            circle = Circle(
                (c.x * 1e3, c.y * 1e3), c.radius * 1e3,
                fill=True, facecolor="#D0D0D0", edgecolor="k",
                linewidth=0.8, zorder=3,
            )
        else:
            circle = Circle(
                (c.x * 1e3, c.y * 1e3), c.radius * 1e3,
                fill=True, facecolor="white", edgecolor="k",
                linewidth=0.8, zorder=3, hatch="////",
            )
        ax.add_patch(circle)

        sign = "\u2212" if is_cathode else "+"
        ax.text(
            c.x * 1e3, c.y * 1e3, sign,
            ha="center", va="center", fontsize=8, fontweight="bold",
            color="k", zorder=4,
        )

    all_x = [abs(c.x) + c.radius for c in layout.contacts]
    all_y = [abs(c.y) + c.radius for c in layout.contacts]
    margin = max(max(all_x), max(all_y)) * 1e3 * 1.6

    if layout.name == "concentric_4plus1":
        cc = cathode_contacts[0]
        rc = return_contacts[0] if return_contacts else None
        cr_mm = cc.radius * 1e3
        _dim_arrow(ax,
                   (cc.x * 1e3, cc.y * 1e3),
                   (cc.x * 1e3 + cr_mm, cc.y * 1e3),
                   f"r = {cr_mm:.1f}",
                   offset=(0, cr_mm * 1.3))
        if rc is not None:
            rr_mm = np.sqrt(rc.x**2 + rc.y**2) * 1e3
            right_rc = max(return_contacts, key=lambda c: c.x)
            _dim_arrow(ax,
                       (cc.x * 1e3, cc.y * 1e3 - cr_mm * 2.5),
                       (right_rc.x * 1e3, cc.y * 1e3 - cr_mm * 2.5),
                       f"R = {rr_mm:.0f}",
                       offset=(0, -cr_mm * 1.2))

    elif layout.name == "bipolar":
        c0, c1 = layout.contacts[0], layout.contacts[1]
        sep_mm = abs(c1.x - c0.x) * 1e3
        r_mm = c0.radius * 1e3
        _dim_arrow(ax,
                   (c0.x * 1e3, c0.y * 1e3 - r_mm * 2.5),
                   (c1.x * 1e3, c1.y * 1e3 - r_mm * 2.5),
                   f"d = {sep_mm:.0f}",
                   offset=(0, -r_mm * 1.2))
        _dim_arrow(ax,
                   (c0.x * 1e3, c0.y * 1e3),
                   (c0.x * 1e3 + r_mm, c0.y * 1e3),
                   f"r = {r_mm:.1f}",
                   offset=(0, r_mm * 1.5))

    ax.plot([-margin * 0.95, margin * 0.95], [0, 0],
            linestyle="-.", color="k", linewidth=0.5, alpha=0.5, zorder=1)
    ax.text(margin * 0.92, 0, "A\u2013A\u2032",
            fontsize=6, ha="right", va="bottom", color="k", alpha=0.6)

    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D0D0D0",
               markeredgecolor="k", markersize=5, markeredgewidth=0.5,
               label="Cathode (\u2212)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor="k", markersize=5, markeredgewidth=0.5,
               label="Return (+)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=5.5,
              handletextpad=0.3, frameon=False)


# ---------------------------------------------------------------------------
# Field cross-section
#   - YlOrRd colormap (low=pale yellow, high=dark red)
#   - LogNorm so structure visible at all depths
#   - Solid black tissue boundary lines
#   - Dashed gray contour lines (no inline labels)
#   - No electrode rectangles
#   - Forced xlim to match across panels
# ---------------------------------------------------------------------------

def _plot_field(
    field: FieldResult, ax: plt.Axes,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
):
    r_mm = field.r * 1e3
    z_mm = field.z * 1e3
    J = field.J_mag.copy()
    J[J < 1e-4] = 1e-4

    norm = LogNorm(vmin=_FIELD_VMIN, vmax=_FIELD_VMAX)
    im = ax.pcolormesh(
        r_mm, z_mm, J.T,
        shading="gouraud", cmap=_FIELD_CMAP,
        norm=norm,
    )

    ax.set_xlim(0, r_mm[-1])
    ax.set_xlabel("Radial distance (mm)")
    ax.set_ylabel("Depth (mm)")
    ax.invert_yaxis()

    _draw_layer_boundaries(ax, layers)

    peak = float(np.max(field.J_mag[np.isfinite(field.J_mag)]))
    contour_levels = [lv for lv in _J_CONTOUR_LEVELS if lv < peak * 0.95]
    if contour_levels:
        ax.contour(
            r_mm, z_mm, field.J_mag.T,
            levels=contour_levels,
            colors="#444444", linewidths=0.4, linestyles="--",
            zorder=4,
        )

    ax.text(
        0.97, 0.05,
        f"peak {peak:.2f} A/m\u00b2",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6, color="k",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white",
                  edgecolor="none", alpha=0.6),
    )
    return im


# ---------------------------------------------------------------------------
# Thermal panel
# ---------------------------------------------------------------------------

def _plot_thermal(
    thermal: ThermalResult, ax: plt.Axes,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
):
    z_top = 0.0
    layer_starts = {}
    for lay in layers:
        layer_starts[lay.name] = z_top
        z_top += lay.thickness if np.isfinite(lay.thickness) else 0

    n_curves = min(5, len(thermal.z))
    indices = np.linspace(0, len(thermal.z) - 1, n_curves, dtype=int)

    for ci, idx in enumerate(indices):
        z_val = thermal.z[idx] * 1e3
        layer_label = ""
        for lname, start in layer_starts.items():
            if thermal.z[idx] >= start:
                layer_label = lname

        ax.plot(
            thermal.t, thermal.dT[idx, :] * 1e3,
            color=_OI[ci % len(_OI)],
            linestyle=_LINESTYLES[ci % len(_LINESTYLES)],
            linewidth=0.9,
            label=f"z={z_val:.1f} mm ({layer_label})",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("\u0394T (mK)")
    ax.legend(fontsize=5.5, loc="upper left", frameon=False, handlelength=2.2)
    ax.set_xlim(0, thermal.t[-1])


# ---------------------------------------------------------------------------
# Design map
#   - Smooth contourf with 50 levels (viridis)
#   - Thin semi-transparent overlay for unsafe region (alpha=0.15)
#   - Clean boundary line, no "UNSAFE" text
#   - Fewer colorbar ticks (5 round numbers)
# ---------------------------------------------------------------------------

def _plot_design_map(sweep: SweepResult, ax: plt.Axes):
    cr_mm = sweep.center_radii * 1e3
    rr_mm = sweep.ring_radii * 1e3
    foc = sweep.focality_map() * 1e3
    mask = sweep.feasible_mask()

    im = ax.contourf(
        rr_mm, cr_mm, foc,
        levels=50, cmap="viridis",
    )
    cbar = plt.colorbar(im, ax=ax, pad=0.02, aspect=18)
    cbar.set_label("50% focality radius (mm)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.locator = ticker.MaxNLocator(nbins=5)
    cbar.update_ticks()

    try:
        from scipy.ndimage import gaussian_filter
        mask_smooth = gaussian_filter(mask.astype(float), sigma=1.2)
        ax.contourf(
            rr_mm, cr_mm, mask_smooth,
            levels=[-0.1, 0.5], colors=["#888888"], alpha=0.15,
            zorder=4,
        )
        ax.contour(
            rr_mm, cr_mm, mask_smooth,
            levels=[0.5], colors=["k"], linewidths=1.2,
            linestyles="-", zorder=5,
        )
    except Exception:
        pass

    ax.set_xlim(3.5, 20.5)
    ax.set_ylim(0.3, 4.2)
    ax.set_xlabel("Ring radius (mm)")
    ax.set_ylabel("Contact radius (mm)")

    legend_elements = [
        Line2D([0], [0], color="k", linewidth=1.2, label="Safety boundary"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=6,
              frameon=False, handletextpad=0.3)


# ---------------------------------------------------------------------------
# Full IEEE dashboard
# ---------------------------------------------------------------------------

def plot_comparison_dashboard(
    conc_layout: ArrayLayout,
    conc_field: FieldResult,
    conc_thermal: ThermalResult,
    bip_layout: ArrayLayout,
    bip_field: FieldResult,
    bip_thermal: ThermalResult,
    conc_verdict=None,
    bip_verdict=None,
    sweep: SweepResult | None = None,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
) -> plt.Figure:
    _apply_style()

    n_rows = 4 if sweep is not None else 3
    fig = plt.figure(figsize=(7.16, 6.2 if sweep else 4.8))

    if sweep is not None:
        gs = fig.add_gridspec(
            4, 3,
            hspace=0.55, wspace=0.40,
            height_ratios=[1.0, 0.75, 0.70, 0.75],
            width_ratios=[1, 1, 0.05],
        )
    else:
        gs = fig.add_gridspec(
            3, 3,
            hspace=0.55, wspace=0.40,
            height_ratios=[1.0, 0.75, 0.70],
            width_ratios=[1, 1, 0.05],
        )

    # Row 0: layout schematics
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _plot_layout(conc_layout, ax_a)
    _plot_layout(bip_layout, ax_b)

    # Row 1: field cross-sections with shared colorbar
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_cbar = fig.add_subplot(gs[1, 2])

    _plot_field(conc_field, ax_c, layers)
    im_d = _plot_field(bip_field, ax_d, layers)

    cbar = fig.colorbar(im_d, cax=ax_cbar)
    cbar.set_label("|J| (A/m\u00b2)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)

    # Row 2: thermal
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])
    _plot_thermal(conc_thermal, ax_e, layers)
    _plot_thermal(bip_thermal, ax_f, layers)

    # Row 3: design map
    if sweep is not None:
        ax_g = fig.add_subplot(gs[3, 0:2])
        _plot_design_map(sweep, ax_g)

    # Panel labels
    panels = [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f]
    labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    if sweep is not None:
        panels.append(ax_g)
        labels.append("(g)")
    for ax_p, lbl in zip(panels, labels):
        _panel_label(ax_p, lbl)

    return fig


# ---------------------------------------------------------------------------
# Figure 2: Depth profiles — |J| vs z at r=0, both layouts overlaid
# ---------------------------------------------------------------------------

def plot_depth_profiles(
    conc_field: FieldResult,
    bip_field: FieldResult,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
) -> plt.Figure:
    _apply_style()
    fig, (ax_j, ax_e) = plt.subplots(1, 2, figsize=(7.16, 3.8))

    z_mm_c = conc_field.z * 1e3
    z_mm_b = bip_field.z * 1e3
    J_c = conc_field.J_mag[0, :]
    J_b = bip_field.J_mag[0, :]
    E_c = conc_field.J_mag[0, :] / (conc_field.sigma_at_z + 1e-30)
    E_b = bip_field.J_mag[0, :] / (bip_field.sigma_at_z + 1e-30)

    bounds = _layer_boundaries_mm(layers)
    colors_band = ["#F5F0E8", "#E8E0D0", "#F0EDE5"]
    for ax in (ax_j, ax_e):
        for ci, (name, z_top, z_bot) in enumerate(bounds):
            z_bot_clip = min(z_bot, 15.0)
            ax.axhspan(z_top, z_bot_clip, color=colors_band[ci % 3],
                       alpha=0.5, zorder=0)
            ax.text(0.95, (z_top + z_bot_clip) / 2, name,
                    ha="right", va="center", fontsize=6.5, fontstyle="italic",
                    transform=ax.get_yaxis_transform())
            if z_top > 0:
                ax.axhline(z_top, color="k", linewidth=0.5, zorder=1)

    ax_j.plot(J_c, z_mm_c, color=_OI[4], linewidth=1.2, label="Concentric 4+1")
    ax_j.plot(J_b, z_mm_b, color=_OI[3], linewidth=1.2, linestyle="--",
              label="Bipolar")
    ax_j.set_xlabel("|J| (A/m\u00b2)")
    ax_j.set_ylabel("Depth (mm)")
    ax_j.invert_yaxis()
    ax_j.set_ylim(15, 0)
    ax_j.legend(fontsize=6, frameon=False, loc="lower left")

    ax_e.plot(E_c, z_mm_c, color=_OI[4], linewidth=1.2, label="Concentric 4+1")
    ax_e.plot(E_b, z_mm_b, color=_OI[3], linewidth=1.2, linestyle="--",
              label="Bipolar")
    ax_e.set_xlabel("|E| (V/m)")
    ax_e.set_ylabel("Depth (mm)")
    ax_e.invert_yaxis()
    ax_e.set_ylim(15, 0)
    ax_e.legend(fontsize=6, frameon=False, loc="lower left")

    _panel_label(ax_j, "(a)")
    _panel_label(ax_e, "(b)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Lateral profiles at cortex surface
# ---------------------------------------------------------------------------

def plot_lateral_profiles(
    conc_field: FieldResult,
    bip_field: FieldResult,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
) -> plt.Figure:
    _apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    from .optimize import _cortex_surface_idx
    cortex_c = _cortex_surface_idx(conc_field.z, layers)
    cortex_b = _cortex_surface_idx(bip_field.z, layers)

    r_c = conc_field.r * 1e3
    r_b = bip_field.r * 1e3
    J_c = conc_field.J_mag[:, cortex_c]
    J_b = bip_field.J_mag[:, cortex_b]

    ax.plot(r_c, J_c, color=_OI[4], linewidth=1.2, label="Concentric 4+1")
    ax.plot(r_b, J_b, color=_OI[3], linewidth=1.2, linestyle="--", label="Bipolar")

    # Half-maximum lines
    for J_arr, r_arr, color in [(J_c, r_c, _OI[4]), (J_b, r_b, _OI[3])]:
        peak = J_arr[0]
        half = peak * 0.5
        idx_half = np.searchsorted(-J_arr, -half)
        if idx_half < len(r_arr):
            r_half = r_arr[idx_half]
            ax.axvline(r_half, color=color, linewidth=0.5, linestyle=":", alpha=0.6)
            ax.annotate(
                f"{r_half:.1f} mm",
                xy=(r_half, half), xytext=(r_half + 2, half + 0.02),
                fontsize=6, color=color,
                arrowprops=dict(arrowstyle="-", color=color, linewidth=0.4),
            )

    ax.axhline(J_c[0] * 0.5, color="gray", linewidth=0.4, linestyle=":", alpha=0.4)
    ax.set_xlabel("Radial distance (mm)")
    ax.set_ylabel("|J| at cortex surface (A/m\u00b2)")
    ax.legend(fontsize=6, frameon=False)
    ax.set_xlim(0, 30)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Current flow arrows (quiver)
# ---------------------------------------------------------------------------

def plot_current_flow(
    conc_field: FieldResult,
    bip_field: FieldResult,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
) -> plt.Figure:
    _apply_style()
    fig, (ax_c, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.8))

    for ax, field, title in [
        (ax_c, conc_field, "Concentric 4+1"),
        (ax_b, bip_field, "Bipolar"),
    ]:
        r_mm = field.r * 1e3
        z_mm = field.z * 1e3
        J = field.J_mag.copy()
        J[J < 1e-4] = 1e-4

        norm = LogNorm(vmin=_FIELD_VMIN, vmax=_FIELD_VMAX)
        ax.pcolormesh(
            r_mm, z_mm, J.T,
            shading="gouraud", cmap=_FIELD_CMAP, norm=norm,
        )
        ax.set_xlim(0, r_mm[-1])
        ax.invert_yaxis()
        _draw_layer_boundaries(ax, layers)

        # Subsample for arrows
        skip_r = max(1, len(r_mm) // 15)
        skip_z = max(1, len(z_mm) // 10)
        rr, zz = np.meshgrid(r_mm[::skip_r], z_mm[::skip_z], indexing="ij")
        Jr_sub = field.Jr[::skip_r, ::skip_z]
        Jz_sub = field.Jz[::skip_r, ::skip_z]
        mag = np.sqrt(Jr_sub**2 + Jz_sub**2) + 1e-12
        Jr_norm = Jr_sub / mag
        Jz_norm = Jz_sub / mag

        ax.quiver(
            rr, zz, Jr_norm, Jz_norm,
            mag, cmap="Greys", scale=25, width=0.004,
            headwidth=3, headlength=4, alpha=0.7, zorder=4,
        )

        ax.set_xlabel("Radial distance (mm)")
        ax.set_ylabel("Depth (mm)")
        ax.set_title(title, fontsize=8)

    _panel_label(ax_c, "(a)")
    _panel_label(ax_b, "(b)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Sensitivity plots (dual y-axis: focality + cortical peak J)
# ---------------------------------------------------------------------------

def plot_sensitivity(
    result: SensitivityResult,
) -> plt.Figure:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.8))

    x = result.param_values
    xlabel = f"{result.param_label} ({result.param_unit})"

    # Left panel: focality
    ax1.plot(x, result.conc_focality * 1e3, color=_OI[4], linewidth=1.2,
             marker="o", markersize=3, label="Concentric 4+1")
    ax1.plot(x, result.bip_focality * 1e3, color=_OI[3], linewidth=1.2,
             linestyle="--", marker="s", markersize=3, label="Bipolar")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("50% focality radius (mm)")
    ax1.legend(fontsize=6, frameon=False)

    # Right panel: cortical peak |J|
    ax2.plot(x, result.conc_cortical_J, color=_OI[4], linewidth=1.2,
             marker="o", markersize=3, label="Concentric 4+1")
    ax2.plot(x, result.bip_cortical_J, color=_OI[3], linewidth=1.2,
             linestyle="--", marker="s", markersize=3, label="Bipolar")
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Peak cortical |J| (A/m\u00b2)")
    ax2.legend(fontsize=6, frameon=False)

    _panel_label(ax1, "(a)")
    _panel_label(ax2, "(b)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 6: Thermal sensitivity (ΔT vs current, showing J² scaling)
# ---------------------------------------------------------------------------

def plot_thermal_sensitivity(
    result: SensitivityResult,
) -> plt.Figure:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.8))

    x = result.param_values
    xlabel = f"{result.param_label} ({result.param_unit})"

    ax1.plot(x, result.conc_thermal * 1e3, color=_OI[4], linewidth=1.2,
             marker="o", markersize=3, label="Concentric 4+1")
    ax1.plot(x, result.bip_thermal * 1e3, color=_OI[3], linewidth=1.2,
             linestyle="--", marker="s", markersize=3, label="Bipolar")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Peak \u0394T (mK)")
    ax1.legend(fontsize=6, frameon=False)

    ax2.plot(x, result.conc_cortical_E, color=_OI[4], linewidth=1.2,
             marker="o", markersize=3, label="Concentric 4+1")
    ax2.plot(x, result.bip_cortical_E, color=_OI[3], linewidth=1.2,
             linestyle="--", marker="s", markersize=3, label="Bipolar")
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Peak cortical |E| (V/m)")
    ax2.legend(fontsize=6, frameon=False)

    _panel_label(ax1, "(a)")
    _panel_label(ax2, "(b)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 7: Cortical peak J design map
# ---------------------------------------------------------------------------

def plot_cortical_peak_map(sweep: SweepResult) -> plt.Figure:
    _apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    cr_mm = sweep.center_radii * 1e3
    rr_mm = sweep.ring_radii * 1e3
    jp = sweep.cortical_peak_map()
    mask = sweep.feasible_mask()

    im = ax.contourf(rr_mm, cr_mm, jp, levels=50, cmap="plasma")
    cbar = plt.colorbar(im, ax=ax, pad=0.02, aspect=18)
    cbar.set_label("Peak cortical |J| (A/m\u00b2)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.locator = ticker.MaxNLocator(nbins=5)
    cbar.update_ticks()

    try:
        from scipy.ndimage import gaussian_filter
        mask_smooth = gaussian_filter(mask.astype(float), sigma=1.2)
        ax.contour(rr_mm, cr_mm, mask_smooth, levels=[0.5],
                   colors=["k"], linewidths=1.2, linestyles="-", zorder=5)
    except Exception:
        pass

    ax.set_xlim(3.5, 20.5)
    ax.set_ylim(0.3, 4.2)
    ax.set_xlabel("Ring radius (mm)")
    ax.set_ylabel("Contact radius (mm)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 8: Comparative metrics bar chart
# ---------------------------------------------------------------------------

def plot_metrics_comparison(
    conc_field: FieldResult,
    bip_field: FieldResult,
    conc_thermal: ThermalResult,
    bip_thermal: ThermalResult,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
) -> plt.Figure:
    _apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.2))

    from .optimize import _cortex_surface_idx, _compute_focality
    cortex_c = _cortex_surface_idx(conc_field.z, layers)
    cortex_b = _cortex_surface_idx(bip_field.z, layers)

    metrics = [
        ("Peak cortical\n|J| (A/m\u00b2)",
         conc_field.J_mag[0, cortex_c], bip_field.J_mag[0, cortex_b]),
        ("Peak cortical\n|E| (V/m)",
         conc_field.J_mag[0, cortex_c] / conc_field.sigma_at_z[cortex_c],
         bip_field.J_mag[0, cortex_b] / bip_field.sigma_at_z[cortex_b]),
        ("Focality\nradius (mm)",
         _compute_focality(conc_field, cortex_c) * 1e3,
         _compute_focality(bip_field, cortex_b) * 1e3),
        ("Peak \u0394T\n(mK)",
         conc_thermal.dT_max * 1e3, bip_thermal.dT_max * 1e3),
    ]

    x = np.array([0, 1])
    colors = [_OI[4], _OI[3]]
    bar_labels = ["Conc. 4+1", "Bipolar"]

    for i, (ylabel, v_c, v_b) in enumerate(metrics):
        ax = axes[i]
        bars = ax.bar(x, [v_c, v_b], width=0.5, color=colors, edgecolor="k",
                      linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, fontsize=6)
        ax.set_ylabel(ylabel, fontsize=6.5)
        for bar, val in zip(bars, [v_c, v_b]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=5.5)
        ax.set_xlim(-0.5, 1.5)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Standalone plot functions
# ---------------------------------------------------------------------------

def plot_layout(layout: ArrayLayout, ax: plt.Axes | None = None) -> plt.Figure:
    _apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
    else:
        fig = ax.figure
    _plot_layout(layout, ax)
    return fig


def plot_field_cross_section(
    field: FieldResult,
    layout_name: str = "",
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    ax: plt.Axes | None = None,
    vmax_override: float | None = None,
) -> plt.Figure:
    _apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
    else:
        fig = ax.figure

    r_mm = field.r * 1e3
    z_mm = field.z * 1e3
    J = field.J_mag.copy()
    J[J < 1e-4] = 1e-4

    vmax = vmax_override if vmax_override is not None else _FIELD_VMAX
    norm = LogNorm(vmin=_FIELD_VMIN, vmax=vmax)

    im = ax.pcolormesh(
        r_mm, z_mm, J.T,
        shading="gouraud", cmap=_FIELD_CMAP,
        norm=norm,
    )
    ax.set_xlim(0, r_mm[-1])
    _draw_layer_boundaries(ax, layers)

    peak_finite = field.J_mag[np.isfinite(field.J_mag)]
    peak = float(np.max(peak_finite)) if len(peak_finite) > 0 else 0
    contour_levels = [lv for lv in _J_CONTOUR_LEVELS if lv < peak * 0.95]
    if contour_levels:
        ax.contour(
            r_mm, z_mm, field.J_mag.T,
            levels=contour_levels,
            colors="#444444", linewidths=0.4, linestyles="--", zorder=4,
        )

    cbar = fig.colorbar(im, ax=ax, pad=0.02, aspect=20)
    cbar.set_label("|J| (A/m\u00b2)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Radial distance (mm)")
    ax.set_ylabel("Depth (mm)")
    ax.invert_yaxis()
    return fig


def plot_thermal_history(
    thermal: ThermalResult,
    layout_name: str = "",
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    _apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
    else:
        fig = ax.figure
    _plot_thermal(thermal, ax, layers)
    return fig


def plot_design_map(
    sweep: SweepResult,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    _apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
    else:
        fig = ax.figure
    _plot_design_map(sweep, ax)
    return fig


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_all_figures(
    output_dir: str | Path,
    layout: ArrayLayout,
    field: FieldResult,
    thermal: ThermalResult,
    sweep: SweepResult | None = None,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    dpi: int = 600,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for gen, name_suffix in [
        (lambda: plot_layout(layout), f"layout_{layout.name}"),
        (lambda: plot_field_cross_section(field, layout.name, layers), f"field_{layout.name}"),
        (lambda: plot_thermal_history(thermal, layout.name, layers), f"thermal_{layout.name}"),
    ]:
        fig = gen()
        for ext in ("pdf", "png"):
            p = output_dir / f"{name_suffix}.{ext}"
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            saved.append(p)
        plt.close(fig)

    if sweep is not None:
        fig = plot_design_map(sweep)
        for ext in ("pdf", "png"):
            p = output_dir / f"design_map.{ext}"
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            saved.append(p)
        plt.close(fig)

    return saved


def save_comparison_dashboard(
    output_dir: str | Path,
    conc_layout, conc_field, conc_thermal, conc_verdict,
    bip_layout, bip_field, bip_thermal, bip_verdict,
    sweep: SweepResult | None = None,
    layers: Sequence[TissueLayer] = DEFAULT_LAYERS,
    dpi: int = 600,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plot_comparison_dashboard(
        conc_layout, conc_field, conc_thermal,
        bip_layout, bip_field, bip_thermal,
        conc_verdict, bip_verdict,
        sweep, layers,
    )

    saved = []
    for ext in ("pdf", "png"):
        p = output_dir / f"comparison_dashboard.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved[0]


# ---------------------------------------------------------------------------
# Device survivability figures
# ---------------------------------------------------------------------------

def plot_device_cross_section(
    stack: DeviceStack | None = None,
    array: ArrayGeometry | None = None,
) -> plt.Figure:
    """Cross-section schematic of the thin-film electrode stack."""
    _apply_style()
    if stack is None:
        stack = DeviceStack()
    if array is None:
        array = ArrayGeometry()

    fig, ax = plt.subplots(figsize=(7.16, 2.4))

    total_t = stack.total_device_thickness
    scale = 1e6  # plot in µm

    # Layers (bottom to top)
    layers_draw = [
        (0, stack.substrate.thickness, stack.substrate.name,
         "#FFE0B2", "///"),
        (stack.substrate.thickness, stack.total_metal_thickness,
         f"Cr/Au/Pt ({stack.total_metal_thickness*1e9:.0f} nm)",
         "#FFC107", None),
        (stack.substrate.thickness + stack.total_metal_thickness,
         stack.insulation.thickness, stack.insulation.name + " insulation",
         "#C8E6C9", "\\\\\\"),
    ]

    width_um = 3000  # 3 mm device width for visualization
    for z_start, dz, label, color, hatch in layers_draw:
        rect = Rectangle(
            (-width_um / 2, z_start * scale), width_um, dz * scale,
            facecolor=color, edgecolor="k", linewidth=0.6,
            hatch=hatch, alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text(width_um / 2 + 50, (z_start + dz / 2) * scale,
                label, va="center", ha="left", fontsize=7,
                fontstyle="italic")

    # Electrode opening in insulation
    elec_d_um = array.electrode.diameter * 1e6
    ins_top = (stack.substrate.thickness + stack.total_metal_thickness) * scale
    ins_h = stack.insulation.thickness * scale
    gap = Rectangle(
        (-elec_d_um / 2, ins_top), elec_d_um, ins_h,
        facecolor="#FFC107", edgecolor="k", linewidth=0.6,
    )
    ax.add_patch(gap)
    ax.annotate(
        f"Ø {elec_d_um:.0f} µm\nelectrode\nopening",
        xy=(0, ins_top + ins_h / 2),
        xytext=(elec_d_um, ins_top + ins_h * 1.5),
        fontsize=6, ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.6, color="k"),
    )

    # Dimension annotations
    for z_start, dz, label, _, _ in layers_draw:
        y_mid = (z_start + dz / 2) * scale
        ax.annotate(
            "", xy=(-width_um / 2 - 100, z_start * scale),
            xytext=(-width_um / 2 - 100, (z_start + dz) * scale),
            arrowprops=dict(arrowstyle="<->", lw=0.5, color="#333"),
        )
        ax.text(-width_um / 2 - 150, y_mid,
                f"{dz*scale:.1f} µm" if dz * scale >= 1 else f"{dz*1e9:.0f} nm",
                va="center", ha="right", fontsize=5.5, color="#333")

    ax.set_xlim(-width_um / 2 - 400, width_um / 2 + 800)
    ax.set_ylim(-0.5, total_t * scale + 1.5)
    ax.invert_yaxis()
    ax.set_xlabel("Lateral position (µm)")
    ax.set_ylabel("Thickness (µm)")
    ax.set_title("Thin-film MEA cross-section", fontsize=8.5, fontweight="bold")
    ax.set_aspect("auto")
    fig.tight_layout()
    return fig


def plot_device_survivability_dashboard(
    result: DeviceSurvivability,
) -> plt.Figure:
    """Four-panel survivability summary: trace, electrode, insulation, verdict."""
    _apply_style()
    fig = plt.figure(figsize=(7.16, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)

    colors_pass = "#4CAF50"
    colors_fail = "#F44336"
    colors_warn = "#FF9800"

    # (a) Trace analysis bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    tc = result.trace_center
    tr = result.trace_return
    labels = ["Center\n(full I)", "Return\n(I/4)"]
    resistances = [tc.resistance, tr.resistance]
    dTs = [tc.temperature_rise * 1e3, tr.temperature_rise * 1e3]  # mK

    x = np.arange(2)
    bars_r = ax1.bar(x - 0.18, resistances, 0.32, color=_OI[4],
                     edgecolor="k", linewidth=0.4, label="R (Ω)")
    ax1_twin = ax1.twinx()
    bars_t = ax1_twin.bar(x + 0.18, dTs, 0.32, color=_OI[1],
                          edgecolor="k", linewidth=0.4, label="ΔT (mK)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6)
    ax1.set_ylabel("Trace resistance (Ω)", fontsize=7)
    ax1_twin.set_ylabel("Joule ΔT (mK)", fontsize=7)
    for bar, val in zip(bars_r, resistances):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.1f}", ha="center", va="bottom", fontsize=5.5)
    for bar, val in zip(bars_t, dTs):
        ax1_twin.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f"{val:.3f}", ha="center", va="bottom", fontsize=5.5)
    ax1.set_title("(a) Trace analysis", fontsize=8, fontweight="bold")
    lines1 = [bars_r[0], bars_t[0]]
    ax1.legend(lines1, ["R (Ω)", "ΔT (mK)"], fontsize=5.5, loc="upper left",
               frameon=False)

    # (b) Electrode current density and charge density
    ax2 = fig.add_subplot(gs[0, 1])
    ec = result.electrode_center
    er = result.electrode_return
    labels_e = ["Center\n(cathode)", "Return\n(anode)"]
    J_vals = [ec.geometric_J_mA_cm2, er.geometric_J_mA_cm2]
    Q_vals = [ec.charge_density_mC_cm2, er.charge_density_mC_cm2]

    bars_j = ax2.bar(x - 0.18, J_vals, 0.32, color=_OI[2],
                     edgecolor="k", linewidth=0.4, label="J (mA/cm²)")
    ax2_twin = ax2.twinx()
    bars_q = ax2_twin.bar(x + 0.18, Q_vals, 0.32, color=_OI[3],
                          edgecolor="k", linewidth=0.4, label="Q/A (mC/cm²)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_e, fontsize=6)
    ax2.set_ylabel("J (mA/cm²)", fontsize=7)
    ax2_twin.set_ylabel("Q/A (mC/cm²)", fontsize=7)
    for bar, val in zip(bars_j, J_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.1f}", ha="center", va="bottom", fontsize=5.5)
    for bar, val in zip(bars_q, Q_vals):
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f"{val:.1f}", ha="center", va="bottom", fontsize=5.5)
    ax2.set_title("(b) Electrode site", fontsize=8, fontweight="bold")
    lines2 = [bars_j[0], bars_q[0]]
    ax2.legend(lines2, ["J (mA/cm²)", "Q/A (mC/cm²)"], fontsize=5.5,
               loc="upper left", frameon=False)

    # (c) Current sweep — trace ΔT and electrode V_pol vs current
    ax3 = fig.add_subplot(gs[1, 0])
    sweep = device_sweep_current(duration=result.duration)
    ax3.plot(sweep["currents_mA"], sweep["trace_dT_center"] * 1e3,
             color=_OI[4], linewidth=1.2, label="Trace ΔT")
    ax3.set_xlabel("Stimulation current (mA)")
    ax3.set_ylabel("Trace ΔT (mK)", color=_OI[4])
    ax3.tick_params(axis="y", labelcolor=_OI[4])
    ax3_twin = ax3.twinx()
    ax3_twin.plot(sweep["currents_mA"], sweep["elec_V_pol_center"],
                  color=_OI[3], linewidth=1.2, linestyle="--",
                  label="V$_{pol}$")
    ax3_twin.set_ylabel("Electrode V$_{pol}$ (V)", color=_OI[3])
    ax3_twin.tick_params(axis="y", labelcolor=_OI[3])
    ax3_twin.axhline(1.4, color="#999", linewidth=0.6, linestyle=":",
                     zorder=1)
    ax3_twin.text(0.15, 1.42, "Water window", fontsize=5.5, color="#666")
    ax3.axvline(result.current * 1e3, color="k", linewidth=0.6,
                linestyle=":", alpha=0.7)
    ax3.text(result.current * 1e3 + 0.03, ax3.get_ylim()[1] * 0.9,
             f"{result.current*1e3:.1f} mA", fontsize=5.5, color="k")
    ax3.set_title("(c) Current sweep", fontsize=8, fontweight="bold")

    # (d) Overall verdict table
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    checks = [
        ("Trace electromigration", tc.electromigration_safe),
        ("Trace Joule heating < 1 K", tc.temperature_rise < 1.0),
        ("Electrode within water window", ec.within_water_window),
        ("Insulation integrity", result.insulation.safe),
    ]
    y_start = 0.88
    for i, (check_name, passed) in enumerate(checks):
        y = y_start - i * 0.18
        marker = "PASS" if passed else "FAIL"
        color = colors_pass if passed else colors_fail
        ax4.text(0.05, y, marker, fontsize=9, fontweight="bold",
                 color=color, transform=ax4.transAxes, va="center")
        ax4.text(0.22, y, check_name, fontsize=7,
                 transform=ax4.transAxes, va="center")

    overall_color = colors_pass if result.overall_safe else colors_fail
    overall_text = "DEVICE SURVIVES" if result.overall_safe else "DEVICE AT RISK"
    ax4.text(0.5, 0.08, overall_text, fontsize=10, fontweight="bold",
             color=overall_color, transform=ax4.transAxes,
             ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.4", facecolor=overall_color,
                       alpha=0.15, edgecolor=overall_color, linewidth=1.0))
    ax4.set_title("(d) Safety verdict", fontsize=8, fontweight="bold")

    fig.suptitle(
        f"Device survivability: {result.current*1e3:.1f} mA DC, "
        f"{result.duration:.0f} s — "
        f"{'SU-8' if 'SU-8' in result.stack.substrate.name else 'PI'}"
        f"/Cr-Au-Pt {result.stack.total_metal_thickness*1e9:.0f} nm/"
        f"{'SU-8' if 'SU-8' in result.stack.insulation.name else 'PI'} "
        f"{result.stack.insulation.thickness*1e6:.0f} µm",
        fontsize=8.5, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_device_trace_sweep(
    stack: DeviceStack | None = None,
    current: float = 0.8e-3,
    duration: float = 480.0,
) -> plt.Figure:
    """Trace width sweep: R, J, ΔT vs trace width."""
    _apply_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.5))

    sweep = device_sweep_trace_width(current=current, duration=duration,
                                     stack=stack)
    w = sweep["widths_um"]

    ax1.plot(w, sweep["trace_R"], color=_OI[0], linewidth=1.2)
    ax1.set_xlabel("Trace width (µm)")
    ax1.set_ylabel("Trace resistance (Ω)")
    ax1.set_title("(a) Resistance", fontsize=8, fontweight="bold")

    ax2.semilogy(w, sweep["trace_J"], color=_OI[4], linewidth=1.2)
    ax2.set_xlabel("Trace width (µm)")
    ax2.set_ylabel("Current density (A/m²)")
    ax2.set_title("(b) Current density", fontsize=8, fontweight="bold")

    ax3.plot(w, sweep["trace_dT"] * 1e3, color=_OI[3], linewidth=1.2)
    ax3.set_xlabel("Trace width (µm)")
    ax3.set_ylabel("Joule ΔT (mK)")
    ax3.set_title("(c) Temperature rise", fontsize=8, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_smooth_vs_nano_pt(
    current: float = 0.8e-3,
    duration: float = 480.0,
) -> plt.Figure:
    """Compare smooth Pt vs nano-Pt: J, Q/A, V_pol."""
    _apply_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.5))

    smooth, nano = compare_smooth_vs_nano_pt(current, duration)

    # (a) Effective current density
    labels = ["Smooth Pt\n(RF=1)", f"Nano-Pt\n(RF={nano.array.electrode.nano_pt_roughness:.0f})"]
    J_vals = [smooth.electrode_center.electrochemical_current_density,
              nano.electrode_center.electrochemical_current_density]
    colors = [_OI[3], _OI[4]]
    ax1.bar([0, 1], J_vals, 0.5, color=colors, edgecolor="k", linewidth=0.4)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(labels, fontsize=6)
    ax1.set_ylabel("Effective J (A/m²)")
    ax1.set_title("(a) Current density", fontsize=8, fontweight="bold")
    for i, v in enumerate(J_vals):
        ax1.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6)

    # (b) Charge density vs CIC
    Q_smooth = smooth.electrode_center.charge_density_electrochemical * 0.1
    Q_nano = nano.electrode_center.charge_density_electrochemical * 0.1
    CIC_smooth = PT_LIMITS.Qinj_max * 0.1
    CIC_nano = NANO_PT_LIMITS.Qinj_max * 0.1

    x2 = np.arange(2)
    ax2.bar(x2 - 0.18, [Q_smooth, Q_nano], 0.32,
            color=colors, edgecolor="k", linewidth=0.4, label="Q/A delivered")
    ax2.bar(x2 + 0.18, [CIC_smooth, CIC_nano], 0.32,
            color=["#FFCCBC", "#C8E6C9"], edgecolor="k", linewidth=0.4,
            label="CIC limit")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=6)
    ax2.set_ylabel("Q/A (mC/cm²)")
    ax2.legend(fontsize=5.5, frameon=False)
    ax2.set_title("(b) Charge density vs CIC", fontsize=8, fontweight="bold")

    # (c) Polarization voltage
    V_vals = [smooth.electrode_center.polarization_voltage_est,
              nano.electrode_center.polarization_voltage_est]
    ax3.bar([0, 1], V_vals, 0.5, color=colors, edgecolor="k", linewidth=0.4)
    ax3.axhline(1.4, color="#999", linewidth=0.8, linestyle=":")
    ax3.text(1.5, 1.42, "Water window", fontsize=5.5, color="#666")
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(labels, fontsize=6)
    ax3.set_ylabel("V$_{pol}$ (V)")
    ax3.set_title("(c) Polarization voltage", fontsize=8, fontweight="bold")
    for i, v in enumerate(V_vals):
        ax3.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6)

    fig.tight_layout()
    return fig
