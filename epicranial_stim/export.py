"""Report and layout exporter.

Generates publication-ready summary tables and optional DXF/GDS mask files
from solver results.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .geometry import ArrayLayout, contact_positions
from .solver import FieldResult, ThermalResult, SafetyVerdict


# ---------------------------------------------------------------------------
# Text / table export
# ---------------------------------------------------------------------------

def safety_summary_table(
    layouts: Sequence[ArrayLayout],
    verdicts: Sequence[SafetyVerdict],
    thermals: Sequence[ThermalResult],
) -> str:
    """LaTeX-ready safety summary table.

    Returns a string suitable for pasting into a paper's table environment.
    """
    lines = [
        r"\begin{tabular}{l r r r r r r}",
        r"\hline",
        (r"Layout & $Q_\mathrm{max}$ & $Q_\mathrm{lim}$ & "
         r"$J_\mathrm{max}$ & $J_\mathrm{lim}$ & "
         r"$\Delta T_\mathrm{max}$ & Pass \\"),
        (r" & [C/m$^2$] & [C/m$^2$] & "
         r"[A/m$^2$] & [A/m$^2$] & [K] & \\"),
        r"\hline",
    ]
    for lay, v, th in zip(layouts, verdicts, thermals):
        status = "Yes" if v.all_pass else "No"
        lines.append(
            f"{lay.name} & {v.charge_density_max:.4f} & {v.charge_density_limit:.4f} & "
            f"{v.current_density_max:.2f} & {v.current_density_limit:.2f} & "
            f"{v.dT_max:.4f} & {status} \\\\"
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def safety_summary_csv(
    layouts: Sequence[ArrayLayout],
    verdicts: Sequence[SafetyVerdict],
    thermals: Sequence[ThermalResult],
) -> str:
    """CSV safety summary."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "layout", "charge_density_max_C_m2", "charge_density_limit_C_m2",
        "current_density_max_A_m2", "current_density_limit_A_m2",
        "dT_max_K", "dT_limit_K", "all_pass",
    ])
    for lay, v, th in zip(layouts, verdicts, thermals):
        writer.writerow([
            lay.name, f"{v.charge_density_max:.6f}", f"{v.charge_density_limit:.6f}",
            f"{v.current_density_max:.4f}", f"{v.current_density_limit:.4f}",
            f"{v.dT_max:.6f}", f"{v.dT_limit:.6f}", v.all_pass,
        ])
    return buf.getvalue()


def safety_summary_json(
    layouts: Sequence[ArrayLayout],
    verdicts: Sequence[SafetyVerdict],
    thermals: Sequence[ThermalResult],
) -> str:
    """JSON safety summary."""
    records = []
    for lay, v, th in zip(layouts, verdicts, thermals):
        records.append({
            "layout": lay.name,
            "n_contacts": lay.n_contacts,
            "total_current_A": lay.total_current,
            "duration_s": lay.duration,
            "charge_density_max_C_m2": v.charge_density_max,
            "charge_density_limit_C_m2": v.charge_density_limit,
            "current_density_max_A_m2": v.current_density_max,
            "current_density_limit_A_m2": v.current_density_limit,
            "dT_max_K": v.dT_max,
            "dT_limit_K": v.dT_limit,
            "all_pass": v.all_pass,
        })
    return json.dumps(records, indent=2)


# ---------------------------------------------------------------------------
# DXF mask export (optional dependency: ezdxf)
# ---------------------------------------------------------------------------

def export_dxf(
    layout: ArrayLayout,
    filepath: str | Path,
    unit_scale: float = 1e6,
) -> Path:
    """Export contact outlines to DXF for lithography mask review.

    Parameters
    ----------
    layout : ArrayLayout
    filepath : str or Path
        Output .dxf file path.
    unit_scale : float
        Scale factor from meters to file units (default 1e6 → µm).

    Returns
    -------
    Path to the written file.
    """
    try:
        import ezdxf
    except ImportError:
        raise ImportError(
            "DXF export requires ezdxf.  Install with: pip install ezdxf"
        )

    filepath = Path(filepath)
    doc = ezdxf.new(dxfversion="R2010")
    msp = doc.modelspace()

    for contact in layout.contacts:
        cx = contact.x * unit_scale
        cy = contact.y * unit_scale
        r = contact.radius * unit_scale
        msp.add_circle((cx, cy), radius=r)

    doc.saveas(str(filepath))
    return filepath


# ---------------------------------------------------------------------------
# GDS mask export (optional dependency: gdstk)
# ---------------------------------------------------------------------------

def export_gds(
    layout: ArrayLayout,
    filepath: str | Path,
    unit_scale: float = 1e6,
    layer: int = 0,
    datatype: int = 0,
    circle_points: int = 128,
) -> Path:
    """Export contact outlines to GDSII for direct mask fabrication.

    Parameters
    ----------
    layout : ArrayLayout
    filepath : str or Path
        Output .gds file path.
    unit_scale : float
        Scale factor from meters to file units (default 1e6 → µm).
    layer, datatype : int
        GDS layer and datatype for the contact polygons.
    circle_points : int
        Number of polygon vertices per circle.

    Returns
    -------
    Path to the written file.
    """
    try:
        import gdstk
    except ImportError:
        raise ImportError(
            "GDS export requires gdstk.  Install with: pip install gdstk"
        )

    filepath = Path(filepath)
    lib = gdstk.Library()
    cell = lib.new_cell("CONTACTS")

    for contact in layout.contacts:
        cx = contact.x * unit_scale
        cy = contact.y * unit_scale
        r = contact.radius * unit_scale
        circle = gdstk.ellipse(
            (cx, cy), r,
            layer=layer, datatype=datatype,
            tolerance=2 * np.pi * r / circle_points,
        )
        cell.add(circle)

    lib.write_gds(str(filepath))
    return filepath


# ---------------------------------------------------------------------------
# Convenience: full report
# ---------------------------------------------------------------------------

def write_report(
    output_dir: str | Path,
    layouts: Sequence[ArrayLayout],
    verdicts: Sequence[SafetyVerdict],
    thermals: Sequence[ThermalResult],
    formats: Sequence[str] = ("csv", "json", "latex"),
) -> list[Path]:
    """Write all summary files to output_dir.

    Returns list of written file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    if "csv" in formats:
        p = output_dir / "safety_summary.csv"
        p.write_text(safety_summary_csv(layouts, verdicts, thermals))
        written.append(p)

    if "json" in formats:
        p = output_dir / "safety_summary.json"
        p.write_text(safety_summary_json(layouts, verdicts, thermals))
        written.append(p)

    if "latex" in formats:
        p = output_dir / "safety_summary.tex"
        p.write_text(safety_summary_table(layouts, verdicts, thermals))
        written.append(p)

    return written
