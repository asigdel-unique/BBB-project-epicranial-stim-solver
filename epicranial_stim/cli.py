"""Command-line interface for one-command analysis and export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="epicranial-solver",
        description=(
            "Design and safety-limit solver for concentric (4+1) vs. bipolar "
            "epicranial neural stimulation arrays."
        ),
    )
    parser.add_argument(
        "--current", type=float, default=1e-3,
        help="Total injected current [A] (default: 1e-3)",
    )
    parser.add_argument(
        "--duration", type=float, default=300.0,
        help="Stimulation duration [s] (default: 300)",
    )
    parser.add_argument(
        "--center-radius", type=float, default=2.0e-3,
        help="Center contact radius [m] (default: 2e-3)",
    )
    parser.add_argument(
        "--ring-radius", type=float, default=10.0e-3,
        help="Ring radius or bipolar separation [m] (default: 10e-3)",
    )
    parser.add_argument(
        "--layout", choices=["both", "concentric", "bipolar"], default="both",
        help="Which layout(s) to analyze (default: both)",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Run parameter sweep (design map)",
    )
    parser.add_argument(
        "--sweep-cr-min", type=float, default=0.5e-3,
        help="Sweep: minimum center radius [m]",
    )
    parser.add_argument(
        "--sweep-cr-max", type=float, default=4.0e-3,
        help="Sweep: maximum center radius [m]",
    )
    parser.add_argument(
        "--sweep-cr-n", type=int, default=8,
        help="Sweep: number of center radius steps",
    )
    parser.add_argument(
        "--sweep-rr-min", type=float, default=4.0e-3,
        help="Sweep: minimum ring radius [m]",
    )
    parser.add_argument(
        "--sweep-rr-max", type=float, default=20.0e-3,
        help="Sweep: maximum ring radius [m]",
    )
    parser.add_argument(
        "--sweep-rr-n", type=int, default=9,
        help="Sweep: number of ring radius steps",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="output",
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--format", nargs="+", default=["csv", "json", "latex"],
        choices=["csv", "json", "latex"],
        help="Report formats (default: csv json latex)",
    )
    parser.add_argument(
        "--plot", action="store_true", default=True,
        help="Generate plots (default: True)",
    )
    parser.add_argument(
        "--no-plot", action="store_false", dest="plot",
        help="Skip plot generation",
    )
    parser.add_argument(
        "--dxf", action="store_true",
        help="Export DXF mask file(s)",
    )
    parser.add_argument(
        "--gds", action="store_true",
        help="Export GDS mask file(s)",
    )
    parser.add_argument(
        "--device", action="store_true",
        help="Run device survivability analysis",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args(argv)

    from .geometry import build_bipolar, build_concentric_4plus1
    from .solver import solve_field, solve_thermal, check_safety
    from .optimize import run_sweep
    from .export import write_report, export_dxf, export_gds
    from .plotting import save_all_figures, save_comparison_dashboard

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    layouts = []
    fields = []
    thermals = []
    verdicts = []

    if args.layout in ("both", "concentric"):
        layout = build_concentric_4plus1(
            center_radius=args.center_radius,
            ring_radius=args.ring_radius,
            return_contact_radius=args.center_radius,
            total_current=args.current,
            duration=args.duration,
        )
        print(f"Solving concentric 4+1 (cr={args.center_radius*1e3:.2f} mm, "
              f"rr={args.ring_radius*1e3:.1f} mm)...")
        field = solve_field(layout)
        thermal = solve_thermal(field, layout=layout, duration=args.duration)
        verdict = check_safety(layout, field, thermal)
        layouts.append(layout)
        fields.append(field)
        thermals.append(thermal)
        verdicts.append(verdict)
        _print_verdict("Concentric 4+1", verdict, thermal)

    if args.layout in ("both", "bipolar"):
        layout = build_bipolar(
            anode_radius=args.center_radius,
            cathode_radius=args.center_radius,
            separation=args.ring_radius,
            total_current=args.current,
            duration=args.duration,
        )
        print(f"\nSolving bipolar (r={args.center_radius*1e3:.2f} mm, "
              f"sep={args.ring_radius*1e3:.1f} mm)...")
        field = solve_field(layout)
        thermal = solve_thermal(field, layout=layout, duration=args.duration)
        verdict = check_safety(layout, field, thermal)
        layouts.append(layout)
        fields.append(field)
        thermals.append(thermal)
        verdicts.append(verdict)
        _print_verdict("Bipolar", verdict, thermal)

    print(f"\nWriting reports to {output_dir}/...")
    written = write_report(output_dir, layouts, verdicts, thermals, formats=args.format)
    for p in written:
        print(f"  {p}")

    if args.plot:
        print("Generating plots...")
        sweep_result = None
        if args.sweep:
            print("Running parameter sweep...")
            sweep_result = run_sweep(
                center_radii=np.linspace(args.sweep_cr_min, args.sweep_cr_max, args.sweep_cr_n),
                ring_radii=np.linspace(args.sweep_rr_min, args.sweep_rr_max, args.sweep_rr_n),
                layout_type="concentric",
                total_current=args.current,
                duration=args.duration,
                verbose=args.verbose,
            )
        for layout, field, thermal in zip(layouts, fields, thermals):
            saved = save_all_figures(output_dir, layout, field, thermal, sweep_result)
            for p in saved:
                print(f"  {p}")

    if args.plot and len(layouts) == 2:
        print("Generating comparison dashboard...")
        p = save_comparison_dashboard(
            output_dir,
            layouts[0], fields[0], thermals[0], verdicts[0],
            layouts[1], fields[1], thermals[1], verdicts[1],
            sweep_result,
        )
        print(f"  {p}")

    if args.device:
        from .device import assess_survivability, format_report
        result = assess_survivability(current=args.current, duration=args.duration)
        report = format_report(result)
        print("\n" + report)
        report_path = output_dir / "device_survivability.txt"
        report_path.write_text(report, encoding="utf-8")
        print(f"Device report saved to {report_path}")

    if args.dxf:
        for layout in layouts:
            p = output_dir / f"mask_{layout.name}.dxf"
            export_dxf(layout, p)
            print(f"  DXF: {p}")

    if args.gds:
        for layout in layouts:
            p = output_dir / f"mask_{layout.name}.gds"
            export_gds(layout, p)
            print(f"  GDS: {p}")

    print("\nDone.")


def _print_verdict(name: str, verdict, thermal) -> None:
    status = "PASS" if verdict.all_pass else "FAIL"
    print(f"\n  {name} — {status}")
    print(f"    Charge density:  {verdict.charge_density_max:.4f} / "
          f"{verdict.charge_density_limit:.4f} C/m²  "
          f"{'OK' if verdict.charge_density_ok else 'FAIL'}")
    print(f"    Current density: {verdict.current_density_max:.2f} / "
          f"{verdict.current_density_limit:.2f} A/m²  "
          f"{'OK' if verdict.current_density_ok else 'FAIL'}")
    print(f"    Thermal rise:    {verdict.dT_max*1e3:.2f} / "
          f"{verdict.dT_limit*1e3:.0f} mK  "
          f"{'OK' if verdict.thermal_ok else 'FAIL'}")
