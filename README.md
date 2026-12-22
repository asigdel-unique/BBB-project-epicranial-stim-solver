# epicranial-stim-solver

**Design and safety-limit solver for concentric (4+1) vs. bipolar epicranial neural stimulation arrays**

A fast, open-source Python tool that turns electrode layout choices into repeatable pass/fail safety bounds across three coupled limits:

1. **Spatial focality** -- How tightly current stays confined beneath the center contact compared with a standard bipolar pair.
2. **Electrochemical safety** -- Charge density per phase and average current density vs. water-electrolysis and material charge-injection limits.
3. **Thermal rise** -- Steady-state and transient Joule heating across layered skull, CSF, and cortex tissue over a 300 s protocol.

## Installation

```bash
pip install -e .
```

With optional mask-export dependencies:

```bash
pip install -e ".[all]"    # DXF + GDS export
pip install -e ".[dev]"    # pytest
```

## Quick start

### Command line

```bash
# Analyze both layouts with default parameters (1 mA, 300 s)
epicranial-solver

# Concentric only, custom geometry
epicranial-solver --layout concentric --center-radius 0.75e-3 --ring-radius 6e-3

# Full parameter sweep with plots
epicranial-solver --sweep --verbose -o results/
```

### Python API

```python
from epicranial_stim.geometry import build_concentric_4plus1, build_bipolar
from epicranial_stim.solver import solve_field, solve_thermal, check_safety

# Build a concentric 4+1 array
layout = build_concentric_4plus1(
    center_radius=0.5e-3,   # 0.5 mm
    ring_radius=5.0e-3,     # 5.0 mm
    total_current=1e-3,     # 1 mA
    duration=300.0,         # 300 s
)

# Solve electric field and temperature rise
field = solve_field(layout)
thermal = solve_thermal(field, duration=300.0)

# Check safety limits
verdict = check_safety(layout, field, thermal)
print(f"All pass: {verdict.all_pass}")
print(f"Peak charge density: {verdict.charge_density_max:.4f} C/m^2")
print(f"Peak dT: {verdict.dT_max*1e3:.2f} mK")
```

### Parameter sweep

```python
from epicranial_stim.optimize import run_sweep
from epicranial_stim.plotting import plot_design_map

sweep = run_sweep(layout_type="concentric", verbose=True)
fig = plot_design_map(sweep)
fig.savefig("design_map.png", dpi=200)
```

## Module overview

| Module | Purpose |
|---|---|
| `geometry.py` | Contact areas, current-sharing weights for bipolar and 4+1 layouts |
| `solver.py` | Layered tissue potential/current density + Pennes bioheat temperature rise |
| `optimize.py` | Parameter sweep to map feasible design zone |
| `export.py` | CSV/JSON/LaTeX tables + optional DXF/GDS mask coordinates |
| `plotting.py` | Layout, field cross-section, thermal history, and design-map plots |
| `cli.py` | One-command analysis and export |

## Tissue model

Default three-layer stack from published literature:

| Layer | Conductivity (S/m) | Thickness (mm) | Perfusion (1/s) |
|---|---|---|---|
| Skull | 0.010 | 7.0 | 0 |
| CSF | 1.650 | 2.0 | 0 |
| Cortex | 0.330 | semi-infinite | 0.009 |

## Safety thresholds

| Limit | Default value | Source |
|---|---|---|
| Charge density | 40 uC/cm^2 (0.40 C/m^2) | Shannon 1992; Cogan 2008 |
| Current density | 25 A/m^2 (cortical surface) | McCreery et al. 1990 |
| Temperature rise | 1.0 K | Datta et al. 2009 |

## Running tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Citation

If you use this tool, please cite:

```
@software{sigdel2026epicranial,
  author = {Sigdel, Ashok},
  title = {epicranial-stim-solver: Design and safety-limit solver for concentric vs. bipolar epicranial neural stimulation arrays},
  year = {2026},
  url = {https://github.com/ashoksigdel/epicranial-stim-solver}
}
```

## License

MIT
