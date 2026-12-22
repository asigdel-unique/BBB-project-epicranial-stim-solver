#https://doi.org/10.5281/zenodo.25542099

# epicranial-stim-solver

**Design and safety-limit solver for concentric (4+1) vs. bipolar epicranial neural stimulation arrays**

Open-source Python tool for designing epicranial DC stimulation electrodes with repeatable pass/fail safety bounds across three coupled limits:

1. **Spatial focality** -- Layered-tissue field solver (Hankel transform + transfer-matrix Green's function) comparing concentric 4+1 vs. bipolar current confinement.
2. **Electrochemical safety** -- Charge density and current density at the cortex surface vs. DC protocol limits.
3. **Thermal rise** -- Pennes bioheat equation (1-D in depth) with Joule heating across skull, CSF, and cortex.

Additionally includes **thin-film device survivability modeling** for SU-8/Cr-Au-Pt/SU-8 electrode stacks, with trace Joule heating, electrode polarization, insulation breakdown margin, and electromigration checks.

## Installation

```bash
pip install -e .
```

With optional dependencies:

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

# Device survivability analysis (eBBB protocol)
epicranial-solver --layout both --device --current 0.8e-3 --duration 480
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
print(f"Peak cortical J: {verdict.current_density_max:.2f} A/m^2")
print(f"Peak dT: {verdict.dT_max*1e3:.2f} mK")
```

### Device survivability

```python
from epicranial_stim.device import assess_survivability, format_report

# Assess thin-film stack at eBBB protocol
result = assess_survivability(current=0.8e-3, duration=480.0)
print(format_report(result))
# -> DEVICE SURVIVES: trace dT=3.1 mK, V_pol=0.25 V, insulation margin=13x
```

### Parameter sweep

```python
from epicranial_stim.optimize import run_sweep

sweep = run_sweep(layout_type="concentric", verbose=True)
```

### Full analysis (14 IEEE-style figures)

```bash
python examples/full_analysis.py
```

Generates field cross-sections, depth profiles, lateral focality, current flow, sensitivity sweeps, device cross-section, survivability dashboards, and smooth vs. nano-Pt comparison.

## Module overview

| Module | Purpose |
|---|---|
| `geometry.py` | Contact areas, current-sharing weights for bipolar and 4+1 layouts |
| `solver.py` | Depth-propagated layered Green's function, spectral field solver, Pennes bioheat |
| `optimize.py` | Parameter sweep with HWHM focality and cortical peak mapping |
| `sensitivity.py` | Skull thickness, conductivity, and current amplitude sweeps |
| `device.py` | Thin-film electrode stack survivability (SU-8/Cr-Au-Pt/SU-8) |
| `export.py` | CSV/JSON/LaTeX tables + optional DXF/GDS mask coordinates |
| `plotting.py` | 14 IEEE Transactions-style figure types |
| `cli.py` | One-command analysis, export, and device report |

## Solver details

The field solver uses a **depth-propagated layered Green's function** G(k, z) with:
- Boundary condition: -sigma_0 * dG/dz(k, 0+) = 1
- Continuity of G and sigma*dG/dz at every layer interface
- R_bot / R_top separation to prevent exp(-2kd) overflow
- Log-spaced wavenumber quadrature with spectral derivatives for Jr (J1) and Jz (dG/dz)
- Verified against the homogeneous half-space analytical solution within 2%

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
| Charge density | 10 kC/m^2 (1 C/cm^2) | DC protocol limit for noble-metal thin-film contacts |
| Current density | 500 A/m^2 (cortical peak) | HD epicranial stimulation |
| Temperature rise | 1.0 K | Datta et al. 2009 |

## Device stack (default)

Parameters from Sellen, Siwakoti, Sigdel et al., Front. Bioeng. Biotechnol. 13:1642063 (2025) and Roy, Siwakoti, ... Sigdel, ... Castagnola & Cai, bioRxiv 2026:

| Layer | Material | Thickness |
|---|---|---|
| Substrate | SU-8 | 4 um |
| Metal | Cr 15nm / Au 85nm / Pt 20nm | 120 nm |
| Insulation | SU-8 | 5 um |

- Sheet resistance: 2.44 +/- 0.39 ohm/sq (measured)
- Electrode diameter: 650 um, nano-Pt roughness factor 4x
- Center-to-cathode spacing: 2.25 mm

## eBBB electrode spacing comparison

Comparison of 1.0 mm vs 2.25 mm center-to-cathode spacing using the actual preprint geometry (650 um electrodes, 0.8 mA DC, 480 s):

```bash
python examples/ebbb_comparison.py
```

| Metric | 1.0 mm spacing | 2.25 mm spacing |
|---|---|---|
| Cortical peak |J| | 0.022 A/m^2 | 0.104 A/m^2 |
| Peak J ratio | 1x | **4.8x** |
| FWHM at cortex | 4.9 mm | 5.0 mm |

The 2.25 mm spacing delivers 4.8x more current density at the cortex with nearly identical focality. The skull attenuates the tighter (1.0 mm) array more because the return electrodes partially cancel the center electrode's field before it penetrates. This quantitatively supports the tunable BBB opening area observed in Roy, Siwakoti, ... Sigdel et al. (bioRxiv 2026).

### Sample figures

**Current density cross-section** (4+1 concentric, 1.0 mm vs 2.25 mm spacing):

![Field comparison](docs/figures/field_comparison_1mm_vs_2.25mm.png)

**Lateral focality at cortex surface:**

![Lateral focality](docs/figures/lateral_focality_comparison.png)

**Depth attenuation profiles** (log scale, peak radial location):

![Depth profiles](docs/figures/depth_profiles.png)

**Current flow direction:**

![Current flow](docs/figures/current_flow.png)

## Running tests

```bash
pip install -e ".[dev]"
pytest tests/ -v    # 40 tests
```

Tests include physics validation: homogeneous half-space accuracy, Jz interface continuity, and bipolar peak location.

## References

- Datta et al., NeuroImage 44 (2009) 1-10 (4x1 HD-tDCS ring)
- Pennes, J. Appl. Physiol. 1 (1948) 93-122 (bioheat equation)
- Cogan, Annu. Rev. Biomed. Eng. 10 (2008) 275-309 (electrode materials)
- Sellen, Siwakoti, Sigdel et al., Front. Bioeng. Biotechnol. 13:1642063 (2025)
- Roy, Siwakoti, ... Sigdel, ... Castagnola & Cai, bioRxiv (2026), doi:10.64898/2026.07.20.738792

## Citation

GitHub will show a "Cite this repository" button from the included `CITATION.cff`. For BibTeX:

```bibtex
@software{sigdel2026epicranial,
  author = {Sigdel, Ashok},
  title = {epicranial-stim-solver: Design and safety-limit solver for
           concentric vs. bipolar epicranial neural stimulation arrays},
  year = {2026},
  url = {https://github.com/asigdel-unique/BBB-project-epicranial-stim-solver}
}
```


## License

MIT
