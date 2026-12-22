"""Tests for device survivability module."""
import numpy as np
import pytest

from epicranial_stim.device import (
    DeviceStack,
    ArrayGeometry,
    ElectrodeGeometry,
    TraceGeometry,
    assess_survivability,
    analyze_trace,
    analyze_electrode,
    analyze_insulation,
    estimate_circuit_voltage,
    sweep_current,
    sweep_trace_width,
    compare_smooth_vs_nano_pt,
    NANO_PT_LIMITS,
    PT_LIMITS,
)


class TestDeviceStack:
    def test_measured_sheet_resistance(self):
        stack = DeviceStack()
        assert stack.sheet_resistance == pytest.approx(2.44)

    def test_total_metal_thickness(self):
        stack = DeviceStack()
        assert stack.total_metal_thickness == pytest.approx(120e-9)

    def test_total_device_thickness(self):
        stack = DeviceStack()
        expected = 4e-6 + 120e-9 + 5e-6
        assert stack.total_device_thickness == pytest.approx(expected)


class TestElectrodeGeometry:
    def test_preprint_diameter(self):
        e = ElectrodeGeometry()
        assert e.diameter == pytest.approx(650e-6)

    def test_geometric_area(self):
        e = ElectrodeGeometry()
        expected = np.pi * (325e-6) ** 2
        assert e.geometric_area == pytest.approx(expected)

    def test_electrochemical_area(self):
        e = ElectrodeGeometry()
        assert e.electrochemical_area == pytest.approx(
            e.geometric_area * 4.0
        )


class TestSurvivability:
    def test_ebbb_protocol_survives(self):
        result = assess_survivability(current=0.8e-3, duration=480.0)
        assert result.overall_safe is True

    def test_solver_default_survives(self):
        result = assess_survivability(current=1.0e-3, duration=300.0)
        assert result.overall_safe is True

    def test_trace_resistance_positive(self):
        result = assess_survivability()
        assert result.trace_center.resistance > 0
        assert result.trace_return.resistance > 0

    def test_center_carries_more_current(self):
        result = assess_survivability()
        assert (result.trace_center.current_density
                > result.trace_return.current_density)

    def test_electrode_voltage_within_window(self):
        result = assess_survivability()
        assert result.electrode_center.within_water_window

    def test_insulation_safe(self):
        result = assess_survivability()
        assert result.insulation.safe is True
        assert result.insulation.breakdown_margin > 1.0

    def test_electromigration_safe(self):
        result = assess_survivability()
        assert result.trace_center.electromigration_safe is True


class TestSweeps:
    def test_current_sweep_shape(self):
        result = sweep_current(
            currents=np.linspace(0.1e-3, 1.0e-3, 5)
        )
        assert len(result["currents_mA"]) == 5
        assert len(result["trace_dT_center"]) == 5

    def test_trace_width_sweep_monotonic(self):
        result = sweep_trace_width(
            widths=np.linspace(50e-6, 300e-6, 5)
        )
        assert np.all(np.diff(result["trace_R"]) < 0)

    def test_smooth_vs_nano_comparison(self):
        smooth, nano = compare_smooth_vs_nano_pt()
        assert (smooth.electrode_center.electrochemical_current_density
                > nano.electrode_center.electrochemical_current_density)
