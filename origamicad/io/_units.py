"""Length units shared by the DXF, sheet-layout, STEP, and SAT exporters."""

from __future__ import annotations

from ezdxf import units as dxf_units

from .._units import length_unit, mm_per_unit

__all__ = ["dxf_unit_code", "length_unit", "mm_per_unit"]

# Canonical abbreviation -> DXF $INSUNITS code.
_DXF_CODES = {
    "mm": dxf_units.MM,
    "cm": dxf_units.CM,
    "m": dxf_units.M,
    "km": dxf_units.KM,
    "in": dxf_units.IN,
    "ft": dxf_units.FT,
    "yd": dxf_units.YD,
    "mi": dxf_units.MI,
}


def dxf_unit_code(unit) -> int:
    """Return the DXF ``$INSUNITS`` code for ``unit``."""
    return _DXF_CODES[length_unit(unit)]
