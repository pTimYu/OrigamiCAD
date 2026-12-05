"""Length units shared by the DXF, sheet-layout, STEP, and SAT exporters."""

from __future__ import annotations

from ezdxf import units as dxf_units


# Canonical abbreviation -> (millimetres per unit, DXF $INSUNITS code).
_UNITS = {
    "mm": (1.0, dxf_units.MM),
    "cm": (10.0, dxf_units.CM),
    "m": (1000.0, dxf_units.M),
    "km": (1_000_000.0, dxf_units.KM),
    "in": (25.4, dxf_units.IN),
    "ft": (304.8, dxf_units.FT),
    "yd": (914.4, dxf_units.YD),
    "mi": (1_609_344.0, dxf_units.MI),
}
_NAMES = {
    "mm": ("millimeter", "millimeters", "millimetre", "millimetres"),
    "cm": ("centimeter", "centimeters", "centimetre", "centimetres"),
    "m": ("meter", "meters", "metre", "metres"),
    "km": ("kilometer", "kilometers", "kilometre", "kilometres"),
    "in": ("inch", "inches"),
    "ft": ("foot", "feet"),
    "yd": ("yard", "yards"),
    "mi": ("mile", "miles"),
}
_ALIASES = {
    alias: unit
    for unit, names in _NAMES.items()
    for alias in (unit, *names)
}


def length_unit(unit) -> str:
    """Return the canonical abbreviation of a supported length unit.

    Abbreviations, singular and plural names, and British spellings are
    accepted without regard to case or surrounding whitespace.
    """
    try:
        return _ALIASES[str(unit).strip().lower()]
    except KeyError:
        raise ValueError(
            f"Unsupported length unit {unit!r}. Use one of "
            f"{', '.join(_UNITS)} or its full name."
        ) from None


def mm_per_unit(unit) -> float:
    """Return the number of millimetres in one ``unit``."""
    return _UNITS[length_unit(unit)][0]


def dxf_unit_code(unit) -> int:
    """Return the DXF ``$INSUNITS`` code for ``unit``."""
    return _UNITS[length_unit(unit)][1]
