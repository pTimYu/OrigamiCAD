"""Supported length units.

This module has no dependencies, so the drawing classes can check a unit
without loading the exporters.
"""

from __future__ import annotations


# Canonical abbreviation -> millimetres per unit.
MM_PER_UNIT = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "km": 1_000_000.0,
    "in": 25.4,
    "ft": 304.8,
    "yd": 914.4,
    "mi": 1_609_344.0,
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
            f"{', '.join(MM_PER_UNIT)} or its full name."
        ) from None


def mm_per_unit(unit) -> float:
    """Return the number of millimetres in one ``unit``."""
    return MM_PER_UNIT[length_unit(unit)]
