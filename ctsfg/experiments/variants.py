"""Variant definitions for the paper's RQ4 (Table VII), RQ5/R6 representation
configurations (Table VIII) and temporal-input/branch controls (Table X)."""
from __future__ import annotations

from typing import Dict, Tuple

from ..config import VariantConfig


def _v(name: str, block: str = "max_grad", order: str = "ordered", scl: bool = True,
       fusion: str = "attention", branches: str = "both",
       dynamic_input: str = "selected_patch") -> VariantConfig:
    return VariantConfig(name=name, block=block, order=order, scl=scl,
                         fusion=fusion, branches=branches,
                         dynamic_input=dynamic_input)


VARIANTS: Dict[str, VariantConfig] = {
    # Main model / Table X N5
    "full": _v("full"),
    "N5": _v("N5"),
    # Table VII controlled ablations
    "A": _v("A", scl=False),
    "C": _v("C", order="shuffled", scl=False),
    "D": _v("D", order="shuffled"),
    "E": _v("E", block="random"),
    "F": _v("F", block="center"),
    "G": _v("G", order="repeated"),
    # Table X branch / temporal input controls
    "N1": _v("N1", branches="static"),
    "N2": _v("N2", branches="dynamic", dynamic_input="whole_roi"),
    "N3": _v("N3", branches="dynamic"),
    "N4": _v("N4", dynamic_input="whole_roi"),
    # Table VIII representation configurations
    "R1": _v("R1", scl=False, fusion="mean"),
    "R2": _v("R2", order="repeated"),
    "R3": _v("R3", order="shuffled"),
    "R4": _v("R4", scl=False),
    "R5": _v("R5", fusion="mean"),
    "R6": _v("R6"),
}

VARIANT_SETS = {
    "main": ["full"],
    "table7": ["full", "A", "C", "D", "E", "F", "G"],
    "table8": ["R1", "R2", "R3", "R4", "R5", "R6"],
    "table10": ["N1", "N2", "N3", "N4", "N5"],
    "all": ["full", "A", "C", "D", "E", "F", "G",
            "N1", "N2", "N3", "N4", "R1", "R2", "R3", "R4", "R5"],
}


def get_variant(name: str) -> VariantConfig:
    if name not in VARIANTS:
        raise KeyError(f"Unknown variant {name!r}; available: {sorted(VARIANTS)}")
    return VARIANTS[name]


def get_variant_list(spec: str) -> Tuple[str, ...]:
    if spec in VARIANT_SETS:
        return tuple(VARIANT_SETS[spec])
    return tuple(v.strip() for v in spec.split(",") if v.strip())
