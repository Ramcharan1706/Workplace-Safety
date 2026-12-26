"""Canonical positive/negative PPE and hazard labels, shared by detector and pipeline."""
from __future__ import annotations

import re

_COLORS = "yellow white red orange blue pink green black grey gray".split()
_HELMETS = {"helmet", "hardhat", "hard_hat", "safety_helmet", "helmets", "hardhats", "with_helmet"}
_VESTS = {"vest", "vests", "safety_vest", "safetyvest", "safety_jacket", "reflective_vest",
          "reflective_jacket", "high_visibility_vest", "high_visibility_jacket", "hi_vis", "hi_vis_vest"}
_HELMETS |= {f"{c}_{v}" for c in _COLORS for v in ("helmet", "hardhat", "hard_hat")}
_VESTS |= {f"{c}_{v}" for c in _COLORS for v in ("vest", "safety_vest", "reflective_vest")}
_MACHINERY = {"machinery", "machine", "equipment", "forklift", "truck", "excavator", "vehicle",
              "car", "bus", "bulldozer", "loader", "crane", "boom_lift", "scissor_lift",
              "cherry_picker", "man_lift", "pallet_jack", "conveyor", "drill_press", "welding_machine",
              "circular_saw"}

def canonical_label(label: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", label.lower().strip()).strip("_")
    if key in {"person", "worker", "people", "ppl"}:
        return "person"
    if key in _HELMETS:
        return "helmet"
    if key in _VESTS:
        return "vest"
    if key in {"no_helmet", "no_hardhat", "no_hard_hat", "without_helmet"}:
        return "no_helmet"
    if key in {"no_vest", "no_safety_vest", "without_vest"}:
        return "no_vest"
    if key in _MACHINERY:
        return "machinery"
    return key

SUPPORTED = {"person", "helmet", "vest", "no_helmet", "no_vest", "machinery"}
