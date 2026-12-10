"""Structured priors for single-compartment neuron parameters (H3.0), driven by experiments/ephys_priors_v1.json."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHANNEL_NAMES = (
    "SHL1", "SHK1", "KVS1", "EGL2", "EGL36", "KQT3", "EGL19", "UNC2", "CCA1",
    "SLO1_EGL19", "SLO1_UNC2", "SLO2_EGL19", "SLO2_UNC2", "KCNL", "NCA", "IRK", "LEAK",
)
FAMILY_OF = {"SLO1_EGL19": "SLO1", "SLO1_UNC2": "SLO1", "SLO2_EGL19": "SLO2", "SLO2_UNC2": "SLO2"}
DEFAULT_RULES = Path(__file__).resolve().parents[2] / "experiments" / "ephys_priors_v1.json"
SCALARS = (
    "capacitance_pF", "potassium_reversal_mV", "calcium_reversal_mV", "sodium_reversal_mV", "leak_reversal_mV",
    "cell_volume_um3", "calcium_equilibrium_uM", "calcium_removal_ms", "free_calcium_fraction",
)


@dataclass(frozen=True)
class Prior:
    name: str
    kind: str  # "normal", "lognormal" (positive, sd in ln units), "halfnormal" (value = sd*|z|, can reach zero) or "fixed"
    center: float
    sd: float
    tier: int
    wired: bool = True  # False when the model does not yet read this parameter

    @property
    def lower(self) -> float:
        if self.kind == "halfnormal":
            return 0.0
        return self.center - 3 * self.sd if self.kind == "normal" else self.center * math.exp(-3 * self.sd)

    @property
    def upper(self) -> float:
        if self.kind == "halfnormal":
            return 3 * self.sd
        return self.center + 3 * self.sd if self.kind == "normal" else self.center * math.exp(3 * self.sd)

    def value_from_z(self, z: float) -> float:
        if self.kind == "normal":
            return self.center + z * self.sd
        if self.kind == "halfnormal":
            return self.sd * abs(z)
        return self.center * math.exp(z * self.sd)

    def log_prob(self, value: float) -> float:
        if self.kind == "fixed":
            return 0.0 if value == self.center else -math.inf
        if not self.lower <= value <= self.upper:
            return -math.inf
        if self.kind == "halfnormal":
            return -0.5 * (value / self.sd) ** 2 - math.log(self.sd * math.sqrt(math.pi / 2))
        z = ((value - self.center) / self.sd) if self.kind == "normal" else (math.log(value / self.center) / self.sd)
        jac = 0.0 if self.kind == "normal" else -math.log(value)
        return -0.5 * z * z - math.log(self.sd * math.sqrt(2 * math.pi)) + jac

    def sample(self, rng: np.random.Generator) -> float:
        if self.kind == "fixed":
            return self.center
        while True:
            z = rng.standard_normal()
            if abs(z) <= 3:
                return self.value_from_z(z)


def build_priors(center: dict, evidence: dict, rules: dict | None = None, float_absent: bool = False) -> list[Prior]:
    """Priors for one cell class.

    ``center`` holds the class values: the 9 scalars in SCALARS plus ``conductances_nS`` (a dict over CHANNEL_NAMES).
    ``evidence`` maps channel name to an evidence label (as in the bundled single-compartment presets).
    """
    rules = rules or json.loads(DEFAULT_RULES.read_text())
    out: list[Prior] = []
    for key in SCALARS:
        r = rules["scalar_rules"][key]
        c = float(r.get("center_override_mV", center[key]))
        out.append(Prior(key, r["kind"], c, float(r["sd"]), int(r["tier"])))
    cr = rules["conductance_rules"]
    for ch in CHANNEL_NAMES:
        g = float(center["conductances_nS"][ch])
        if g <= 0.0:
            if float_absent:
                out.append(Prior(f"g_{ch}", "halfnormal", 0.0, float(cr["absent_channel_float"]["scale_nS"][ch]), 4))
            else:
                out.append(Prior(f"g_{ch}", "fixed", 0.0, 0.0, 4))
            continue
        sd = cr["sd_ln_leak"] if ch == "LEAK" else (cr["sd_ln_whole_cell_fit"] if evidence.get(ch) == "whole_cell_fit" else cr["sd_ln_other_evidence"])
        out.append(Prior(f"g_{ch}", "lognormal", g, float(sd), 4))
    kr = rules["kinetic_rules"]
    for fam in kr["families"]:
        out.append(Prior(f"shift_{fam}_mV", "normal", 0.0, float(kr["midpoint_shift_sd_mV"][fam]), 3))
        out.append(Prior(f"slope_scale_{fam}", "lognormal", 1.0, float(kr["slope_scale_sd_ln"]), 1))
        out.append(Prior(f"tau_scale_{fam}", "lognormal", 1.0, float(kr["tau_scale_sd_ln"]), 2))
    return out


def kinetics_arrays(values: dict, families: tuple[str, ...]):
    """(shift_mV, slope_scale, tau_scale) arrays ordered by ``families`` (single_compartment.KINETIC_FAMILIES)."""
    return (
        np.array([values.get(f"shift_{f}_mV", 0.0) for f in families]),
        np.array([values.get(f"slope_scale_{f}", 1.0) for f in families]),
        np.array([values.get(f"tau_scale_{f}", 1.0) for f in families]),
    )


def log_prior(priors: list[Prior], values: dict) -> float:
    return sum(p.log_prob(values[p.name]) for p in priors)


def sample_prior(priors: list[Prior], rng: np.random.Generator) -> dict:
    return {p.name: p.sample(rng) for p in priors}


def center_from_preset(name: str):
    """Center dict and evidence labels of a bundled class (needs the repo environment with JAX)."""
    from r_elegans.data.physiology import load_neuron_parameters

    rec = load_neuron_parameters(name)
    p = rec.params
    c = {k: float(getattr(p, k)) for k in SCALARS}
    c["conductances_nS"] = {n: float(v) for n, v in zip(CHANNEL_NAMES, np.asarray(p.conductances_nS))}
    return c, dict(rec.evidence)


def table(priors: list[Prior]) -> str:
    rows = ["tier  name                      kind       center        sd     [lower, upper]   wired"]
    for p in sorted(priors, key=lambda q: (q.tier, q.name)):
        rows.append(f"{p.tier:>3}   {p.name:<24} {p.kind:<9} {p.center:>9.4g} {p.sd:>9.3g}  [{p.lower:.4g}, {p.upper:.4g}]   {p.wired}")
    return "\n".join(rows)
