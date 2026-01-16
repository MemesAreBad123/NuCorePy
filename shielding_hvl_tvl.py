#!/usr/bin/env python3

"""
Shielding HVL/TVL Calculator + Optimizer

Models narrow beam photon attenuation using:
    I / I0 = exp(-mu * x)

Where:
- mu is the linear attenuation coefficient [1/cm]
- x is thickness [cm]

Supports:
- HVL and TVL computation
- required thickness for a target transmission (I/I0)
- parameter sweep table (CSV)
- optional 2 layer shielding (simple narrow beam model)
- optional plot

Notes:
- This is like very simplified
- For real design work incorporate buildup factors, spectrum, source geometry

Usage examples:
1) Single material from linear mu:
   python shielding_hvl_tvl.py --mu 0.12 --thickness-max 50 --plot

2) From mass attenuation coefficient:
   python shielding_hvl_tvl.py --mu-rho 0.07 --rho 11.34 --thickness-max 20 --csv out.csv

3) Compute required thickness for 1% transmission:
   python shielding_hvl_tvl.py --mu 0.12 --target-transmission 0.01

4) Two-layer stack (each with either mu or mu-rho+rho):
   python shielding_hvl_tvl.py \
     --layer "Lead,mu_rho=0.07,rho=11.34,thickness=2.0" \
     --layer "Concrete,mu=0.08,thickness=10.0" \
     --target-transmission 0.05
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    import matplotlib.pyplot as plt
except Exception:  # optional; script can still run without plotting
    plt = None


LN2 = math.log(2.0)
LN10 = math.log(10.0)


@dataclass(frozen=True)
class Layer:
    name: str
    mu: float          # linear attenuation coefficient [1/cm]
    thickness_cm: float

    @property
    def areal_density(self) -> float:
        # Areal density is not computed because density may be unknown in mu-form.

        return float("nan")


def _parse_layer(s: str) -> Layer:
    """
    Parse a layer definition string,:
      "Lead,mu=0.58,thickness=2.0"
      "Lead,mu_rho=0.07,rho=11.34,thickness=2.0"

    Returns a Layer with mu in 1/cm and thickness in cm.
    """
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --layer definition.")

    name = parts[0]
    kv = {}
    for p in parts[1:]:
        if "=" not in p:
            # Fix: this needs to be an f-string so {p} shows the token
            raise ValueError(f"Bad token '{p}' in --layer. Use key=value.")
        k, v = p.split("=", 1)
        kv[k.strip().lower()] = v.strip()

    if "thickness" not in kv:
        raise ValueError(f"--layer '{name}' missing thickness=... (cm).")

    thickness_cm = float(kv["thickness"])
    if thickness_cm < 0:
        raise ValueError("Layer thickness must be >= 0 cm.")

    # Either mu OR mu_rho + rho
    if "mu" in kv:
        mu = float(kv["mu"])
    elif "mu_rho" in kv and "rho" in kv:
        mu_rho = float(kv["mu_rho"])   # [cm^2/g]
        rho = float(kv["rho"])         # [g/cm^3]
        mu = mu_rho * rho              # [1/cm]
    else:
        raise ValueError(
            f"--layer '{name}' must include either mu=... or mu_rho=... and rho=..."
        )

    if mu <= 0:
        raise ValueError("mu must be > 0 (1/cm).")

    return Layer(name=name, mu=mu, thickness_cm=thickness_cm)


def transmission_single(mu: float, x_cm: float) -> float:
    """Return I/I0 for a single material."""
    if x_cm < 0:
        raise ValueError("Thickness must be >= 0 cm.")
    return math.exp(-mu * x_cm)


def transmission_layers(layers: List[Layer]) -> float:
    """Return I/I0 for stacked layers under narrow beam exponential attenuation."""
    tot = 0.0
    for layer in layers:
        tot += layer.mu * layer.thickness_cm
    return math.exp(-tot)


def hvl(mu: float) -> float:
    """Half Value Layer thickness [cm]."""
    return LN2 / mu


def tvl(mu: float) -> float:
    """Tenth Value Layer thickness [cm]."""
    return LN10 / mu


def required_thickness_for_transmission(mu: float, target_t: float) -> float:
    """
    Solve exp(-mu*x) = target_t for x:
      x = -ln(target_t) / mu
    """
    if not (0.0 < target_t < 1.0):
        raise ValueError("target transmission must be between 0 and 1 (exclusive).")
    return -math.log(target_t) / mu


def required_scale_factor_for_layers(layers: List[Layer], target_t: float) -> float:
    """
    If you keep layer thicknesses fixed and scale all thicknesses by factor k:
        T = exp(-sum(mu_i * (k * x_i))) = exp(-k * sum(mu_i*x_i))
    Solve for k:
        k = -ln(T) / sum(mu_i*x_i)
    """
    if not (0.0 < target_t < 1.0):
        raise ValueError("target transmission must be between 0 and 1 (exclusive).")

    a = sum(layer.mu * layer.thickness_cm for layer in layers)
    if a <= 0:
        raise ValueError("Total attenuation coefficient sum must be > 0.")

    return -math.log(target_t) / a


def sweep_table(mu: float, x_max: float, step: float) -> List[Tuple[float, float]]:
    """Generate [(thickness_cm, transmission)] from 0..x_max inclusive."""
    if x_max <= 0:
        raise ValueError("--thickness-max must be > 0.")
    if step <= 0:
        raise ValueError("--step must be > 0.")
    n = int(math.floor(x_max / step))
    rows: List[Tuple[float, float]] = []
    for i in range(n + 1):
        x = i * step
        rows.append((x, transmission_single(mu, x)))
    if rows[-1][0] < x_max:
        rows.append((x_max, transmission_single(mu, x_max)))
    return rows


def write_csv(path: str, rows: List[Tuple[float, float]]) -> None:
    """Write sweep rows to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["thickness_cm", "transmission_I_over_I0"])
        for x, t in rows:
            w.writerow([f"{x:.6g}", f"{t:.6g}"])


def print_summary_single(mu: float, target_t: Optional[float]) -> None:
    print("\n=== Single-Material Summary (narrow-beam) ===")
    print(f"mu (linear)              : {mu:.6g} 1/cm")
    print(f"HVL                      : {hvl(mu):.6g} cm")
    print(f"TVL                      : {tvl(mu):.6g} cm")
    if target_t is not None:
        req = required_thickness_for_transmission(mu, target_t)
        print(f"Required thickness for T : {req:.6g} cm  (T={target_t:g})")


def print_summary_layers(layers: List[Layer], target_t: Optional[float]) -> None:
    print("\n=== Layered Shield Summary (narrow-beam) ===")
    for i, layer in enumerate(layers, start=1):
        print(f"Layer {i}: {layer.name}")
        print(f"  mu        : {layer.mu:.6g} 1/cm")
        print(f"  thickness : {layer.thickness_cm:.6g} cm")

    t_now = transmission_layers(layers)
    print(f"\nCurrent stacked transmission (I/I0): {t_now:.6g}")

    if target_t is not None:
        k = required_scale_factor_for_layers(layers, target_t)
        print(f"Scale factor to reach target T={target_t:g}: k = {k:.6g}")
        print("Scaled thicknesses (cm):")
        for layer in layers:
            print(f"  {layer.name}: {(k * layer.thickness_cm):.6g} cm")


def maybe_plot(rows: List[Tuple[float, float]], title: str) -> None:
    if plt is None:
        raise RuntimeError(
            "matplotlib is not available in this environment. Run without --plot or install matplotlib."
        )
    xs = [r[0] for r in rows]
    ts = [r[1] for r in rows]
    plt.figure()
    plt.plot(xs, ts)
    plt.xlabel("Thickness (cm)")
    plt.ylabel("Transmission (I/I0)")
    plt.yscale("log")
    plt.title(title)
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.show()


# ---------------- CLI (no main) ----------------

p = argparse.ArgumentParser(
    description="Shielding HVL/TVL Calculator + Optimizer (narrow-beam exponential attenuation)."
)

# Single-material inputs
p.add_argument("--mu", type=float, default=None, help="Linear attenuation coefficient mu [1/cm].")
p.add_argument("--mu-rho", type=float, default=None, help="Mass attenuation coefficient (mu/rho) [cm^2/g].")
p.add_argument("--rho", type=float, default=None, help="Density rho [g/cm^3], used with --mu-rho.")
p.add_argument("--material", type=str, default="Material", help="Material name label for outputs.")

# Layered shielding input
p.add_argument(
    "--layer",
    action="append",
    default=[],
    help=("Add a shielding layer. Repeat for multiple layers. Format:\n"
          "  'Name,mu=0.12,thickness=5'\n"
          "  'Name,mu_rho=0.07,rho=11.34,thickness=2'"),
)

# Tasks / outputs
p.add_argument(
    "--target-transmission",
    type=float,
    default=None,
    help="Target transmission T (I/I0), 0<T<1; compute required thickness / scaling."
)
p.add_argument(
    "--thickness-max",
    type=float,
    default=50.0,
    help="Max thickness [cm] for sweep table (single-material mode). Default 50."
)
p.add_argument(
    "--step",
    type=float,
    default=1.0,
    help="Step size [cm] for sweep table (single-material mode). Default 1."
)
p.add_argument("--csv", type=str, default=None, help="Write sweep table CSV to this path (single-material mode).")
p.add_argument("--plot", action="store_true", help="Plot transmission vs thickness (single-material mode).")

args = p.parse_args()

# Layered mode
if args.layer:
    layers = [_parse_layer(s) for s in args.layer]
    print_summary_layers(layers, args.target_transmission)
else:
    # Single material mode
    if args.mu is not None:
        mu_val = float(args.mu)
    elif args.mu_rho is not None and args.rho is not None:
        mu_val = float(args.mu_rho) * float(args.rho)
    else:
        raise SystemExit(
            "Error: Provide either --mu OR (--mu-rho and --rho), or use one or more --layer definitions."
        )

    if mu_val <= 0:
        raise SystemExit("Error: mu must be > 0 (1/cm).")

    print_summary_single(mu_val, args.target_transmission)

    rows_out = sweep_table(mu_val, args.thickness_max, args.step)

    if args.csv:
        write_csv(args.csv, rows_out)
        print(f"\nWrote sweep table to: {args.csv}")

    if args.plot:
        maybe_plot(rows_out, title=f"Transmission vs Thickness ({args.material})")
