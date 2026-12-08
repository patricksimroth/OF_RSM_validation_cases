#!/usr/bin/env python3
"""Report figures of the upwind error on a non-aligned core (Section 4.5): SSG/LRR, gmshHex,
h+ = 548, one line per core size.

    .venv/bin/python3 turbulentFlatPlate/studies/core_refinement/upwind_example.py

bilder/sensitivity_upwind_cf_along_plate.pdf  C_f error along the plate, base schemes (a) and
                                              upwind (b)
bilder/sensitivity_upwind_profiles.pdf        velocity (a) and Reynolds shear stress (b) at
                                              x = 1.6 m with upwind, blockMesh dashed

Reads only archived data of SSGLRR and SSGLRR_upwind (analyze.py, sampleUyPlus).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import profile_validation as pv  # noqa: E402

pp, plt = an.pp, an.plt
RESULTS = an.ROOT / "results" / "turbulentFlatPlate"
BILDER = an.ROOT / "documentation" / "report_latex" / "bilder"
STUDIES = ("SSGLRR", "SSGLRR_upwind")
APPROACH, N_PRISMS, STATION = "gmshHex", 40, 1.6
Y_RANGE = (4e-3, 3.0)


def load(study):
    runs = an.load_runs(RESULTS / study, select=lambda c: c["approach"] == pp.ERROR_BASELINE or (
        c["approach"] == APPROACH and c["params"]["nPrisms"] == N_PRISMS))
    base = next(r for r in runs if r["approach"] == pp.ERROR_BASELINE)
    return base, an.cell_runs(runs, APPROACH, N_PRISMS)


def panel_letters(axes, x=0.97, y=0.04, ha="right"):
    for ax, letter in zip(axes, "ab"):
        ax.text(x, y, f"({letter})", transform=ax.transAxes, ha=ha)


def save(fig, name):
    path = BILDER / f"sensitivity_{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(path)


def fig_cf(studies):
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.7), sharey=True)
    for ax, (base, runs) in zip(axes, studies):
        for r in runs:
            grid, err = an.plate_error(r, base)
            xi = grid / an.X_UNIT
            ax.plot(xi, err, **an.core_style(r, xi))
        ax.axhline(0, color=an.MUTED, linewidth=0.7)
        ax.axvline(an.x_crit_an(an.stack(N_PRISMS)) / an.X_UNIT, color=an.INK, linestyle=":",
                   linewidth=1.0)
        ax.set_xlim(*pp.plate_limits(an.SCALES))
        ax.set_xlabel(pp.X_PLATE_LABEL)
    axes[0].set_ylabel(pp.error_label("cf"))
    panel_letters(axes)
    handles = an.core_handles(runs) + [pp.line_handle(an.XCRIT, an.INK, ":")]
    fig.tight_layout(rect=pp.legend_below(fig, handles))
    save(fig, "upwind_cf_along_plate")


def fig_profiles(base, runs):
    u_inf, delta = an.SCALES["u_inf"], an.SCALES["delta_mean"]
    quantities = ((lambda p: p["Ux"] / u_inf, r"$u/U_\infty$"),
                  (lambda p: -p["R_xy"], r"$-R_{xy}$ [m$^2$/s$^2$]"))
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.9), sharey=True)
    for ax, (value, label) in zip(axes, quantities):
        for r in [base] + runs:
            profile = pv.read_run_profiles(r["case"])[STATION]
            y = profile["y"] / delta
            keep = (y >= Y_RANGE[0]) & (y <= Y_RANGE[1])
            style = pp.BASELINE_STYLE if r is base else an.core_style(r, y[keep], log=True)
            ax.plot(value(profile)[keep], y[keep], **style)
        ax.axhline(an.stack(N_PRISMS) / delta, **pp.STACK_TOP_STYLE)
        ax.set_yscale("log")
        pp.plain_log_axis(ax, subs=(1.0,))
        ax.set_ylim(*Y_RANGE)
        ax.set_xlabel(label)
    axes[0].set_ylabel(r"$y/\bar\delta$")
    panel_letters(axes)
    handles = [pp.line_handle(pp.ERROR_BASELINE, an.INK, "--"), *an.core_handles(runs),
               pp.line_handle(pp.STACK_TOP_LABEL, an.MUTED, ":")]
    fig.tight_layout(rect=pp.legend_below(fig, handles, ncol=3))
    save(fig, "upwind_profiles")


def main():
    studies = [load(s) for s in STUDIES]
    an.RE_PER_M = an.SCALES["u_inf"] / an.SCALES["nu"]
    an.CORE_ORDER[:] = an.core_sizes(studies[0][1])
    fig_cf(studies)
    fig_profiles(*studies[1])


if __name__ == "__main__":
    main()
