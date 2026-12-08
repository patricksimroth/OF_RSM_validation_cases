#!/usr/bin/env python3
"""Report figures of the prism layer meshes, read from the polyMesh of the archived SSG/LRR runs.

bilder/sensitivity_core_types.pdf     one panel per core type around x = 1 m, h+ 548 and L_nom/delta
                                      0.09
bilder/sensitivity_stack_heights.pdf  gmshTri around x = 1 m at the same core size, one panel per
                                      stack height with the analytical delta99
bilder/sensitivity_core_sizes.pdf     gmshTri around x = 1 m, h+ 548, one panel per core size with
                                      the analytical delta99
bilder/sensitivity_hplus_regions.pdf  stack tops over the regions of the boundary layer, the
                                      figure of prism_coverage.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "turbulentFlatPlate" / "_postProcessing"))
import _bl_theory as theory  # noqa: E402
import _pp_common as pp  # noqa: E402
import prism_coverage as pcov  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

STUDY = REPO / "results" / "turbulentFlatPlate" / "SSGLRR"
BILDER = REPO / "documentation" / "report_latex" / "bilder"
OUTPUT_TYPES = BILDER / "sensitivity_core_types.pdf"
OUTPUT_STACKS = BILDER / "sensitivity_stack_heights.pdf"
OUTPUT_SIZES = BILDER / "sensitivity_core_sizes.pdf"
OUTPUT_REGIONS = BILDER / "sensitivity_hplus_regions.pdf"
U_INF, NU = 69.4, 1.769e-5 / 1.274486
X_UNIT, X_STEP = pp.x_unit({"u_inf": U_INF, "nu": NU}), 0.04
N_PRISMS, L_NOM = 40, 0.00125
X_RANGE, Y_RANGE = (1.0, 1.018), (0.0, 0.0079)
PANELS = ("snappy", "snappy45", "gmshTri", "gmshHex")
STACKS = (20, 40, 50)
STACK_Y_RANGE = (0.0, 0.0205)
SIZES = (0.005, 0.0025, 0.00125, 0.000625)
SIZE_X_RANGE = (1.0, 1.015)
DELTA_STYLE = dict(color="#d62728", linestyle="--", linewidth=1.3)
TOP_STYLE = dict(color=pp.INK, linewidth=1.6)


def binary_list(data, count_width, start=0):
    match = re.compile(rb"(\d+)\s*\(").search(data, start)
    count = int(match.group(1))
    return count, match.end(), match.end() + count * count_width


def read_points(mesh):
    data = (mesh / "points").read_bytes()
    count, begin, _ = binary_list(data, 24, data.index(b"}"))
    return np.frombuffer(data, "<f8", count * 3, begin).reshape(-1, 3)


def read_faces(mesh):
    data = (mesh / "faces").read_bytes()
    count, begin, end = binary_list(data, 4, data.index(b"}"))
    offsets = np.frombuffer(data, "<i4", count, begin)
    count, begin, _ = binary_list(data, 4, end)
    return offsets, np.frombuffer(data, "<i4", count, begin)


def empty_patch(mesh):
    text = (mesh / "boundary").read_text(errors="replace")
    block = re.search(r"frontAndBack\s*\{(.*?)\}", text, re.S).group(1)
    return (int(re.search(r"startFace\s+(\d+)", block).group(1)),
            int(re.search(r"nFaces\s+(\d+)", block).group(1)))


def cell_polygons(mesh, x_range=X_RANGE, y_range=Y_RANGE):
    points = read_points(mesh)
    offsets, labels = read_faces(mesh)
    start, size = empty_patch(mesh)
    z_mid = 0.5 * (points[:, 2].min() + points[:, 2].max())
    polygons = []
    for face in range(start, start + size):
        xyz = points[labels[offsets[face]:offsets[face + 1]]]
        if xyz[:, 2].max() > z_mid:
            continue
        if (xyz[:, 0].max() < x_range[0] or xyz[:, 0].min() > x_range[1]
                or xyz[:, 1].min() > y_range[1]):
            continue
        polygons.append(xyz[:, :2])
    return polygons


def select_run(combos, approach, n_prisms=N_PRISMS, l_nom=L_NOM):
    for combo in combos:
        if combo["approach"] != approach:
            continue
        params = combo["params"]
        size = params.get("wallCellSize", 0.02 / 2 ** params.get("wallLevel", 0))
        if params["nPrisms"] == n_prisms and abs(size - l_nom) < 1e-9:
            return combo
    raise LookupError(approach)


def stack_height(n_prisms):
    return 1e-6 * (1.17 ** n_prisms - 1) / 0.17


def draw_mesh(ax, run, delta, x_range, y_range):
    unit = np.array([X_UNIT, delta])
    polygons = [p / unit for p in cell_polygons(run / "constant" / "polyMesh", x_range, y_range)]
    ax.add_collection(PolyCollection(polygons, facecolors="none", edgecolors=pp.INK,
                                     linewidths=0.25))
    ax.set_xlim(x_range[0] / X_UNIT, x_range[1] / X_UNIT)
    ax.set_ylim(y_range[0] / delta, y_range[1] / delta)
    ax.set_aspect(delta / X_UNIT)
    ax.grid(False)
    ax.xaxis.set_major_locator(MultipleLocator(X_STEP, offset=0.5 * X_STEP))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))


def fig_topologies(combos, scales):
    delta = scales["delta_mean"]
    height = stack_height(N_PRISMS) / delta
    fig, axes = plt.subplots(2, 2, figsize=(pp.REPORT_WIDTH_IN, 3.8), sharex=True, sharey=True)
    for ax, approach in zip(axes.flat, PANELS):
        run = STUDY / "_rundata" / select_run(combos, approach)["run_dir"]
        draw_mesh(ax, run, delta, X_RANGE, Y_RANGE)
        ax.axhline(height, **TOP_STYLE, zorder=4)
        ax.set_title(approach)
    for ax in axes[-1]:
        ax.set_xlabel(pp.X_PLATE_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y/\bar\delta$")
    rect = pp.legend_below(fig, [pp.line_handle(pp.STACK_TOP_LABEL, pp.INK)])
    fig.tight_layout(rect=rect)
    fig.savefig(OUTPUT_TYPES)
    plt.close(fig)
    print(OUTPUT_TYPES)


def fig_delta_panels(panels, scales, x_range, height_in, output):
    delta = scales["delta_mean"]
    x = np.linspace(*x_range, 50)
    d99 = theory.delta99_composite(x, U_INF / NU)
    fig, axes = plt.subplots(1, len(panels), figsize=(pp.REPORT_WIDTH_IN, height_in), sharey=True)
    for ax, (title, combo, n) in zip(axes, panels):
        draw_mesh(ax, STUDY / "_rundata" / combo["run_dir"], delta, x_range, STACK_Y_RANGE)
        ax.plot(x / X_UNIT, d99 / delta, **DELTA_STYLE, zorder=5)
        ax.axhline(stack_height(n) / delta, **TOP_STYLE, zorder=4)
        ax.set_title(title)
        ax.set_xlabel(pp.X_PLATE_LABEL)
    axes[0].set_ylabel(r"$y/\bar\delta$")
    rect = pp.legend_below(fig, [pp.line_handle(pp.STACK_TOP_LABEL, pp.INK),
                                 pp.line_handle(r"$\delta_{99}$", DELTA_STYLE["color"], "--")])
    fig.tight_layout(rect=rect, w_pad=0.4)
    fig.savefig(output)
    plt.close(fig)
    print(output)


def fig_stacks(combos, scales):
    panels = [(pp.fmt_hplus(stack_height(n) * scales["u_tau"] / NU),
               select_run(combos, "gmshTri", n), n) for n in STACKS]
    fig_delta_panels(panels, scales, X_RANGE, 3.3, OUTPUT_STACKS)


def fig_sizes(combos, scales):
    panels = [(pp.fmt_dx(size / scales["delta_mean"]),
               select_run(combos, "gmshTri", l_nom=size), N_PRISMS) for size in SIZES]
    fig_delta_panels(panels, scales, SIZE_X_RANGE, 2.95, OUTPUT_SIZES)


def main():
    pp.report_style()
    scales = pp.flow_scales(U_INF, NU)
    combos = json.loads((STUDY / "study_manifest.json").read_text())["combos"]
    fig_topologies(combos, scales)
    fig_stacks(combos, scales)
    fig_sizes(combos, scales)
    pcov.plot_prism_top([stack_height(n) for n in STACKS], OUTPUT_REGIONS, scales)


if __name__ == "__main__":
    main()
