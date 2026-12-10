"""Hanging-node test: core one refinement level finer than the prism stack, SSG/LRR, h+ 548.

    .venv/bin/python3 turbulentFlatPlate/studies/core_refinement/hanging_nodes.py

Compares the four hanging-node (HN) runs of results/turbulentFlatPlate/core_decoupled_SSGLRR
resp. core_decoupled_SSGLRR_upwind (prisms 2.5 mm wide, core next to the stack 1.25 mm,
L_nom/delta_mean 0.18 / 0.09) with the coupled meshes of the same approach and stack
(nPrisms 40) of results/turbulentFlatPlate/SSGLRR resp. SSGLRR_upwind, all four core sizes,
and with the blockMesh reference of those folders.  Two coupled runs bracket each HN run:
"prism" (coupled, L_nom = prism width 2.5 mm) and "core" (coupled, L_nom = HN core size
1.25 mm).  Reads only caches: boundary_layer/delta99.csv (bl_thickness.py), the cell-centroid
profiles and cell sizes (prism_coverage.py), the sampleUyPlus lines and the polyMesh of the
archived runs; run run_postpro.sh on each folder first.  Wall times are not compared (the runs
ran on four machines with 4-16 ranks); cost is the cell count and cells x iterations.  Writes
results/turbulentFlatPlate/comparison/hanging_nodes/:

    hanging_nodes.csv                one row per run (both scheme sets, blockMesh included)
    overview.png                     every error and cost measure of every run, one matrix
    mesh.png                         the meshes around the stack top: prism / HN / core
    cost/cf_error_vs_cells.png       L1 Cf error over cells (a) and cells x iterations (b)
    cost/errors_vs_cells.png         L1 error of Cf, delta99, delta*, theta, H over cells
    error_vs_core.png                errors over the core size, HN at its core size
    error_along_plate/<q>.png        signed q error vs blockMesh along the plate
    along_plate/<q>.png              q along the plate, blockMesh dashed
    profiles[_upwind]/<q>.png        deviation of the profiles from blockMesh, 3 stations
    convergence/cd_history.png       C_D deviation from blockMesh over the iterations
    CAPTIONS.md                      caption drafts (CAPTIONS)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import mesh_topologies as mt  # noqa: E402
import profile_validation as pv  # noqa: E402

pp = an.pp
RESULTS = an.ROOT / "results" / "turbulentFlatPlate"
OUT = RESULTS / "comparison" / "hanging_nodes"
SETS = {"base": ("SSGLRR", "core_decoupled_SSGLRR"),
        "upwind": ("SSGLRR_upwind", "core_decoupled_SSGLRR_upwind")}
SET_LABELS = {"base": "base schemes", "upwind": "upwind schemes"}
N_PRISMS = 40
PRISM_SIZE, CORE_SIZE = 0.0025, 0.00125
FAMILIES = pp.APPROACHES
HN_OF = {base: hn for hn, base in pp.HN_BASE.items()}
VARIANTS = ("prism", "HN", "core")
HN_COLOR = "#0f8b8d"
STATIONS = (0.4, 1.0, 1.95)
MESH_X, MESH_Y_TOP = (1.0, 1.0125), 0.5
INK, MUTED = an.INK, an.MUTED

pp.report_style()


def variant_style(variant, marker=False):
    """prism / core: the colours of L_nom/delta 0.18 / 0.09 in the core-refinement figures."""
    color, ls, mk = {"prism": (pp.CORE_COLORS[1], "--", "s"),
                     "core": (pp.CORE_COLORS[2], "-.", "^"),
                     "HN": (HN_COLOR, "-", "*")}[variant]
    s = dict(color=color, linestyle=ls, linewidth=1.4 if variant == "HN" else 1.1,
             zorder=4 if variant == "HN" else 3)
    if marker:
        s.update(marker=mk, markersize=7 if variant == "HN" else 4.5,
                 markeredgecolor="white", markeredgewidth=0.4)
    return s


def variant_label(variant, scales):
    d = scales["delta_mean"]
    return {"prism": f"coupled, {pp.DX_SYMBOL} = {PRISM_SIZE / d:.2g} (prism width)",
            "core": f"coupled, {pp.DX_SYMBOL} = {CORE_SIZE / d:.2g} (HN core)",
            "HN": f"hanging nodes, prisms {PRISM_SIZE / d:.2g} / core {CORE_SIZE / d:.2g}"}[variant]


def short_label(variant, scales):
    d = scales["delta_mean"]
    return {"prism": f"coupled {PRISM_SIZE / d:.2g}",
            "core": f"coupled {CORE_SIZE / d:.2g}",
            "HN": f"HN {PRISM_SIZE / d:.2g} / {CORE_SIZE / d:.2g}"}[variant]


def variant_handles(scales, marker=False):
    return [pp.line_handle(variant_label(v, scales), **{
        k: w for k, w in variant_style(v, marker).items()
        if k in ("color", "linestyle", "marker", "linewidth")}) for v in VARIANTS]


def manifest_combos(folder):
    data = json.loads((folder / "study_manifest.json").read_text())
    return {c["run_dir"]: c for c in data["combos"]}


def load():
    reference = an.cfv.load_reference(str(an.ROOT / "turbulentFlatPlate" / "_validation_data"))
    tmr = float(np.interp(an.STATION_X, reference[:, 0], reference[:, 1]))
    runs, bases = [], {}
    for sset, (ref, hn) in SETS.items():
        base = an.load_runs(RESULTS / ref, select=lambda c: c["approach"] == "blockMesh")[0]
        coupled = an.load_runs(RESULTS / ref, select=lambda c: c["approach"] in FAMILIES
                               and c["params"].get("nPrisms") == N_PRISMS)
        hanging = an.load_runs(RESULTS / hn, select=lambda c: c["approach"] in pp.HN_APPROACHES)
        an.metrics(coupled + hanging, base, tmr)
        combos = {**manifest_combos(RESULTS / ref), **manifest_combos(RESULTS / hn)}
        base.update(set=sset, family="blockMesh", variant=None, folder=ref, prism_size=None)
        base["work"] = base["nCells"] * base["iters"] if base["nCells"] and base["iters"] else None
        scaled_cost(base)
        bases[sset] = base
        for r in coupled + hanging:
            combo = combos[r["name"]]
            hn_run = r["approach"] in pp.HN_APPROACHES
            r.update(set=sset, family=pp.HN_BASE.get(r["approach"], r["approach"]),
                     folder=hn if hn_run else ref, prism_size=pp.prism_cell_size(combo),
                     n_prism_cells=(combo.get("mesh") or {}).get("nPrismCells"))
            r["variant"] = ("HN" if hn_run else "prism" if abs(r["size"] - PRISM_SIZE) < 1e-9
                            else "core" if abs(r["size"] - CORE_SIZE) < 1e-9 else None)
            r["work"] = r["nCells"] * r["iters"] if r["nCells"] and r["iters"] else None
            scaled_cost(r)
            r["cd_history"] = cd_history(r["case"])
        base["cd_history"] = cd_history(base["case"])
        runs += coupled + hanging
    return runs, bases


def scaled_cost(r):
    r["kcells"] = r["nCells"] * 1e-3 if r["nCells"] else None
    r["mwork"] = r["work"] * 1e-6 if r["work"] else None


def cd_history(case):
    """(iteration, C_D) over every integralCf time directory of a run, or None."""
    rows = []
    for d in sorted((Path(case) / "postProcessing" / "integralCf").glob("*"),
                    key=lambda p: float(p.name) if p.name.replace(".", "").isdigit() else 0):
        data = pp.read_numeric_rows(d / "coefficient.dat")
        if data is not None and data.ndim == 2:
            rows.append(data[:, :2])
    if not rows:
        return None
    data = np.concatenate(rows)
    _, keep = np.unique(data[:, 0], return_index=True)
    return data[keep]


def pick(runs, sset, family, variant):
    return next((r for r in runs if r["set"] == sset and r["family"] == family
                 and r["variant"] == variant), None)


def coupled_series(runs, sset, family):
    return sorted((r for r in runs if r["set"] == sset and r["approach"] == family),
                  key=lambda r: -r["size"])


def hn_run(runs, sset, family):
    return pick(runs, sset, family, "HN")


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
CSV_KEYS = ["set", "folder", "family", "approach", "variant", "name", "prism_size", "size",
            "dx_norm", "l_core_norm", "nCells", "n_prism_cells", "iters", "work", "converged",
            "p_res", "cd", "cd_err", "cf_station", "err_station", "err_l1", "err_max",
            "err_tmr", "clock_s", "cpu_h", "host"]
CSV_KEYS += [f"{q}_err_{m}" for q, *_ in an.ERROR_QUANTITIES[1:] for m in ("station", "l1")]


def write_csv(runs, bases, path):
    order = {f: i for i, f in enumerate(("blockMesh",) + FAMILIES)}
    rows = list(bases.values()) + runs
    rows.sort(key=lambda r: (r["set"], order[r["family"]], r["approach"] in pp.HN_APPROACHES,
                             -(r["size"] or 1.0)))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_KEYS)
        for r in rows:
            writer.writerow([r.get(k) for k in CSV_KEYS])


# ---------------------------------------------------------------------------
# overview matrix
# ---------------------------------------------------------------------------
ERROR_COLUMNS = (("err_station", r"$\varepsilon_{C_f}(x_{ref})$"),
                 ("err_l1", r"$\varepsilon_{L1,\,C_f}$"),
                 ("cd_err", r"$\varepsilon_{C_D}$"),
                 ("delta99_err_l1", r"$\varepsilon_{L1,\,\delta_{99}}$"),
                 ("dstar_err_l1", r"$\varepsilon_{L1,\,\delta^*}$"),
                 ("theta_err_l1", r"$\varepsilon_{L1,\,\theta}$"),
                 ("H_err_l1", r"$\varepsilon_{L1,\,H}$"))
COST_COLUMNS = (("nCells", "cells\n" + r"[$10^3$]", 1e-3),
                ("iters", "iterations", 1.0),
                ("work", "cells x it.\n" + r"[$10^6$]", 1e-6))
ERROR_NORM = LogNorm(0.01, 30.0)
ERROR_CMAP, COST_CMAP = plt.get_cmap("Oranges"), plt.get_cmap("Blues")


def text_color(rgb):
    r, g, b = rgb[:3]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


def fmt_value(key, v):
    if v is None:
        return "-"
    if key in ("err_station", "cd_err"):
        return f"{v:+.2f}" if abs(v) < 10 else f"{v:+.1f}"
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def overview_rows(runs, bases, sset, scales):
    rows = [("blockMesh (reference)", bases[sset], True)]
    for family in FAMILIES:
        for v in VARIANTS:
            r = pick(runs, sset, family, v)
            if r is not None:
                rows.append((f"{family}: {short_label(v, scales)}", r, False))
    return rows


def fig_overview(runs, bases, scales, path):
    n_err, n_cost = len(ERROR_COLUMNS), len(COST_COLUMNS)
    n_rows = 1 + len(FAMILIES) * len(VARIANTS)
    fig, axes = plt.subplots(len(SETS), 1, figsize=(pp.REPORT_WIDTH_IN, 0.2 * n_rows * 2 + 2.0))
    cost_range = {}
    for key, _h, scale in COST_COLUMNS:
        vals = [r[key] * scale for r in runs + list(bases.values()) if r.get(key)]
        cost_range[key] = Normalize(0.0, max(vals))
    for ax, (tag, sset) in zip(axes, zip("ab", SETS)):
        rows = overview_rows(runs, bases, sset, scales)
        ax.set_xlim(-0.5, n_err + n_cost - 0.5 + 0.3)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        for i, (_label, r, is_ref) in enumerate(rows):
            for j, (key, _h) in enumerate(ERROR_COLUMNS):
                v = None if is_ref else r.get(key)
                rgb = (0.96, 0.96, 0.95) if v is None else ERROR_CMAP(
                    0.85 * ERROR_NORM(max(abs(v), 0.01)))
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgb,
                                           edgecolor="white", linewidth=1.0))
                ax.text(j, i, fmt_value(key, v), ha="center", va="center", fontsize=6.5,
                        color=text_color(to_rgb(rgb) if v is None else rgb))
            for k, (key, _h, scale) in enumerate(COST_COLUMNS):
                j = n_err + k + 0.3
                v = r.get(key)
                rgb = COST_CMAP(0.75 * cost_range[key](v * scale)) if v else (0.96, 0.96, 0.95)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgb,
                                           edgecolor="white", linewidth=1.0))
                text = "-" if not v else (f"{v * scale:.0f}" if key != "work" else
                                          f"{v * scale:.0f}")
                ax.text(j, i, text, ha="center", va="center", fontsize=6.5,
                        color=text_color(rgb))
            if r.get("variant") == "HN":
                ax.add_patch(plt.Rectangle((-0.5, i - 0.5), n_err + n_cost + 0.3, 1,
                                           facecolor="none", edgecolor=HN_COLOR,
                                           linewidth=1.1, zorder=5))
        for i in range(1, len(rows), len(VARIANTS)):
            ax.axhline(i - 0.5, color=INK, linewidth=0.6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([label for label, _r, _ref in rows], fontsize=7)
        headers = [h for _k, h in ERROR_COLUMNS] + [h for _k, h, _s in COST_COLUMNS]
        ax.set_xticks(list(range(n_err)) + [n_err + k + 0.3 for k in range(n_cost)])
        ax.set_xticklabels(headers, fontsize=7)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"({tag})  {SET_LABELS[sset]}", loc="left", pad=22)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------
def draw_mesh(ax, case, scales):
    delta = scales["delta_mean"]
    unit = np.array([an.X_UNIT, delta])
    y_range = (0.0, MESH_Y_TOP * delta)
    polygons = [p / unit for p in mt.cell_polygons(Path(case) / "constant" / "polyMesh",
                                                    MESH_X, y_range)]
    ax.add_collection(PolyCollection(polygons, facecolors="none", edgecolors=INK,
                                     linewidths=0.25))
    ax.set_xlim(MESH_X[0] / an.X_UNIT, MESH_X[1] / an.X_UNIT)
    ax.set_ylim(0.0, MESH_Y_TOP)
    ax.set_aspect(delta / an.X_UNIT)
    ax.grid(False)


def fig_mesh(runs, scales, path):
    fig, axes = plt.subplots(len(FAMILIES), len(VARIANTS),
                             figsize=(pp.REPORT_WIDTH_IN, 1.45 * len(FAMILIES) + 0.5),
                             sharex=True, sharey=True, squeeze=False)
    ticks = np.arange(5.0, MESH_X[1] / an.X_UNIT + 1e-9, 0.02)
    for i, family in enumerate(FAMILIES):
        for j, v in enumerate(VARIANTS):
            ax = axes[i][j]
            r = pick(runs, "base", family, v)
            if r is None:
                ax.set_axis_off()
                continue
            draw_mesh(ax, r["case"], scales)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:.2f}" for t in ticks])
            ax.tick_params(labelsize=7)
    pp.label_grid(axes, list(FAMILIES), [short_label(v, scales) for v in VARIANTS],
                  r"$y/\bar\delta$", pp.X_PLATE_LABEL)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# cost and errors over the core size
# ---------------------------------------------------------------------------
def family_handles():
    hs = [pp.line_handle(f"{f} (coupled)", pp.APPROACH_COLORS[f], "-", "o") for f in FAMILIES]
    for f in FAMILIES:
        h = pp.line_handle(HN_OF[f], pp.APPROACH_COLORS[HN_OF[f]], "none", "*")
        h.set_markersize(7)
        hs.append(h)
    return hs


def draw_family(ax, runs, sset, family, xkey, ykey, connect=True, hn_shift=1.0):
    """Coupled runs of one approach as a line over the four core sizes, the HN run as a star
    with a thin connector to the coupled run of the same core size."""
    sel = [r for r in coupled_series(runs, sset, family)
           if r.get(xkey) is not None and r.get(ykey) is not None]
    color = pp.APPROACH_COLORS[family]
    if sel:
        ax.plot([r[xkey] for r in sel], [r[ykey] for r in sel], color=color, marker="o",
                markersize=3.5, markeredgecolor="white", markeredgewidth=0.4, linewidth=1.0)
    h = hn_run(runs, sset, family)
    if h is None or h.get(xkey) is None or h.get(ykey) is None:
        return
    core = pick(runs, sset, family, "core")
    if connect and core is not None and core.get(xkey) is not None:
        ax.plot([core[xkey], h[xkey]], [core[ykey], h[ykey]], color=color, linewidth=0.6,
                linestyle=":")
    ax.plot([h[xkey] * hn_shift], [h[ykey]], linestyle="none", marker="*", markersize=8,
            color=pp.APPROACH_COLORS[h["approach"]], markeredgecolor="white",
            markeredgewidth=0.4, zorder=6)


def log_axes(ax, x=True, y=True):
    if x:
        ax.set_xscale("log")
        pp.plain_log_axis(ax, "x")
    if y:
        ax.set_yscale("log")
        pp.plain_log_axis(ax)


def fig_cf_cost(runs, bases, path):
    fig, axes = pp.grid_figure(2, len(SETS), row_height=2.2)
    for j, sset in enumerate(SETS):
        for i, (xkey, label) in enumerate((("kcells", CELLS_LABEL), ("mwork", WORK_LABEL))):
            ax = axes[i][j]
            for family in FAMILIES:
                draw_family(ax, runs, sset, family, xkey, "err_l1")
            if bases[sset].get(xkey):
                ax.axvline(bases[sset][xkey], **pp.BASELINE_STYLE)
            log_axes(ax)
            ax.set_xlabel(label)
        axes[0][j].set_title(SET_LABELS[sset])
    for i, tag in enumerate("ab"):
        axes[i][0].set_ylabel(f"({tag})  " + pp.error_label("cf", l1=True))
    handles = family_handles() + [pp.line_handle("blockMesh reference", INK, "--")]
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect, h_pad=0.8, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


CELLS_LABEL = r"cells [$10^3$]"
WORK_LABEL = r"cells $\times$ iterations [$10^6$]"
L1_ROWS = (("err_l1", "cf"), ("delta99_err_l1", "delta99"), ("dstar_err_l1", "dstar"),
           ("theta_err_l1", "theta"), ("H_err_l1", "H"))


def fig_errors_cost(runs, bases, path):
    fig, axes = pp.grid_figure(len(L1_ROWS), len(SETS), row_height=1.5, sharex=True)
    for i, (ykey, q) in enumerate(L1_ROWS):
        for j, sset in enumerate(SETS):
            ax = axes[i][j]
            for family in FAMILIES:
                draw_family(ax, runs, sset, family, "kcells", ykey)
            if bases[sset].get("kcells"):
                ax.axvline(bases[sset]["kcells"], **pp.BASELINE_STYLE)
            log_axes(ax)
        axes[i][0].set_ylabel(pp.error_label(q, l1=True))
    pp.label_grid(axes, [None] * len(L1_ROWS), [SET_LABELS[s] for s in SETS],
                  "", CELLS_LABEL)
    for i, (_k, q) in enumerate(L1_ROWS):
        axes[i][0].set_ylabel(pp.error_label(q, l1=True))
    handles = family_handles() + [pp.line_handle("blockMesh reference", INK, "--")]
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect, h_pad=0.5, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


HN_SHIFT = 1.1


def fig_error_vs_core(runs, path):
    fig, axes = pp.grid_figure(len(L1_ROWS), len(SETS), row_height=1.45, sharex=True)
    for i, (ykey, q) in enumerate(L1_ROWS):
        for j, sset in enumerate(SETS):
            ax = axes[i][j]
            for family in FAMILIES:
                draw_family(ax, runs, sset, family, "dx_norm", ykey, connect=False,
                            hn_shift=HN_SHIFT)
            ax.set_yscale("log")
            pp.plain_log_axis(ax)
            an.dx_axis(ax, runs)
        axes[i][0].set_ylabel(pp.error_label(q, l1=True))
    for j, sset in enumerate(SETS):
        axes[0][j].set_title(SET_LABELS[sset])
    for ax in axes[-1]:
        ax.set_xlabel(pp.DX_SYMBOL)
    rect = pp.legend_below(fig, family_handles(), ncol=4)
    fig.tight_layout(rect=rect, h_pad=0.4, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# along the plate
# ---------------------------------------------------------------------------
def family_grid(draw, ylabel, path, scales, extras=(), panel=None, row_height=1.45,
                sharey="row", xlabel=None):
    """Rows approach, columns scheme set, one line per variant (draw(ax, run, sset))."""
    fig, axes = pp.grid_figure(len(FAMILIES), len(SETS), row_height=row_height, sharex=True,
                               sharey=sharey)
    for i, family in enumerate(FAMILIES):
        for j, sset in enumerate(SETS):
            ax = axes[i][j]
            for v in VARIANTS:
                r = pick(RUNS, sset, family, v)
                if r is not None:
                    draw(ax, r, sset)
            if panel:
                panel(ax, sset)
    pp.label_grid(axes, list(FAMILIES), [SET_LABELS[s] for s in SETS], ylabel,
                  xlabel or an.XI_LABEL)
    rect = pp.legend_below(fig, variant_handles(scales) + list(extras), ncol=2)
    fig.tight_layout(rect=rect, h_pad=0.5, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def x_crit_line(ax):
    xc = an.x_crit_an(an.stack(N_PRISMS))
    if xc and an.PLATE[0] <= xc <= an.PLATE[1]:
        ax.axvline(xc / an.X_UNIT, color=INK, linestyle=":", linewidth=1.0)


def fig_error_along_plate(bases, key, scales, path):
    def draw(ax, r, sset):
        data = an.plate_error(r, bases[sset], key)
        if data is not None:
            ax.plot(data[0] / an.X_UNIT, data[1], **variant_style(r["variant"]))

    def panel(ax, sset):
        ax.axhline(0, color=MUTED, linewidth=0.7)
        x_crit_line(ax)
        ax.set_xlim(an.PLATE[0] / an.X_UNIT, an.PLATE[1] / an.X_UNIT)

    family_grid(draw, pp.error_label(key), path, scales, sharey=False,
                extras=[pp.line_handle(an.XCRIT, INK, ":")], panel=panel)


def fig_along_plate(bases, key, series, ylabel, stack_line, scales, path):
    all_runs = RUNS + list(bases.values())
    ylim = an.plate_limits(all_runs, series, key in ("cf", "delta99", "dstar", "theta"))
    if ylim is None:
        return

    def draw(ax, r, sset):
        data = series(r)
        if data is not None:
            ax.plot(data[0] / an.X_UNIT, data[1], **variant_style(r["variant"]))

    def panel(ax, sset):
        ref = series(bases[sset])
        if ref is not None:
            ax.plot(ref[0] / an.X_UNIT, ref[1], **pp.BASELINE_STYLE)
        if stack_line:
            ax.axhline(1e3 * an.stack(N_PRISMS), **pp.STACK_TOP_STYLE)
        ax.set_xlim(*pp.plate_limits(scales))
        ax.set_ylim(*ylim)

    extras = [pp.line_handle("blockMesh reference", INK, "--")]
    if stack_line:
        extras.append(pp.line_handle(pp.STACK_TOP_LABEL, MUTED, ":"))
    family_grid(draw, ylabel, path, scales, extras=extras, panel=panel, sharey=True)


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------
def _col(p, *names):
    for n in names:
        if n in p:
            return p[n]
    return None


# (file stem, axis label, value(profile), normalisation(ref values, nu) -> scale array)
PROFILE_QUANTITIES = (
    ("Ux", r"$\Delta U_x / U_\infty$ [%]", lambda p: _col(p, "Ux"),
     lambda ref, nu, u_inf: np.full_like(ref, u_inf)),
    ("nut", r"$\Delta\nu_t / \nu_{t,bM,max}$ [%]", lambda p: _col(p, "nut"),
     lambda ref, nu, u_inf: np.full_like(ref, np.nanmax(ref))),
    ("k", r"$\Delta k / k_{bM,max}$ [%]", pv._k,
     lambda ref, nu, u_inf: np.full_like(ref, np.nanmax(ref))),
    ("Rxy", r"$\Delta\overline{u'v'} / |\overline{u'v'}|_{bM,max}$ [%]",
     lambda p: _col(p, "R_xy", "R_tp_xy"),
     lambda ref, nu, u_inf: np.full_like(ref, np.nanmax(np.abs(ref)))),
)


def profile_deviation(profile, ref, value_fn, norm_fn, nu, u_inf):
    """(y_ref, 100 (q - q_bM) / norm) on the reference's sample points, or None."""
    if profile is None or ref is None:
        return None
    q, qr = value_fn(profile), value_fn(ref)
    if q is None or qr is None:
        return None
    y, yr = profile["y"], ref["y"]
    keep, keep_r = y > pv.WALL_POINT_Y, yr > pv.WALL_POINT_Y
    y, q, yr, qr = y[keep], q[keep], yr[keep_r], qr[keep_r]
    order = np.argsort(y)
    qi = np.interp(np.log(yr), np.log(y[order]), q[order], left=np.nan, right=np.nan)
    return yr, 100.0 * (qi - qr) / norm_fn(qr, nu, u_inf)


def fig_profiles(bases, sset, quantity, scales, path, profiles):
    stem, label, value_fn, norm_fn = quantity
    nu, u_inf = scales["nu"], scales["u_inf"]
    fig, axes = pp.grid_figure(len(FAMILIES), len(STATIONS), row_height=1.6, sharey=True)
    ref_profiles = profiles[str(bases[sset]["case"])]
    for j, x in enumerate(STATIONS):
        delta = pp.flow_scales(u_inf, nu, x)["delta_L"]
        h = an.stack(N_PRISMS) / delta
        for i, family in enumerate(FAMILIES):
            ax = axes[i][j]
            inner = []
            for v in VARIANTS:
                r = pick(RUNS, sset, family, v)
                if r is None:
                    continue
                data = profile_deviation(profiles[str(r["case"])].get(x), ref_profiles.get(x),
                                         value_fn, norm_fn, nu, u_inf)
                if data is not None:
                    ax.plot(data[1], data[0] / delta, **variant_style(v))
                    inside = data[1][(data[0] <= delta) & np.isfinite(data[1])]
                    inner.append(inside)
            if inner and np.concatenate(inner).size:
                lo, hi = np.concatenate(inner).min(), np.concatenate(inner).max()
                pad = 0.08 * max(hi - lo, 0.1)
                ax.set_xlim(min(lo, 0.0) - pad, max(hi, 0.0) + pad)
            ax.axvline(0, color=MUTED, linewidth=0.7)
            ax.axhline(h, **pp.STACK_TOP_STYLE)
            pp.log_y_delta_axis(ax)
            ax.set_ylim(1e-3, 1.1)
    pp.label_grid(axes, list(FAMILIES), [f"x = {x:g} m" for x in STATIONS],
                  r"$y/\delta_{99}$", label)
    rect = pp.legend_below(fig, variant_handles(scales)
                           + [pp.line_handle(pp.STACK_TOP_LABEL, MUTED, ":")], ncol=2)
    fig.tight_layout(rect=rect, h_pad=0.5, w_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# convergence
# ---------------------------------------------------------------------------
CD_HISTORY_FLOOR = -15.0


def fig_cd_history(bases, scales, path):
    def draw(ax, r, sset):
        hist, cd_ref = r.get("cd_history"), bases[sset]["cd"]
        if hist is not None and cd_ref:
            ax.plot(hist[:, 0], 100.0 * (hist[:, 1] - cd_ref) / cd_ref,
                    **{**variant_style(r["variant"]), "linewidth": 0.9})

    def panel(ax, sset):
        ax.axhline(0, color=MUTED, linewidth=0.7)
        ax.set_xlim(0, None)
        ax.set_ylim(CD_HISTORY_FLOOR, None)

    family_grid(draw, pp.error_label("cd"), path, scales, panel=panel, sharey=False,
                xlabel="iteration")


# ---------------------------------------------------------------------------
# captions
# ---------------------------------------------------------------------------
def captions(scales):
    d = scales["delta_mean"]
    setup = (f"SSG/LRR-$\\omega$ (2019, simple diffusion), $h^+$ = 548 (40 prisms, growth ratio"
             f" 1.17). Hanging-node (HN) meshes: prisms {1e3 * PRISM_SIZE:g} mm wide"
             f" ($L_\\mathrm{{nom}}/\\bar\\delta$ = {PRISM_SIZE / d:.2g}), core next to the stack one"
             f" refinement level finer ({1e3 * CORE_SIZE:g} mm, {CORE_SIZE / d:.2g}), i.e. two core"
             " faces on every prism top; snappyHN / snappy45HN castellate at the finer level and"
             " merge the prism columns in pairs, gmshTriHN / gmshHexHN build the stack in Python and"
             " mesh the core with gmsh. Coupled meshes: the core-refinement runs of the same approach"
             f" and stack, whose core cell next to the stack equals the prism width.")
    ref = ("Errors relative to the blockMesh reference of the same scheme set (40 stack cells"
           " matching the prisms, 60.5k cells); $x_\\mathrm{ref}$ = 0.97 m, L1 errors over"
           " 0.1 m $\\le x \\le$ 1.95 m. $\\theta$, $\\delta^*$ and $H$ are integrated up to"
           " y = 55 mm.")
    norm = ("$Re_x = U_\\infty x/\\nu$; core sizes are divided by $\\bar\\delta$ ="
            f" {1e3 * d:.2f} mm, the analytical $\\delta_{{99}}$ averaged over the plate.")
    cost = ("Wall times are not compared: the coupled runs ran on a workstation, a laptop,"
            " Barnard and Romeo with 4-16 ranks, the HN runs on the laptop, several at once."
            " Cells x iterations is the solver work up to the stop criterion.")
    variants = ("Lines per panel: coupled mesh with the prism width as core size (dashed),"
                " coupled mesh with the HN core size (dash-dotted), HN mesh (solid).")
    texts = {
        "overview.png":
            "All runs in one matrix: (a) base schemes, (b) first-order upwind convection schemes."
            " Rows: per approach the coupled mesh with the prism width as core size, the HN mesh"
            " (framed) and the coupled mesh with the HN core size; top row the blockMesh"
            " reference. Error columns: signed $C_f$ error at $x_\\mathrm{ref}$, L1 $C_f$ error,"
            " signed $C_D$ error and L1 errors of $\\delta_{99}$, $\\delta^*$, $\\theta$ and $H$, in"
            " %, shaded by magnitude on a log scale (0.01-30 %); cost columns: cells, iterations"
            " to the stop criterion and their product, shaded linearly per column. "
            + setup + " " + ref + " " + cost,
        "mesh.png":
            "Meshes at the prism-stack top, 1 m $\\le x \\le$ 1.0125 m (base-scheme runs)."
            " Columns: coupled mesh with the prism width as core size, HN mesh, coupled"
            " mesh with the HN core size; rows: approach. The stack top is the edge between the"
            " thin prism layers and the core cells. " + setup + " " + norm,
        "cost/cf_error_vs_cells.png":
            "L1 skin-friction error over the number of cells (a) and over cells x iterations to"
            " the stop criterion (b); left: base schemes, right: upwind schemes. Lines: coupled"
            " meshes of one approach, four core sizes; stars: HN meshes, dotted connector to the"
            " coupled mesh with the same core size. Dashed: blockMesh reference. A star left of"
            " and below its line is cheaper for the same error. " + setup + " " + ref + " "
            + cost,
        "cost/errors_vs_cells.png":
            "L1 errors of $C_f$, $\\delta_{99}$, $\\delta^*$, $\\theta$ and $H$ over the number of"
            " cells; columns: scheme set. Lines: coupled meshes of one approach, four core sizes;"
            " stars: HN meshes, dotted connector to the coupled mesh with the same core size."
            " Dashed: blockMesh reference. " + setup + " " + ref,
        "error_vs_core.png":
            "L1 errors of $C_f$, $\\delta_{99}$,"
            " $\\delta^*$, $\\theta$ and $H$ over the core size next to the stack; columns:"
            " scheme set. Lines: coupled meshes; stars: HN meshes at their core size (their prisms"
            " are twice as wide), drawn 10 % to the left of it, towards the prism width, so that"
            " the coupled marker stays visible. " + setup + " " + ref + " " + norm,
        "convergence/cd_history.png":
            "Drag-coefficient deviation from the converged blockMesh value over the iterations,"
            " until the stop criterion; rows: approach, columns: scheme set. The start-up"
            f" transient below {CD_HISTORY_FLOOR:g} % is cut off. " + variants + " "
            + setup,
    }
    for key, _sym in an.ERROR_QUANTITIES:
        texts[f"error_along_plate/{key}.png"] = (
            f"Signed error of {QUANTITY[key]} relative to the blockMesh reference along the"
            " plate; rows: approach, columns: scheme set. " + variants + " Dotted:"
            " $x_\\mathrm{crit}$, where the analytical $\\delta_{99}$ reaches the stack height. "
            + setup + " " + ref)
    for key, *_ in an.ALONG_PLATE:
        texts[f"along_plate/{key}.png"] = (
            f"{QUANTITY[key][0].upper() + QUANTITY[key][1:]} along the plate; rows: approach,"
            " columns: scheme set. " + variants + " Black dashed: blockMesh reference"
            + ("; dotted: prism-stack top" if key == "delta99" else "") + ". " + setup + " "
            + norm)
    for folder, sset in (("profiles", "base"), ("profiles_upwind", "upwind")):
        for stem, *_ in PROFILE_QUANTITIES:
            texts[f"{folder}/{stem}.png"] = (
                f"Deviation of {PROFILE_TEXT[stem]} from the blockMesh reference at three"
                f" stations, {SET_LABELS[sset]}; rows: approach. Wall distance over the"
                " analytical $\\delta_{99}$ at the station; the profiles are sampled on the"
                " line through the station and interpolated onto the blockMesh sample points"
                " (log y). The value axis covers $y \\le \\delta_{99}$; above it the deviations"
                " follow the slightly different edge positions and run off the axis. " + variants
                + " Dotted: prism-stack top. " + setup)
    return texts


QUANTITY = {"cf": "the skin-friction coefficient $C_f$", "yplus": "the wall-cell $y^+$",
            "delta99": "the boundary-layer thickness $\\delta_{99}$",
            "dstar": "the displacement thickness $\\delta^*$",
            "theta": "the momentum thickness $\\theta$", "H": "the shape factor $H$"}
PROFILE_TEXT = {"Ux": "the streamwise velocity, relative to $U_\\infty$",
                "nut": "the eddy viscosity, relative to the blockMesh maximum",
                "k": "the turbulent kinetic energy, relative to the blockMesh maximum",
                "Rxy": "the Reynolds shear stress $\\overline{u'v'}$, relative to the blockMesh"
                       " maximum of its magnitude"}


def write_captions(texts, path):
    lines = ["# Caption drafts - comparison/hanging_nodes", ""]
    for name, text in texts.items():
        lines += [f"## {name}", "", text, ""]
    path.write_text("\n".join(lines))


RUNS = []


def main():
    for sub in ("cost", "error_along_plate", "along_plate", "profiles", "profiles_upwind",
                "convergence"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    runs, bases = load()
    if not any(r["variant"] == "HN" for r in runs):
        print("[error] no hanging-node runs found")
        return 1
    RUNS[:] = [r for r in runs if r["variant"] is not None or r["approach"] in FAMILIES]
    scales = an.SCALES
    an.CORE_ORDER[:] = an.core_sizes(runs)
    write_csv(runs, bases, OUT / "hanging_nodes.csv")
    fig_overview(runs, bases, scales, OUT / "overview.png")
    fig_mesh(runs, scales, OUT / "mesh.png")
    fig_cf_cost(runs, bases, OUT / "cost" / "cf_error_vs_cells.png")
    fig_errors_cost(runs, bases, OUT / "cost" / "errors_vs_cells.png")
    fig_error_vs_core(runs, OUT / "error_vs_core.png")
    for key, _sym in an.ERROR_QUANTITIES:
        fig_error_along_plate(bases, key, scales, OUT / "error_along_plate" / f"{key}.png")
    for key, series, ylabel, stack_line in an.ALONG_PLATE:
        fig_along_plate(bases, key, series, ylabel, stack_line, scales,
                        OUT / "along_plate" / f"{key}.png")
    profiles = {str(r["case"]): pv.read_run_profiles(r["case"])
                for r in runs + list(bases.values()) if r["variant"] is not None
                or r["family"] == "blockMesh"}
    for folder, sset in (("profiles", "base"), ("profiles_upwind", "upwind")):
        for quantity in PROFILE_QUANTITIES:
            fig_profiles(bases, sset, quantity, scales, OUT / folder / f"{quantity[0]}.png",
                         profiles)
    fig_cd_history(bases, scales, OUT / "convergence" / "cd_history.png")
    write_captions(captions(scales), OUT / "CAPTIONS.md")
    print(f"wrote {OUT}  ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
