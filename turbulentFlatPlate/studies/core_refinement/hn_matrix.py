"""Hanging-node matrix: prism width x core size, gmshTri, SSG/LRR, base schemes, h+ 548.

    .venv/bin/python3 turbulentFlatPlate/studies/core_refinement/hn_matrix.py

Rows prism width, columns core cell size next to the stack (L_nom/delta_mean 0.36 / 0.18 /
0.09 / 0.045), core never coarser than the prisms.  Diagonal: the coupled gmshTri nPrisms 40
runs of results/turbulentFlatPlate/SSGLRR; above it the gmshTriHN runs of
core_decoupled_SSGLRR (prisms 0.18 / core 0.09) and core_decoupled_matrix_SSGLRR (the other
five).  Errors against the blockMesh reference of SSGLRR.  Reads only caches: run
run_postpro.sh on both HN folders first.  Cost is cells and cells x iterations (the coupled
runs ran on other machines).  Writes results/turbulentFlatPlate/comparison/hanging_nodes_matrix/:

    hn_matrix.csv                one row per run, blockMesh included
    matrix.png                   L1 and station C_f error, cells, cells x iterations
    mesh.png                     the meshes at the stack top in the matrix layout
    error_vs_core.png            errors over the core size, one line per prism width
    cost.png                     L1 C_f error over cells and cells x iterations
    error_along_plate/<q>.png    signed error along the plate, one row per core size
    along_plate/<q>.png          q along the plate, blockMesh dashed
    profiles/<q>.png             deviation of the profiles from blockMesh, 3 stations
    convergence/cd_history.png   C_D deviation from blockMesh over the iterations
    CAPTIONS.md                  caption drafts
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import hanging_nodes as hn  # noqa: E402
import profile_validation as pv  # noqa: E402

pp = an.pp
RESULTS = hn.RESULTS
OUT = RESULTS / "comparison" / "hanging_nodes_matrix"
REF = "SSGLRR"
HN_FOLDERS = ("core_decoupled_SSGLRR", "core_decoupled_matrix_SSGLRR")
FAMILY, HN_APPROACH = "gmshTri", "gmshTriHN"
N_PRISMS = hn.N_PRISMS
INK, MUTED = an.INK, an.MUTED
EMPTY = (0.96, 0.96, 0.95)
COUPLED_LINE = dict(color="#c4c4c4", linestyle="-", linewidth=3.0, zorder=1)
SIZES = []

pp.report_style()


def load():
    reference = an.cfv.load_reference(str(an.ROOT / "turbulentFlatPlate" / "_validation_data"))
    tmr = float(np.interp(an.STATION_X, reference[:, 0], reference[:, 1]))
    base = an.load_runs(RESULTS / REF, select=lambda c: c["approach"] == "blockMesh")[0]
    runs = []
    for folder, approach in [(REF, FAMILY)] + [(f, HN_APPROACH) for f in HN_FOLDERS]:
        if not (RESULTS / folder / "study_manifest.json").exists():
            print(f"  [warn] {folder}: no study_manifest.json, skipped")
            continue
        combos = hn.manifest_combos(RESULTS / folder)
        found = an.load_runs(RESULTS / folder, select=lambda c, a=approach: c["approach"] == a
                             and c["params"].get("nPrisms") == N_PRISMS)
        for r in found:
            combo = combos[r["name"]]
            r.update(folder=folder, hn=approach == HN_APPROACH,
                     prism_size=pp.prism_cell_size(combo),
                     refinement=int(combo["params"].get("coreRefinement", 0)),
                     n_prism_cells=(combo.get("mesh") or {}).get("nPrismCells"))
        runs += found
    an.metrics(runs, base, tmr)
    d = an.SCALES["delta_mean"]
    base.update(folder=REF, hn=False, prism_size=None, prism_norm=None, refinement=None)
    for r in [base] + runs:
        if r is not base:
            r["prism_norm"] = r["prism_size"] / d
        r["work"] = r["nCells"] * r["iters"] if r["nCells"] and r["iters"] else None
        hn.scaled_cost(r)
        r["cd_history"] = hn.cd_history(r["case"])
    SIZES[:] = sorted({round(r["dx_norm"], 6) for r in runs if not r["hn"]}, reverse=True)
    return runs, base


def index(value):
    return int(np.argmin([abs(np.log(value / s)) for s in SIZES]))


def at(runs, i_prism, j_core):
    return next((r for r in runs if index(r["prism_norm"]) == i_prism
                 and index(r["dx_norm"]) == j_core), None)


def prism_line(runs, i):
    """Runs with prism width SIZES[i], coarsest core first (the coupled run leads)."""
    return sorted((r for r in runs if index(r["prism_norm"]) == i), key=lambda r: -r["dx_norm"])


def prism_style(i, marker=True, coupled=False):
    s = dict(color=pp.CORE_COLORS[i % len(pp.CORE_COLORS)], linewidth=1.1,
             linestyle="--" if coupled else "-")
    if marker:
        s.update(marker=pp.CORE_MARKERS[i % len(pp.CORE_MARKERS)], markersize=4,
                 markeredgecolor="white", markeredgewidth=0.4)
    return s


def prism_label(i):
    return f"prisms {pp.DX_SYMBOL} = {SIZES[i]:.2g}"


def core_label(j):
    return f"core {pp.DX_SYMBOL} = {SIZES[j]:.2g}"


def prism_handles(marker=True):
    return [pp.line_handle(prism_label(i), **{k: v for k, v in prism_style(i, marker).items()
                                               if k in ("color", "marker", "linestyle")})
            for i in range(len(SIZES))]


def line_kind_handles():
    return [pp.line_handle("hanging nodes", MUTED, "-"),
            pp.line_handle("coupled (prisms = core)", MUTED, "--")]


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
CSV_KEYS = ["folder", "approach", "name", "hn", "prism_size", "size", "refinement",
            "prism_norm", "dx_norm", "l_core_norm", "nCells", "n_prism_cells", "iters", "work",
            "converged", "p_res", "cd", "cd_err", "cf_station", "err_station", "err_l1",
            "err_max", "err_tmr", "clock_s", "cpu_h", "host"]
CSV_KEYS += [f"{q}_err_{m}" for q, *_ in an.ERROR_QUANTITIES[1:] for m in ("station", "l1")]


def write_csv(runs, base, path):
    rows = [base] + sorted(runs, key=lambda r: (-r["prism_size"], -r["size"]))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_KEYS)
        for r in rows:
            writer.writerow([r.get(k) for k in CSV_KEYS])


# ---------------------------------------------------------------------------
# matrix
# ---------------------------------------------------------------------------
MATRIX_PANELS = (("err_l1", pp.error_label("cf", l1=True), "error"),
                 ("err_station", r"$\varepsilon_{C_f}(x_{ref})$ [%]", "error"),
                 ("delta99_err_l1", pp.error_label("delta99", l1=True), "error"),
                 ("dstar_err_l1", pp.error_label("dstar", l1=True), "error"),
                 ("theta_err_l1", pp.error_label("theta", l1=True), "error"),
                 ("H_err_l1", pp.error_label("H", l1=True), "error"),
                 ("kcells", r"cells [$10^3$]", "cost"),
                 ("mwork", r"cells $\times$ iterations [$10^6$]", "cost"))


MATRIX_COLS = 3


def fmt_value(key, v):
    if v is None:
        return "-"
    if key == "err_station":
        return f"{v:+.2f}" if abs(v) < 10 else f"{v:+.1f}"
    if key in ("kcells", "mwork"):
        return f"{v:.0f}"
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def matrix_axes(ax, first_col=True):
    n = len(SIZES)
    labels = [f"{s:.2g}" for s in SIZES]
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(f"core {pp.DX_SYMBOL}")
    if first_col:
        ax.set_ylabel(f"prisms {pp.DX_SYMBOL}")
    ax.tick_params(length=0, labelsize=7)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def fig_matrix(runs, path):
    n = len(SIZES)
    n_cols = MATRIX_COLS
    n_rows = -(-len(MATRIX_PANELS) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(pp.REPORT_WIDTH_IN, 2.45 * n_rows),
                             squeeze=False)
    for ax in axes.flat[len(MATRIX_PANELS):]:
        ax.set_axis_off()
    for k, (ax, (key, label, kind)) in enumerate(zip(axes.flat, MATRIX_PANELS)):
        tag = "abcdefghi"[k]
        values = [r[key] for r in runs if r.get(key) is not None]
        norm = hn.ERROR_NORM if kind == "error" else Normalize(0.0, max(values or [1.0]))
        for i in range(n):
            for j in range(i, n):
                r = at(runs, i, j)
                v = None if r is None else r.get(key)
                if v is None:
                    rgb = EMPTY
                elif kind == "error":
                    rgb = hn.ERROR_CMAP(0.85 * norm(max(abs(v), 0.01)))
                else:
                    rgb = hn.COST_CMAP(0.75 * norm(v))
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgb,
                                           edgecolor="white", linewidth=1.5))
                ax.text(j, i, fmt_value(key, v), ha="center", va="center", fontsize=6.5,
                        color=hn.text_color(to_rgb(rgb)))
                if i == j:
                    ax.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, facecolor="none",
                                               edgecolor=INK, linewidth=0.8, zorder=5))
        matrix_axes(ax, first_col=k % n_cols == 0)
        ax.text(-0.5, n - 0.5 + 0.3, f"({tag})  {label}", ha="left", va="top", fontsize=8)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------
def fig_mesh(runs, scales, path):
    n = len(SIZES)
    fig, axes = plt.subplots(n, n, figsize=(pp.REPORT_WIDTH_IN, 1.05 * n + 0.6), squeeze=False)
    ticks = np.arange(5.0, hn.MESH_X[1] / an.X_UNIT + 1e-9, 0.02)
    for i in range(n):
        for j in range(n):
            ax = axes[i][j]
            r = at(runs, i, j) if j >= i else None
            if r is None:
                ax.set_axis_off()
                continue
            hn.draw_mesh(ax, r["case"], scales)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:.2f}" for t in ticks] if i == j else [])
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(core_label(j))
            if i == j:
                ax.set_ylabel(f"prisms {SIZES[i]:.2g}\n" + r"$y/\bar\delta$")
                ax.set_xlabel(pp.X_PLATE_LABEL)
            else:
                ax.set_yticklabels([])
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# errors and cost
# ---------------------------------------------------------------------------
def core_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([f"{s:.2g}" for s in SIZES])
    ax.minorticks_off()
    ax.set_xlim(1.25 * SIZES[0], 0.8 * SIZES[-1])


def draw_lines(ax, runs, xkey, ykey):
    """Coupled runs as a grey band, every prism width as a line from its coupled run
    through its HN runs."""
    ok = [r for r in runs if r.get(xkey) is not None and r.get(ykey) is not None]
    coupled = sorted((r for r in ok if not r["hn"]), key=lambda r: -r["dx_norm"])
    if coupled:
        ax.plot([r[xkey] for r in coupled], [r[ykey] for r in coupled], **COUPLED_LINE)
    for i in range(len(SIZES)):
        sel = [r for r in prism_line(ok, i)]
        if sel:
            ax.plot([r[xkey] for r in sel], [r[ykey] for r in sel], zorder=3, **prism_style(i))


VS_CORE_PANELS = (("err_l1", pp.error_label("cf", l1=True), True),
                  ("err_station", r"$\varepsilon_{C_f}(x_{ref})$ [%]", False),
                  ("delta99_err_l1", pp.error_label("delta99", l1=True), True),
                  ("dstar_err_l1", pp.error_label("dstar", l1=True), True),
                  ("theta_err_l1", pp.error_label("theta", l1=True), True),
                  ("H_err_l1", pp.error_label("H", l1=True), True))


def fig_error_vs_core(runs, path):
    fig, axes = pp.grid_figure(3, 2, row_height=1.6, sharex=True)
    for ax, (key, label, log) in zip(axes.flat, VS_CORE_PANELS):
        draw_lines(ax, runs, "dx_norm", key)
        if log:
            ax.set_yscale("log")
            pp.plain_log_axis(ax)
        else:
            ax.axhline(0, color=MUTED, linewidth=0.7)
        core_axis(ax)
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel(f"core {pp.DX_SYMBOL}")
    handles = prism_handles() + [pp.line_handle("coupled (prisms = core)", **COUPLED_LINE)]
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect, h_pad=0.4, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


ISO_CORE_LINE = dict(color=INK, linestyle=":", linewidth=1.1, zorder=2)


def draw_iso_lines(ax, runs, xkey, ykey):
    """Solid: constant prism width; dotted, labelled at the finest prisms: constant core size."""
    ok = [r for r in runs if r.get(xkey) is not None and r.get(ykey) is not None]
    for j in range(len(SIZES)):
        sel = sorted((r for r in ok if index(r["dx_norm"]) == j), key=lambda r: -r["prism_norm"])
        if len(sel) < 2:
            continue
        ax.plot([r[xkey] for r in sel], [r[ykey] for r in sel], **ISO_CORE_LINE)
        ax.annotate(f"{SIZES[j]:.2g}", (sel[-1][xkey], sel[-1][ykey]), xytext=(5, -9),
                    textcoords="offset points", fontsize=7, color=INK, ha="left")
    for i in range(len(SIZES)):
        sel = prism_line(ok, i)
        if sel:
            ax.plot([r[xkey] for r in sel], [r[ykey] for r in sel], zorder=3, **prism_style(i))


def fig_cost(runs, base, path, log=True):
    fig, axes = pp.grid_figure(1, 2, row_height=2.5, sharey=True)
    for ax, (xkey, label) in zip(axes[0], (("kcells", hn.CELLS_LABEL), ("mwork", hn.WORK_LABEL))):
        draw_iso_lines(ax, runs, xkey, "err_l1")
        if base.get(xkey):
            ax.axvline(base[xkey], **pp.BASELINE_STYLE)
        xmax = max(r[xkey] for r in runs if r.get(xkey))
        if log:
            hn.log_axes(ax)
            ax.set_xlim(None, 1.45 * xmax)
            ax.set_ylim(0.8 * min(r["err_l1"] for r in runs if r.get("err_l1")), None)
        else:
            ax.set_xlim(0, 1.1 * xmax)
            ax.set_ylim(0, None)
        ax.set_xlabel(label)
    axes[0][0].set_ylabel(pp.error_label("cf", l1=True))
    handles = (prism_handles()
               + [pp.line_handle(f"constant core size (label: core {pp.DX_SYMBOL})",
                                 **ISO_CORE_LINE),
                  pp.line_handle("blockMesh reference", INK, "--")])
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# per core size: along the plate, convergence, profiles
# ---------------------------------------------------------------------------
def hn_cores():
    """Core sizes with at least one HN run (all but the coarsest)."""
    return list(range(1, len(SIZES)))


def core_rows(draw, ylabel, path, extras=(), panel=None, xlabel=None, sharey=True):
    """One row per core size, every prism width as a line (draw(ax, run, i_prism))."""
    rows = hn_cores()
    fig, axes = plt.subplots(len(rows), 1, figsize=(pp.REPORT_WIDTH_IN, 1.55 * len(rows) + 0.9),
                             sharex=True, sharey=sharey, squeeze=False)
    for row, j in enumerate(rows):
        ax = axes[row][0]
        for i in range(j + 1):
            r = at(RUNS, i, j)
            if r is not None:
                draw(ax, r, i)
        if panel:
            panel(ax)
    pp.label_grid(axes, [core_label(j) for j in rows], [None], ylabel,
                  xlabel or an.XI_LABEL)
    handles = prism_handles(marker=False) + line_kind_handles() + list(extras)
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect, h_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def line_style(r, i):
    return prism_style(i, marker=False, coupled=not r["hn"])


def fig_error_along_plate(base, key, path):
    def draw(ax, r, i):
        data = an.plate_error(r, base, key)
        if data is not None:
            ax.plot(data[0] / an.X_UNIT, data[1], **line_style(r, i))

    def panel(ax):
        ax.axhline(0, color=MUTED, linewidth=0.7)
        hn.x_crit_line(ax)
        ax.set_xlim(an.PLATE[0] / an.X_UNIT, an.PLATE[1] / an.X_UNIT)

    core_rows(draw, pp.error_label(key), path, sharey=False,
              extras=[pp.line_handle(an.XCRIT, INK, ":")], panel=panel)


def fig_along_plate(base, key, series, ylabel, stack_line, scales, path):
    ylim = an.plate_limits(RUNS + [base], series, key in ("cf", "delta99", "dstar", "theta"))
    if ylim is None:
        return
    ref = series(base)

    def draw(ax, r, i):
        data = series(r)
        if data is not None:
            ax.plot(data[0] / an.X_UNIT, data[1], **line_style(r, i))

    def panel(ax):
        if ref is not None:
            ax.plot(ref[0] / an.X_UNIT, ref[1], **pp.BASELINE_STYLE)
        if stack_line:
            ax.axhline(1e3 * an.stack(N_PRISMS), **pp.STACK_TOP_STYLE)
        ax.set_xlim(*pp.plate_limits(scales))
        ax.set_ylim(*ylim)

    extras = [pp.line_handle("blockMesh reference", INK, "--")]
    if stack_line:
        extras.append(pp.line_handle(pp.STACK_TOP_LABEL, MUTED, ":"))
    core_rows(draw, ylabel, path, extras=extras, panel=panel)


def fig_cd_history(base, path):
    def draw(ax, r, i):
        hist, cd_ref = r.get("cd_history"), base["cd"]
        if hist is not None and cd_ref:
            ax.plot(hist[:, 0], 100.0 * (hist[:, 1] - cd_ref) / cd_ref,
                    **{**line_style(r, i), "linewidth": 0.9})

    def panel(ax):
        ax.axhline(0, color=MUTED, linewidth=0.7)
        ax.set_xlim(0, None)
        ax.set_ylim(hn.CD_HISTORY_FLOOR, None)

    core_rows(draw, pp.error_label("cd"), path, panel=panel, sharey=False, xlabel="iteration")


def fig_profiles(base, quantity, scales, path, profiles):
    _stem, label, value_fn, norm_fn = quantity
    nu, u_inf = scales["nu"], scales["u_inf"]
    rows = hn_cores()
    fig, axes = pp.grid_figure(len(rows), len(hn.STATIONS), row_height=1.6, sharey=True)
    ref_profiles = profiles[str(base["case"])]
    for col, x in enumerate(hn.STATIONS):
        delta = pp.flow_scales(u_inf, nu, x)["delta_L"]
        h = an.stack(N_PRISMS) / delta
        for row, j in enumerate(rows):
            ax = axes[row][col]
            inner = []
            for i in range(j + 1):
                r = at(RUNS, i, j)
                if r is None:
                    continue
                data = hn.profile_deviation(profiles[str(r["case"])].get(x), ref_profiles.get(x),
                                            value_fn, norm_fn, nu, u_inf)
                if data is not None:
                    ax.plot(data[1], data[0] / delta, **line_style(r, i))
                    inner.append(data[1][(data[0] <= delta) & np.isfinite(data[1])])
            if inner and np.concatenate(inner).size:
                lo, hi = np.concatenate(inner).min(), np.concatenate(inner).max()
                pad = 0.08 * max(hi - lo, 0.1)
                ax.set_xlim(min(lo, 0.0) - pad, max(hi, 0.0) + pad)
            ax.axvline(0, color=MUTED, linewidth=0.7)
            ax.axhline(h, **pp.STACK_TOP_STYLE)
            pp.log_y_delta_axis(ax)
            ax.set_ylim(1e-3, 1.1)
    pp.label_grid(axes, [core_label(j) for j in rows], [f"x = {x:g} m" for x in hn.STATIONS],
                  r"$y/\delta_{99}$", label)
    handles = (prism_handles(marker=False) + line_kind_handles()
               + [pp.line_handle(pp.STACK_TOP_LABEL, MUTED, ":")])
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect, h_pad=0.5, w_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# captions
# ---------------------------------------------------------------------------
def captions(scales):
    d = scales["delta_mean"]
    sizes = " / ".join(f"{s:.2g}" for s in SIZES)
    mm = " / ".join(f"{1e3 * s * d:.3g}" for s in SIZES)
    setup = ("SSG/LRR-$\\omega$ (2019, simple diffusion), base schemes, $h^+$ = 548 (40 prisms,"
             " growth ratio 1.17), gmshTri. Prism width and core cell size next to the stack"
             f" $L_\\mathrm{{nom}}/\\bar\\delta$ = {sizes} ({mm} mm). Coupled meshes (prism width ="
             " core size): the gmshTri core-refinement runs. Hanging-node (HN) meshes (gmshTriHN):"
             " structured prism strip, gmsh triangles above it with $2^m$ core faces on every"
             " prism top, $m$ = 1-3 refinement levels.")
    ref = ("Errors relative to the blockMesh reference (40 stack cells matching the prisms,"
           " 60.5k cells); $x_\\mathrm{ref}$ = 0.97 m, L1 errors over 0.1 m $\\le x \\le$ 1.95 m."
           " $\\theta$, $\\delta^*$ and $H$ are integrated up to y = 55 mm.")
    norm = ("$Re_x = U_\\infty x/\\nu$; cell sizes are divided by $\\bar\\delta$ ="
            f" {1e3 * d:.2f} mm, the analytical $\\delta_{{99}}$ averaged over the plate.")
    cost = ("Wall times are not compared (the coupled runs ran on other machines); cells x"
            " iterations is the solver work up to the stop criterion.")
    lines = ("Colour: prism width; solid: HN mesh, dashed: coupled mesh (prism width = core"
             " size).")
    texts = {
        "matrix.png":
            "Prism width (rows) against core cell size next to the stack (columns): (a) L1 $C_f$"
            " error, (b) signed $C_f$ error at $x_\\mathrm{ref}$, (c)-(f) L1 errors of"
            " $\\delta_{99}$, $\\delta^*$, $\\theta$ and $H$, all in %, shaded by magnitude on a"
            " log scale (0.01-30 %); (g) cells, (h) cells x iterations to the stop criterion,"
            " shaded linearly. Framed diagonal: coupled meshes; above it: HN meshes. "
            + setup + " " + ref + " " + cost,
        "mesh.png":
            "Meshes at the prism-stack top, 1 m $\\le x \\le$ 1.0125 m, in the layout of the"
            " matrix: rows prism width, columns core size; diagonal coupled, above it HN. "
            + setup + " " + norm,
        "error_vs_core.png":
            "L1 errors of $C_f$, $\\delta_{99}$, $\\delta^*$, $\\theta$ and $H$ and the signed"
            " $C_f$ error at $x_\\mathrm{ref}$ over the core size next to the stack. One line per"
            " prism width, starting at its coupled mesh and running through its HN meshes; grey"
            " band: the coupled meshes. " + setup + " " + ref + " " + norm,
        "cost.png":
            "L1 skin-friction error over the number of cells (a) and over cells x iterations to"
            " the stop criterion (b). Iso-lines through the mesh matrix: solid, coloured by"
            " prism width: constant prism width; dotted, labelled with the core"
            " $L_\\mathrm{nom}/\\bar\\delta$ at the finest prisms: constant core size (and thus"
            " constant $L_\\mathrm{core}$). Coupled meshes are where both lines of the same size"
            " meet. Black dashed: blockMesh reference. "
            + setup + " " + ref + " " + cost,
        "cost_linear.png":
            "As cost.png, with linear axes starting at zero. " + setup + " " + ref + " " + cost,
        "convergence/cd_history.png":
            "Drag-coefficient deviation from the converged blockMesh value over the iterations,"
            " until the stop criterion; one row per core size. The start-up transient below"
            f" {hn.CD_HISTORY_FLOOR:g} % is cut off. " + lines + " " + setup,
    }
    for key, _sym in an.ERROR_QUANTITIES:
        texts[f"error_along_plate/{key}.png"] = (
            f"Signed error of {hn.QUANTITY[key]} relative to the blockMesh reference along the"
            " plate; one row per core size. " + lines + " Dotted: $x_\\mathrm{crit}$, where the"
            " analytical $\\delta_{99}$ reaches the stack height. " + setup + " " + ref)
    for key, *_ in an.ALONG_PLATE:
        texts[f"along_plate/{key}.png"] = (
            f"{hn.QUANTITY[key][0].upper() + hn.QUANTITY[key][1:]} along the plate; one row per"
            " core size. " + lines + " Black dashed: blockMesh reference"
            + ("; dotted: prism-stack top" if key == "delta99" else "") + ". " + setup + " "
            + norm)
    for stem, *_ in hn.PROFILE_QUANTITIES:
        texts[f"profiles/{stem}.png"] = (
            f"Deviation of {hn.PROFILE_TEXT[stem]} from the blockMesh reference at three"
            " stations; one row per core size. Wall distance over the analytical $\\delta_{99}$"
            " at the station; the profiles are sampled on the line through the station and"
            " interpolated onto the blockMesh sample points (log y). The value axis covers"
            " $y \\le \\delta_{99}$. " + lines + " Dotted: prism-stack top. " + setup)
    return texts


def write_captions(texts, path):
    lines = ["# Caption drafts - comparison/hanging_nodes_matrix", ""]
    for name, text in texts.items():
        lines += [f"## {name}", "", text, ""]
    path.write_text("\n".join(lines))


RUNS = []


def main():
    for sub in ("error_along_plate", "along_plate", "profiles", "convergence"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    runs, base = load()
    if not any(r["hn"] for r in runs):
        print("[error] no hanging-node runs found")
        return 1
    RUNS[:] = runs
    scales = an.SCALES
    write_csv(runs, base, OUT / "hn_matrix.csv")
    fig_matrix(runs, OUT / "matrix.png")
    fig_mesh(runs, scales, OUT / "mesh.png")
    fig_error_vs_core(runs, OUT / "error_vs_core.png")
    fig_cost(runs, base, OUT / "cost.png")
    fig_cost(runs, base, OUT / "cost_linear.png", log=False)
    for key, _sym in an.ERROR_QUANTITIES:
        fig_error_along_plate(base, key, OUT / "error_along_plate" / f"{key}.png")
    for key, series, ylabel, stack_line in an.ALONG_PLATE:
        fig_along_plate(base, key, series, ylabel, stack_line, scales,
                        OUT / "along_plate" / f"{key}.png")
    profiles = {str(r["case"]): pv.read_run_profiles(r["case"]) for r in runs + [base]}
    for quantity in hn.PROFILE_QUANTITIES:
        fig_profiles(base, quantity, scales, OUT / "profiles" / f"{quantity[0]}.png", profiles)
    fig_cd_history(base, OUT / "convergence" / "cd_history.png")
    write_captions(captions(scales), OUT / "CAPTIONS.md")
    print(f"wrote {OUT}  ({len(runs)} runs, {sum(r['hn'] for r in runs)} HN)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
