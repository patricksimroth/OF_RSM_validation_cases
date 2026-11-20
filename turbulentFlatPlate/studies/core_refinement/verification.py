#!/usr/bin/env python3
"""Report figures of Section 3.3 (verification on the reference mesh), compared with CFL3D (TMR).

    .venv/bin/python3 turbulentFlatPlate/studies/core_refinement/verification.py

PNGs go to results/turbulentFlatPlate/comparison/verification/, the same figures as PDF to
documentation/report_latex/bilder/verification_<name>.pdf.

grid_convergence.png  stock SA on the blockMesh family (studies/grid_SA_*): C_f(x = 0.97) and C_D
                      over h = N^-1/2, with CFL3D SA on the TMR grids
cf_along_plate.png    C_f(x) of SALSA and SA (vs CFL3D SA) and SSG/LRR (vs CFL3D SSG/LRR-w2012) on
                      the reference mesh, with the composite profile of _bl_theory
profile_<q>.png       u+, nu_t/nu, R_ij/u_tau^2 and omega nu/u_tau^2 at the TMR station x = 0.97008
thickness.png         delta99 and theta along the plate, with the composite profile and CFL3D at
                      x = 0.97 and 1.90 m (integrated from the TMR velocity profiles)
iterative_convergence_<model>.png  initial residuals of every equation and C_D relative to its
                      final value over the iterations of the SALSA and SSG/LRR reference runs

Profiles are the cell values of the cell column at the station, sampled from the archived fields
by postProcess in a throw-away shadow case and cached in <out>/_cache/.  delta99 comes from
boundary_layer/delta99.csv (bl_thickness.py) and theta from the cell-centroid profiles of
prism_coverage.py, as in analyze.py.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CASE = REPO / "turbulentFlatPlate"
sys.path.insert(0, str(CASE / "_postProcessing"))
import _bl_theory as bl  # noqa: E402
import _pp_common as pp  # noqa: E402
import prism_coverage as pcov  # noqa: E402

RESULTS = REPO / "results" / "turbulentFlatPlate"
OUT = RESULTS / "comparison" / "verification"
CACHE = OUT / "_cache"
VAL = CASE / "_validation_data"
BILDER = REPO / "documentation" / "report_latex" / "bilder"
BASHRC = "/usr/lib/openfoam/openfoam2512/etc/bashrc"

REFERENCE_TAG = "blockMesh_dxSymmetryLE0p0005574_gradingX30_n_x420_n_x_symmetry64"
RUNS = {"SALSA": RESULTS / "SALSA" / "_rundata" / f"SpalartAllmarasSALSA__{REFERENCE_TAG}",
        "SSGLRR": RESULTS / "SSGLRR" / "_rundata" / f"SSGLRROmega2019__{REFERENCE_TAG}"}
SA_STUDIES = ("grid_SA_coarse", "grid_SA_L2", "grid_SA_L1")

U_INF, RHO_INF, MU = 69.4, 1.274486, 1.769e-05
NU = MU / RHO_INF
Q_INF = 0.5 * RHO_INF * U_INF ** 2
RE_PER_M = U_INF / NU
STATION = 0.970084071
# CFL3D's lift/drag reference is the plate length 2 m x unit span; integralCf uses Aref 0.1 m^2
# for the 0.2 m^2 wall (open issue 1), hence the factor.
CD_AREF_FACTOR = 0.1 / 0.2

COLORS = {"SALSA": "#1f4e79", "SSGLRR": "#b5651d", "SA": "#5b9bd5"}
LABELS = {"SALSA": "SALSA", "SSGLRR": "SSG/LRR", "SA": "SA"}
CFL3D_STYLE = dict(color=pp.INK, linestyle="--", linewidth=1.1)
THEORY_STYLE = dict(color=pp.MUTED, linestyle=":", linewidth=1.2)
COMPONENTS = (("R_xx", r"$R_{xx}$", "#d62728"), ("R_yy", r"$R_{yy}$", "#2ca02c"),
              ("R_zz", r"$R_{zz}$", "#9467bd"), ("R_xy", r"$-R_{xy}$", "#ff7f0e"))

CAPTIONS = {
    "grid_convergence": (
        "Skin friction coefficient at $x = \\unit[0.97]{m}$ (a) and drag coefficient (b) of the "
        "SA model over the grid spacing $h = N^{-1/2}$, with $N$ the number of cells: OpenFOAM on "
        "the reference mesh and three coarser versions of it (each halving the cell count per "
        "direction and doubling the first cell), CFL3D on the five TMR grids. The finest "
        "OpenFOAM point is the reference mesh."),
    "cf_along_plate": (
        "Skin friction coefficient along the plate on the reference mesh: SALSA and the stock SA "
        "model of OpenFOAM against CFL3D SA (a), SSG/LRR-$\\omega$ against CFL3D "
        "SSG/LRR-RSM-w2012 (b), both CFL3D results on the finest TMR grid; dotted: composite "
        "velocity profile with the momentum integral equation."),
    "profile_uplus": (
        "Mean velocity in wall units at $x = \\unit[0.97]{m}$ on the reference mesh, against CFL3D "
        "on the finest TMR grid; dotted: $u^+ = y^+$ and the log law with $\\kappa = 0.41$ and "
        "$B = 5.0$."),
    "profile_nut": (
        "Eddy viscosity at $x = \\unit[0.97]{m}$ of SALSA and the stock SA model on the reference "
        "mesh, against CFL3D SA on the finest TMR grid."),
    "profile_rij": (
        "Reynolds stresses in wall units at $x = \\unit[0.97]{m}$ of the SSG/LRR-$\\omega$ model on "
        "the reference mesh (solid), against CFL3D SSG/LRR-RSM-w2012 on the finest TMR grid "
        "(dashed)."),
    "profile_omega": (
        "Specific dissipation rate in wall units at $x = \\unit[0.97]{m}$ of the SSG/LRR-$\\omega$ "
        "model on the reference mesh, against CFL3D SSG/LRR-RSM-w2012 on the finest TMR grid."),
    "thickness": (
        "Boundary layer thickness (a) and momentum thickness (b) along the plate on the reference "
        "mesh; dotted: composite velocity profile with the momentum integral equation; markers: "
        "CFL3D on the finest TMR grid at $x = \\unit[0.97]{m}$ and $x = \\unit[1.90]{m}$, "
        "integrated from its velocity profiles with the same edge velocity at "
        "$y = \\unit[55]{mm}$."),
    "iterative_convergence_salsa": (
        "Iterative convergence of SALSA on the reference mesh: initial residuals of all solved "
        "equations (a) and deviation of the drag coefficient from its value after 5000 "
        "iterations (b). The run starts from the mapped solution of a mesh with a coarser "
        "leading edge; the stop criterion ends it after 1102 iterations, and it is continued "
        "without the stop criterion for this figure."),
    "iterative_convergence_ssglrr": (
        "Iterative convergence of SSG/LRR-$\\omega$ on the reference mesh: initial residuals of all solved "
        "equations (a) and deviation of the drag coefficient from its value after 5000 "
        "iterations (b). The run starts from the mapped solution of a mesh with a coarser "
        "leading edge; the stop criterion ends it after 1102 iterations, and it is continued "
        "without the stop criterion for this figure."),
}


def latest_time(run):
    times = [p for p in run.iterdir() if p.is_dir() and p.name.replace(".", "", 1).isdigit()
             and float(p.name) > 0]
    return max(times, key=lambda p: float(p.name))


def wall_cf(run):
    path = sorted((run / "postProcessing" / "samplePlate").glob("*/wallShearStress_bottomWall.raw"),
                  key=lambda p: float(p.parent.name))[-1]
    data = np.loadtxt(path)
    order = np.argsort(data[:, 0])
    return data[order, 0], -data[order, 3] / Q_INF


def drag_coefficient(run):
    path = sorted((run / "postProcessing" / "integralCf").glob("*/coefficient.dat"),
                  key=lambda p: float(p.parent.name))[-1]
    return float(np.loadtxt(path, comments="#", ndmin=2)[-1, 1]) * CD_AREF_FACTOR


def n_cells(run):
    for line in open(run / "log.checkMesh"):
        if line.strip().startswith("cells:"):
            return int(line.split()[1])
    raise RuntimeError(f"no cell count in {run}/log.checkMesh")


CONTROL_DICT = """FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application rhoSimpleFoam;
startFrom latestTime; startTime 0; stopAt endTime; endTime 1e9; deltaT 1;
writeControl timeStep; writeInterval 1000000;
libs ("libturbulenceModels.so" "libcompressibleTurbulenceModels.so");
functions
{{
    station
    {{
        type sets; libs (sampling); interpolationScheme cell; setFormat raw;
        fields ({fields});
        sets
        {{
            station_profile {{ type midPoint; axis y; start ({x} 1e-12 0.05); end ({x} 0.15 0.05); }}
        }}
    }}
}}
"""


def sample_station(run):
    """{column: ndarray} of the cell column at STATION, cached per archived run."""
    latest = latest_time(run)
    cache = CACHE / f"{run.parent.parent.name}__{run.name}.npz"
    if cache.exists() and cache.stat().st_mtime > latest.stat().st_mtime or (
            not pp.extracting() and pp.use_stale([cache], f"{run.parent.parent.name}/{run.name}")):
        with np.load(cache) as data:
            return {key: data[key] for key in data.files}
    if not pp.extracting():
        raise RuntimeError(f"no cached station profile for {run} ({pp.STAGE_ENV}=plot)")
    fields = [f for f in ("rho", "U", "nut", "nuTilda", "omega", "k", "R") if (latest / f).exists()]
    with tempfile.TemporaryDirectory() as tmp:
        shadow = Path(tmp)
        (shadow / "constant").symlink_to(run / "constant")
        time_dir = shadow / latest.name
        time_dir.mkdir()
        for entry in latest.iterdir():
            if entry.is_dir():
                shutil.copytree(entry, time_dir / entry.name)
            else:
                (time_dir / entry.name).symlink_to(entry)
        (shadow / "system").mkdir()
        for name in ("fvSchemes", "fvSolution"):
            shutil.copy2(run / "system" / name, shadow / "system" / name)
        (shadow / "system" / "controlDict").write_text(
            CONTROL_DICT.format(fields=" ".join(fields), x=STATION))
        log = shadow / "log.postProcess"
        cmd = (f"source {BASHRC} >/dev/null 2>&1; postProcess -case {shadow} -latestTime "
               f"-fields '({' '.join(fields)})' > {log} 2>&1")
        if subprocess.run(["bash", "-c", cmd]).returncode != 0:
            raise RuntimeError(f"postProcess failed for {run}:\n{log.read_text()[-2000:]}")
        files = list((shadow / "postProcessing" / "station").glob("*/station_profile_*.xy"))
        if len(files) != 1:
            raise RuntimeError(f"expected one sampled set for {run}, got {files}")
        columns, arr = pp.read_profile_set(files[0])
        if columns is None:
            raise RuntimeError(f"unreadable sampled set {files[0]}")
    profile = {name: arr[:, i] for i, name in enumerate(columns)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **profile)
    return profile


def wall_units(run, profile):
    """u_tau, nu_w at STATION from the wall shear and the first-cell density."""
    x, cf = wall_cf(run)
    rho_w = profile["rho"][0] if "rho" in profile else RHO_INF
    u_tau = np.sqrt(np.interp(STATION, x, cf) * Q_INF / rho_w)
    return u_tau, MU / rho_w


def tmr_zone(name, zone=None):
    zones = pp.parse_tecplot_zones(VAL / name)
    if zone is None:
        return next(iter(zones.values()))
    return next(v for k, v in zones.items() if k.replace(" ", "") == zone)


def cfl3d_cf(name):
    arr = tmr_zone(name, "CFL3D")
    return arr[:, 0], arr[:, 1]


def sa_levels():
    runs = []
    for study in SA_STUDIES:
        runs += sorted((RESULTS / study / "_rundata").glob("SpalartAllmaras__*"))
    return sorted((r for r in runs if (r / "log.checkMesh").exists()), key=n_cells)


def fig_grid_convergence(plt, sa_runs):
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.5))
    h = np.array([n_cells(r) ** -0.5 for r in sa_runs])
    cf = np.array([np.interp(STATION, *wall_cf(r)) for r in sa_runs])
    cd = np.array([drag_coefficient(r) for r in sa_runs])
    tmr_cf = tmr_zone("tmr_cf_convergence_sa.dat", "CFL3D")
    tmr_cd = tmr_zone("tmr_drag_convergence_sa.dat", "CFL3D")
    for ax, ours, tmr, sym in ((axes[0], cf, tmr_cf, r"$C_f$ at $x = 0.97$ m"),
                               (axes[1], cd, tmr_cd, r"$C_d$")):
        ax.plot(tmr[:, 2], 1e3 * tmr[:, 3], marker="s", markersize=4, markerfacecolor="white",
                **CFL3D_STYLE)
        ax.plot(h, 1e3 * ours, marker="o", markersize=4, color=COLORS["SA"])
        ax.set_xlim(0, 0.037)
        ax.set_xlabel(r"$h = N^{-1/2}$")
        ax.set_ylabel(sym + r" $\times 10^3$")
    for ax, letter in zip(axes, "ab"):
        ax.text(0.03, 0.94, f"({letter})", transform=ax.transAxes, va="top")
    rect = pp.legend_below(fig, [pp.line_handle("SA, OpenFOAM", COLORS["SA"], marker="o"),
                                 pp.line_handle("SA, CFL3D", pp.INK, "--", marker="s")])
    fig.tight_layout(rect=rect)
    return fig


def fig_cf_along_plate(plt, sa_ref):
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.7), sharey=True)
    sol = bl.solve_plate()
    x_th = sol["re_x"] / RE_PER_M
    keep = x_th <= 2.0
    x_th, cf_th = x_th[keep], sol["cf"][keep]
    columns = (("tmr_cf_plate.dat", [("SALSA", RUNS["SALSA"])] + ([("SA", sa_ref)] if sa_ref else [])),
               ("tmr_cf_plate_ssglrrrsm.dat", [("SSGLRR", RUNS["SSGLRR"])]))
    for ax, letter, (ref_name, members) in zip(axes, "ab", columns):
        x_ref, cf_ref = cfl3d_cf(ref_name)
        ax.plot(x_ref, 1e3 * cf_ref, **CFL3D_STYLE)
        ax.plot(x_th, 1e3 * cf_th, **THEORY_STYLE)
        for key, run in members:
            x, cf = wall_cf(run)
            m = x < 1.99
            ax.plot(x[m], 1e3 * cf[m], color=COLORS[key])
        ax.set_ylim(2.0, 7.0)
        ax.set_xlim(0, 2)
        ax.set_xlabel(r"$x$ [m]")
        ax.text(0.97, 0.94, f"({letter})", transform=ax.transAxes, va="top", ha="right")
    axes[0].set_ylabel(r"$C_f \times 10^3$")
    handles = [pp.line_handle("SALSA", COLORS["SALSA"])]
    if sa_ref:
        handles.append(pp.line_handle("SA", COLORS["SA"]))
    handles += [pp.line_handle("SSG/LRR", COLORS["SSGLRR"]),
                pp.line_handle("CFL3D", pp.INK, "--"),
                pp.line_handle("composite profile", pp.MUTED, ":")]
    rect = pp.legend_below(fig, handles, ncol=len(handles))
    fig.tight_layout(rect=rect)
    return fig


def cfl3d_wall_units(cf_name):
    x, cf = cfl3d_cf(cf_name)
    return U_INF * np.sqrt(0.5 * np.interp(STATION, x, cf)), NU


def station_data(sa_ref):
    runs = dict(RUNS, **({"SA": sa_ref} if sa_ref else {}))
    data = {}
    for key, run in runs.items():
        prof = sample_station(run)
        u_tau, nu_w = wall_units(run, prof)
        data[key] = (prof, u_tau, nu_w, prof["y"] * u_tau / nu_w)
    return data


def profile_axes(plt):
    fig, ax = plt.subplots(figsize=(0.62 * pp.REPORT_WIDTH_IN, 2.6))
    ax.set_xscale("log")
    ax.set_xlim(0.1, 1e4)
    pp.plain_log_axis(ax, axis="x", subs=(1.0,))
    ax.set_xlabel(r"$y^+$")
    return fig, ax


def finish(fig, handles, ncol=3):
    rect = pp.legend_below(fig, handles, ncol=ncol)
    fig.tight_layout(rect=rect)
    return fig


def fig_uplus(plt, data):
    fig, ax = profile_axes(plt)
    for name, style in (("tmr_uplus_sa.dat", CFL3D_STYLE),
                        ("tmr_uplus_ssglrrrsm.dat", dict(CFL3D_STYLE, linestyle="-."))):
        arr = tmr_zone(name, "x=0.97008")
        ax.plot(10 ** arr[:, 0], arr[:, 1], **style)
    yp = np.logspace(-1, 4, 200)
    ax.plot(yp[yp < 12], yp[yp < 12], **THEORY_STYLE)
    ax.plot(yp[yp > 10], np.log(yp[yp > 10]) / 0.41 + 5.0, **THEORY_STYLE)
    for key, (prof, u_tau, _, yplus) in data.items():
        ax.plot(yplus, prof["Ux"] / u_tau, color=COLORS[key])
    ax.set_ylabel(r"$u^+$")
    ax.set_ylim(0, 30)
    handles = [pp.line_handle(LABELS[k], COLORS[k]) for k in ("SALSA", "SA", "SSGLRR") if k in data]
    handles += [pp.line_handle("CFL3D SA", pp.INK, "--"), pp.line_handle("CFL3D SSG/LRR", pp.INK, "-."),
                pp.line_handle("law of the wall", pp.MUTED, ":")]
    return finish(fig, handles)


def fig_nut(plt, data):
    fig, ax = profile_axes(plt)
    u_tau_sa, nu_sa = cfl3d_wall_units("tmr_cf_plate.dat")
    arr = tmr_zone("tmr_nut_sa.dat", "x=0.97008")
    ax.plot(arr[:, 0] * u_tau_sa / nu_sa, arr[:, 1] / nu_sa, **CFL3D_STYLE)
    keys = [k for k in ("SALSA", "SA") if k in data]
    for key in keys:
        prof, _, nu_w, yplus = data[key]
        ax.plot(yplus, prof["nut"] / nu_w, color=COLORS[key])
    ax.set_ylabel(r"$\nu_t/\nu$")
    handles = [pp.line_handle(LABELS[k], COLORS[k]) for k in keys]
    return finish(fig, handles + [pp.line_handle("CFL3D SA", pp.INK, "--")])


def cfl3d_ssglrr():
    u_tau, nu = cfl3d_wall_units("tmr_cf_plate_ssglrrrsm.dat")
    arr = tmr_zone("tmr_rstress_ssglrrrsm.dat", "x=0.97008")
    tmr = dict(zip(("y", "R_xx", "R_yy", "R_zz", "R_xy", "omega"), arr.T))
    return tmr, u_tau, nu, tmr["y"] * u_tau / nu


def fig_rij(plt, data):
    fig, ax = profile_axes(plt)
    tmr, u_tau_c, _, yplus_c = cfl3d_ssglrr()
    prof, u_tau, _, yplus = data["SSGLRR"]
    for comp, _, color in COMPONENTS:
        sign = -1.0 if comp == "R_xy" else 1.0
        ax.plot(yplus_c, sign * tmr[comp] / u_tau_c ** 2, color=color, linestyle="--", linewidth=1.1)
        ax.plot(yplus, sign * prof[comp] / u_tau ** 2, color=color)
    ax.set_ylabel(r"$R_{ij}/u_\tau^2$")
    handles = [pp.line_handle(label, color) for _, label, color in COMPONENTS]
    handles += [pp.line_handle("SSG/LRR", pp.INK), pp.line_handle("CFL3D SSG/LRR", pp.INK, "--")]
    return finish(fig, handles)


def fig_omega(plt, data):
    fig, ax = profile_axes(plt)
    tmr, u_tau_c, nu_c, yplus_c = cfl3d_ssglrr()
    prof, u_tau, nu_w, yplus = data["SSGLRR"]
    ax.plot(yplus_c, tmr["omega"] * nu_c / u_tau_c ** 2, **CFL3D_STYLE)
    ax.plot(yplus, prof["omega"] * nu_w / u_tau ** 2, color=COLORS["SSGLRR"])
    ax.set_yscale("log")
    ax.set_ylabel(r"$\omega\,\nu/u_\tau^2$")
    return finish(fig, [pp.line_handle("SSG/LRR", COLORS["SSGLRR"]),
                        pp.line_handle("CFL3D SSG/LRR", pp.INK, "--")])


def thickness_data(run):
    """x, delta99 (bl_thickness) and x, theta (prism_coverage cell profiles) of one run."""
    out_dir = RESULTS / run.parent.parent.name / run.name / "boundary_layer"
    d99 = np.loadtxt(out_dir / "delta99.csv", delimiter=",", skiprows=1)
    cells = out_dir / pcov.CACHE_NAME
    if not cells.is_file():
        raise RuntimeError(f"no cell profiles for {run} - run run_postpro.sh on its study "
                           f"(prism_coverage) first")
    field = dict(np.load(cells))
    return (d99[:, 0], d99[:, 1]), (field["x"], pcov.integrals(field)[:, 2])


def cfl3d_thickness(name):
    """{x: (delta99, theta)} from a TMR velocity profile file, edge velocity at Y_FREE."""
    out = {}
    trap = getattr(np, "trapezoid", None) or np.trapz
    for zone, arr in pp.parse_tecplot_zones(VAL / name).items():
        u, y = arr[:, 0], arr[:, 1]
        ue = float(np.interp(pcov.Y_FREE, y, u))
        k = int(np.argmax(u >= 0.99 * ue))
        d99 = y[k - 1] + (0.99 * ue - u[k - 1]) * (y[k] - y[k - 1]) / (u[k] - u[k - 1])
        yq = np.concatenate([[0.0], np.logspace(-7, np.log10(pcov.Y_FREE), 4000)])
        r = np.interp(yq, y, u) / ue
        out[float(zone.split("=")[-1])] = (d99, trap(r * (1 - r), yq))
    return out


def fig_thickness(plt, sa_ref):
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.7))
    sol = bl.solve_plate()
    x_th = sol["re_x"] / RE_PER_M
    keep = x_th <= 2.0
    theory = (sol["re_d99"][keep] / RE_PER_M, sol["re_theta"][keep] / RE_PER_M)
    runs = dict(RUNS, **({"SA": sa_ref} if sa_ref else {}))
    for key in ("SALSA", "SA", "SSGLRR"):
        if key not in runs:
            continue
        for ax, (x, q) in zip(axes, thickness_data(runs[key])):
            ax.plot(x, 1e3 * q, color=COLORS[key])
    for ax, q in zip(axes, theory):
        ax.plot(x_th[keep], 1e3 * q, **THEORY_STYLE)
    for name, marker in (("tmr_u_sa.dat", "s"), ("tmr_u_ssglrrrsm.dat", "D")):
        for x, values in cfl3d_thickness(name).items():
            for ax, q in zip(axes, values):
                ax.plot([x], [1e3 * q], marker=marker, markersize=4, linestyle="none",
                        markerfacecolor="white", color=pp.INK, zorder=6)
    for ax, letter, label in zip(axes, "ab", (r"$\delta_{99}$ [mm]", r"$\theta$ [mm]")):
        ax.set_xlim(0, 2)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$x$ [m]")
        ax.set_ylabel(label)
        ax.text(0.03, 0.94, f"({letter})", transform=ax.transAxes, va="top")
    handles = [pp.line_handle(LABELS[k], COLORS[k]) for k in ("SALSA", "SA", "SSGLRR") if k in runs]
    handles += [pp.line_handle("composite profile", pp.MUTED, ":"),
                _marker_handle("CFL3D SA", "s"), _marker_handle("CFL3D SSG/LRR", "D")]
    rect = pp.legend_below(fig, handles, ncol=3)
    fig.tight_layout(rect=rect)
    return fig


def _marker_handle(label, marker):
    from matplotlib.lines import Line2D

    return Line2D([], [], color=pp.INK, linestyle="none", marker=marker, markersize=4,
                  markerfacecolor="white", label=label)


EQUATIONS = (("Ux", r"$u_x$", "#1f77b4"), ("Uy", r"$u_y$", "#17becf"), ("e", r"$e$", "#8c564b"),
             ("p", r"$p$", "#0b0b0b"), ("nuTilda", r"$\tilde\nu$", "#2ca02c"),
             ("omega", r"$\omega$", "#2ca02c"), ("Rxx", r"$R_{xx}$", "#d62728"),
             ("Rxy", r"$R_{xy}$", "#ff7f0e"), ("Ryy", r"$R_{yy}$", "#9467bd"),
             ("Rzz", r"$R_{zz}$", "#e377c2"))


def solver_logs(run, key):
    """The archived solver log plus, if present, the log of its continuation without the stop
    criterion (_continuation/<key>/log.rhoSimpleFoam, restarted from the archived last time)."""
    logs = [run / "log.rhoSimpleFoam"]
    continuation = OUT / "_continuation" / key / "log.rhoSimpleFoam"
    return logs + ([continuation] if continuation.exists() else [])


def log_lines(logs):
    for path in logs:
        yield from open(path)


def log_residuals(logs):
    """{equation: (iterations, initial residuals)} of every equation in the solver logs."""
    out, current, seen = {}, None, set()
    for line in log_lines(logs):
        if line.startswith("Time = "):
            current, seen = float(line.split()[2]), set()
        elif current is not None and "Solving for " in line and "Initial residual" in line:
            field = line.split("Solving for ")[1].split(",")[0]
            if field in seen:
                continue
            seen.add(field)
            value = float(line.split("Initial residual = ")[1].split(",")[0])
            out.setdefault(field, ([], []))
            out[field][0].append(current)
            out[field][1].append(value)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


def drag_history(logs):
    """Iteration and C_D of every iteration, from the forceCoeffs lines of the solver logs."""
    it, cd, current = [], [], None
    for line in log_lines(logs):
        if line.startswith("Time = "):
            current = float(line.split()[2])
        elif current is not None and line.strip().startswith("Cd:"):
            it.append(current)
            cd.append(float(line.split()[1]) * CD_AREF_FACTOR)
            current = None
    return np.array(it), np.array(cd)


def fig_iterative_convergence(plt, key):
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.7))
    logs = solver_logs(RUNS[key], key)
    residuals = log_residuals(logs)
    handles = []
    for field, label, color in EQUATIONS:
        if field in residuals:
            axes[0].plot(*residuals[field], color=color, linewidth=0.8)
            handles.append(pp.line_handle(label, color))
    it, cd = drag_history(logs)
    axes[1].plot(it, 100 * (cd / cd[-1] - 1), color=pp.INK, linewidth=0.9)
    axes[1].axhline(0, color=pp.EDGE, linewidth=0.6)
    axes[0].set_ylabel("initial residual")
    axes[1].set_ylabel(r"$(C_d - C_{d,\mathrm{final}})/C_{d,\mathrm{final}}$ [%]")
    axes[0].set_yscale("log")
    for ax, letter in zip(axes, "ab"):
        ax.set_xlim(0, None)
        ax.set_xlabel("iteration $n$")
        ax.text(0.97, 0.94, f"({letter})", transform=ax.transAxes, va="top", ha="right")
    rect = pp.legend_below(fig, handles, ncol=min(len(handles), 5))
    fig.tight_layout(rect=rect)
    return fig

def write_captions():
    lines = ["# Captions: Section 3.3 verification figures", ""]
    for name, text in CAPTIONS.items():
        lines += [f"## {name}.png", "", text, ""]
    (OUT / "CAPTIONS.md").write_text("\n".join(lines))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pp.report_style()
    OUT.mkdir(parents=True, exist_ok=True)
    sa_runs = sa_levels()
    sa_ref = next((r for r in sa_runs if r.name.endswith(REFERENCE_TAG)), None)
    print(f"SA levels: {[n_cells(r) for r in sa_runs]}; reference run: {sa_ref is not None}")
    data = station_data(sa_ref)
    figures = {"cf_along_plate": lambda: fig_cf_along_plate(plt, sa_ref),
               "profile_uplus": lambda: fig_uplus(plt, data),
               "profile_nut": lambda: fig_nut(plt, data),
               "profile_rij": lambda: fig_rij(plt, data),
               "profile_omega": lambda: fig_omega(plt, data),
               "thickness": lambda: fig_thickness(plt, sa_ref),
               "iterative_convergence_salsa": lambda: fig_iterative_convergence(plt, "SALSA"),
               "iterative_convergence_ssglrr": lambda: fig_iterative_convergence(plt, "SSGLRR")}
    if sa_runs:
        figures["grid_convergence"] = lambda: fig_grid_convergence(plt, sa_runs)
    for name, make in figures.items():
        fig = make()
        fig.savefig(OUT / f"{name}.png")
        if BILDER.is_dir():
            fig.savefig(BILDER / f"verification_{name}.pdf")
        plt.close(fig)
        print(f"  wrote {OUT / name}.png")
    write_captions()


if __name__ == "__main__":
    main()
