#!/usr/bin/env python3
"""Report figures of Section 3.3 (verification on the reference mesh), compared with CFL3D (TMR).

    .venv/bin/python3 turbulentFlatPlate/studies/core_refinement/verification.py [figure ...]

Without arguments every figure is drawn, otherwise only the named ones. PNGs go to results/turbulentFlatPlate/comparison/verification/, the same figures as PDF to
documentation/report_latex/bilder/verification_<name>.pdf.

grid_convergence.png  stock SA on the blockMesh family (studies/grid_SA_*): C_f(x = 0.97) and C_D
                      over h = N^-1/2, with CFL3D SA on the TMR grids, both based on the edge
                      velocity at y = Y_FREE (fixed-U inlet + closed top accelerate our outer flow,
                      CFL3D's lies slightly below U_inf); CFL3D's U_e from tmr_u_sa.dat
cf_along_plate.png    C_f(x) of SALSA and SA (vs CFL3D SA) and SSG/LRR (vs CFL3D SSG/LRR-w2012) on
                      the reference mesh, with the composite profile of _bl_theory
profile_<q>.png       u+, nu_t/nu, R_ij/u_tau^2 and omega nu/u_tau^2 at the TMR station x = 0.97008
thickness.png         delta99 and theta along the plate, with the composite profile and CFL3D at
                      x = 0.97 and 1.90 m (integrated from the TMR velocity profiles)
iterative_convergence_<model>.png  initial residuals of every equation and C_D relative to its
                      final value over the iterations of the SALSA and SSG/LRR reference runs
contours.png          R_ij/u_tau^2 and omega nu/u_tau^2 over the plate: CFL3D SSG/LRR-w2012 field
                      (_validation_data/tmr_contours_cfl3d_ssglrrrsm.dat.zip, the TMR download) as
                      filled bands, SSG/LRR on the reference mesh as contour lines at the band edges

Profiles are the cell values of the cell column at the station, sampled from the archived fields
by postProcess in a throw-away shadow case and cached in <out>/_cache/.  delta99 comes from
boundary_layer/delta99.csv (bl_thickness.py) and theta from the cell-centroid profiles of
prism_coverage.py, as in analyze.py.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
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
SUPPORTING = RESULTS / "comparison" / "supporting_studies"
VAL = CASE / "_validation_data"
BILDER = REPO / "documentation" / "report_latex" / "bilder"
BASHRC = "/usr/lib/openfoam/openfoam2512/etc/bashrc"

REFERENCE_TAG = "blockMesh_dxSymmetryLE0p0005574_gradingX30_n_x420_n_x_symmetry64"
RUNS = {"SALSA": RESULTS / "SALSA" / "_rundata" / f"SpalartAllmarasSALSA__{REFERENCE_TAG}",
        "SSGLRR": (RESULTS / "SSGLRR" / "_fine_blockMesh" / "_rundata"
                   / f"SSGLRROmega2019__{REFERENCE_TAG}")}
SA_STUDIES = ("grid_SA_coarse", "grid_SA_L2", "grid_SA_L1")

U_INF, RHO_INF, MU = 69.4, 1.274486, 1.769e-05
NU = MU / RHO_INF
Q_INF = 0.5 * RHO_INF * U_INF ** 2
RE_PER_M = U_INF / NU
FLOW = {"u_inf": U_INF, "nu": NU}
X_UNIT = pp.x_unit(FLOW)
LEADING_EDGE = (0.5, 7.0)  # zoom of cf_along_plate: upper ends of Re_x x 10^-6 and C_f x 10^3
STATION = 0.970084071
# CFL3D's lift/drag reference is the plate length 2 m x unit span; integralCf uses Aref 0.1 m^2
# for the 0.2 m^2 wall (open issue 1), hence the factor.
CD_AREF_FACTOR = 0.1 / 0.2

COLORS = {"SALSA": "#1f4e79", "SSGLRR": "#b5651d", "SA": "#5b9bd5"}
LABELS = {"SALSA": "SALSA", "SSGLRR": "SSG/LRR", "SA": "SA"}
CFL3D_STYLE = dict(color=pp.INK, linestyle="--", linewidth=1.1, zorder=4)
THEORY_STYLE = dict(color=pp.MUTED, linestyle=":", linewidth=1.2)
COMPONENTS = (("R_xx", r"$R_{xx}$", "#d62728"), ("R_yy", r"$R_{yy}$", "#2ca02c"),
              ("R_zz", r"$R_{zz}$", "#9467bd"), ("R_xy", r"$-R_{xy}$", "#ff7f0e"))

CAPTIONS = {
    "grid_convergence": (
        "Skin friction coefficient at $x = \\unit[0.97]{m}$ (a) and drag coefficient (b) of the "
        "SA model, both based on the edge velocity $U_e$ at $y = \\unit[55]{mm}$ instead of "
        "$U_\\infty$, over the grid spacing $h = N^{-1/2}$, with $N$ the number of cells: "
        "OpenFOAM on the reference mesh and three coarser versions of it (each halving the cell "
        "count per direction and doubling the first cell), CFL3D on the five TMR grids. OpenFOAM: "
        "$U_e(x)$ of each run; CFL3D: $U_e$ of the TMR velocity profiles on the finest grid at "
        "$x = \\unit[0.97]{m}$ and $\\unit[1.90]{m}$, linear in $x$ for $C_d$. The finest "
        "OpenFOAM point is the reference mesh."),
    "cf_along_plate": (
        "Skin friction coefficient along the plate on the reference mesh: SALSA and the stock SA "
        "model of OpenFOAM against CFL3D SA (a), SSG/LRR-$\\omega$ against CFL3D "
        "SSG/LRR-RSM-w2012 (b), both CFL3D results on the finest TMR grid; dotted: composite "
        "velocity profile with the momentum integral equation. Insets: leading edge."),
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
    "contours": (
        "Reynolds stresses (a)-(d) and specific dissipation rate (e) of SSG/LRR-$\\omega$: "
        "colored bands: CFL3D SSG/LRR-RSM-w2012 on the finest TMR grid, black lines: contour "
        "lines of the present results on the reference mesh at the boundaries of the bands; "
        "normalized with $u_\\tau = \\unit[2.425]{m/s}$ and $\\bar\\delta = \\unit[13.86]{mm}$, "
        "wall-normal direction stretched."),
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


def study_name(run):
    """Results folder of a run; the SSG/LRR fine mesh lies in <folder>/_fine_blockMesh/."""
    root = run.parent.parent
    return root.parent.name if root.name.startswith("_") else root.name


def sample_station(run):
    """{column: ndarray} of the cell column at STATION, cached per archived run."""
    latest = latest_time(run)
    cache = CACHE / f"{study_name(run)}__{run.name}.npz"
    if cache.exists() and cache.stat().st_mtime > latest.stat().st_mtime or (
            not pp.extracting() and pp.use_stale([cache], f"{study_name(run)}/{run.name}")):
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
        runs += sorted((SUPPORTING / study / "_rundata").glob("SpalartAllmaras__*"))
    return sorted((r for r in runs if (r / "log.checkMesh").exists()), key=n_cells)


def edge_velocity(run):
    """x and U_e/U_inf: Ux of the cell row nearest y = Y_FREE, sorted by x."""
    latest = latest_time(run)
    centres = foam_internal_field(latest / "C", 3)
    ux = foam_internal_field(latest / "U", 3)[:, 0]
    dist = np.abs(centres[:, 1] - pcov.Y_FREE)
    row = dist <= dist.min() + 1e-9
    order = np.argsort(centres[row, 0])
    return centres[row, 0][order], ux[row][order] / U_INF


def cfl3d_edge_velocity():
    """U_e/U_inf of CFL3D SA as a function of x: linear through the stations of the TMR velocity
    profiles (finest grid), at y = Y_FREE."""
    zones = pp.parse_tecplot_zones(VAL / "tmr_u_sa.dat")
    x = np.array([float(zone.split("=")[-1]) for zone in zones])
    ue = np.array([np.interp(pcov.Y_FREE, arr[:, 1], arr[:, 0]) for arr in zones.values()])
    return np.poly1d(np.polyfit(x, ue, 1))


def edge_based(x, cf, ue_of_x):
    """C_f(STATION) and the C_d factor when q_inf is replaced by the local 0.5 rho_inf U_e^2."""
    plate = x > 0
    trap = getattr(np, "trapezoid", None) or np.trapz
    cd_factor = trap(cf[plate] / ue_of_x(x[plate]) ** 2, x[plate]) / trap(cf[plate], x[plate])
    return np.interp(STATION, x, cf) / ue_of_x(STATION) ** 2, cd_factor


def fig_grid_convergence(plt, sa_runs):
    fig, axes = plt.subplots(1, 2, figsize=(pp.REPORT_WIDTH_IN, 2.5))
    h = np.array([n_cells(r) ** -0.5 for r in sa_runs])
    cf, cd = [], []
    for run in sa_runs:
        xe, ue = edge_velocity(run)
        cf_e, factor = edge_based(*wall_cf(run), lambda xq: np.interp(xq, xe, ue))
        cf.append(cf_e)
        cd.append(drag_coefficient(run) * factor)
    cf, cd = np.array(cf), np.array(cd)
    ue_tmr = cfl3d_edge_velocity()
    tmr_cf_e, tmr_cd_factor = edge_based(*cfl3d_cf("tmr_cf_plate.dat"), ue_tmr)
    tmr_cf = tmr_zone("tmr_cf_convergence_sa.dat", "CFL3D").copy()
    tmr_cd = tmr_zone("tmr_drag_convergence_sa.dat", "CFL3D").copy()
    tmr_cf[:, 3] /= ue_tmr(STATION) ** 2
    tmr_cd[:, 3] *= tmr_cd_factor
    for i, n in enumerate(sorted((n_cells(r) for r in sa_runs), reverse=True)):
        print(f"  grid_convergence N = {n}: C_f,e {100 * (cf[::-1][i] / tmr_cf[i, 3] - 1):+.2f} %, "
              f"C_d,e {100 * (cd[::-1][i] / tmr_cd[i, 3] - 1):+.2f} % vs CFL3D level {i + 1}")
    for ax, ours, tmr, sym in ((axes[0], cf, tmr_cf, r"$C_{f,e}$ at $x = 0.97$ m"),
                               (axes[1], cd, tmr_cd, r"$C_{d,e}$")):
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
        zoom = ax.inset_axes([0.34, 0.4, 0.63, 0.56])
        for a in (ax, zoom):
            a.plot(x_ref / X_UNIT, 1e3 * cf_ref, **CFL3D_STYLE)
            a.plot(x_th / X_UNIT, 1e3 * cf_th, **THEORY_STYLE)
            for key, run in members:
                x, cf = wall_cf(run)
                m = x < 1.99
                a.plot(x[m] / X_UNIT, 1e3 * cf[m], color=COLORS[key])
            a.set_ylim(2.0, LEADING_EDGE[1])
        zoom.set_xlim(0, LEADING_EDGE[0])
        zoom.tick_params(labelsize=7)
        ax.set_xlim(*pp.plate_limits(FLOW))
        ax.set_xlabel(pp.X_PLATE_LABEL)
        ax.text(0.03, 0.04, f"({letter})", transform=ax.transAxes)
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


def profile_axes(plt, wall_distance="y"):
    """Profile figure with a logarithmic y+ on the given axis."""
    fig, ax = plt.subplots(figsize=(0.62 * pp.REPORT_WIDTH_IN, 2.6))
    ax.set(**{f"{wall_distance}scale": "log", f"{wall_distance}lim": (0.1, 1e4),
              f"{wall_distance}label": r"$y^{+}$"})
    pp.plain_log_axis(ax, axis=wall_distance, subs=(1.0,))
    return fig, ax


def finish(fig, handles, ncol=3):
    rect = pp.legend_below(fig, handles, ncol=ncol)
    fig.tight_layout(rect=rect)
    return fig


def fig_uplus(plt, data):
    fig, ax = profile_axes(plt, "x")
    for name, style in (("tmr_uplus_sa.dat", CFL3D_STYLE),
                        ("tmr_uplus_ssglrrrsm.dat", dict(CFL3D_STYLE, linestyle="-."))):
        arr = tmr_zone(name, "x=0.97008")
        ax.plot(10 ** arr[:, 0], arr[:, 1], **style)
    yp = np.logspace(-1, 4, 200)
    ax.plot(yp[yp < 12], yp[yp < 12], **THEORY_STYLE)
    ax.plot(yp[yp > 10], np.log(yp[yp > 10]) / 0.41 + 5.0, **THEORY_STYLE)
    for key, (prof, u_tau, _, yplus) in data.items():
        ax.plot(yplus, prof["Ux"] / u_tau, color=COLORS[key])
    ax.set_ylabel(r"$u^{+}$")
    ax.set_ylim(0, 30)
    handles = [pp.line_handle(LABELS[k], COLORS[k]) for k in ("SALSA", "SA", "SSGLRR") if k in data]
    handles += [pp.line_handle("CFL3D SA", pp.INK, "--"), pp.line_handle("CFL3D SSG/LRR", pp.INK, "-."),
                pp.line_handle("law of the wall", pp.MUTED, ":")]
    return finish(fig, handles)


def fig_nut(plt, data):
    fig, ax = profile_axes(plt)
    u_tau_sa, nu_sa = cfl3d_wall_units("tmr_cf_plate.dat")
    arr = tmr_zone("tmr_nut_sa.dat", "x=0.97008")
    ax.plot(arr[:, 1] / nu_sa, arr[:, 0] * u_tau_sa / nu_sa, **CFL3D_STYLE)
    keys = [k for k in ("SALSA", "SA") if k in data]
    for key in keys:
        prof, _, nu_w, yplus = data[key]
        ax.plot(prof["nut"] / nu_w, yplus, color=COLORS[key])
    ax.set_xlabel(r"$\nu_t/\nu$")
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
        ax.plot(sign * tmr[comp] / u_tau_c ** 2, yplus_c, color=color, linestyle="--", linewidth=1.1)
        ax.plot(sign * prof[comp] / u_tau ** 2, yplus, color=color)
    ax.set_xlabel(r"$R_{ij}/u_\tau^2$")
    handles = [pp.line_handle(label, color) for _, label, color in COMPONENTS]
    handles += [pp.line_handle("SSG/LRR", pp.INK), pp.line_handle("CFL3D SSG/LRR", pp.INK, "--")]
    return finish(fig, handles)


def fig_omega(plt, data):
    fig, ax = profile_axes(plt)
    tmr, u_tau_c, nu_c, yplus_c = cfl3d_ssglrr()
    prof, u_tau, nu_w, yplus = data["SSGLRR"]
    ax.plot(tmr["omega"] * nu_c / u_tau_c ** 2, yplus_c, **CFL3D_STYLE)
    ax.plot(prof["omega"] * nu_w / u_tau ** 2, yplus, color=COLORS["SSGLRR"])
    ax.set_xscale("log")
    ax.set_xlabel(r"$\omega\,\nu/u_\tau^2$")
    return finish(fig, [pp.line_handle("SSG/LRR", COLORS["SSGLRR"]),
                        pp.line_handle("CFL3D SSG/LRR", pp.INK, "--")])


def thickness_data(run):
    """x, delta99 (bl_thickness) and x, theta (prism_coverage cell profiles) of one run."""
    out_dir = run.parent.parent / run.name / "boundary_layer"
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
            ax.plot(x / X_UNIT, 1e3 * q, color=COLORS[key])
    for ax, q in zip(axes, theory):
        ax.plot(x_th[keep] / X_UNIT, 1e3 * q, **THEORY_STYLE)
    for name, marker in (("tmr_u_sa.dat", "s"), ("tmr_u_ssglrrrsm.dat", "D")):
        for x, values in cfl3d_thickness(name).items():
            for ax, q in zip(axes, values):
                ax.plot([x / X_UNIT], [1e3 * q], marker=marker, markersize=4, linestyle="none",
                        markerfacecolor="white", color=pp.INK, zorder=6)
    for ax, letter, label in zip(axes, "ab", (r"$\delta_{99}$ [mm]", r"$\theta$ [mm]")):
        ax.set_xlim(*pp.plate_limits(FLOW))
        ax.set_ylim(bottom=0)
        ax.set_xlabel(pp.X_PLATE_LABEL)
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


# The residuals of the R_ij equations coincide: each line is drawn over the previous one with
# wider gaps, so that all of them stay visible.
EQUATIONS = (("Ux", r"$u_x$", "#1f77b4", "-"), ("Uy", r"$u_y$", "#17becf", "-"),
             ("e", r"$e$", "#8c564b", "-"), ("p", r"$p$", "#0b0b0b", "-"),
             ("nuTilda", r"$\tilde\nu$", "#2ca02c", "-"), ("omega", r"$\omega$", "#2ca02c", "-"),
             ("Rxx", r"$R_{xx}$", "#d62728", "-"), ("Rxy", r"$R_{xy}$", "#ffb000", (0, (9, 3))),
             ("Ryy", r"$R_{yy}$", "#9467bd", (0, (6, 6))), ("Rzz", r"$R_{zz}$", "#004d1a", (0, (2, 10))))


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
    for field, label, color, linestyle in EQUATIONS:
        if field in residuals:
            width = 1.3 if field.startswith("R") else 0.8
            axes[0].plot(*residuals[field], color=color, linestyle=linestyle, linewidth=width)
            handles.append(pp.line_handle(label, color, linestyle))
    it, cd = drag_history(logs)
    axes[1].plot(it, 100 * (cd / cd[-1] - 1), color=pp.INK, linewidth=0.9)
    axes[1].axhline(0, color=pp.EDGE, linewidth=0.6)
    axes[0].set_ylabel("initial residual")
    axes[1].set_ylabel(r"$(C_d - C_{d,final})/C_{d,final}$ [%]")
    axes[0].set_yscale("log")
    for ax, letter in zip(axes, "ab"):
        ax.set_xlim(0, None)
        ax.set_xlabel("iteration $n$")
        ax.text(0.97, 0.94, f"({letter})", transform=ax.transAxes, va="top", ha="right")
    rect = pp.legend_below(fig, handles, ncol=min(len(handles), 5))
    fig.tight_layout(rect=rect)
    return fig

CP, R_GAS, T_INF = 1007.0, 287.7, 300.0
A_INF = (CP / (CP - R_GAS) * R_GAS * T_INF) ** 0.5
TMR_CONTOURS = "tmr_contours_cfl3d_ssglrrrsm.dat.zip"
CONTOUR_Y_MAX = 2.4
CONTOUR_X_MIN = -1.0
CONTOUR_CMAP = ("YlGnBu", 0.0, 0.8)


def foam_internal_field(path, n_comp):
    """Cell values of a nonuniform internalField (ascii or binary, scalar=64)."""
    raw = Path(path).read_bytes()
    match = re.search(rb"internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\(", raw)
    if match is None:
        raise RuntimeError(f"no nonuniform internalField in {path}")
    n = int(match.group(1))
    if re.search(rb"format\s+binary", raw[:match.start()]):
        arr = np.frombuffer(raw, dtype="<f8", count=n * n_comp, offset=match.end())
    else:
        body = raw[match.end():].split(b";", 1)[0].replace(b"(", b" ").replace(b")", b" ")
        arr = np.array(body.split(), dtype=float)[:n * n_comp]
    return arr.reshape(n, n_comp) if n_comp > 1 else arr


def reference_fields(run):
    """{x, y, R_xx, R_yy, R_zz, R_xy, omega} of the latest time of a blockMesh run as
    (n_y, n_x) arrays: cell rows of equal y, sorted by x."""
    latest = latest_time(run)
    centres = foam_internal_field(latest / "C", 3)
    stress = foam_internal_field(latest / "R", 6)
    omega = foam_internal_field(latest / "omega", 1)
    x, y = np.round(centres[:, 0], 12), np.round(centres[:, 1], 12)
    n_y = len(np.unique(y))
    order = np.lexsort((x, y))
    if len(x) % n_y or np.any(np.diff(x[order].reshape(n_y, -1), axis=1) <= 0):
        raise RuntimeError(f"{run} is not a structured mesh with straight cell rows")
    columns = {"x": centres[:, 0], "y": centres[:, 1], "R_xx": stress[:, 0], "R_yy": stress[:, 3],
               "R_zz": stress[:, 5], "R_xy": stress[:, 1], "omega": omega}
    return {key: value[order].reshape(n_y, -1) for key, value in columns.items()}


def tmr_fields():
    """The CFL3D field of the TMR download in the names and units of reference_fields: there z
    is wall-normal (R33 -> R_yy, R13 -> R_xy), R_ij in a_inf^2 and omega in rho a_inf^2/mu."""
    with zipfile.ZipFile(VAL / TMR_CONTOURS) as archive:
        text = archive.read(archive.namelist()[0]).decode()
    header, body = text.split("DT=", 1)
    n_i = int(re.search(r"\bI=(\d+)", header).group(1))
    n_j = int(re.search(r"\bJ=(\d+)", header).group(1))
    names = re.findall(r'"(\w+)"', header.split("ZONE")[0])
    values = np.array(body.split(")", 1)[1].split(), dtype=float).reshape(len(names), n_j, n_i)
    tmr = dict(zip(names, values))
    return {"x": tmr["x"], "y": tmr["z"], "R_xx": tmr["R11"] * A_INF ** 2,
            "R_yy": tmr["R33"] * A_INF ** 2, "R_zz": tmr["R22"] * A_INF ** 2,
            "R_xy": tmr["R13"] * A_INF ** 2, "omega": tmr["omega"] * RHO_INF * A_INF ** 2 / MU}


def fig_contours(plt):
    import matplotlib
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    scales = pp.flow_scales(U_INF, NU)
    u_tau2, delta = scales["u_tau"] ** 2, scales["delta_mean"]
    fields = (("R_xx", r"$R_{xx}/u_\tau^2$", 1 / u_tau2, np.arange(0.5, 3.01, 0.5)),
              ("R_yy", r"$R_{yy}/u_\tau^2$", 1 / u_tau2, np.arange(0.25, 1.51, 0.25)),
              ("R_zz", r"$R_{zz}/u_\tau^2$", 1 / u_tau2, np.arange(0.4, 2.01, 0.4)),
              ("R_xy", r"$-R_{xy}/u_\tau^2$", -1 / u_tau2, np.arange(0.2, 1.01, 0.2)),
              ("omega", r"$\omega\,\nu/u_\tau^2$", NU / u_tau2, 10 ** np.arange(-3.0, 0.01, 0.5)))
    data = []
    for source in (tmr_fields(), reference_fields(RUNS["SSGLRR"])):
        rows = source["y"][:, 0] < 1.5 * CONTOUR_Y_MAX * delta
        data.append({key: value[rows] for key, value in source.items()})
    tmr, ours = data
    base = matplotlib.colormaps[CONTOUR_CMAP[0]]
    fig, grid = plt.subplots(3, 2, figsize=(pp.REPORT_WIDTH_IN, 4.5), layout="constrained")
    axes = grid.ravel()
    for i, (ax, letter, (key, label, scale, levels)) in enumerate(zip(axes, "abcde", fields)):
        n = len(levels) + 1
        cmap = ListedColormap(base(np.linspace(CONTOUR_CMAP[1], CONTOUR_CMAP[2], n)))
        low = levels[0] * 1e-3 if key == "omega" else -1e3
        bounds = np.concatenate([[low], levels, [1e9]])
        bands = ax.contourf(tmr["x"] / X_UNIT, tmr["y"] / delta, scale * tmr[key], levels=bounds,
                            cmap=cmap, norm=BoundaryNorm(bounds, n))
        bands.set_edgecolor("face")
        ax.contour(ours["x"] / X_UNIT, ours["y"] / delta, scale * ours[key], levels=levels,
                   colors=pp.INK, linewidths=0.6)
        ax.set_xlim(CONTOUR_X_MIN, pp.plate_limits(FLOW)[1])
        ax.set_ylim(0, CONTOUR_Y_MAX)
        ax.grid(False)
        if i % 2 == 0:
            ax.set_ylabel(r"$y/\bar\delta$")
        else:
            ax.tick_params(labelleft=False)
        if i >= 3:
            ax.set_xlabel(pp.X_PLATE_LABEL)
        else:
            ax.tick_params(labelbottom=False)
        ax.text(0.02, 0.92, f"({letter})", transform=ax.transAxes, va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        key_bar = ScalarMappable(norm=BoundaryNorm(np.arange(n + 1), n), cmap=cmap)
        bar = fig.colorbar(key_bar, ax=ax, pad=0.02, fraction=0.06, aspect=12,
                           ticks=np.arange(1, n))
        bar.set_ticklabels([rf"$10^{{{np.log10(v):g}}}$" if key == "omega" else f"{v:g}"
                            for v in levels])
        bar.ax.tick_params(length=2, labelsize=7)
        bar.set_label(label)
    legend_ax = axes[-1]
    legend_ax.axis("off")
    handles = [Patch(facecolor=base(0.45), edgecolor="none", label="CFL3D SSG/LRR (bands)"),
               pp.line_handle("SSG/LRR, OpenFOAM (lines)", pp.INK)]
    legend_ax.legend(handles=handles, loc="center", frameon=False, handlelength=2.4)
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
    selected = sys.argv[1:]
    sa_runs = sa_levels()
    sa_ref = next((r for r in sa_runs if r.name.endswith(REFERENCE_TAG)), None)
    print(f"SA levels: {[n_cells(r) for r in sa_runs]}; reference run: {sa_ref is not None}")
    cached = {}

    def data():
        if "station" not in cached:
            cached["station"] = station_data(sa_ref)
        return cached["station"]

    figures = {"cf_along_plate": lambda: fig_cf_along_plate(plt, sa_ref),
               "profile_uplus": lambda: fig_uplus(plt, data()),
               "profile_nut": lambda: fig_nut(plt, data()),
               "profile_rij": lambda: fig_rij(plt, data()),
               "profile_omega": lambda: fig_omega(plt, data()),
               "thickness": lambda: fig_thickness(plt, sa_ref),
               "iterative_convergence_salsa": lambda: fig_iterative_convergence(plt, "SALSA"),
               "iterative_convergence_ssglrr": lambda: fig_iterative_convergence(plt, "SSGLRR"),
               "contours": lambda: fig_contours(plt)}
    if sa_runs:
        figures["grid_convergence"] = lambda: fig_grid_convergence(plt, sa_runs)
    unknown = set(selected) - set(figures)
    if unknown:
        raise SystemExit(f"unknown figure(s) {sorted(unknown)}, choose from {sorted(figures)}")
    for name, make in figures.items():
        if selected and name not in selected:
            continue
        fig = make()
        fig.savefig(OUT / f"{name}.png")
        if BILDER.is_dir():
            fig.savefig(BILDER / f"verification_{name}.pdf")
        plt.close(fig)
        print(f"  wrote {OUT / name}.png")
    write_captions()


if __name__ == "__main__":
    main()
