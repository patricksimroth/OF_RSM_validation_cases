"""
_oat15a.py - shared helpers of the OAT15A post-processing (not a script of its own).

The scripts work on finished or running cases:

    python mesh_windows.py [case ...]       # explicit case folders
    python mesh_windows.py                  # every run of a study: run/oat15a/ or the folder
                                            # in PP_RUN_CASE_DIR (run_study.sh, run_postpro.sh)

Figures of a study go to results/oat15a/<study>/summary/, those of explicit cases to
<folder of the first case>/../summary/ or --out, in the report style of
turbulentFlatPlate/_postProcessing/_pp_common.py.
Titles and settings belong in the captions, collected in summary/CAPTIONS.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
CASE_NAME = "oat15a"
sys.path.insert(0, str(REPO_ROOT / "turbulentFlatPlate" / "_postProcessing"))

import _pp_common as pp  # noqa: E402

DATA_DIR = REPO_ROOT / CASE_NAME / "_validation_data"
CHORD = 1.0
T_START = 0.6       # begin of the averaging in the case (fieldAverage, surface)

X_LABEL = r"$x/c$"
CTU_LABEL = r"$t\,U_\infty/c$"
# Mesh parameters of a study in figure labels: wall cell size, cell size of the shock and wake
# boxes, height of the prism stack (from nPrisms), all in chords (c = 1 m).
PARAM_LABELS = {"wallCellSize": "$L/c = {}$", "regionCellSize": "$L_{{box}}/c = {}$",
                "nPrisms": "$h/c = {}$"}
LINE_STYLES = {"SpalartAllmarasSALSA": "-", "SSGLRROmega2019": "--"}


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def is_case(path):
    return (path / "system" / "controlDict").is_file() and (path / "constant").is_dir()


def find_cases():
    """(case folders, results folder) of the study the drivers point at."""
    _, _, run_dir, _, results = pp.resolve_case_paths(SCRIPT_DIR)
    if not run_dir.is_dir():
        return [], results
    failed = {c["run_dir"] for c in (pp.load_manifest(run_dir) or {}).get("combos", [])
              if c.get("status", "ok") != "ok"}
    return [d for d in sorted(run_dir.iterdir())
            if d.is_dir() and is_case(d) and d.name not in failed], results


def arguments(doc, **extra):
    """(args, cases, output folder); extra: name -> add_argument keywords."""
    parser = argparse.ArgumentParser(description=doc,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", type=Path, help="case folders")
    parser.add_argument("--out", type=Path, help="output folder")
    for name, keywords in extra.items():
        parser.add_argument(f"--{name.replace('_', '-')}", **keywords)
    args = parser.parse_args()
    if pp.skip_drawing("figures"):
        sys.exit(0)
    paths, results = [c.resolve() for c in args.cases], None
    if not paths:
        paths, results = find_cases()
    cases = [Case(c) for c in paths if is_case(c)]
    if not cases:
        sys.exit("[error] no case found, name the case folders")
    distinguish(cases)
    out = (args.out or (results or cases[0].path.parent) / "summary").resolve()
    out.mkdir(parents=True, exist_ok=True)
    pp.report_style()
    return args, cases, out


def distinguish(cases):
    """Runs that share model and approach (a mesh sweep): one colour per mesh, and the mesh
    parameters that differ in the labels."""
    if len({(c.model, c.approach) for c in cases}) == len(cases):
        return
    meshes = list(dict.fromkeys(c.mesh_key for c in cases))
    values = {}
    for case in cases:
        for key, value in case.params.items():
            values.setdefault((case.approach, key), set()).add(str(value))
    for case in cases:
        case.color = pp.CORE_COLORS[meshes.index(case.mesh_key) % len(pp.CORE_COLORS)]
        extra = []
        for key, value in sorted(case.params.items()):
            if len(values[case.approach, key]) < 2:
                continue
            if key == "nPrisms":
                value = f"{case.info['mesh']['totalLayerThickness'] / CHORD:.2g}"
            extra.append(PARAM_LABELS.get(key, f"{key} {{}}").format(value))
        case.label = ", ".join([case.label, *extra])
        case.mesh_label = "\n".join([case.mesh_label, *extra])


def save(fig, out, name, caption):
    """Write <out>/<name>.png and its entry in <out>/CAPTIONS.md."""
    import matplotlib.pyplot as plt

    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    path = out / "CAPTIONS.md"
    entries = dict(re.findall(r"(?ms)^## (\S+)\n\n(.*?)\n(?=\n## |\Z)", path.read_text())
                   if path.is_file() else [])
    entries[f"{name}.png"] = " ".join(caption.split())
    path.write_text("\n".join(f"## {key}\n\n{text}\n" for key, text in sorted(entries.items())))
    print(f"-> {out / name}.png")


def legend(fig, handles, ncol=None):
    """pp.legend_below with two columns where the labels of a mesh sweep would not fit."""
    if max(len(h.get_label()) for h in handles) > 25:
        ncol = min(2, ncol or 2)
    return pp.legend_below(fig, handles, ncol=ncol)


def case_handles(cases):
    return [pp.line_handle(c.label, **c.style) for c in cases]


EXP_STYLE = dict(linestyle="none", marker="o", markersize=2.6, markerfacecolor="none",
                 markeredgecolor=pp.INK, markeredgewidth=0.6, zorder=1)


def exp_handle(label):
    from matplotlib.lines import Line2D

    return Line2D([], [], label=label, **EXP_STYLE)


def validation(name):
    return np.loadtxt(DATA_DIR / name, delimiter=",", comments="#")


class Case:
    """One run folder: model, mesh and flow conditions."""

    def __init__(self, path):
        self.path = Path(path)
        self.info = self._info()
        text = (self.path / "constant" / "turbulenceProperties").read_text()
        self.model = re.search(r"(?m)^\s*RASModel\s+(\w+)", text).group(1)
        self.approach = self.info.get("approach", "blockMesh")
        flow = (self.path / "constant" / "flowConditions").read_text()
        value = lambda key: float(re.search(rf"(?m)^{key}\s+([-\d.eE+]+)", flow).group(1))  # noqa: E731
        self.alpha, self.u_inf, self.rho = value("alpha"), value("Uinlet"), value("rhoInlet")
        self.q_inf = 0.5 * self.rho * self.u_inf ** 2
        self.label = f"{pp.MODEL_LABELS.get(self.model, self.model)}, {self.approach}"
        self.mesh_label = self.approach
        self.color = pp.APPROACH_COLORS.get(self.approach, pp.MUTED)

    def _info(self):
        """Model, approach, params and mesh of the run: case_info.json (setup_case.sh) or the
        study manifest beside it (run_study.sh)."""
        path = self.path / "case_info.json"
        if path.is_file():
            return json.loads(path.read_text())
        combos = (pp.load_manifest(self.path.parent) or {}).get("combos", [])
        return next((c for c in combos if c["run_dir"] == self.path.name), {})

    @property
    def params(self):
        """All mesh parameters, the defaults included."""
        return self.info.get("mesh", {}).get("params") or self.info.get("params", {})

    @property
    def mesh_key(self):
        return self.approach, json.dumps(self.params, sort_keys=True)

    @property
    def style(self):
        return {"color": self.color, "linestyle": LINE_STYLES.get(self.model, "-.")}

    def ctu(self, t):
        return np.asarray(t) * self.u_inf / CHORD

    # -- function objects ---------------------------------------------------
    def history(self, name, file_name, columns):
        """DataFrame (Time + columns) of postProcessing/<name>/<start>/<file_name> with all
        restarts joined; where parts overlap, the later start counts.  None if absent."""
        root = self.path / "postProcessing" / name
        starts = sorted((d for d in root.glob("*") if (d / file_name).is_file()),
                        key=lambda d: float(d.name))
        joined = None
        for start in starts:
            path = start / file_name
            header = ""
            with open(path) as stream:
                for line in stream:
                    if not line.startswith("#"):
                        break
                    header = line
            names = header.lstrip("# ").split()
            part = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=names,
                               usecols=["Time", *columns])
            if len(part):
                joined = part if joined is None else pd.concat(
                    [joined[joined["Time"] < part["Time"].iloc[0]], part])
        if joined is None:
            return None
        # the time is written with 6 digits, steps below that give duplicates
        return joined.drop_duplicates("Time").reset_index(drop=True)

    def surface_series(self, t_start=T_START, t_end=np.inf):
        """dict x, z, cp, cf, t, n_upper of the wall points in one y plane, ordered from the
        trailing edge over the upper side to the leading edge and back; cp and cf have one
        column per write time, cf is positive for flow towards the trailing edge."""
        root = self.path / "postProcessing" / "surface"
        times = sorted((d for d in root.glob("*") if t_start <= float(d.name) <= t_end),
                       key=lambda d: float(d.name)) if root.is_dir() else []
        cp, tau, order, plane, points = [], [], None, None, None
        for folder in times:
            files = [folder / f"{name}_airfoil.raw" for name in ("total(p)_coeff", "wallShearStress")]
            if not all(f.is_file() for f in files):
                continue
            p_data, tau_data = (np.loadtxt(f, comments="#") for f in files)
            if order is None:
                plane = np.isclose(p_data[:, 1], p_data[:, 1].max(), atol=1e-6)
                points = p_data[plane][:, [0, 2]]
                order = contour_order(*points.T)
                points = points[order]
            cp.append(p_data[plane][order, 3])
            tau.append(tau_data[plane][order][:, [3, 5]])
        if not cp:
            return None
        nose = int(np.argmin(points[:, 0]))
        tangent = np.gradient(points, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        tangent[:nose] *= -1.0
        # OpenFOAM's wallShearStress points against the flow
        cf = [-(t * tangent).sum(axis=1) / self.q_inf for t in tau]
        return {"x": points[:, 0], "z": points[:, 1], "cp": np.array(cp).T, "cf": np.array(cf).T,
                "t": np.array([float(f.name) for f in times])[:len(cp)], "n_upper": nose + 1}

    def line_sample(self, station):
        """Last write time of the line at x/c (028, 045, ...): (distance from the wall,
        DataFrame, time); None if absent."""
        root = self.path / "postProcessing" / "sample_lines"
        for folder in sorted(root.glob("*"), key=lambda d: -float(d.name)):
            files = list(folder.glob(f"xc_{station}_*.csv"))
            if files:
                data = pd.read_csv(files[0])
                return data["z"].to_numpy() - data["z"].iloc[0], data, float(folder.name)
        return None


def contour_order(x, z):
    """Indices that run from the trailing edge over the upper side (z > 0 at the nose)
    to the leading edge and back on the lower side: nearest-neighbour walk."""
    points = np.column_stack([x, z])
    te = np.flatnonzero(x > x.max() - 1e-3)
    current = te[np.argmax(z[te])]
    left = np.ones(len(points), bool)
    order = [current]
    left[current] = False
    while left.any():
        candidates = np.flatnonzero(left)
        d = np.linalg.norm(points[candidates] - points[order[-1]], axis=1)
        current = candidates[np.argmin(d)]
        order.append(current)
        left[current] = False
    return np.array(order)


# ---------------------------------------------------------------------------
# polyMesh (ascii or binary)
# ---------------------------------------------------------------------------
def _foam_list(path):
    raw = path.read_bytes()
    body = raw[raw.index(b"}", raw.index(b"FoamFile")) + 1:]
    return (b"binary" in raw[:1000]), body


def _binary_block(body, position, dtype, width=1):
    match = re.compile(rb"\s*(\d+)\s*\(").search(body, position)
    n = int(match.group(1))
    end = match.end() + n * width * np.dtype(dtype).itemsize
    return np.frombuffer(body[match.end():end], dtype).reshape(-1, width), end + 1


def read_points(mesh):
    binary, body = _foam_list(mesh / "points")
    if binary:
        return _binary_block(re.sub(rb"//[^\n]*\n", b"\n", body[:300]) + body[300:], 0, "<f8", 3)[0]
    return np.array(re.findall(rb"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", body), float)


def read_patch_faces(mesh, patch):
    """Point indices of each face of a patch."""
    block = re.search(rf"\n\s*{patch}\s*\{{(.*?)\}}", (mesh / "boundary").read_text(), re.S).group(1)
    n = int(re.search(r"nFaces\s+(\d+)", block).group(1))
    start = int(re.search(r"startFace\s+(\d+)", block).group(1))
    binary, body = _foam_list(mesh / "faces")
    if binary:
        offsets, end = _binary_block(re.sub(rb"//[^\n]*\n", b"\n", body[:300]) + body[300:], 0, "<i4")
        labels, _ = _binary_block(re.sub(rb"//[^\n]*\n", b"\n", body[:300]) + body[300:], end, "<i4")
        offsets, labels = offsets.ravel(), labels.ravel()
        return [labels[offsets[i]:offsets[i + 1]] for i in range(start, start + n)]
    faces = re.findall(rb"\d+\(([\d ]+)\)", body)
    return [np.array(f.split(), int) for f in faces[start:start + n]]
