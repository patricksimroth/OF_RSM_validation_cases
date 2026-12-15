"""
airfoil_mesh.py - OAT15A meshes: blockMesh (reference), gmshTri and gmshHex.

blockMesh  The structured mesh of github.com/JanisGeise/buffet_oat15, written by
           block_mesh_generator.py.
gmshTri    The gmsh mesh of oat15a_meshing_03-08-2026.tar.gz with the wall
           resolution of the flat-plate meshes: triangles, prism stack by
           snappyHexMesh (first layer + expansion ratio + nPrisms).
gmshHex    polyDualMesh of the same triangulation, then the same stack.

The gmsh steps are those of turbulentFlatPlate/meshing/approaches/_gmsh.py and are
imported from there; only the geometry, the size field and the patches are the
airfoil's.  The gmsh meshes are built in the x-y plane and rotated at the end, so
every mesh has the orientation, patches and depth of the reference:

    x-z plane, one cell in y from -0.0375 to 0, chord 1 m,
    patches airfoil (wall), inlet_outlet (patch), front, back (empty).

The airfoil contour, including the rounded trailing edge, and the far-field radius
are taken from the blockMesh generator, so they are the same in every mesh.
"""
from __future__ import annotations

import logging
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

MESHING_DIR = Path(__file__).resolve().parent
REPO_ROOT = MESHING_DIR.parents[1]
TEMPLATE_DIR = MESHING_DIR / "templates"
COORDINATES = "ONERA-OAT15A_coordinates.dat"

sys.path.insert(0, str(MESHING_DIR))
sys.path.insert(0, str(REPO_ROOT / "turbulentFlatPlate"))

from block_mesh_generator import EXPANSION_RATES, BlockMeshGenerator  # noqa: E402
from meshing.approaches import _gmsh  # noqa: E402
from meshing.approaches.base import Approach, ApproachError  # noqa: E402
from meshing.common import stack_total_thickness  # noqa: E402

PATCH_TYPES = {"airfoil": "wall", "inlet_outlet": "patch", "front": "empty", "back": "empty"}
MESH_DICTS = ("blockMeshDict", "plate.geo", "snappyHexMeshDict", "meshQualityDict")


class AirfoilApproach(Approach):
    """generate() builds the mesh in <target>/_mesh, a case of its own: the meshing tools need
    neither the solver settings nor the turbulence-model libraries of the run.  It leaves
    constant/polyMesh, the mesh dictionaries in system/ and the logs as log.* in <target>."""

    def build(self, work, p):
        raise NotImplementedError

    def generate(self, target_case, params):
        p = self.validate(params)
        target = Path(target_case)
        work = target / "_mesh"
        (work / "system").mkdir(parents=True)
        (work / "constant").mkdir()
        for name in ("controlDict", "fvSchemes", "fvSolution"):
            shutil.copy2(TEMPLATE_DIR / name, work / "system" / name)
        try:
            meta = self.build(work, p)
        finally:
            for log in list(work.rglob("log.*")):
                shutil.move(str(log), str(target / log.name))
        (target / "constant").mkdir(exist_ok=True)
        shutil.move(str(work / "constant" / "polyMesh"), str(target / "constant" / "polyMesh"))
        (target / "system" / "blockMeshDict").unlink(missing_ok=True)
        for name in MESH_DICTS:
            if (work / "system" / name).is_file():
                shutil.move(str(work / "system" / name), str(target / "system" / name))
        shutil.rmtree(work)
        return meta


# ---------------------------------------------------------------------------
# Structured reference
# ---------------------------------------------------------------------------
def _generator(write_path, grid="default", first_layer=1e-5, depth=0.0375):
    logging.disable(logging.INFO)
    generator = BlockMeshGenerator(str(MESHING_DIR), COORDINATES, str(write_path),
                                   reverse=True, y_min=-depth,
                                   first_layer_thickness=first_layer,
                                   expansion_rates=EXPANSION_RATES[grid])
    generator.generate_block_mesh()
    return generator


class BlockMeshApproach(AirfoilApproach):
    """grid = coarse | default | fine are the three grids of the repo's
    grid-convergence study; its validation runs use `default`."""
    name = "blockMesh"
    defaults = {"grid": "default", "firstLayerThickness": 1.0e-05}

    def build(self, work, p):
        if p["grid"] not in EXPANSION_RATES:
            raise ApproachError(f"grid must be one of {sorted(EXPANSION_RATES)}")
        generator = _generator(work / "system", p["grid"], p["firstLayerThickness"])
        generator.write_block_mesh_dict()
        _gmsh._foam(["blockMesh"], work, "log.blockMesh")
        return finalize(work, {"tool": "blockMesh", "core": "structured", "params": p})


# ---------------------------------------------------------------------------
# Airfoil contour
# ---------------------------------------------------------------------------
def airfoil_contour():
    """Contour of the blockMesh reference: the two sides between the leading edge and
    x/c = 0.998 as point lists, the two trailing-edge arcs as (start, middle, end) and
    the far-field radius around the leading edge."""
    with tempfile.TemporaryDirectory() as scratch:
        generator = _generator(scratch)
    nodes = {k: np.asarray(v, float)[:2] for k, v in generator._all_nodes.items()}
    arcs = {k: np.asarray(v, float).ravel()[:2] for k, v in generator._all_arcs.items()}
    x_te = nodes["12"][0]
    upper = generator._ss[::-1]
    lower = generator._ps
    upper = np.vstack([upper[upper[:, 0] < x_te], nodes["12"]])
    lower = np.vstack([lower[lower[:, 0] < nodes["17"][0]], nodes["17"]])
    return {
        "upper": upper,
        "lower": lower,
        "arc_upper": (nodes["12"], arcs["TE_ss"], nodes["33"]),
        "arc_lower": (nodes["30"], arcs["TE_ps"], nodes["17"]),
        "radius": float(generator._distance_projection[3]),
    }


def _circle_centre(a, b, c):
    lhs = 2.0 * np.array([b - a, c - a])
    rhs = np.array([b @ b - a @ a, c @ c - a @ a])
    return np.linalg.solve(lhs, rhs)


# ---------------------------------------------------------------------------
# gmsh core
# ---------------------------------------------------------------------------
def write_geo(target, p):
    """system/plate.geo (the file name _gmsh.run_gmsh expects): circular far field,
    airfoil contour, size field, extruded one cell in z."""
    contour = airfoil_contour()
    upper, lower = contour["upper"], contour["lower"]
    h_wall, h_far, growth = p["wallCellSize"], p["farCellSize"], p["growth"]
    h_region = p["regionCellSize"] or h_wall
    h_te = min(p["trailingEdgeCellSize"], h_wall)

    points = []

    def add(xy):
        points.append(f"Point({len(points) + 1}) = {{{xy[0]:.16g}, {xy[1]:.16g}, 0}};")
        return len(points)

    le = add(upper[0])
    up = [le] + [add(xy) for xy in upper[1:]]
    te_up, te_low = add(contour["arc_upper"][2]), add(contour["arc_lower"][0])
    low = [add(xy) for xy in lower[1:][::-1]] + [le]
    c_up = add(_circle_centre(*contour["arc_upper"]))
    c_low = add(_circle_centre(*contour["arc_lower"]))
    centre = add((0.5, 0.0))
    radius = contour["radius"]
    far = [add((0.5 + radius * math.cos(a), radius * math.sin(a)))
           for a in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)]
    tags = lambda ids: ", ".join(map(str, ids))  # noqa: E731

    def threshold(number, source, size, dist_min):
        return f"""Field[{number}] = Threshold;
Field[{number}].InField = {source};
Field[{number}].SizeMin = {size:.16g};
Field[{number}].SizeMax = hFar;
Field[{number}].DistMin = {dist_min:.16g};
Field[{number}].DistMax = {dist_min + (h_far - size) / growth:.16g};
"""

    def box(number, bounds):
        x0, x1, y0, y1 = bounds
        return f"""Field[{number}] = Box;
Field[{number}].VIn = hRegion;
Field[{number}].VOut = hFar;
Field[{number}].XMin = {x0:.16g};
Field[{number}].XMax = {x1:.16g};
Field[{number}].YMin = {y0:.16g};
Field[{number}].YMax = {y1:.16g};
Field[{number}].Thickness = {(h_far - h_region) / growth:.16g};
"""

    geo = f"""// Generated by oat15a/meshing/airfoil_mesh.py
SetFactory("Built-in");
Mesh.MshFileVersion = 2.2;
Mesh.Algorithm = 6;
Mesh.RecombineAll = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;

hFar    = {h_far:.16g};
hRegion = {h_region:.16g};

{chr(10).join(points)}

Spline(1) = {{{tags(up)}}};                  // suction side, LE -> TE
Circle(2) = {{{up[-1]}, {c_up}, {te_up}}};
Line(3)   = {{{te_up}, {te_low}}};
Circle(4) = {{{te_low}, {c_low}, {low[0]}}};
Spline(5) = {{{tags(low)}}};                 // pressure side, TE -> LE
Circle(6) = {{{far[0]}, {centre}, {far[1]}}};
Circle(7) = {{{far[1]}, {centre}, {far[2]}}};
Circle(8) = {{{far[2]}, {centre}, {far[3]}}};
Circle(9) = {{{far[3]}, {centre}, {far[0]}}};
Curve Loop(1) = {{6, 7, 8, 9}};
Curve Loop(2) = {{1, 2, 3, 4, 5}};
Plane Surface(1) = {{1, 2}};

// Every size grows by the same rate with the distance from its source.
// airfoil surface
Field[1] = Distance;
Field[1].CurvesList = {{1, 2, 3, 4, 5}};
Field[1].Sampling = 4000;
{threshold(2, 1, h_wall, p["distMin"])}
// trailing edge
Field[3] = Distance;
Field[3].CurvesList = {{2, 3, 4}};
Field[3].Sampling = 100;
{threshold(4, 3, h_te, 0.0)}
// shock and wake region
{box(5, p["nearBox"])}{box(6, p["wakeBox"])}
Field[7] = Min;
Field[7].FieldsList = {{2, 4, 5, 6}};
Background Field = 7;

out[] = Extrude {{0, 0, {p["depth"]:.16g}}} {{ Surface{{1}}; Layers{{1}}; Recombine; }};

Physical Volume("fluid")         = {{out[1]}};
Physical Surface("front")        = {{1}};
Physical Surface("back")         = {{out[0]}};
Physical Surface("inlet_outlet") = {{out[2], out[3], out[4], out[5]}};
Physical Surface("airfoil")      = {{out[6], out[7], out[8], out[9], out[10]}};
"""
    system_dir = Path(target) / "system"
    system_dir.mkdir(parents=True, exist_ok=True)
    (system_dir / "plate.geo").write_text(geo)


# ---------------------------------------------------------------------------
# Patches, prism stack, finish
# ---------------------------------------------------------------------------
def set_patch_types(target):
    path = Path(target) / "constant" / "polyMesh" / "boundary"
    text = re.sub(r"\n\s*physicalType\s+[^;]+;", "", path.read_text())
    for name, patch_type in PATCH_TYPES.items():
        pattern = rf"(\n\s*{name}\s*\n\s*\{{[^}}]*?\n\s*type\s+)[^;]+;"
        text, count = re.subn(pattern, rf"\g<1>{patch_type};", text, count=1)
        if not count:
            raise ApproachError(f"mesh has no patch {name}")
    path.write_text(text)


def _render(name, target, substitutions):
    text = (TEMPLATE_DIR / name).read_text()
    for key, value in substitutions.items():
        text = text.replace(key, str(value))
    (Path(target) / "system" / name).write_text(text)


def add_prism_layers(target, p):
    ratio, n = float(p["expansionRatio"]), int(p["nPrisms"])
    total = stack_total_thickness(p["firstLayerThickness"], ratio, n)
    outermost = p["firstLayerThickness"] * ratio ** (n - 1)
    print(f"    prisms: {n} layers, ratio {ratio:g}, stack {1e3 * total:.2f} mm, outermost "
          f"{1e3 * outermost:.2f} mm, core/outermost {p['wallCellSize'] / outermost:.1f}x")
    _render("meshQualityDict", target, {})
    _render("snappyHexMeshDict", target, {
        "@N_PRISMS@": n,
        "@FIRST_LAYER@": f"{p['firstLayerThickness']:.16g}",
        "@EXPANSION_RATIO@": f"{ratio:.9f}",
        "@MIN_THICKNESS@": f"{p['minThickness']:.16g}",
        "@LOCATION_IN_MESH@": f"(2 0 {0.5 * p['depth']:.16g})",
    })
    _gmsh._foam(["snappyHexMesh", "-overwrite"], target, "log.snappyHexMesh")
    log = (Path(target) / "log.snappyHexMesh").read_text()
    extruded = re.findall(r"Extruding \d+ out of \d+ faces \(([\d.]+)%\)", log)
    coverage = float(extruded[-1]) if extruded else 0.0
    added = re.findall(r"Added (\d+) out of (\d+) cells", log)
    fraction = 100.0 * int(added[-1][0]) / max(int(added[-1][1]), 1) if added else 0.0
    print(f"    layers: on {coverage:.1f} % of the wall faces, {fraction:.1f} % of the cells")
    if min(coverage, fraction) < p["minLayerCoverage"]:
        raise ApproachError(
            f"prism stack incomplete: {coverage:.1f} % of the wall faces, {fraction:.1f} % of "
            f"the layer cells (limit {p['minLayerCoverage']:g} %), see log.snappyHexMesh")
    return {"totalLayerThickness": round(total, 9), "outermostLayer": round(outermost, 9),
            "layerCoverage": coverage, "layerCells": f"{added[-1][0]}/{added[-1][1]}"}


def finalize(target, meta):
    _gmsh._foam(["renumberMesh", "-constant", "-overwrite"], target, "log.renumberMesh")
    found = _gmsh.patch_names(target)
    if found != set(PATCH_TYPES):
        raise ApproachError(f"patches are {sorted(found)}, expected {sorted(PATCH_TYPES)}")
    _gmsh._run(["checkMesh", "-allTopology", "-allGeometry"], target, "log.checkMesh")
    log = (Path(target) / "log.checkMesh").read_text()
    meta = dict(meta)
    for key, pattern in (("nCells", r"^\s*cells:\s+(\d+)"),
                         ("maxNonOrtho", r"non-orthogonality Max:\s*([\d.eE+-]+)"),
                         ("avgNonOrtho", r"non-orthogonality Max:.*average:\s*([\d.eE+-]+)"),
                         ("maxSkewness", r"Max skewness = ([\d.eE+-]+)")):
        match = re.search(pattern, log, re.MULTILINE)
        meta[key] = float(match.group(1)) if match else None
    if meta["nCells"]:
        meta["nCells"] = int(meta["nCells"])
    return meta


class GmshTriApproach(AirfoilApproach):
    name = "gmshTri"
    dual = False
    defaults = {
        # Same names and values as turbulentFlatPlate/meshing/approaches/gmshTri.py
        "wallCellSize": 0.005,
        "distMin": 0.01,
        "nPrisms": 50,
        "firstLayerThickness": 1.0e-06,
        "expansionRatio": 1.17,
        "minThickness": 1.0e-09,
        # growth of the cell size with the wall distance, flat plate:
        # (farCellSize - wallCellSize)/(distMax - distMin) = 0.055/0.39
        "growth": 0.141,
        # outermost cells of the blockMesh reference: 2.4 m
        "farCellSize": 2.5,
        # shock and wake boxes of the supplied script; None = wallCellSize, its default
        "regionCellSize": None,
        "nearBox": (-0.15, 1.0, -0.15, 0.55),
        "wakeBox": (1.0, 2.5, -0.15, 0.3),
        # supplied script: 0.39 mm (20 cells on the trailing edge).  0.6 mm halves the number
        # of faces above 70 deg that the 15 mm stack leaves at its rim behind the trailing edge
        "trailingEdgeCellSize": 0.0006,
        "depth": 0.0375,
        "minLayerCoverage": 95.0,
    }

    def build(self, work, p):
        write_geo(work, p)
        _gmsh.run_gmsh(work)
        _gmsh.gmsh_to_foam(work)
        set_patch_types(work)
        if self.dual:
            _gmsh.dualize(work, p)
            set_patch_types(work)
        stack = add_prism_layers(work, p)
        _gmsh._foam(["transformPoints", "-rotate", "((0 1 0) (0 0 1))"], work,
                    "log.transformPoints.rotate")
        return finalize(work, {"tool": "gmsh+polyDualMesh+snappy" if self.dual else "gmsh+snappy",
                               "core": "polyDual" if self.dual else "tri",
                               "params": p, **stack})


class GmshHexApproach(GmshTriApproach):
    name = "gmshHex"
    dual = True
    defaults = dict(GmshTriApproach.defaults, dualFeatureAngle=60)


APPROACHES = {a.name: a for a in (BlockMeshApproach(), GmshTriApproach(), GmshHexApproach())}


def get_approach(name):
    if name not in APPROACHES:
        raise ApproachError(f"unknown approach '{name}', available: {sorted(APPROACHES)}")
    return APPROACHES[name]
