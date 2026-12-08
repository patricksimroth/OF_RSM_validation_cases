"""
_hanging.py - shared steps of the hanging-node ("HN") approaches.

The HN approaches decouple the streamwise resolution of the prism stack from
the size of the core cells it hands over to: every prism column meets
2**coreRefinement core faces at the top of the stack.  OpenFOAM needs no
special data structure for that - the top prism cell is a polyhedron with
several top faces, and its front/back polygons carry the hanging points as
collinear vertices.  Everything here works on the 2-D cells (the z = 0
polygons) and extrudes them one cell deep at the end.

  gmshTriHN / gmshHexHN (pure gmsh + this module, no snappy):
      prism_strip         structured quad strip 0 <= y <= H in Python, the
                          stack defined exactly as snappy receives it
                          (firstLayerThickness, expansionRatio, nPrisms)
      run_gmsh_core       gmsh (_gmsh_core.py) triangulates only H <= y <= yTop,
                          with 2**coreRefinement interface nodes per column
      (gmshHexHN)         the CORE ALONE goes through polyDualMesh (+ the 2-D
                          repair of _gmsh.dualize) and is read back
                          (read_polymesh_2d) - the strip never sees
                          polyDualMesh, so it stays intact
      join_on_interface   the union of the interface nodes of both sides is
                          inserted into the cells of both sides

  snappyHN / snappy45HN (snappy core at the fine level):
      the parent mesh at wallLevel + coreRefinement, read back
      (ascii_copy + read_polymesh_2d); coarsen_prisms merges every
      2**coreRefinement layer columns into one, keeping the core untouched

  write_polymesh_2d       2-D cells -> constant/polyMesh (points, faces, owner,
                          neighbour, boundary), patches from edge positions
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..common import VENV_PYTHON
from .base import ApproachError

CORE_SCRIPT = Path(__file__).resolve().parent / "_gmsh_core.py"

FOAM_HEADER = """\
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    location    "constant/polyMesh";
    object      {obj};{note}
}}
"""


# ---------------------------------------------------------------------------
# Prism strip
# ---------------------------------------------------------------------------
def stack_heights(first, ratio, n):
    """y_j = first * (r**j - 1)/(r - 1), j = 0 .. n (y_n = stack height H)."""
    j = np.arange(n + 1, dtype=float)
    if abs(ratio - 1.0) < 1e-12:
        return first * j
    return first * (ratio ** j - 1.0) / (ratio - 1.0)


def column_counts(p):
    """Prism columns upstream of / along the plate for prismCellSize."""
    n_up = max(1, round(-p["xInlet"] / p["prismCellSize"]))
    n_plate = max(1, round(p["xOutlet"] / p["prismCellSize"]))
    return n_up, n_plate


def prism_strip(p):
    """Structured quad strip under the core: (points, cells, H).

    Uniform columns on [xInlet, 0] and [0, xOutlet] (a node at the leading
    edge), geometric rows from the wall.  Cells are CCW index lists.
    """
    n_up, n_plate = column_counts(p)
    xs = np.concatenate([np.linspace(p["xInlet"], 0.0, n_up + 1),
                         np.linspace(0.0, p["xOutlet"], n_plate + 1)[1:]])
    ys = stack_heights(p["firstLayerThickness"], float(p["expansionRatio"]),
                       int(p["nPrisms"]))
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)               # row j = height ys[j]
    points = np.column_stack([X.ravel(), Y.ravel()])
    cells = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            cells.append([a, a + 1, a + 1 + nx, a + nx])
    return points, cells, float(ys[-1])


# ---------------------------------------------------------------------------
# gmsh core
# ---------------------------------------------------------------------------
def _gmsh_python():
    """(python interpreter, env) with the gmsh module importable."""
    env = os.environ.copy()
    if Path(VENV_PYTHON).is_file():
        lib_dir = Path(VENV_PYTHON).parents[1] / "lib"
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(lib_dir)] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        return str(VENV_PYTHON), env
    return sys.executable, env


def run_gmsh_core(target, p, H):
    """Triangulate H <= y <= yTop; (points, tris) with CCW triangles."""
    target = Path(target)
    n_up, n_plate = column_counts(p)
    k = 2 ** int(p["coreRefinement"])
    work = target / "system"
    work.mkdir(parents=True, exist_ok=True)
    params = {key: float(p[key]) for key in
              ("xInlet", "xOutlet", "yTop", "farCellSize", "distMin", "distMax")}
    params.update(H=H, nUp=n_up * k, nPlate=n_plate * k,
                  coreCellSize=p["prismCellSize"] / k)
    (work / "core.json").write_text(json.dumps(params, indent=2))
    python, env = _gmsh_python()
    out = target / "constant" / "core.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(target / "log.gmshCore", "w") as log:
        rc = subprocess.run([python, str(CORE_SCRIPT), str(work / "core.json"), str(out)],
                            stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0 or not out.is_file():
        raise ApproachError(f"gmsh core failed (rc={rc}), see log.gmshCore")
    data = np.load(out)
    points, tris = data["points"], data["tris"].copy()
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tris[signed < 0] = tris[signed < 0][:, ::-1]
    return points, [list(t) for t in tris]


# ---------------------------------------------------------------------------
# Joining strip and core
# ---------------------------------------------------------------------------
def _polygon_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def join_on_interface(parts, H, tol):
    """Merge several 2-D cell sets that only touch on the line y = H.

    parts: [(points, cells), ...].  Returns (points, cells) with
      - coincident interface points merged (within tol in x),
      - every interface point that lies on a cell edge inserted into that
        cell's polygon (the hanging nodes), so all edges are conformal.
    """
    points = np.vstack([pts for pts, _ in parts]).astype(float)
    offsets = np.cumsum([0] + [len(pts) for pts, _ in parts])
    cells = [[i + off for i in c] for (pts, cs), off in zip(parts, offsets) for c in cs]

    on_line = np.abs(points[:, 1] - H) < tol
    points[on_line, 1] = H
    idx = np.flatnonzero(on_line)
    idx = idx[np.argsort(points[idx, 0], kind="stable")]
    remap = np.arange(len(points))
    rep, unique_line = idx[0], [idx[0]]
    for i in idx[1:]:
        if points[i, 0] - points[rep, 0] < tol:
            remap[i] = rep
        else:
            rep = i
            unique_line.append(i)
    line_x = points[unique_line, 0]
    line_idx = np.array(unique_line)

    used = np.zeros(len(points), bool)
    joined = []
    for cell in cells:
        cell = [int(remap[i]) for i in cell]
        poly = []
        for a, b in zip(cell, cell[1:] + cell[:1]):
            poly.append(a)
            if on_line[a] and on_line[b]:
                xa, xb = points[a, 0], points[b, 0]
                lo, hi = sorted((xa, xb))
                sel = line_idx[(line_x > lo + tol) & (line_x < hi - tol)]
                sel = sorted(sel, key=lambda i: points[i, 0], reverse=xa > xb)
                poly.extend(int(i) for i in sel)
        used[poly] = True
        joined.append(poly)
    # compact the point list
    new_id = -np.ones(len(points), dtype=np.int64)
    new_id[used] = np.arange(used.sum())
    return points[used], [[int(new_id[i]) for i in c] for c in joined]


# ---------------------------------------------------------------------------
# polyMesh writer / reader
# ---------------------------------------------------------------------------
def domain_classifier(p, tol, interface_y=None):
    """Patch name of a boundary edge from its midpoint (x, y)."""
    def classify(x, y):
        if abs(x - p["xInlet"]) < tol:
            return "inlet"
        if abs(x - p["xOutlet"]) < tol:
            return "outlet"
        if abs(y - p["yTop"]) < tol:
            return "topWall"
        if interface_y is not None and abs(y - interface_y) < tol:
            return "interface"
        if abs(y) < tol:
            return "bottomWall" if x > 0 else "symmetry"
        raise ApproachError(f"boundary edge at ({x:.6g}, {y:.6g}) fits no patch")
    return classify


def write_polymesh_2d(target, points, cells, depth, classify, patch_types,
                      front_back=("frontAndBack",)):
    """Extrude 2-D polygons one cell deep (z = 0 .. depth) into constant/polyMesh.

    front_back: one name -> both z faces in one patch; two names (z0, z1) ->
    separate patches for the faces at z = 0 and z = depth.
    Returns {nCells, nFaces, nPoints, volume}.
    """
    points = np.asarray(points, float)
    n2 = len(points)
    cells = [list(c) if _polygon_area(points[c]) > 0 else list(c)[::-1] for c in cells]
    areas = np.array([_polygon_area(points[c]) for c in cells])
    if (areas <= 0).any():
        raise ApproachError(f"{int((areas <= 0).sum())} degenerate 2-D cells")

    edges = {}
    for ci, c in enumerate(cells):
        for a, b in zip(c, c[1:] + c[:1]):
            edges.setdefault((min(a, b), max(a, b)), []).append((ci, a, b))

    internal, boundary = [], {}
    for key, users in edges.items():
        if len(users) == 2:
            (c0, a0, b0), (c1, _, _) = sorted(users)
            internal.append((c0, c1, [a0, b0, b0 + n2, a0 + n2]))
        elif len(users) == 1:
            ci, a, b = users[0]
            mid = 0.5 * (points[a] + points[b])
            boundary.setdefault(classify(*mid), []).append((ci, [a, b, b + n2, a + n2]))
        else:
            raise ApproachError(f"edge {key} shared by {len(users)} cells")
    internal.sort(key=lambda f: (f[0], f[1]))

    back = [(ci, [i for i in reversed(c)]) for ci, c in enumerate(cells)]
    front = [(ci, [i + n2 for i in c]) for ci, c in enumerate(cells)]
    if len(front_back) == 1:
        boundary[front_back[0]] = back + front
    else:
        boundary[front_back[0]], boundary[front_back[1]] = back, front

    faces = [f for _, _, f in internal]
    owner = [o for o, _, _ in internal]
    neighbour = [n for _, n, _ in internal]
    patches = []
    for name in sorted(boundary, key=lambda n: (n in front_back, n)):
        flist = sorted(boundary[name], key=lambda f: f[0])
        patches.append((name, len(faces), len(flist)))
        faces += [f for _, f in flist]
        owner += [o for o, _ in flist]

    poly = Path(target) / "constant" / "polyMesh"
    if poly.exists():
        shutil.rmtree(poly)
    poly.mkdir(parents=True)
    note = (f'\n    note        "nPoints:{2 * n2}  nCells:{len(cells)}  '
            f'nFaces:{len(faces)}  nInternalFaces:{len(internal)}";')
    pts3 = np.vstack([np.column_stack([points, np.zeros(n2)]),
                      np.column_stack([points, np.full(n2, depth)])])
    with open(poly / "points", "w") as fh:
        fh.write(FOAM_HEADER.format(cls="vectorField", obj="points", note=""))
        fh.write(f"\n{len(pts3)}\n(\n")
        fh.writelines(f"({x:.16g} {y:.16g} {z:.16g})\n" for x, y, z in pts3)
        fh.write(")\n")
    with open(poly / "faces", "w") as fh:
        fh.write(FOAM_HEADER.format(cls="faceList", obj="faces", note=""))
        fh.write(f"\n{len(faces)}\n(\n")
        fh.writelines(f"{len(f)}({' '.join(map(str, f))})\n" for f in faces)
        fh.write(")\n")
    for name, data in (("owner", owner), ("neighbour", neighbour)):
        with open(poly / name, "w") as fh:
            fh.write(FOAM_HEADER.format(cls="labelList", obj=name, note=note))
            fh.write(f"\n{len(data)}\n(\n")
            fh.writelines(f"{i}\n" for i in data)
            fh.write(")\n")
    with open(poly / "boundary", "w") as fh:
        fh.write(FOAM_HEADER.format(cls="polyBoundaryMesh", obj="boundary", note=""))
        fh.write(f"\n{len(patches)}\n(\n")
        for name, start, n in patches:
            ptype = patch_types.get(name, "patch")
            group = f"\n        inGroups        1({ptype});" if ptype in ("wall", "empty") else ""
            fh.write(f"    {name}\n    {{\n        type            {ptype};{group}\n"
                     f"        nFaces          {n};\n        startFace       {start};\n    }}\n")
        fh.write(")\n")
    return {"nCells": len(cells), "nFaces": len(faces), "nPoints": len(pts3),
            "volume": float(areas.sum() * depth)}


def _foam_body(path):
    text = Path(path).read_text()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"FoamFile\s*\{.*?\}", "", text, count=1, flags=re.S)


def _read_list(path):
    """Body of an ascii OpenFOAM list file -> list of item strings."""
    body = _foam_body(path)
    m = re.search(r"(\d+)\s*\(", body)
    if not m:
        raise ApproachError(f"cannot parse {path} (binary format?)")
    inner = body[m.end():body.rindex(")")]
    return int(m.group(1)), inner


def read_polymesh(case):
    """(points (n,3), faces, owner, {patch: (start, nFaces)}) of an ascii polyMesh."""
    poly = Path(case) / "constant" / "polyMesh"
    _, inner = _read_list(poly / "points")
    pts = np.array([list(map(float, v.split())) for v in re.findall(r"\(([^()]*)\)", inner)])
    _, inner = _read_list(poly / "faces")
    faces = [list(map(int, f.split())) for f in re.findall(r"\d+\s*\(([^()]*)\)", inner)]
    _, inner = _read_list(poly / "owner")
    owner = list(map(int, inner.split()))
    bnd = _foam_body(poly / "boundary")
    patches = {m.group(1): (int(m.group(3)), int(m.group(2))) for m in re.finditer(
        r"(\w+)\s*\{[^}]*?nFaces\s+(\d+);[^}]*?startFace\s+(\d+);", bnd, re.S)}
    return pts, faces, owner, patches


def read_polymesh_2d(case, patch):
    """2-D cells of a one-cell-deep mesh from the faces of a z patch:
    (points2d, cells), cells ordered by cell label, points compacted.

    patch may hold both z planes (frontAndBack); then the lower one counts.
    The case must be ascii (see ascii_copy).
    """
    pts, faces, owner, patches = read_polymesh(case)
    if patch not in patches:
        raise ApproachError(f"patch {patch} not found in {Path(case) / 'constant/polyMesh'}")
    start, n = patches[patch]
    ztol = 1e-9 * max(1.0, float(np.ptp(pts[:, 2])))
    # the lower of the z planes the patch lies on (a front or back patch can
    # end up on either plane, depending on the extrusion direction)
    plane = min(float(pts[faces[f], 2].max()) for f in range(start, start + n))
    sel = [f for f in range(start, start + n)
           if np.all(np.abs(pts[faces[f], 2] - plane) < ztol)]
    if not sel:
        raise ApproachError(f"patch {patch} has no planar z faces")
    used = sorted({i for f in sel for i in faces[f]})
    new_id = {old: new for new, old in enumerate(used)}
    by_cell = {owner[f]: [new_id[i] for i in faces[f]] for f in sel}
    return pts[used, :2], [by_cell[c] for c in sorted(by_cell)]


def ascii_copy(target, foam):
    """Copy of target's polyMesh in <target>/_ascii, converted to ascii.

    The case controlDict may write binary (base_case does); foamFormatConvert
    with an ascii controlDict makes it readable for read_polymesh*.
    """
    target = Path(target)
    work = target / "_ascii"
    if work.exists():
        shutil.rmtree(work)
    (work / "system").mkdir(parents=True)
    for name in ("controlDict", "fvSchemes", "fvSolution"):
        shutil.copy2(target / "system" / name, work / "system" / name)
    control = work / "system" / "controlDict"
    text = re.sub(r"\bwriteFormat\s+\w+;", "writeFormat ascii;", control.read_text())
    text = re.sub(r"\bwriteCompression\s+\w+;", "writeCompression off;", text)
    control.write_text(text)
    shutil.copytree(target / "constant" / "polyMesh", work / "constant" / "polyMesh")
    for sets in (work / "constant" / "polyMesh" / "sets",):
        shutil.rmtree(sets, ignore_errors=True)
    foam(["foamFormatConvert", "-constant"], work, "log.foamFormatConvert")
    return work


# ---------------------------------------------------------------------------
# snappy cores: coarsen the prism columns under a fine core
# ---------------------------------------------------------------------------
def _merge_polygons(polys):
    """Union of edge-adjacent CCW polygons: directed edges that appear in both
    directions are interior and cancel, the rest is chained into one loop."""
    directed = {(a, b) for p in polys for a, b in zip(p, p[1:] + p[:1])}
    outer = [(a, b) for a, b in directed if (b, a) not in directed]
    nxt = {}
    for a, b in outer:
        if a in nxt:
            raise ApproachError("merged prism cells are not simply connected")
        nxt[a] = b
    loop = [outer[0][0]]
    while nxt[loop[-1]] != loop[0]:
        loop.append(nxt[loop[-1]])
        if len(loop) > len(outer):
            break
    if len(loop) != len(outer):
        raise ApproachError("merged prism cells do not form a single loop")
    return loop


def prism_columns(points, cells, n_layers, tol):
    """Columns of layer cells above every wall edge (|y| < tol):
    [(x_mid, [cells], (wall point, wall point))].

    Walks from the wall cell through the edge opposite to the lower edge, which
    is how snappy stacks its layer quads; stops early at a non-quad cell or a
    missing neighbour (column shorter than n_layers - collapsed layers).
    """
    edge_users = {}
    for ci, c in enumerate(cells):
        for a, b in zip(c, c[1:] + c[:1]):
            edge_users.setdefault((min(a, b), max(a, b)), []).append(ci)
    columns = []
    for key, users in edge_users.items():
        (x0, y0), (x1, y1) = points[key[0]], points[key[1]]
        # a wall edge lies at y ~ 0 and runs along it (horizontal): the slope
        # test keeps out the bottom edges of the inlet/outlet faces, which also
        # end within tol of y = 0
        if (len(users) != 1 or abs(y0) > tol or abs(y1) > tol
                or abs(y1 - y0) > 0.01 * abs(x1 - x0)):
            continue
        cur, low, col = users[0], set(key), [users[0]]
        while len(col) < n_layers:
            poly = cells[cur]
            if len(poly) != 4:
                break
            top = [(a, b) for a, b in zip(poly, poly[1:] + poly[:1])
                   if a not in low and b not in low]
            if len(top) != 1:
                break
            a, b = top[0]
            above = [u for u in edge_users[(min(a, b), max(a, b))] if u != cur]
            if not above:
                break
            cur, low = above[0], {a, b}
            col.append(cur)
        columns.append((0.5 * (points[key[0], 0] + points[key[1], 0]), col, key))
    return columns


def coarsen_prisms(points, cells, n_layers, k, wall_tol, collinear_tol=1e-6):
    """Merge every k fine prism columns into one, layer by layer.

    Grouping is by position: on each side of the leading edge the coarse width
    is k x the median fine wall-face length of that side, and each fine column
    goes to the bin floor(|x_mid| / width).  The coarse column edges thus sit
    at (the fine edge nearest to) multiples of that width from x = 0, the
    bottomWall / symmetry split is kept, and the short wall faces snappy45
    leaves at the leading edge do not skew the grouping as a plain count
    would.  The last bin at the inlet / outlet may be narrower.  Columns whose
    wall edge is not flat on y = 0 (|y| > wall_tol/100) are left unmerged.  Points that only merged prism cells
    use and that are straight-through (collinear) in all of them are dropped -
    the former column edges inside the stack and on the wall; on the stack top
    they are shared with the core and stay as hanging nodes.

    wall_tol: |y| below which a wall-edge end counts as on the wall.  snappy45
    snaps its leading-edge point only to ~0.7 um of y = 0, so use about the
    first layer thickness.  Returns (points, cells, info).
    """
    points = np.asarray(points, float)
    cells = [list(c) if _polygon_area(points[c]) > 0 else list(c)[::-1] for c in cells]
    columns = prism_columns(points, cells, n_layers, wall_tol)
    short = [x for x, col, _ in columns if len(col) != n_layers]
    if short:
        raise ApproachError(
            f"{len(short)} prism columns have fewer than {n_layers} layers (first at "
            f"x = {short[0]:.4g}) - snappy collapsed layers there; coarsening needs "
            f"full columns")
    lengths, flat = {}, {}
    for x, col, wall in columns:
        a = list(wall)
        lengths.setdefault(x > 0, []).append(float(np.ptp(points[a, 0])))
        # a wall edge that is not flat on y = 0 (snappy45's leading-edge point
        # sits ~0.7 um above the wall) lifts its whole column; merged into a
        # wide cell that kink would be a step of most of a 1 um layer
        flat[x] = bool(np.all(np.abs(points[a, 1]) <= 0.01 * wall_tol))
    width = {side: k * float(np.median(v)) for side, v in lengths.items()}
    groups = []
    for side in (False, True):
        ordered = sorted((c for c in columns if (c[0] > 0) == side), key=lambda c: abs(c[0]))
        last = None
        for x, col, _ in ordered:
            key = int(abs(x) // width[side]) if flat[x] else None
            if key is None or key != last:
                groups.append([])
            groups[-1].append((x, col))
            last = key
    groups = [sorted(g, key=lambda c: c[0]) for g in groups]

    merged_ids, replaced = [], set()
    new_cells = []
    for group in groups:
        if len(group) == 1:
            continue
        for j in range(n_layers):
            members = [col[j] for _, col in group]
            replaced.update(members)
            merged_ids.append(len(new_cells))
            new_cells.append(_merge_polygons([cells[m] for m in members]))
    first_other = len(new_cells)
    new_cells += [c for ci, c in enumerate(cells) if ci not in replaced]
    merged = set(merged_ids)

    users = {}
    for ci, c in enumerate(new_cells):
        for p in c:
            users.setdefault(p, []).append(ci)

    def straight(poly, i):
        a, b, c = points[poly[i - 1]], points[poly[i]], points[poly[(i + 1) % len(poly)]]
        u, v = b - a, c - b
        cross = abs(u[0] * v[1] - u[1] * v[0])
        return np.dot(u, v) > 0 and cross <= collinear_tol * np.linalg.norm(u) * np.linalg.norm(v)

    drop = set()
    for p, cs in users.items():
        if all(c in merged for c in cs) and all(
                straight(new_cells[c], new_cells[c].index(p)) for c in cs):
            drop.add(p)
    new_cells = [[p for p in c if p not in drop] for c in new_cells]
    used = np.zeros(len(points), bool)
    for c in new_cells:
        used[c] = True
    new_id = -np.ones(len(points), dtype=np.int64)
    new_id[used] = np.arange(used.sum())
    widths = []
    for group in groups:
        xs = [points[p, 0] for _, col in group for p in cells[col[0]]]
        widths.append(max(xs) - min(xs))
    info = {"prismColumnsFine": len(columns), "prismColumns": len(groups),
            "prismWidthRange": [round(float(min(widths)), 9), round(float(max(widths)), 9)],
            "nPrismCells": len(merged_ids) + sum(n_layers for g in groups if len(g) == 1),
            "nCoreCells": len(new_cells) - first_other - sum(
                n_layers for g in groups if len(g) == 1)}
    return points[used], [[int(new_id[p]) for p in c] for c in new_cells], info
