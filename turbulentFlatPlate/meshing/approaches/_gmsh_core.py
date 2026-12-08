"""
_gmsh_core.py - standalone gmsh script for the hanging-node approaches.

Meshes ONLY the isotropic core above the prism stack, y = H .. yTop, as a 2-D
triangulation and writes nodes + triangles to an .npz.  Run as a subprocess
(the gmsh wheel needs the GL runtime on LD_LIBRARY_PATH, see _gmsh.find_gmsh):

    python _gmsh_core.py <params.json> <out.npz>

params.json keys: xInlet, xOutlet, yTop, H, nUp, nPlate, coreCellSize,
farCellSize, distMin, distMax (distMin/distMax measured from the plate, y = 0,
like the gmshTri core).

The bottom curve (the interface to the prism stack) is split at x = 0 and both
parts are transfinite with nUp + 1 / nPlate + 1 uniformly spaced nodes, so the
interface nodes are a uniform subdivision of the prism columns.
"""
import json
import sys

import gmsh
import numpy as np


def main(param_path, out_path):
    p = json.loads(open(param_path).read())
    xi, xo, yt, H = p["xInlet"], p["xOutlet"], p["yTop"], p["H"]
    h_core, h_far = p["coreCellSize"], p["farCellSize"]

    gmsh.initialize(["-v", "2"])
    gmsh.model.add("core")
    geo = gmsh.model.geo
    p1 = geo.addPoint(xi, H, 0)
    p2 = geo.addPoint(0.0, H, 0)
    p3 = geo.addPoint(xo, H, 0)
    p4 = geo.addPoint(xo, yt, 0)
    p5 = geo.addPoint(xi, yt, 0)
    l_up = geo.addLine(p1, p2)
    l_pl = geo.addLine(p2, p3)
    l_out = geo.addLine(p3, p4)
    l_top = geo.addLine(p4, p5)
    l_in = geo.addLine(p5, p1)
    loop = geo.addCurveLoop([l_up, l_pl, l_out, l_top, l_in])
    surf = geo.addPlaneSurface([loop])
    geo.mesh.setTransfiniteCurve(l_up, int(p["nUp"]) + 1)
    geo.mesh.setTransfiniteCurve(l_pl, int(p["nPlate"]) + 1)
    geo.synchronize()

    # size graded with the distance from the PLATE (y = 0): distance from the
    # interface + H, so distMin/distMax mean the same as in gmshTri
    field = gmsh.model.mesh.field
    f_dist = field.add("Distance")
    field.setNumbers(f_dist, "CurvesList", [l_up, l_pl])
    field.setNumber(f_dist, "Sampling", 4000)
    f_thr = field.add("Threshold")
    field.setNumber(f_thr, "InField", f_dist)
    field.setNumber(f_thr, "SizeMin", h_core)
    field.setNumber(f_thr, "SizeMax", h_far)
    field.setNumber(f_thr, "DistMin", max(p["distMin"] - H, 0.0))
    field.setNumber(f_thr, "DistMax", max(p["distMax"] - H, 1e-9))
    field.setAsBackgroundMesh(f_thr)

    opt = gmsh.option
    opt.setNumber("Mesh.Algorithm", 6)
    opt.setNumber("Mesh.RecombineAll", 0)
    opt.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    opt.setNumber("Mesh.MeshSizeFromPoints", 0)
    opt.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.mesh.generate(2)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    xy = coords.reshape(-1, 3)[:, :2]
    index = {int(t): i for i, t in enumerate(tags)}
    _, elem_nodes = gmsh.model.mesh.getElementsByType(2, surf)
    tris = np.array([index[int(t)] for t in elem_nodes], dtype=np.int64).reshape(-1, 3)
    gmsh.finalize()
    np.savez(out_path, points=xy, tris=tris)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
