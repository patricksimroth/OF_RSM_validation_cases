"""
gmshTriHN approach - triangular gmsh core on a structured prism strip, with the
core refined independently of the prism columns (hanging nodes on the stack
top).  Pure gmsh + Python, no snappyHexMesh.

  1. prism strip in Python: prismCellSize columns (node at the leading edge),
     nPrisms geometric rows from firstLayerThickness / expansionRatio, height H.
  2. gmsh triangulates H <= y <= yTop; the interface carries
     2**coreRefinement nodes per prism column, the size field is gmshTri's
     (coreCellSize = prismCellSize / 2**coreRefinement at the wall, farCellSize
     beyond distMax, distances from the plate).
  3. join on y = H (hanging nodes as collinear vertices), extrude one cell,
     write constant/polyMesh with the final patch names and types.
  4. renumberMesh + checkMesh + patch-set check (_gmsh.finalize).

coreRefinement 0 gives a conformal mesh (one core face per prism column).
"""
from . import _gmsh, _hanging
from .base import Approach, ApproachError
from .gmshTri import GmshTriApproach

HN_DEFAULTS = {
    "xInlet": GmshTriApproach.defaults["xInlet"],
    "xOutlet": GmshTriApproach.defaults["xOutlet"],
    "yTop": GmshTriApproach.defaults["yTop"],
    "depth": GmshTriApproach.defaults["depth"],
    # streamwise prism spacing and the number of core halvings on top of it
    "prismCellSize": 0.0025,
    "coreRefinement": 0,
    "farCellSize": 0.06,
    "distMin": 0.01,
    "distMax": 0.4,
    "nPrisms": 50,
    "firstLayerThickness": 1.0e-06,
    "expansionRatio": 1.17,
}


class GmshTriHNApproach(Approach):
    name = "gmshTriHN"
    defaults = dict(HN_DEFAULTS)

    def tolerance(self, p):
        return 1e-9 * (p["xOutlet"] - p["xInlet"])

    def build_core(self, target_case, p, H):
        return _hanging.run_gmsh_core(target_case, p, H)

    def generate(self, target_case, params):
        p = self.validate(params)
        if int(p["coreRefinement"]) < 0:
            raise ApproachError("coreRefinement must be >= 0")
        tol = self.tolerance(p)
        strip_pts, strip_cells, H = _hanging.prism_strip(p)
        core_pts, core_cells = self.build_core(target_case, p, H)
        points, cells = _hanging.join_on_interface(
            [(strip_pts, strip_cells), (core_pts, core_cells)], H, tol)
        info = _hanging.write_polymesh_2d(
            target_case, points, cells, p["depth"],
            _hanging.domain_classifier(p, tol), _gmsh.PATCH_TYPES)
        n_up, n_plate = _hanging.column_counts(p)
        expected = (p["xOutlet"] - p["xInlet"]) * p["yTop"] * p["depth"]
        if abs(info["volume"] - expected) > 1e-9 * expected:
            raise ApproachError(f"mesh volume {info['volume']:.12g} != domain "
                                f"{expected:.12g} - cells overlap or leave gaps")
        n = int(p["nPrisms"])
        return _gmsh.finalize(target_case, {
            "tool": f"python strip + {self.core_label}",
            "core": self.core_name, "params": p,
            "stackHeight": round(H, 9),
            "outermostLayer": round(p["firstLayerThickness"]
                                    * float(p["expansionRatio"]) ** (n - 1), 9),
            "prismColumns": n_up + n_plate,
            "coreCellSize": p["prismCellSize"] / 2 ** int(p["coreRefinement"]),
            "nPrismCells": len(strip_cells), "nCoreCells": len(core_cells),
        })

    core_label = "gmsh tri core"
    core_name = "tri"
