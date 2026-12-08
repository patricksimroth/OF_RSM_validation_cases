"""
snappyHN / snappy45HN approaches - the snappy / snappy45 core at a finer wall
level than the prism stack under it (hanging nodes on the stack top).

wallLevel keeps its meaning from snappy/snappy45 for the PRISMS (their
streamwise width is backgroundCellSize / 2**wallLevel, x sqrt(2) on snappy45);
the core next to the stack is coreRefinement levels finer:

  1. the parent approach, unchanged, at wallLevel + coreRefinement with
     refineDistance / 2**coreRefinement (the finest band keeps its thickness in
     cells, like the core_refinement sets): castellate + snap + addLayers on
     the FINE wall faces, 2-D collapse, patch split, finalize.  The core is
     therefore exactly the parent's mesh at the finer level.
  2. coarsen_prisms: every 2**coreRefinement fine layer columns are merged,
     layer by layer, into one (binned by position from the leading edge, so
     the short wall faces snappy45 leaves at x = 0 do not skew the grouping),
     and the former column edges inside the stack and on the wall are
     dropped.  On the stack top they stay - those are the hanging nodes.
     Columns whose wall edge is not flat stay unmerged: snappy45 snaps its
     leading-edge point ~0.7 um above the wall, which lifts the two columns
     next to x = 0 by most of the 1 um first layer; merged into 2.5 mm cells
     that step gave skewness ~39 and 76 deg non-orthogonality.
  3. the 2-D cells are written back as constant/polyMesh (write_polymesh_2d),
     then renumberMesh + checkMesh.

Why coarsen the prisms instead of refining the core: refining the coarse core
afterwards with refineMesh works on snappy (pure hexes), but not on snappy45.
Its first core row on the stack is triangles (half diamonds), and refineMesh
turned them and the snapped hexes next to them into slivers - with the hex
looper along the global or the tilted axes alike - and with geometric plane
cuts it left fans of small cells at every prism corner (max skewness 4.7).
Coarsening keeps every core cell exactly as snappy made it, for both variants.
"""
import math
import shutil
from pathlib import Path

from . import _gmsh, _hanging
from .base import ApproachError
from .snappy import X_INLET, X_OUTLET, Y_TOP, SnappyApproach
from .snappy45 import Snappy45Approach

HN_DEFAULTS = {"coreRefinement": 0}


class _CoarsenPrismsMixin:
    def generate(self, target_case, params):
        p = self.validate(params)
        m = int(p["coreRefinement"])
        if m < 0:
            raise ApproachError("coreRefinement must be >= 0")
        target = Path(target_case)
        fine = {k: v for k, v in p.items() if k not in HN_DEFAULTS}
        fine["wallLevel"] = int(p["wallLevel"]) + m
        fine["refineDistance"] = p["refineDistance"] / 2 ** m
        meta = super().generate(target, fine)
        # counts of the fine snappy mesh (before the columns are merged)
        meta["fineMesh"] = {"wallLevel": fine["wallLevel"],
                            "refineDistance": fine["refineDistance"],
                            **{k: meta.pop(k) for k in ("nCells", "layerCells3D", "layerCells",
                                                        "wallFaces", "wallFaceSpacing")
                               if k in meta}}
        meta["params"] = p
        meta["coreRefinement"] = m
        prism = self.prism_cell_size(p)
        meta["prismCellSize"] = round(prism, 9)
        meta["coreCellSize"] = round(prism / 2 ** m, 9)
        if m == 0:
            meta["nCells"] = meta["fineMesh"]["nCells"]
            return meta

        work = _hanging.ascii_copy(target, _gmsh._foam)
        points, cells = _hanging.read_polymesh_2d(work, "frontAndBack")
        shutil.rmtree(work)
        geometry = {"xInlet": X_INLET, "xOutlet": X_OUTLET, "yTop": Y_TOP}
        # snapped boundary points sit on the domain sides only to snap accuracy
        tol = 1e-6 * (X_OUTLET - X_INLET)
        points, cells, info = _hanging.coarsen_prisms(
            points, cells, int(p["nPrisms"]), 2 ** m, p["firstLayerThickness"])
        depth = float(p["depth"])
        written = _hanging.write_polymesh_2d(target, points, cells, depth,
                                             _hanging.domain_classifier(geometry, tol),
                                             _gmsh.PATCH_TYPES)
        expected = (X_OUTLET - X_INLET) * Y_TOP * depth
        if abs(written["volume"] - expected) > 1e-6 * expected:
            raise ApproachError(f"coarsened mesh volume {written['volume']:.10g} != domain "
                                f"{expected:.10g}")
        final = _gmsh.finalize(target, meta)
        final.pop("layerCells", None)  # finalize re-reads the fine snappy log
        final.update(info)
        final["tool"] = meta["tool"] + f" at wallLevel {fine['wallLevel']}, prism columns x{2 ** m} merged"
        return final


class SnappyHNApproach(_CoarsenPrismsMixin, SnappyApproach):
    name = "snappyHN"
    defaults = {**SnappyApproach.defaults, **HN_DEFAULTS}

    @staticmethod
    def prism_cell_size(p):
        h = Y_TOP / round(Y_TOP / p["backgroundCellSize"])
        return h / 2 ** int(p["wallLevel"])


class Snappy45HNApproach(_CoarsenPrismsMixin, Snappy45Approach):
    name = "snappy45HN"
    defaults = {**Snappy45Approach.defaults, **HN_DEFAULTS}

    @staticmethod
    def prism_cell_size(p):
        # wall faces of the tilted squares are h*sqrt(2) long
        return float(p["backgroundCellSize"]) * math.sqrt(2.0) / 2 ** int(p["wallLevel"])
