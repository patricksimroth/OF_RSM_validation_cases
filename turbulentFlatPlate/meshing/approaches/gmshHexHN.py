"""
gmshHexHN approach - hexagon-dominant polyDual core on a structured prism
strip, core refined independently of the prism columns (hanging nodes).

Same as gmshTriHN, except that the core ALONE is dualized before the join:

  2a. the gmsh core triangles are written as a core-only polyMesh in
      <target>/_core (patches interface/inlet/outlet/topWall, front at z = 0
      and back at z = depth - the layout _gmsh.dualize expects);
  2b. _gmsh.dualize: polyDualMesh + setSet/subsetMesh/combinePatchFaces/
      extrudeMesh 2-D repair, exactly as gmshHex;
  2c. the dual cells are read back from the z = 0 patch.

The prism strip never passes through polyDualMesh, which is what keeps the
stack intact (dualizing the whole mesh turns the prism layer into polygons).
The dual's interface nodes are the edge midpoints of the triangulation
(+ kept vertices); the join merges them with the prism nodes, whatever they
are.
"""
import re
import shutil
from pathlib import Path

from . import _gmsh, _hanging
from .gmshTriHN import GmshTriHNApproach


class GmshHexHNApproach(GmshTriHNApproach):
    name = "gmshHexHN"
    defaults = dict(GmshTriHNApproach.defaults, dualFeatureAngle=60)
    core_label = "gmsh tri core -> polyDualMesh"
    core_name = "polyDual"

    def build_core(self, target_case, p, H):
        tri_pts, tri_cells = _hanging.run_gmsh_core(target_case, p, H)
        target = Path(target_case)
        work = target / "_core"
        if work.exists():
            shutil.rmtree(work)
        (work / "system").mkdir(parents=True)
        for name in ("controlDict", "fvSchemes", "fvSolution"):
            shutil.copy2(target / "system" / name, work / "system" / name)
        # the dual is read back by read_polymesh_2d, which needs ascii
        control = work / "system" / "controlDict"
        text = re.sub(r"\bwriteFormat\s+\w+;", "writeFormat ascii;", control.read_text())
        text = re.sub(r"\bwriteCompression\s+\w+;", "writeCompression off;", text)
        control.write_text(text)
        tol = self.tolerance(p)
        types = dict(_gmsh.PATCH_TYPES, interface="patch")
        _hanging.write_polymesh_2d(work, tri_pts, tri_cells, p["depth"],
                                   _hanging.domain_classifier(p, tol, interface_y=H),
                                   types, front_back=("front", "back"))
        _gmsh.dualize(work, p)
        return _hanging.read_polymesh_2d(work, "back")
