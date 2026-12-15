"""
mesh_windows.py - the mesh around the airfoil, at the leading edge, in the shock region
and at the trailing edge, one column per mesh: summary/mesh_windows.png.

Reads constant/polyMesh only, so it also works on a case that has not been run.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

import _oat15a as oat  # noqa: E402
from _oat15a import pp  # noqa: E402

# row label: (x0, x1, z0, z1)
WINDOWS = {
    "airfoil": (-0.25, 1.35, -0.3, 0.6),
    "leading edge": (-0.03, 0.05, -0.025, 0.02),
    "shock region": (0.42, 0.58, 0.05, 0.14),
    "trailing edge": (0.96, 1.05, -0.028, 0.0226),
}


def main():
    _, cases, out = oat.arguments(__doc__)
    meshes = {}
    for case in cases:
        meshes.setdefault(case.mesh_key, case)
    cases = list(meshes.values())
    fig, axes = plt.subplots(len(WINDOWS), len(cases), squeeze=False,
                             figsize=(pp.REPORT_WIDTH_IN, 0.25 + len(WINDOWS) * 0.6
                                      * pp.REPORT_WIDTH_IN / len(cases)))
    for j, case in enumerate(cases):
        mesh = case.path / "constant" / "polyMesh"
        points = oat.read_points(mesh)[:, [0, 2]]
        faces = oat.read_patch_faces(mesh, "front")
        centres = np.array([points[f].mean(axis=0) for f in faces])
        for i, (name, (x0, x1, z0, z1)) in enumerate(WINDOWS.items()):
            ax = axes[i][j]
            margin = 0.1 * (x1 - x0)
            inside = np.flatnonzero((centres[:, 0] > x0 - margin) & (centres[:, 0] < x1 + margin)
                                    & (centres[:, 1] > z0 - margin) & (centres[:, 1] < z1 + margin))
            ax.add_collection(PolyCollection([points[faces[k]] for k in inside], facecolors="none",
                                             edgecolors=pp.INK, linewidths=0.2))
            ax.set(xlim=(x0, x1), ylim=(z0, z1), aspect="equal", xticks=[], yticks=[])
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(name)
            if i == 0:
                ax.set_title(case.mesh_label)
        print(f"{case.path.name}: {len(faces)} cells")
    fig.tight_layout(pad=0.3)
    oat.save(fig, out, "mesh_windows", f"""Meshes of the OAT15A airfoil: {', '.join(
        f'{c.approach} ({c.info["mesh"]["nCells"]} cells)' if c.info else c.approach
        for c in cases)}. From top to bottom: near field, leading edge, shock region on the
        upper side, and trailing edge.""")


if __name__ == "__main__":
    main()
