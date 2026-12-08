#!/usr/bin/env python3
"""Report figure of the reference mesh: bilder/verification_reference_mesh_{domain,leading_edge}.pdf.

ParaView renders the fine blockMesh of the verification section (archived SSG/LRR run in
SSGLRR/_fine_blockMesh/; pvbatch, camera fitted exactly to each window), matplotlib adds the
axes (Re_x and y/delta_mean, drawn to scale):
    .venv/bin/python3 turbulentFlatPlate/studies/core_refinement/reference_mesh.py
The script runs itself under pvbatch for the rendering (--render).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STUDY = REPO / "results" / "turbulentFlatPlate" / "SSGLRR"
BILDER = REPO / "documentation" / "report_latex" / "bilder"
IMAGE = (4200, 1800)
WINDOWS = {
    "domain": ((-1.0 / 3.0, 2.0, 0.0, 1.0), 2.0, 20.0, 1.5),
    "leading_edge": ((-0.035, 0.035, 0.0, 0.03), 0.05, 0.5, 2.5),
}


def render(foam, specs):
    from paraview.simple import CreateView, OpenFOAMReader, SaveScreenshot, Show, Slice

    reader = OpenFOAMReader(FileName=foam)
    reader.CaseType = "Reconstructed Case"
    reader.MeshRegions = ["internalMesh"]
    reader.CellArrays = []
    reader.UpdatePipeline()
    _, _, _, _, z0, z1 = reader.GetDataInformation().GetBounds()
    z_mid = 0.5 * (z0 + z1)

    cut = Slice(Input=reader)
    cut.SliceType = "Plane"
    cut.SliceType.Origin = [0.0, 0.0, z_mid]
    cut.SliceType.Normal = [0.0, 0.0, 1.0]
    cut.Triangulatetheslice = 0

    view = CreateView("RenderView")
    view.ViewSize = list(IMAGE)
    view.OrientationAxesVisibility = 0
    for name, value in (("UseColorPaletteForBackground", 0),
                        ("BackgroundColorMode", "Single Color")):
        if hasattr(view, name):
            setattr(view, name, value)
    view.Background = [1.0, 1.0, 1.0]
    view.CameraParallelProjection = 1

    display = Show(cut, view)
    display.Representation = "Wireframe"
    display.AmbientColor = [0.0, 0.0, 0.0]
    display.DiffuseColor = [0.0, 0.0, 0.0]

    for spec in specs:
        display.LineWidth = spec["line_width"]
        x0, x1, y0, y1 = spec["window"]
        centre = [0.5 * (x0 + x1), 0.5 * (y0 + y1)]
        view.CameraFocalPoint = [*centre, z_mid]
        view.CameraPosition = [*centre, z_mid + 10.0]
        view.CameraViewUp = [0.0, 1.0, 0.0]
        view.CameraParallelScale = 0.5 * (y1 - y0)
        SaveScreenshot(spec["png"], view, ImageResolution=list(IMAGE))


def reference_run():
    return next((STUDY / "_fine_blockMesh" / "_rundata").glob("*__blockMesh*"))


def compose(png, window, x_step, y_step, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    sys.path.insert(0, str(REPO / "turbulentFlatPlate" / "_postProcessing"))
    import _pp_common as pp

    pp.report_style()
    scales = pp.case_scales(reference_run())
    x_unit, delta = pp.x_unit(scales), scales["delta_mean"]
    x0, x1 = pp.plate_limits(scales, *window[:2])
    y0, y1 = window[2] / delta, window[3] / delta
    image = plt.imread(png)[..., :3].mean(axis=-1)
    fig, ax = plt.subplots(figsize=(pp.REPORT_WIDTH_IN, 0.43 * pp.REPORT_WIDTH_IN + 0.5))
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, extent=(x0, x1, y0, y1),
              interpolation="none", origin="upper")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(delta / x_unit)
    ax.grid(False)
    ax.xaxis.set_major_locator(MultipleLocator(x_step))
    ax.yaxis.set_major_locator(MultipleLocator(y_step))
    ax.set_xlabel(pp.X_PLATE_LABEL)
    ax.set_ylabel(r"$y/\bar\delta$")
    fig.savefig(output)
    plt.close(fig)
    print(output)


def main():
    sys.path.insert(0, str(REPO / "turbulentFlatPlate" / "_postProcessing"))
    import _pp_common as pp

    pvbatch = pp.find_pvbatch()
    if pvbatch is None:
        sys.exit("pvbatch not found ($PARAVIEW_PVBATCH, PATH, ~/opt/ParaView-*)")
    run = reference_run()
    with tempfile.TemporaryDirectory() as tmp:
        specs = [{"png": str(Path(tmp) / f"{name}.png"), "window": window, "line_width": width}
                 for name, (window, _, _, width) in WINDOWS.items()]
        subprocess.run([pvbatch, "--force-offscreen-rendering", str(Path(__file__).resolve()),
                        "--render", str(run / "p.foam"), json.dumps(specs)],
                       env=pp.pvbatch_env(), check=True)
        for spec, (name, (window, x_step, y_step, _)) in zip(specs, WINDOWS.items()):
            compose(spec["png"], window, x_step, y_step,
                    BILDER / f"verification_reference_mesh_{name}.pdf")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--render":
        render(sys.argv[2], json.loads(sys.argv[3]))
    else:
        main()
