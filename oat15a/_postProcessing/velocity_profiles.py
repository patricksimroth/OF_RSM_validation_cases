"""
velocity_profiles.py - mean and rms of the streamwise velocity at x/c = 0.28, 0.45, 0.6, 0.75.

summary/velocity_profiles.png from the last write time of the `sample_lines` function object
(fieldAverage from t = 0.6 s on), against the data of the reference repo (Grossi et al.).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _oat15a as oat  # noqa: E402
from _oat15a import pp  # noqa: E402

STATIONS = {"028": "0.28", "045": "0.45", "06": "0.6", "075": "0.75"}


def main():
    _, cases, out = oat.arguments(__doc__)
    fig, axes = plt.subplots(2, len(STATIONS), sharey=True, sharex="row",
                             figsize=(pp.REPORT_WIDTH_IN, 4.6))
    shown = []
    for case in cases:
        for j, station in enumerate(STATIONS):
            sample = case.line_sample(station)
            if sample is None or "UMean_0" not in sample[1]:
                continue
            distance, data, _ = sample
            axes[0][j].plot(data["UMean_0"] / case.u_inf, distance, **case.style)
            axes[1][j].plot(np.sqrt(data["UPrime2Mean_0"].clip(lower=0)) / case.u_inf, distance,
                            **case.style)
            if case not in shown:
                shown.append(case)
        if case not in shown:
            print(f"[skip] {case.path.name}: no averaged line samples")
    if not shown:
        return
    for j, x in enumerate(STATIONS.values()):
        axes[0][j].set_title(rf"$x/c = {x}$")
        for i, kind in enumerate(("mean", "rms")):
            values = oat.validation(f"Grossi_Ux_{kind}_xc{x}.csv")
            axes[i][j].plot(values[:, 0], values[:, 1], **oat.EXP_STYLE)
    axes[0][0].set(ylim=(0, 0.06), xlim=(-0.3, 1.8), ylabel=r"$(z - z_w)/c$")
    axes[1][0].set(xlim=(0, 0.65), ylabel=r"$(z - z_w)/c$")
    for ax in axes[0]:
        ax.set_xlabel(r"$\overline{u}/U_\infty$")
    for ax in axes[1]:
        ax.set_xlabel(r"$u_{rms}/U_\infty$")
    handles = oat.case_handles(shown) + [oat.exp_handle("reference data")]
    fig.tight_layout(rect=oat.legend(fig, handles))
    oat.save(fig, out, "velocity_profiles", f"""Mean (top) and root mean square (bottom) of the
        streamwise velocity above the upper side of the OAT15A airfoil over the distance z - z_w
        from the wall in z direction, alpha = {shown[0].alpha:g} deg, Ma = 0.73, Re_c = 3e6.
        Symbols: data of Grossi et al. as digitized in the reference repository.""")


if __name__ == "__main__":
    main()
