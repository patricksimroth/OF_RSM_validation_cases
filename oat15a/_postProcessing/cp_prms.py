"""
cp_prms.py - mean pressure and skin friction coefficient, pressure fluctuation on the upper side.

summary/cp_prms.png (against Jacquin et al. 2009) and summary/cf.png from the airfoil data the
`surface` function object writes every 2 ms from t = 0.6 s on (--t-start to change the window).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _oat15a as oat  # noqa: E402
from _oat15a import pp  # noqa: E402


def main():
    args, cases, out = oat.arguments(__doc__, t_start={"type": float, "default": oat.T_START})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(pp.REPORT_WIDTH_IN, 4.6),
                             gridspec_kw={"height_ratios": [2.4, 1]})
    fig_f, ax_f = plt.subplots(figsize=(pp.REPORT_WIDTH_IN, 2.6))
    shown, samples, limits = [], [], []
    for case in cases:
        data = case.surface_series(args.t_start)
        if data is None:
            print(f"[skip] {case.path.name}: no airfoil data for t >= {args.t_start:g} s")
            continue
        shown.append(case)
        samples.append(len(data["t"]))
        upper = slice(0, data["n_upper"])
        axes[0].plot(data["x"], data["cp"].mean(axis=1), **case.style)
        axes[1].plot(data["x"][upper], data["cp"][upper].std(axis=1), **case.style)
        cf = 1e3 * data["cf"][upper].mean(axis=1)
        ax_f.plot(data["x"][upper], cf, **case.style)
        limits.append(cf[(data["x"][upper] > 0.02) & (data["x"][upper] < 0.98)])
    if not shown:
        return
    flow = f"alpha = {shown[0].alpha:g} deg, Ma = 0.73, Re_c = 3e6"
    handles = oat.case_handles(shown)
    exp = [oat.exp_handle("experiment")]
    reference = oat.DATA_DIR / f"Jacquin_cp_Ma0.73_alpha{shown[0].alpha:g}deg.csv"
    if reference.is_file():
        x, cp = oat.validation(reference.name).T[:2]
        axes[0].plot(x, cp, **oat.EXP_STYLE)
    reference = oat.DATA_DIR / f"Jacquin_pRMS_Ma0.73_alpha{shown[0].alpha:g}deg.csv"
    if reference.is_file():
        x, rms = oat.validation(reference.name).T[:2]
        axes[1].plot(x, rms, **oat.EXP_STYLE)
    axes[0].invert_yaxis()
    axes[0].set(ylabel=r"$\overline{c}_p$")
    axes[1].set(xlim=(0, 1), xlabel=oat.X_LABEL, ylabel=r"$p_{rms}/q_\infty$")
    fig.tight_layout(rect=oat.legend(fig, handles + exp))
    window = f"{min(samples)} to {max(samples)} samples for t >= {args.t_start:g} s"
    oat.save(fig, out, "cp_prms", f"""Mean pressure coefficient (top) and root mean square of
        the pressure fluctuation on the upper side (bottom) of the OAT15A airfoil, {flow},
        {window}. Symbols: Jacquin et al.""")
    limits = np.concatenate(limits)
    ax_f.set_ylim(min(limits.min(), 0.0) - 0.5, limits.max() + 0.5)
    ax_f.axhline(0.0, color=pp.MUTED, linewidth=0.7)
    ax_f.set(xlim=(0, 1), xlabel=oat.X_LABEL, ylabel=r"$\overline{c}_f \times 10^{3}$")
    fig_f.tight_layout(rect=oat.legend(fig_f, handles))
    oat.save(fig_f, out, "cf", f"""Mean skin friction coefficient on the upper side of the OAT15A
        airfoil, {flow}, {window}. Negative values: separated flow. The value range
        leaves out the spikes at the nose and the trailing edge.""")


if __name__ == "__main__":
    main()
