"""
forces.py - lift and drag over time, power spectrum of the lift.

summary/forces.png, summary/lift_spectrum.png and summary/tables/forces.csv (mean and
amplitude of the coefficients, buffet frequency, wall y+, time step and run time).
--t-start sets the begin of the evaluation (default 0.6 s, the case's averaging start).
"""
import gzip
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _oat15a as oat  # noqa: E402
from _oat15a import pp  # noqa: E402

SR_EXPERIMENT = 0.067           # Jacquin et al. (2009), alpha = 3.5 deg
CL_RANGE = (0.814, 0.965)       # Giannelis et al., lift range marked in the reference repo
SAMPLE_RATE = 5000.0            # [Hz], of the uniform series for the spectrum
ZERO_PADDING = 16


def spectrum(t, signal):
    """(f, power spectral density) of the fluctuation, Hann window, zero-padded: the peak is
    located more finely than 1/T, two peaks closer than ~2/T are still not separated."""
    uniform = np.arange(t[0], t[-1], 1.0 / SAMPLE_RATE)
    values = np.interp(uniform, t, signal)
    window = np.hanning(len(values))
    values = (values - values.mean()) * window
    n = ZERO_PADDING * len(values)
    psd = 2.0 * np.abs(np.fft.rfft(values, n)) ** 2 / (SAMPLE_RATE * (window ** 2).sum())
    return np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE), psd


def solver_seconds(case):
    """Solver wall time of all parts of the run."""
    total, last = 0.0, 0.0
    log = case.path / "log.rhoPimpleFoam"
    packed = log.with_name(f"{log.name}.gz")        # as archived by run_study.py when large
    if not log.is_file() and not packed.is_file():
        return np.nan
    with (open(log, errors="replace") if log.is_file()
          else gzip.open(packed, "rt", errors="replace")) as stream:
        for line in stream:
            if line.startswith("ExecutionTime"):
                now = float(re.search(r"ClockTime = ([\d.]+)", line).group(1))
                if now < last:
                    total += last
                last = now
    return total + last


def main():
    args, cases, out = oat.arguments(__doc__, t_start={"type": float, "default": oat.T_START})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(pp.REPORT_WIDTH_IN, 3.8))
    fig_s, ax_s = plt.subplots(figsize=(0.62 * pp.REPORT_WIDTH_IN, 2.6))
    rows, shown, spectra = [], [], 0
    for case in cases:
        data = case.history("forces", "coefficient.dat", ["Cd", "Cl"])
        if data is None:
            print(f"[skip] {case.path.name}: no force coefficients")
            continue
        shown.append(case)
        t, cl, cd = (data[k].to_numpy() for k in ("Time", "Cl", "Cd"))
        axes[0].plot(case.ctu(t), cl, **case.style)
        axes[1].plot(case.ctu(t), cd, **case.style)
        row = {"case": case.path.name, "model": case.model, "mesh": case.approach,
               "alpha": case.alpha, "t_end": t[-1], "steps": len(t),
               "mean_dt": (t[-1] - t[0]) / max(len(t) - 1, 1), "wall_time_h": solver_seconds(case) / 3600.0}
        y_plus = case.history("yPlus", "yPlus.dat", ["min", "max", "average"])
        if y_plus is not None:
            row.update(yplus_max=y_plus["max"].iloc[-1], yplus_mean=y_plus["average"].iloc[-1])
        late = t >= args.t_start
        if late.sum() > 100:
            row.update(cl_mean=np.trapezoid(cl[late], t[late]) / np.ptp(t[late]),
                       cd_mean=np.trapezoid(cd[late], t[late]) / np.ptp(t[late]),
                       cl_amplitude=np.ptp(cl[late]), cd_amplitude=np.ptp(cd[late]))
            f, psd = spectrum(t[late], cl[late])
            sr = f * oat.CHORD / case.u_inf
            resolution = oat.CHORD / (case.u_inf * np.ptp(t[late]))
            peak = np.argmax(np.where(sr > resolution, psd, 0.0))
            row.update(sr_buffet=sr[peak], sr_resolution=resolution,
                       periods=np.ptp(t[late]) * f[peak])
            ax_s.plot(sr, psd, **case.style)
            spectra += 1
        rows.append(row)
    if not rows:
        return
    (out / "tables").mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "tables" / "forces.csv", index=False, float_format="%.6g")
    print(table.to_string(index=False))

    flow = f"alpha = {shown[0].alpha:g} deg, Ma = 0.73, Re_c = 3e6"
    axes[0].axhspan(*CL_RANGE, color=pp.EDGE, alpha=0.25, linewidth=0)
    axes[0].set_ylabel(r"$c_l$")
    axes[1].set_ylabel(r"$c_d$")
    axes[1].set_xlabel(oat.CTU_LABEL)
    axes[0].set_xlim(left=0)
    for ax, key, pad in ((axes[0], "Cl", 0.05), (axes[1], "Cd", 0.01)):
        values = np.concatenate([
            d[key].to_numpy()[c.ctu(d["Time"].to_numpy()) > min(5.0, 0.5 * c.ctu(d["Time"].iloc[-1]))]
            for c in shown for d in [c.history("forces", "coefficient.dat", [key])]])
        ax.set_ylim(values.min() - pad, values.max() + pad)
    rect = oat.legend(fig, oat.case_handles(shown))
    fig.tight_layout(rect=rect)
    oat.save(fig, out, "forces", f"""Lift and drag coefficient of the OAT15A airfoil over the
        time in chord passages, {flow}. Grey band: lift range of Giannelis et al. The value
        range leaves out the impulsive start (first five chord passages).""")
    if spectra:
        ax_s.axvline(SR_EXPERIMENT, color=pp.MUTED, linestyle=":", linewidth=1.0)
        ax_s.set(xlim=(0, 0.3), xlabel=r"$f\,c/U_\infty$", ylabel=r"PSD of $c_l$ [s]")
        rect = oat.legend(fig_s, oat.case_handles(shown) + [
            pp.line_handle("experiment", pp.MUTED, ":")], ncol=2)
        fig_s.tight_layout(rect=rect)
        oat.save(fig_s, out, "lift_spectrum", f"""Power spectral density of the lift coefficient
            for t >= {args.t_start:g} s, {flow}. Dotted line: buffet frequency of Jacquin et al.,
            f c/U = {SR_EXPERIMENT}.""")


if __name__ == "__main__":
    main()
