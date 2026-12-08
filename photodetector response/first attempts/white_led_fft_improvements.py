"""
white_led_fft_improvements.py - ways of making the white LED FFT match the grating
spectrometer, each one switched on/off so their effects can be compared step by step.

Starting point (all options off) = white_led_local_calibration.py: the four lab 8 scans,
locally calibrated with the 457 nm blue line, FFT of the fringe region, spectra averaged.

Options (in the order they are applied):
  HILBERT_PHASE     (5) local calibration from the Hilbert phase (every sample), not crossings
  GLOBAL_AXIS       (6) use the whole scan, not just the ~8 um fringe region
  COHERENT_AVERAGE  (8) average the interferograms (aligned at zero path) before one FFT
  JACOBIAN          (1) convert per-wavenumber to per-wavelength: S(lam) = S(k) / lam^2
  TWO_PEAK_AXIS     (7) correct the wavelength axis using the blue AND phosphor peaks
  RESPONSE          (2) divide out a fitted detector spectral response R(lam)

Edit STEPS below to choose which combinations are compared.

Usage (from the repository folder):
    python "photodetector response/white_led_fft_improvements.py"
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import curve_fit

files = ["white led 5k negative", "white led negative 10k",
         "white led negative 20k", "white led negative 50k"]
reference_file = "data/lab 7/white led/grating white led spectra.csv"
path_per_microstep = 3.80e-11       # m of path difference (532 nm laser), first guess only
RESPONSE_DEGREE = 3                 # low order: R can only remove a SMOOTH detector response,
                                    # not copy the spectrometer's features (degree 13 would
                                    # make any spectrum match - see white_led_vs_spectrometer.py)

# each step switches on one more option, in pipeline order
STEPS = [
    ("baseline (local cal only)", {}),
    ("+ 6 global axis",           {"GLOBAL_AXIS": 1}),
    ("+ 8 coherent average",      {"GLOBAL_AXIS": 1, "COHERENT_AVERAGE": 1}),
    ("+ 1 Jacobian 1/lam^2",      {"GLOBAL_AXIS": 1, "COHERENT_AVERAGE": 1, "JACOBIAN": 1}),
    ("+ 7 two-peak axis",         {"GLOBAL_AXIS": 1, "COHERENT_AVERAGE": 1, "JACOBIAN": 1,
                                   "TWO_PEAK_AXIS": 1}),
    ("+ 2 fitted response",       {"GLOBAL_AXIS": 1, "COHERENT_AVERAGE": 1, "JACOBIAN": 1,
                                   "TWO_PEAK_AXIS": 1, "RESPONSE": 1}),
    # option 5 compared at both ends: alone against the baseline, and with everything on
    ("baseline + 5 Hilbert phase", {"HILBERT_PHASE": 1}),
    ("all + 5 Hilbert phase",     {"GLOBAL_AXIS": 1, "COHERENT_AVERAGE": 1, "JACOBIAN": 1,
                                   "TWO_PEAK_AXIS": 1, "RESPONSE": 1, "HILBERT_PHASE": 1}),
]

grid = np.linspace(350, 800, 2000)  # common wavelength grid (nm)
COMPARE = (grid > 400) & (grid < 700)   # where both instruments are reliable


def gaussian(x, A, mu, s, c):
    return A * np.exp(-(x - mu) ** 2 / (2 * s ** 2)) + c


def peak_centre(nm, s, lo, hi, half):
    """Centre of the highest peak between lo and hi (nm) from a Gaussian fit over +-half nm.
    A fit uses the whole peak, so it is not limited to the grid spacing or one noisy point."""
    m = (nm > lo) & (nm < hi)
    c = nm[m][np.argmax(s[m])]
    near = np.abs(nm - c) < half
    try:
        return curve_fit(gaussian, nm[near], s[near], p0=[s[m].max(), c, half / 2, 0])[0][1]
    except RuntimeError:
        return c


# ---- reference spectrum (Thorlabs CSV: 53 metadata lines, data, then [EndOfFile]) ----------
ref = pd.read_csv(reference_file, skiprows=53, skipfooter=1, engine="python",
                  header=None, names=["nm", "I"])
ref = ref[(ref.nm > 350) & (ref.nm < 800)]
ref_nm, ref_I = ref.nm.to_numpy(), (ref.I / ref.I.max()).to_numpy()
ref_grid = np.interp(grid, ref_nm, ref_I)
lam0 = peak_centre(ref_nm, ref_I, 420, 500, 15) * 1e-9          # blue line, ruler for step 1
ref_blue, ref_phos = lam0 * 1e9, peak_centre(ref_nm, ref_I, 500, 650, 50)
print("Spectrometer: blue %.1f nm, phosphor %.1f nm" % (ref_blue, ref_phos))


# ---- local calibration (white_led_local_calibration.py, condensed) ------------------------
def local_calibration(name):
    path = name if name.endswith(".txt") else "data/lab 8/%s.txt" % name
    data = np.loadtxt(path, skiprows=2)                         # header + stale first row
    order = np.argsort(data[:, 5])
    x_raw = data[order, 5] * path_per_microstep
    y = data[order, 1] - data[order, 1].mean()
    n = np.arange(len(y))
    # band-pass +-10 % around the blue line (zero phase), keeps the phosphor fringes out
    f0 = np.median(np.diff(x_raw)) / lam0
    y_blue = signal.sosfiltfilt(signal.butter(2, [0.9 * f0, 1.1 * f0], "bp", fs=1,
                                              output="sos"), y)
    # crossings in the longest continuous stretch where the fringes are > 20 % of max
    analytic = signal.hilbert(y_blue)
    env = np.abs(analytic)
    edges = np.flatnonzero(np.diff(np.r_[0, (env > 0.2 * env.max()).astype(int), 0]))
    k = np.argmax(edges[1::2] - edges[::2])
    region = np.arange(edges[2 * k], edges[2 * k + 1])
    i = region[:-1]
    i = i[np.sign(y_blue[i]) * np.sign(y_blue[i + 1]) < 0]
    crossings = i - y_blue[i] / (y_blue[i + 1] - y_blue[i])      # linear interpolation
    # (the sine refinement of the previous file is left out to keep this short: it changes
    #  the crossings by much less than the ~2 nm grid used below)
    expected = np.arange(len(crossings)) * lam0 / 2
    expected += np.mean(np.interp(crossings, n, x_raw) - expected)

    # Option 5: position from the Hilbert phase. The analytic signal of the band-passed
    # fringes is env * exp(i phi) with phi = 2 pi x / lam0, so x = phi lam0 / (2 pi) at EVERY
    # sample, not only at the crossings: no assumption of constant speed between crossings.
    # np.unwrap removes the 2 pi jumps; it is reliable while the envelope is well above the
    # noise (the same > 20 % region as the crossings). The sign is set so x increases with
    # M_POS, and the offset so the mean position is unchanged (as for the crossings).
    phase = np.unwrap(np.angle(analytic[region]))
    x_phase = phase * lam0 / (2 * np.pi) * np.sign(phase[-1] - phase[0])
    x_phase += np.mean(x_raw[region] - x_phase)
    return dict(n=n, x_raw=x_raw, y=y, env=env,
                crossings=(crossings, expected), hilbert=(region, x_phase))


def make_axis(c, global_axis, hilbert):
    """Turns calibration points (sample number -> true position) into an x for every sample.
    Option 5 picks the points: crossings (2 per fringe) or Hilbert phase (every sample).
    Option 6. Off: only samples between the first and last point (stretched).
    On: whole scan with the best constant calibration (slope of true vs M_POS position at
    the points), plus the local correction inside the fringe region. np.interp holds the
    correction constant outside the points, so the axis stays continuous there."""
    n = c["n"]
    pts, true_x = c["hilbert"] if hilbert else c["crossings"]
    if not global_axis:
        keep = (n >= pts[0]) & (n <= pts[-1])
        return np.interp(n[keep], pts, true_x), keep
    slope = np.polyfit(np.interp(pts, n, c["x_raw"]), true_x, 1)[0]
    x_global = c["x_raw"] * slope
    correction = true_x - np.interp(pts, n, x_global)
    return x_global + np.interp(n, pts, correction), np.ones(len(n), bool)


def fft_on_grid(x, y):
    """|FFT| on an even grid (zero padded x8 for a smooth curve), interpolated onto grid."""
    dx = np.median(np.diff(x))
    y_even = np.interp(np.arange(x[0], x[-1], dx), x, y)
    nm = 1e9 / np.fft.rfftfreq(8 * len(y_even), dx)[1:]
    s = np.abs(np.fft.rfft(y_even, 8 * len(y_even)))[1:]
    return np.interp(grid, nm[::-1], s[::-1])          # np.interp needs increasing x


def coherent_average(scans, dx=2e-9):
    """Option 8. Put every scan on a common grid centred on its zero path difference
    (maximum of the fringe envelope), refine the alignment by cross-correlation with the
    first scan (the white-light central fringe gives one sharp maximum), then average.
    Averaging BEFORE the FFT reduces random noise by ~sqrt(4); averaging |FFT|s does not,
    because |noise| is always positive and adds a baseline."""
    half = min(min(z - x[0], x[-1] - z) for x, y, z in scans)
    u = np.arange(-half, half, dx)
    centre = np.abs(u) < 10e-6
    ys = []
    for x, y, z in scans:
        y_u = np.interp(z + u, x, y)
        if ys:          # shift onto the first scan, searching +-1.5 um (a few fringes)
            corr = signal.correlate(y_u[centre], ys[0][centre], mode="full")
            lags = signal.correlation_lags(centre.sum(), centre.sum())
            ok = np.abs(lags * dx) < 1.5e-6
            shift = lags[ok][np.argmax(corr[ok])] * dx
            print("    alignment shift %+.0f nm" % (shift * 1e9))
            y_u = np.interp(z + u + shift, x, y)
        ys.append(y_u / np.std(y_u[centre]))     # equal weight for each scan
    return u, np.mean(ys, axis=0)


def two_peak_axis(s):
    """Option 7. One reference line fixes only the scale at 457 nm. Using the phosphor peak
    as well gives two equations for k_true = a k + b, so a scale AND an offset in wavenumber
    are corrected. (The phosphor peak is broad, so it is a weaker constraint than the line.)"""
    blue, phos = peak_centre(grid, s, 420, 500, 15), peak_centre(grid, s, 500, 650, 50)
    a, b = np.linalg.solve([[1 / blue, 1], [1 / phos, 1]], [1 / ref_blue, 1 / ref_phos])
    new_nm = 1 / (a / grid + b)                       # where each grid point really is
    print("    two-peak axis: a = %.4f, b = %.2e /nm" % (a, b))
    return np.interp(grid, new_nm, s)


def divide_response(s):
    """Option 2. R = measured / reference, fitted with a low order polynomial (as the
    SpectralResponse class), only where the reference is > 5 % of its peak (elsewhere the
    ratio is noise). NOTE: R is fitted to these same data, so this step is partly circular -
    its value is in how SMALL and SMOOTH the correction needs to be after options 1, 6-8."""
    use = (grid > 380) & (grid < 720) & (ref_grid > 0.05)
    xs = (grid - 550) / 100                           # scaled so polyfit is well conditioned
    # weights = reference: minimises (s - R ref)^2, the real mismatch, instead of (s/ref - R)^2,
    # which lets the noisy ratio in the dip and the wings (small ref) dominate the fit
    p = np.polyfit(xs[use], s[use] / ref_grid[use], RESPONSE_DEGREE, w=ref_grid[use])
    fitted["response"] = p
    R = np.polyval(p, xs)
    band = (grid > 420) & (grid < 680)
    print("    response R varies by x%.2f over 420-680 nm" % (R[band].max() / R[band].min()))
    return np.where((grid > 380) & (grid < 720) & (R > 0.05 * R.max()), s / R, np.nan)


def run(opts):
    on = lambda key: bool(opts.get(key))
    scans = []
    for c in cals:
        x, keep = make_axis(c, on("GLOBAL_AXIS"), on("HILBERT_PHASE"))
        y, env = c["y"][keep], c["env"][keep]
        scans.append((x, y, x[np.argmax(env)]))

    if on("COHERENT_AVERAGE"):
        s = fft_on_grid(*coherent_average(scans))
    else:   # FFT each scan, normalise, average (as white_led_vs_spectrometer.py)
        s = np.mean([f / f.max() for f in (fft_on_grid(x, y) for x, y, z in scans)], axis=0)

    if on("JACOBIAN"):
        s = s / grid ** 2      # S_lam = S_k |dk/dlam| = S_k / lam^2 (the FFT is per unit k)
    if on("TWO_PEAK_AXIS"):
        s = two_peak_axis(s)
    if on("RESPONSE"):
        s = divide_response(s)

    # least-squares scale onto the spectrometer (fairer than peak normalisation, which lets
    # one noisy point set the whole scale)
    ok = COMPARE & np.isfinite(s)
    s = s * np.sum(s[ok] * ref_grid[ok]) / np.sum(s[ok] ** 2)
    rms = np.sqrt(np.mean((s[ok] - ref_grid[ok]) ** 2))
    s0 = np.nan_to_num(s)
    return s, rms, peak_centre(grid, s0, 420, 500, 15), peak_centre(grid, s0, 500, 650, 50)


fitted = {}     # last fitted response coefficients, read by white_led_make_calibration.py


def main():
    global cals
    cals = [local_calibration(name) for name in files]
    fig, axes = plt.subplots(2, (len(STEPS) + 1) // 2, figsize=(18, 8), sharex=True, sharey=True)
    for a in axes.flat[len(STEPS):]:
        a.set_visible(False)                  # odd number of steps: hide the spare panel
    print("\n%-28s %8s %10s %10s" % ("step", "rms", "blue nm", "phos nm"))
    for (label, opts), a in zip(STEPS, axes.flat):
        print(label)
        s, rms, blue, phos = run(opts)
        print("%-28s %8.4f %10.1f %10.1f" % ("", rms, blue, phos))
        a.plot(ref_nm, ref_I, "k", lw=1.5, label="spectrometer")
        a.plot(grid, s, "C3", lw=1, label="FFT")
        a.axvspan(400, 700, color="C0", alpha=0.05)
        a.set_title("%s\nrms %.3f, peaks %.0f / %.0f nm" % (label, rms, blue, phos), fontsize=9)
        a.set_xlim(350, 800)
        a.set_ylim(-0.05, 1.4)
    for a in axes[-1]:
        a.set_xlabel("Wavelength (nm)")
    for a in axes[:, 0]:
        a.set_ylabel("Intensity (scaled to spectrometer)")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("White LED FFT vs spectrometer: effect of each option "
                 "(rms over the shaded 400-700 nm; spectrometer peaks %.0f / %.0f nm)"
                 % (ref_blue, ref_phos))
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
