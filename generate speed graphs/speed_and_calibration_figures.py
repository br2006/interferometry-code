"""
speed_and_calibration_figures.py - publication-style figures from the HeNe runs.

Figure 1 - speed distribution
    Per-fringe mirror speed from the HeNe zero crossings (as in hene_crossing_speed.py),
    divided by the average speed, as a histogram with a fitted Gaussian.

Figure 2 - local vs global calibration
    FFT spectrum of the HeNe interferogram with
      * the LOCAL calibration (every full fringe = 632.8 nm of path difference,
        as in original/apply_local_calibration.py), and
      * the GLOBAL calibration (path difference = M_POS x metres per microstep), where
        the metres per microstep is FITTED so that the FFT peak sits at 632.8 nm.
    Both peaks are then at the right wavelength, so the comparison shows the peak SHAPE:
    the global calibration assumes a constant speed, so speed variations broaden the peak.

Global step fit: the HeNe signal is cos(2 pi x / lam) with x = m * s (s in microsteps),
so its frequency in cycles per microstep is f = m / lam, i.e. m = f_peak * lam.
f_peak comes from a zero-padded FFT against M_POS, refined with a parabola through the
three highest bins.

Usage (from the repository folder):
    python "generate speed graphs/speed_and_calibration_figures.py"            # both HeNe runs
    python "generate speed graphs/speed_and_calibration_figures.py" "data/lab 6/hene/hene negative to zero.txt"

Figures are saved as PDF (vector) and PNG (300 dpi) in "generate speed graphs/figures/".
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import curve_fit
import scipy.interpolate as spi

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
LAM_HENE = 632.8e-9                  # m, frequency-stabilised HeNe
N_RESAMPLE = 2**16                   # points on the even grid before the FFT
ZERO_PAD = 16                        # FFT length = ZERO_PAD * N_RESAMPLE (smooth peak shape)
HIST_BINS = "fd"                     # Freedman-Diaconis rule; or an integer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGURE_DIR = os.path.join(HERE, "figures")
DEFAULT_FILES = [
    "data/lab 6/hene/interferometry_data_20261126_115849.txt",   # slow run
    "data/lab 6/hene/hene negative to zero.txt",                 # fast run
]

COLOUR_LOCAL = "#257de0"             # blue
COLOUR_GLOBAL = "#f47230"            # orange
COLOUR_HIST = "#84b9f3"              # light blue (bars)
COLOUR_FIT = "#0e3d7e"               # dark blue (Gaussian)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "figure.figsize": (5.5, 3.8),
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Data and zero crossings (same method as hene_crossing_speed.py)
# ---------------------------------------------------------------------------
def load(file):
    data = np.loadtxt(file, skiprows=1)
    y = data[:, 0]                           # ADC1 - HeNe detector
    t = data[:, 2] + data[:, 3] * 1e-6       # s
    pos = data[:, 5]                         # M_POS (microsteps)

    # keep only the constant-speed part of the scan
    step = np.diff(pos)
    moving = np.where(np.abs(step / np.median(step) - 1) < 0.01)[0]
    keep = slice(moving[0], moving[-1] + 1)
    y, t, pos = y[keep], t[keep] - t[keep][0], pos[keep]
    dt = np.median(np.diff(t))
    nominal = abs(np.median(np.diff(pos) / np.diff(t)))

    # zero-phase high-pass filter to remove the offset
    sos = signal.butter(2, 0.5, "hp", fs=1 / dt, output="sos")
    y = signal.sosfiltfilt(sos, y)
    return y, t, pos, nominal


def linear_crossings(x, y):
    s = np.sign(y)
    i = np.where((s[:-1] <= 0) & (s[1:] > 0) | (s[:-1] >= 0) & (s[1:] < 0))[0]
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


def sine(x, A, w, x0, c):
    return A * np.sin(w * (x - x0)) + c


def sine_crossings(x, y):
    """Crossings refined by a local sine fit (a crossing is never dropped)."""
    first = linear_crossings(x, y)
    half = np.median(np.diff(first))
    crossings = first.copy()
    for k, xc in enumerate(first):
        near = np.abs(x - xc) <= half
        if near.sum() < 5:
            continue
        i = int(xc)
        A0 = np.sign(y[i + 1] - y[i]) * np.std(y[near]) * np.sqrt(2)
        try:
            p, _ = curve_fit(sine, x[near], y[near], p0=[A0, np.pi / half, xc, 0])
        except RuntimeError:
            continue
        if abs(p[2] - xc) < 0.5 and p[0] * A0 > 0:
            crossings[k] = p[2]
    # drop crossings within one fringe of either end (filter edge effects)
    fringe = 2 * half
    return crossings[(crossings > fringe) & (crossings < len(x) - 1 - fringe)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def gaussian(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def spectrum(x, y):
    """Resample y(x) onto an even grid, zero-padded FFT. Returns frequency (1/unit of x)
    and normalised amplitude."""
    xs = np.linspace(x[0], x[-1], N_RESAMPLE)
    ys = spi.CubicSpline(x, y)(xs)
    ys = (ys - ys.mean()) * np.hanning(N_RESAMPLE)       # window: cleaner peak shape
    n_fft = ZERO_PAD * N_RESAMPLE
    amp = np.abs(np.fft.rfft(ys, n_fft))[1:]
    freq = np.fft.rfftfreq(n_fft, xs[1] - xs[0])[1:]
    return freq, amp / amp.max()


def peak_frequency(freq, amp):
    """Peak position refined with a parabola through the three highest bins."""
    i = np.argmax(amp)
    a, b, c = amp[i - 1], amp[i], amp[i + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c)
    return freq[i] + shift * (freq[1] - freq[0])


def fit_peak(freq, amp, f_guess, width=0.15):
    """Gaussian fit to the FFT peak within +-width (fractional) of f_guess.
    Returns the parameters (A, f_centre, sigma_f) and their errors. Zero padding makes
    neighbouring FFT points correlated (ZERO_PAD points per independent bin), so the
    fit errors are scaled up by sqrt(ZERO_PAD)."""
    region = np.abs(freq / f_guess - 1) < width
    g, g_cov = curve_fit(gaussian, freq[region], amp[region],
                         p0=[amp[region].max(), f_guess, 0.02 * f_guess])
    g[2] = abs(g[2])
    return g, np.sqrt(np.diag(g_cov) * ZERO_PAD)


def gaussian_in_wavelength(g, dg, lam_centre):
    """Convert a frequency-domain Gaussian fit to a centre and FWHM in wavelength (nm).
    lam_centre is the wavelength the fitted centre corresponds to (1/f for a frequency in
    1/m). FWHM_lam = 2.355 * (sigma_f / f_c) * lam_c."""
    rel_w = 2.355 * g[2] / g[1]
    fwhm_nm = rel_w * lam_centre * 1e9
    dfwhm_nm = fwhm_nm * np.hypot(dg[2] / g[2], dg[1] / g[1])
    return fwhm_nm, dfwhm_nm


def fwhm(x, amp):
    above = np.where(amp >= 0.5)[0]
    return abs(x[above[-1]] - x[above[0]])


def save(fig, name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        out = os.path.join(FIGURE_DIR, "%s.%s" % (name, ext))
        fig.savefig(out, **kw)
    print("Saved figures/%s.pdf and .png" % name)


# ---------------------------------------------------------------------------
# Analysis of one file
# ---------------------------------------------------------------------------
def analyse(file):
    name = os.path.splitext(os.path.basename(file))[0].replace(" ", "_")
    print("\n=== %s ===" % file)
    y, t, pos, nominal = load(file)
    x = np.arange(len(y), dtype=float)
    crossings = sine_crossings(x, y)
    print("Nominal speed %.0f usteps/s, %d crossings (%.0f fringes)"
          % (nominal, len(crossings), len(crossings) / 2))

    # ---------------- Figure 1: speed distribution ----------------
    t_cross = np.interp(crossings, x, t)
    speed = LAM_HENE / 2 / (t_cross[2:] - t_cross[:-2])          # mirror speed per fringe
    mirror = np.arange(len(t_cross)) * LAM_HENE / 4               # each crossing = lam/4
    mean_speed = np.polyfit(t_cross, mirror, 1)[0]
    ratio = speed / mean_speed

    counts, edges = np.histogram(ratio, bins=HIST_BINS)
    centres = 0.5 * (edges[1:] + edges[:-1])
    p0 = [counts.max(), ratio.mean(), ratio.std()]
    p, cov = curve_fit(gaussian, centres, counts, p0=p0,
                       sigma=np.sqrt(np.maximum(counts, 1)), absolute_sigma=True)
    A, mu, sig = p
    dmu, dsig = np.sqrt(np.diag(cov))[1:]
    sig = abs(sig)
    print("Mean mirror speed %.2f nm/s; Gaussian fit mu = %.5f +- %.5f, sigma = %.5f +- %.5f"
          % (mean_speed * 1e9, mu, dmu, sig, dsig))

    fig, ax = plt.subplots()
    ax.hist(ratio, bins=edges, color=COLOUR_HIST, edgecolor="white", linewidth=0.5,
            label="Per-fringe speed ($N = %d$)" % len(ratio))
    xf = np.linspace(edges[0], edges[-1], 500)
    ax.plot(xf, gaussian(xf, *p), color=COLOUR_FIT,
            label="Gaussian fit\n$\\mu = %.4f \\pm %.4f$\n$\\sigma = %.4f \\pm %.4f$"
            % (mu, dmu, sig, dsig))
    ax.axvline(1, color="k", ls="--", lw=0.9,
               label="$\\bar{v} = %.1f$ nm s$^{-1}$" % (mean_speed * 1e9))
    ax.set_xlabel("Mirror speed / average speed, $v / \\bar{v}$")
    ax.set_ylabel("Number of fringes")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right")
    save(fig, "speed_distribution_%s" % name)

    # ---------------- Figure 2: local vs global calibration ----------------
    # same samples for both: from the first to the last full-fringe crossing
    full = crossings[::2]
    inside = (x >= full[0]) & (x <= full[-1])
    ys = y[inside]

    # local: every full fringe = one HeNe wavelength of path difference
    x_local = np.interp(x[inside], full, np.arange(len(full)) * LAM_HENE)
    f_loc, a_loc = spectrum(x_local, ys)

    # global: fit metres per microstep so the peak is at the HeNe wavelength.
    # With a constant-speed assumption the peak is smeared into many spikes, so the
    # tallest spike is not a reliable centre: fit a Gaussian to the whole peak instead.
    steps = np.abs(pos[inside] - pos[inside][0])
    f_step, a_glob = spectrum(steps, ys)                 # cycles per microstep
    f_top = peak_frequency(f_step, a_glob)
    g, dg = fit_peak(f_step, a_glob, f_top)              # +-15 % around the tallest spike
    f_centre, df_centre = g[1], dg[1]
    m_fit, dm_fit = f_centre * LAM_HENE, df_centre * LAM_HENE   # path difference per microstep
    f_glob = f_step / m_fit                               # cycles per metre
    m_speed = 2 * mean_speed / nominal                    # cross-check from the mean speed
    print("Fitted global step: (%.4f +- %.4f)e-11 m/ustep (path difference)"
          % (m_fit * 1e11, dm_fit * 1e11))
    print("  tallest spike alone would give %.4fe-11; mean HeNe speed gives %.4fe-11 m/ustep"
          % (f_top * LAM_HENE * 1e11, m_speed * 1e11))

    lam_loc, lam_glob = 1e9 / f_loc, 1e9 / f_glob         # nm
    envelope = gaussian(f_step, *g)
    # global: the centre is 632.8 nm by construction (that is how m_fit is defined)
    mu_glob = LAM_HENE * 1e9
    w_glob, dw_glob = gaussian_in_wavelength(g, dg, LAM_HENE)

    # local: same Gaussian fit to the local peak (frequency in 1/m)
    gl, dgl = fit_peak(f_loc, a_loc, peak_frequency(f_loc, a_loc))
    envelope_loc = gaussian(f_loc, *gl)
    mu_loc, dmu_loc = 1e9 / gl[1], 1e9 * dgl[1] / gl[1] ** 2
    w_loc, dw_loc = gaussian_in_wavelength(gl, dgl, 1 / gl[1])
    print("Local Gaussian fit: mu = %.4f +- %.4f nm, FWHM = %.4f +- %.4f nm "
          "(half-maximum width of the data %.4f nm)"
          % (mu_loc, dmu_loc, w_loc, dw_loc, fwhm(lam_loc, a_loc)))
    print("Global Gaussian fit: mu = %.1f nm (fixed by calibration), FWHM = %.3f +- %.3f nm"
          % (mu_glob, w_glob, dw_glob))

    fig, ax = plt.subplots()
    ax.plot(lam_glob, a_glob, color=COLOUR_GLOBAL, lw=0.9,
            label="Global calibration\n($%.3f \\times 10^{-11}$ m/µstep, fitted)" % (m_fit * 1e11))
    ax.plot(lam_glob, envelope, color=COLOUR_GLOBAL, ls="--", lw=1.0,
            label="Gaussian fit (global)\n$\\mu = %.1f$ nm (fixed)\nFWHM $= %.2f \\pm %.2f$ nm"
            % (mu_glob, w_glob, dw_glob))
    ax.plot(lam_loc, a_loc, color=COLOUR_LOCAL, label="Local calibration\n(HeNe crossings)")
    ax.plot(lam_loc, envelope_loc, color=COLOUR_FIT, ls="--", lw=1.0,
            label="Gaussian fit (local)\n$\\mu = %.3f \\pm %.3f$ nm\nFWHM $= %.3f \\pm %.3f$ nm"
            % (mu_loc, dmu_loc, w_loc, dw_loc))
    ax.axvline(LAM_HENE * 1e9, color="k", ls=":", lw=0.9, label="632.8 nm")
    half_range = max(3 * max(w_loc, w_glob), 2.0)
    ax.set_xlim(LAM_HENE * 1e9 - half_range, LAM_HENE * 1e9 + half_range)
    ax.set_ylim(0, 1.5)                         # headroom for the legend
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Normalised intensity")
    ax.legend(loc="upper left")
    save(fig, "calibration_comparison_%s" % name)


if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else [os.path.join(ROOT, f) for f in DEFAULT_FILES]
    for f in files:
        analyse(f)
    plt.show()
