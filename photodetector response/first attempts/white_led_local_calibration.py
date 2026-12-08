"""
white_led_local_calibration.py - local (fringe by fringe) calibration of the white LED
interferograms, using the blue LED line measured on the grating spectrometer as the ruler.

Idea (same as hene_crossing_speed.py, but with no HeNe in these scans - ADC1 is flat):
  1. Fit a Gaussian to the highest peak of the grating spectrum -> reference wavelength lam0.
     The spectrometer is independent of the motor, so this is not circular.
  2. Band-pass the interferogram around lam0, so only that line's fringes are left.
  3. Its zero crossings must be exactly lam0/2 apart in path difference. Where they are not,
     the motor speed varied. Move every crossing to where it should be and stretch the
     samples in between (linear interpolation).
  4. FFT before and after, compared with the spectrometer.

Usage (from the repository folder):
    python "photodetector response/white_led_local_calibration.py"
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import curve_fit

files = ["white led 5k negative", "white led negative 10k",
         "white led negative 20k", "white led negative 50k"]
reference_file = "data/lab 7/white led/grating white led spectra.csv"
path_per_microstep = 3.80e-11      # m of path difference (532 nm laser) - only a first guess here
BAND = 0.10                        # band-pass half width (fraction of the fringe frequency)
ENVELOPE_CUT = 0.2                 # only use crossings where the fringes are > 20 % of their max


def gaussian(x, A, mu, s, c):
    return A * np.exp(-(x - mu) ** 2 / (2 * s ** 2)) + c


# Step 1: reference wavelength from the grating spectrometer
# Thorlabs CSV: 53 metadata lines, then wavelength(nm),intensity, then [EndOfFile]
ref = pd.read_csv(reference_file, skiprows=53, skipfooter=1, engine="python",
                  header=None, names=["nm", "I"])
ref = ref[(ref.nm > 350) & (ref.nm < 800)]
ref_nm, ref_I = ref.nm.to_numpy(), (ref.I / ref.I.max()).to_numpy()
# Fit only +-15 nm around the maximum: the blue line is ~21 nm FWHM and the phosphor band
# starts beyond that, so a wider window would pull the centre towards the phosphor.
near = np.abs(ref_nm - ref_nm[np.argmax(ref_I)]) < 15
p, cov = curve_fit(gaussian, ref_nm[near], ref_I[near], p0=[1, ref_nm[np.argmax(ref_I)], 9, 0])
lam0, lam0_err, sigma_nm = p[1] * 1e-9, np.sqrt(cov[1, 1]) * 1e-9, abs(p[2])
print("Reference line: %.2f +- %.2f nm (Gaussian sigma %.1f nm)" % (lam0 * 1e9, lam0_err * 1e9, sigma_nm))


# Step 2: crossing finder (copied from hene_crossing_speed.py)
def linear_crossings(x, y):
    i = np.where(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


def sine(x, A, w, x0, c):
    return A * np.sin(w * (x - x0)) + c


def sine_crossings(x, y, first_guess):
    """Refine each linear crossing with a sine fitted over one fringe around it.
    A fit uses ~all samples of the fringe, so it is much less noisy than 2 points."""
    half_fringe = np.median(np.diff(first_guess))
    crossings = first_guess.copy()            # keep the linear value if the fit fails
    for k, xc in enumerate(first_guess):
        near = np.abs(x - xc) <= half_fringe
        i = int(xc)
        A_guess = np.sign(y[i + 1] - y[i]) * np.std(y[near]) * np.sqrt(2)
        try:
            p, _ = curve_fit(sine, x[near], y[near], p0=[A_guess, np.pi / half_fringe, xc, 0])
            if abs(p[2] - xc) < 0.5 and p[0] * A_guess > 0:
                crossings[k] = p[2]
        except RuntimeError:
            pass
    return crossings


def fft_spectrum(x, y):
    """|FFT| on an even grid (as simple_fft.py), zero padded x8 so the short calibrated
    region gives a smooth curve (padding adds no resolution)."""
    dx = np.median(np.diff(x))
    y_even = np.interp(np.arange(x[0], x[-1], dx), x, y)
    n = 8 * len(y_even)
    return 1e9 / np.fft.rfftfreq(n, dx)[1:], np.abs(np.fft.rfft(y_even, n))[1:]


results = []
for name in files:
    # Step 3: load (as improving.py). skiprows=2: header + stale first row
    data = np.loadtxt("data/lab 8/%s.txt" % name, skiprows=2)
    order = np.argsort(data[:, 5])                    # sort so scan direction does not matter
    x_raw = data[order, 5] * path_per_microstep       # M_POS path difference (m)
    y = data[order, 1] - data[order, 1].mean()
    n = np.arange(len(y))                             # sample number

    # Step 4: band-pass around lam0 (2nd order Butterworth, filtfilt = zero phase shift,
    # so the crossings are not moved). Fringe frequency in cycles/sample from the nominal
    # calibration: a few % speed error is well inside the +-10 % band, while the phosphor
    # (~550 nm, 20 % lower frequency) is outside it.
    f0 = np.median(np.diff(x_raw)) / lam0
    sos = signal.butter(2, [f0 * (1 - BAND), f0 * (1 + BAND)], "bp", fs=1, output="sos")
    y_blue = signal.sosfiltfilt(sos, y)

    # Step 5: crossings, only where the fringes are clearly above the noise (envelope from
    # the Hilbert transform). Use the longest continuous stretch so no crossing is missing
    # from the middle - each crossing must be exactly one half fringe after the previous one.
    envelope = np.abs(signal.hilbert(y_blue))
    strong = envelope > ENVELOPE_CUT * envelope.max()
    edges = np.flatnonzero(np.diff(np.r_[0, strong.astype(int), 0]))
    longest = np.argmax(edges[1::2] - edges[::2])
    lo, hi = edges[2 * longest], edges[2 * longest + 1] - 1
    region = slice(lo, hi + 1)
    first = linear_crossings(n[region], y_blue[region])
    crossings = sine_crossings(n, y_blue, first)

    # Step 6: expected crossing positions: lam0/2 apart. The constant offset is chosen so the
    # mean position is unchanged (only spacings are corrected, zero path difference stays put).
    measured_x = np.interp(crossings, n, x_raw)
    expected_x = np.arange(len(crossings)) * lam0 / 2
    expected_x += np.mean(measured_x - expected_x)

    # Stretch: samples between crossings are placed by linear interpolation between the
    # expected positions (constant speed assumed only within half a fringe). Outside the
    # first/last crossing there is no information, so only this region is kept.
    inside = (n >= crossings[0]) & (n <= crossings[-1])
    x_cal = np.interp(n[inside], crossings, expected_x)
    stretch = (lam0 / 2) / np.diff(measured_x)      # >1 where the motor ran slow per microstep

    # Step 7: spectra of the SAME samples (unfiltered) with the old and new x axes
    nm_old, s_old = fft_spectrum(x_raw[inside], y[inside])
    nm_new, s_new = fft_spectrum(x_cal, y[inside])
    # blue peak only (400-500 nm): at this resolution the phosphor band is about as high as
    # the blue line, so "highest peak" would flip between them and not compare like with like
    peak = lambda nm, s: nm[(nm > 400) & (nm < 500)][np.argmax(s[(nm > 400) & (nm < 500)])]
    peak_old, peak_new = peak(nm_old, s_old), peak(nm_new, s_new)
    print("%-24s %3d crossings over %.1f um, stretch %.3f +- %.3f, FFT peak %.1f -> %.1f nm"
          % (name, len(crossings), (expected_x[-1] - expected_x[0]) * 1e6,
             stretch.mean(), stretch.std(), peak_old, peak_new))
    results.append((name, x_raw, y, y_blue, inside, x_cal, crossings, measured_x, expected_x,
                    stretch, nm_old, s_old, nm_new, s_new))

# Step 8: plots, one figure per file
for (name, x_raw, y, y_blue, inside, x_cal, crossings, measured_x, expected_x,
     stretch, nm_old, s_old, nm_new, s_new) in results:
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), num=name)
    fig.suptitle("Local calibration with the %.1f nm line: %s" % (lam0 * 1e9, name))

    a = ax[0, 0]
    a.plot(x_raw[inside] * 1e6, y[inside], lw=0.6, label="raw (M_POS axis)")
    a.plot(x_cal * 1e6, y[inside], lw=0.6, label="calibrated axis")
    a.plot(x_raw[inside] * 1e6, y_blue[inside], "k", lw=0.5, alpha=0.5, label="band-passed")
    a.set_xlabel("Path difference (µm)"), a.set_ylabel("Signal"), a.legend(fontsize=8)
    a.set_title("Interferogram (calibrated region)")

    a = ax[0, 1]
    a.plot(expected_x[1:] * 1e6, stretch, ".-")
    a.axhline(1, color="k", lw=0.5)
    a.set_xlabel("Path difference (µm)"), a.set_ylabel("Stretch (expected / measured)")
    a.set_title("Stretch per half fringe (= local speed correction)")

    a = ax[1, 0]
    a.plot(ref_nm, ref_I, "k", lw=2, label="grating spectrometer")
    a.plot(nm_old, s_old / s_old[(nm_old > 350) & (nm_old < 800)].max(), label="FFT, M_POS axis")
    a.plot(nm_new, s_new / s_new[(nm_new > 350) & (nm_new < 800)].max(), label="FFT, calibrated")
    a.axvline(lam0 * 1e9, color="C3", ls="--", lw=0.8)
    a.set_xlim(350, 800), a.set_xlabel("Wavelength (nm)"), a.set_ylabel("Normalised")
    a.set_title("Spectrum (short region -> low resolution)"), a.legend(fontsize=8)

    a = ax[1, 1]
    a.plot(expected_x * 1e6, (measured_x - expected_x) * 1e9, ".-")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("Path difference (µm)"), a.set_ylabel("Measured - expected (nm)")
    a.set_title("Crossing position error of the M_POS axis")
    fig.tight_layout()

plt.show()

# Justifications not covered above:
# - Gaussian on the spectrometer peak, not the raw maximum: uses ~250 points instead of one,
#   so the centre is not limited by the 0.12 nm pixel spacing or noise.
# - Crossings from the band-passed signal: a white LED interferogram is the sum of the blue
#   line and the phosphor band, whose crossings are NOT lam0/2 apart. Filtering leaves only
#   the component whose wavelength we know.
# - Using crossings n and n+1 (half fringes) gives twice as many calibration points as full
#   fringes; filtfilt removes the offset, so alternate half fringes are not biased.
# - Limitation: only the ~5-10 um with strong fringes can be calibrated, so the FFT resolution
#   there is lam^2/L ~ 20-40 nm. The error in lam0 (fit + spectrometer calibration) scales the
#   whole calibrated axis directly.
