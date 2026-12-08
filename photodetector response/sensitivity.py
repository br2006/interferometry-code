"""
Spectral sensitivity S(lambda) of the photodiode (SFH 2200), defined by

    I_measured(lambda) = S(lambda) * I_reference(lambda)

1) Interferograms of a white LED at various speeds and directions (lab 8)
2) FFT each one to an emission spectrum and average them
3) Globally calibrate the step size so the average lines up with the reference
4) S = averaged spectrum / reference

Usage (from the repository folder):
    .venv/Scripts/python.exe "photodetector response/sensitivity.py"
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

path_per_microstep = 3.80e-11      # m of PATH difference per microstep (532 nm laser)
grid = np.linspace(350, 800, 1000)  # common wavelength grid (nm)


# --- Step 1: interferograms at various speeds and directions -----------------
files = ["white led 5k negative", "white led negative 10k", "white led negative 20k",
         "white led negative 50k"]


def load_interferogram(name):
    data = np.loadtxt("data/lab 8/%s.txt" % name, skiprows=2)
    x = data[:, 5] * path_per_microstep           # M_POS -> path difference (m)
    order = np.argsort(x)                         # same orientation for both directions
    return x[order], data[order, 1]               # ADC2 = photodiode


# --- Step 2: FFT to spectra, then average ------------------------------------
def fft_spectrum(x, y):
    y = y - y.mean()
    dx = np.median(np.diff(x))
    y_even = np.interp(np.arange(x[0], x[-1], dx), x, y)   # resample evenly
    spectrum = np.abs(np.fft.rfft(y_even))[1:]
    nm = 1e9 / np.fft.rfftfreq(len(y_even), dx)[1:]
    s = np.interp(grid, nm[::-1], spectrum[::-1])           # onto the common grid
    return s / np.trapezoid(s, grid)                        # equal area: equal weight per scan


spectra = np.array([fft_spectrum(*load_interferogram(f)) for f in files])
mean, std = spectra.mean(axis=0), spectra.std(axis=0)
spectra, std, mean = spectra / mean.max(), std / mean.max(), mean / mean.max()

# Reference: Thorlabs CSV, 53 metadata lines, then nm,intensity, then [EndOfFile]
ref = pd.read_csv("data/lab 7/white led/grating white led spectra.csv", skiprows=53,
                  skipfooter=1, engine="python", header=None, names=["nm", "I"])
ref = ref[(ref.nm > 350) & (ref.nm < 800)]
ref_nm, ref_I = ref.nm.to_numpy(), (ref.I / ref.I.max()).to_numpy()

plt.figure(figsize=(9, 5))
for f, s in zip(files, spectra):
    plt.plot(grid, s, lw=0.6, alpha=0.6, label=f)
plt.plot(grid, mean, "C3", lw=2, label="average")
plt.fill_between(grid, mean - std, mean + std, color="C3", alpha=0.2)
plt.plot(ref_nm, ref_I, "k", lw=2, label="grating spectrometer")
plt.title("Step 2: FFT spectra of %d scans and their average" % len(files))


# --- Step 3: global step-size calibration ------------------------------------
# lambda = 1/f and f scales as 1/path_per_microstep, so a new step size just
# stretches the wavelength axis by scale = new/old. Align the sharp blue LED peak
# (the broad phosphor peak is itself shifted by S, so it is not used).
blue = (430, 490)
peak = lambda nm, I: nm[(nm > blue[0]) & (nm < blue[1])][np.argmax(I[(nm > blue[0]) & (nm < blue[1])])]
scale = peak(ref_nm, ref_I) / peak(grid, mean)
nm_cal = grid * scale
print("Step 3: blue peak: average %.1f nm, reference %.1f nm"
      % (peak(grid, mean), peak(ref_nm, ref_I)))
print("        path_per_microstep = %.4e m (was %.4e m, scale %.4f)"
      % (path_per_microstep * scale, path_per_microstep, scale))

plt.figure(figsize=(9, 5))
plt.plot(ref_nm, ref_I, "k", lw=2, label="grating spectrometer")
plt.plot(grid, mean, "C3", lw=0.8, ls="--", label="average, uncalibrated")
plt.plot(nm_cal, mean, "C2", lw=2, label="average, calibrated (x %.4f)" % scale)
plt.fill_between(nm_cal, mean - std, mean + std, color="C2", alpha=0.2, label="±1 std between scans")
plt.title("Step 3: step-size calibration")


# --- Step 4: S(lambda) = measured / reference --------------------------------
# Only where the reference is above 5% of its peak; elsewhere the ratio is noise.
use = (ref_nm > 450) & (ref_nm < 720) & (ref_I > 0.05)
nm_S = ref_nm[use]
S = np.interp(nm_S, nm_cal, mean) / ref_I[use]
S_err = np.interp(nm_S, nm_cal, std) / ref_I[use]   # spread between scans

# Normalise so that S(550 nm) = 1.
# The overall size of S means nothing: `mean` and `ref_I` were each scaled
# arbitrarily (equal area per scan, then peak = 1), so S is only known up to a
# constant factor. We fix that factor by choosing a reference wavelength where
# S = 1, so S_rel says "how sensitive the photodiode is here compared with 550 nm".
# 550 nm is used because:
#   - it is near the middle of the usable range (450-720 nm), so neither end of
#     the curve is extrapolated relative to an edge value;
#   - the LED's phosphor emission is strong there, so the ratio measured/reference
#     is well above the noise (normalising at a noisy point would scale every
#     value by that noise);
#   - it is the usual convention (green, peak of the eye's photopic response),
#     which makes the curve easy to compare with other relative-response curves.
# Any other choice only rescales the whole curve, and the shape is unchanged. When S
# is used to correct a spectrum (dividing by S), the corrected spectrum is
# normalised afterwards anyway, so the choice cancels out.
norm = np.interp(550, nm_S, S)
S, S_err = S / norm, S_err / norm

np.savetxt("photodetector response/sensitivity.txt", np.c_[nm_S, S, S_err],
           header="wavelength_nm  S_rel  S_err(std between scans)", fmt="%.4f")

# For the plot only, rescale so S(457.5 nm) = 1 (the saved file keeps S(550) = 1),
# and overlay the manufacturer's datasheet response (polynomial fit to the
# digitised datasheet curve, in %, valid 400-1100 nm) scaled the same way.
plot_nm = 457.5
p = np.interp(plot_nm, nm_S, S)
S_plot, S_err_plot = S / p, S_err / p

coeffs = np.loadtxt("photodetector response/poly_coefficients.txt", comments="#")
ds_nm = np.linspace(400, 800, 500)
ds = np.polyval(coeffs, ds_nm)
ds = ds / np.polyval(coeffs, plot_nm)

plt.figure(figsize=(9, 5))
plt.plot(nm_S, S_plot, "C0", label="S = measured / reference")
plt.fill_between(nm_S, S_plot - S_err_plot, S_plot + S_err_plot, color="C0", alpha=0.3,
                 label="±1 std between scans")
plt.plot(ds_nm, ds, "k--", label="manufacturer datasheet (SFH 2200)")
plt.axvline(plot_nm, color="grey", lw=0.8, ls=":")
plt.ylabel("Relative sensitivity S($\\lambda$) / S(%.1f nm)" % plot_nm)
plt.title("Step 4: photodiode spectral sensitivity")

for n in plt.get_fignums():
    plt.figure(n)
    plt.xlim(350, 800)
    plt.xlabel("Wavelength (nm)")
    if n < 3:
        plt.ylabel("Normalised intensity")
    plt.legend(fontsize=8)
    plt.tight_layout()
plt.show()
