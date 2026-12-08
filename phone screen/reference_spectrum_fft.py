"""
reference_spectrum_fft.py - Fourier transform of the grating-spectrometer reference spectrum
of the iPhone 13 white screen.

Steps:
  1. Read the Thorlabs CSV (intensity vs vacuum wavelength in nm).
  2. Resample onto a uniform grid in wavenumber sigma = 1/lambda, because the conjugate
     variable of sigma is optical path difference (OPD), and the FFT needs uniform spacing.
  3. Low-pass Butterworth filter (zero-phase, sosfiltfilt) to remove pixel-to-pixel noise.
     The cutoff is given as an OPD: filtering in sigma removes interferogram content
     beyond that path difference.
  4. Zero pad to a power of two (ZERO_PAD times the data length) to interpolate the FFT.
  5. FFT -> interferogram the screen would give, plotted vs OPD.
  6. Beside it, a measured interferogram from data/lab 8 for comparison.

Usage (from the repository folder):
    python "phone screen/reference_spectrum_fft.py"
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

reference_file = "data/lab 7/iphone 13 white.csv"
interferogram_file = "data/lab 8/20k negative run.txt"     # measured scan of the same screen

WL_RANGE = (350, 800)      # nm, range of the spectrum kept
FILTER_ORDER = 4           # Butterworth order
CUTOFF_OPD = 100e-6        # m, low-pass cutoff expressed as path difference
ZERO_PAD = 16               # padded length = next power of 2 above ZERO_PAD * N

# --- 1. Read the spectrum (53 metadata lines, data, then [EndOfFile]) -------------------
ref = pd.read_csv(reference_file, skiprows=53, skipfooter=1, engine="python",
                  header=None, names=["nm", "I"])
ref = ref[(ref.nm > WL_RANGE[0]) & (ref.nm < WL_RANGE[1])]
wl = ref.nm.to_numpy() * 1e-9          # m
I = ref.I.to_numpy()

# --- 2. Uniform wavenumber grid ---------------------------------------------------------
sigma_raw = 1 / wl                     # m^-1, decreasing with wl
order = np.argsort(sigma_raw)
sigma_raw, I_sigma_raw = sigma_raw[order], I[order]
N = len(sigma_raw)
sigma = np.linspace(sigma_raw[0], sigma_raw[-1], N)
d_sigma = sigma[1] - sigma[0]
# Intensity per unit wavelength -> per unit wavenumber: I(sigma) = I(lambda) * lambda^2
I_sigma = np.interp(sigma, sigma_raw, I_sigma_raw) / sigma ** 2
I_sigma /= I_sigma.max()

# --- 3. Butterworth low-pass filter -----------------------------------------------------
# Sampling "frequency" in sigma is 1/d_sigma (units of m, i.e. OPD); Nyquist = 1/(2 d_sigma)
fs = 1 / d_sigma
sos = butter(FILTER_ORDER, CUTOFF_OPD, btype="low", fs=fs, output="sos")
I_filt = sosfiltfilt(sos, I_sigma)
print("wavenumber step %.3f m^-1, Nyquist OPD %.1f um, cutoff OPD %.1f um"
      % (d_sigma, fs / 2 * 1e6, CUTOFF_OPD * 1e6))

# --- 4. Zero padding --------------------------------------------------------------------
# Subtract nothing: the spectrum is already ~0 at the edges of the range.
n_pad = int(2 ** np.ceil(np.log2(ZERO_PAD * N)))
I_padded = np.zeros(n_pad)
I_padded[:N] = I_filt

# --- 5. FFT -----------------------------------------------------------------------------
F = np.fft.fftshift(np.fft.fft(I_padded))
opd = np.fft.fftshift(np.fft.fftfreq(n_pad, d=d_sigma))   # m
# Remove the linear phase from the spectrum starting at sigma[0] rather than 0, so the real
# part is the interferogram (fringes at the mean wavenumber under the coherence envelope)
F *= np.exp(-2j * np.pi * sigma[0] * opd)
F /= np.abs(F).max()
print("zero padded %d -> %d points, OPD step %.3f um" % (N, n_pad, (opd[1] - opd[0]) * 1e6))

# --- 6. Measured interferogram ----------------------------------------------------------
# Columns: ADC1 ADC2 tv_sec tv_usec M_STAT M_POS ...; skip the header and the stale first row.
# Path difference = M_POS * path per microstep, with the constant for the scan direction
# from photodetector response/white_led_calibration.txt (line 1 negative, line 2 positive).
data = np.loadtxt(interferogram_file, skiprows=2)
going_up = data[-1, 5] > data[0, 5]
path_per_step = 3.850566e-11 if going_up else 3.776954e-11      # m per microstep
order = np.argsort(data[:, 5])
x_meas = data[order, 5] * path_per_step
y_meas = data[order, 1] - data[order, 1].mean()                 # ADC2, AC part
x_meas -= x_meas[np.argmax(np.abs(y_meas))]                     # zero path at largest fringe
y_meas /= np.abs(y_meas).max()

# --- Plot -------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))

ax1.plot(sigma * 1e-6, I_sigma, color="0.7", lw=1, label="reference (resampled)")
ax1.plot(sigma * 1e-6, I_filt, color="C0", lw=1.5,
         label="Butterworth low-pass (order %d, cutoff %g µm OPD)"
               % (FILTER_ORDER, CUTOFF_OPD * 1e6))
ax1.set_xlabel(r"Wavenumber $\sigma$ (µm$^{-1}$)")
ax1.set_ylabel("Normalised intensity")
ax1.set_title("iPhone 13 white screen - spectrometer reference")
top = ax1.secondary_xaxis("top", functions=(lambda s: 1e3 / np.maximum(s, 1e-9),
                                            lambda l: 1e3 / np.maximum(l, 1e-9)))
top.set_xlabel("Wavelength (nm)")
ax1.legend()

ax2.plot(x_meas * 1e6, y_meas, color="C2", lw=0.8, alpha=0.8,
         label="measured (%s)" % os.path.basename(interferogram_file))
ax2.plot(opd * 1e6, F.real, color="C1", lw=0.8, label="FFT of reference: Re (interferogram)")
ax2.plot(opd * 1e6, np.abs(F), color="C0", lw=1.5, label="FFT of reference: |FFT| (envelope)")
ax2.set_xlim(-15, 15)
ax2.set_xlabel("Optical path difference (µm)")
ax2.set_ylabel("Normalised amplitude")
ax2.set_title("Predicted vs measured interferogram (FFT zero padded %d → %d points)"
              % (N, n_pad))
ax2.legend(loc="upper right", fontsize=8)

fig.tight_layout()
plt.show()
