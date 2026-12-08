import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.optimize import curve_fit
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.ndimage import gaussian_filter1d
import read_data_results3 as rd

#Step 1 get the data and the x position
# file='%s'%(sys.argv[1]) #this is the data
file = "data/lab 3/white led/3m to 9m 30k.txt"
# file = "data/lab 7/white led/-6m to 0 30k.txt"

# Reference spectrum from the Thorlabs spectrometer, overlaid on the "Spectrum" figure.
# Change the path to compare with another source, or set to None to hide it.
REFERENCE_SPECTRUM_FILE = "data/lab 7/white led/grating white led spectra.csv"

# Background (baseline) settings
BASELINE_MODEL = "polynomial"   # "polynomial" or "exponential"
POLY_DEGREE = 6                 # degree of the polynomial background
FRINGE_WINDOW = 101             # samples used to measure the local fringe size
FRINGE_THRESHOLD = 5            # a point is "fringe" if its local spread is this many
                                # times bigger than the typical (fringe-free) spread

results = rd.read_data3(file)

y1 = np.array(results[0])
y2 = np.array(results[1])
x = np.array(results[5])
speed = np.array(results[8])

# sort by position so the scan direction does not matter
order = np.argsort(x)
x, y1, y2, speed = x[order], y1[order], y2[order], speed[order]


#Step 2 find which points are background (no fringes)
def local_spread(y, window):
    """Moving standard deviation: large where there are fringes, small elsewhere."""
    kernel = np.ones(window) / window
    mean = np.convolve(y, kernel, mode="same")
    mean_sq = np.convolve(y**2, kernel, mode="same")
    return np.sqrt(np.maximum(mean_sq - mean**2, 0))

spread = local_spread(y2 - np.median(y2), FRINGE_WINDOW)
is_background = spread < FRINGE_THRESHOLD * np.median(spread)
# the moving window is unreliable at the very ends, so trust the end points
is_background[:FRINGE_WINDOW // 2] = True
is_background[-(FRINGE_WINDOW // 2):] = True

# widen the masked (fringe) regions a bit so their faint edges are not fitted
grow = np.convolve(~is_background, np.ones(FRINGE_WINDOW), mode="same") > 0
is_background = ~grow

zpd = x[np.argmax(np.abs(y2 - np.median(y2)))]   # zero path difference
print("Zero path difference at M_POS = %.0f" % zpd)
print("Background points used for the fit: %d of %d" % (is_background.sum(), len(x)))


#Step 3 fit a smooth background to the fringe-free points only
def exponential_dip(x, c, a, x0, length):
    """Flat level c with a dip of depth a that dies away exponentially either side of x0."""
    return c - a * np.exp(-np.abs(x - x0) / length)

if BASELINE_MODEL == "polynomial":
    # Polynomial.fit rescales x to [-1, 1] internally, which keeps the fit well behaved
    poly = np.polynomial.Polynomial.fit(x[is_background], y2[is_background], POLY_DEGREE)
    baseline = poly(x)
    label = "polynomial, degree %d" % POLY_DEGREE

y2_corrected = y2 - baseline

residual = y2_corrected[is_background]
print("Baseline model: %s" % label)
print("  background varied by %.0f counts; after subtraction rms = %.0f counts"
      % (np.ptp(baseline), residual.std()))


#Step 4 plot
plt.figure("Detector 1")
plt.plot(x, y1, 'o-')
plt.xlabel("Position [$\\mu$steps]")
plt.ylabel("Signal 1")

fig, ax = plt.subplots(3, 1, figsize=(10, 10), num="Detector 2 baseline")

ax[0].plot(x, y2, lw=0.5, label="data")
ax[0].plot(x[is_background], y2[is_background], '.', ms=1, color="C2", label="used for fit")
ax[0].plot(x, baseline, color="C3", label="baseline (%s)" % label)
# zoom the y-axis on the background so the slope is visible
pad = 3 * np.ptp(baseline) + 1
ax[0].set_ylim(baseline.min() - pad, baseline.max() + pad)
ax[0].set_ylabel("Signal 2")
ax[0].set_title("Raw signal (y zoomed on the background)")
ax[0].legend(loc="upper right")

ax[1].plot(x[is_background], residual, '.', ms=1, color="C2")  # dots: no lines across the gaps
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("Data - baseline")
ax[1].set_title("Residual on the background points (should be flat)")

ax[2].plot(x, y2_corrected, lw=0.5, label="corrected")
ax[2].set_xlabel("Position [$\\mu$steps]")
ax[2].set_ylabel("Signal 2 - baseline")
ax[2].set_title("Corrected interferogram")
fig.tight_layout()


#Step 5 quick FFT of the corrected interferogram (same method as claude/led/simple_fft.py)
path_per_microstep = 4.0e-11                 # metres of PATH difference per microstep (532 nm laser)
xm = x * path_per_microstep
dx = np.median(np.diff(xm))                   # FFT needs an even grid: keep the median spacing
x_even = np.arange(xm[0], xm[-1], dx)
y_even = np.interp(x_even, xm, y2_corrected)


# Filters (all work on the EVEN grid, so call them here, just before the FFT)
def moving_average(y, window=10):
    """Sliding box window: each point becomes the mean of its `window` neighbours."""
    return np.convolve(y, np.ones(window) / window, mode="same")

def gaussian_smooth(y, sigma=2):
    """Sliding Gaussian window, sigma in samples. Smoother cut-off than the box."""
    return gaussian_filter1d(y, sigma)

def butter_bandpass(y, dx, shortest=350e-9, longest=800e-9, order=4):
    """Butterworth band-pass: keeps only fringes with wavelengths shortest..longest (m)."""
    sos = butter(order, [1 / longest, 1 / shortest], btype="bandpass", fs=1 / dx, output="sos")
    return sosfiltfilt(sos, y)   # forwards + backwards = no phase shift of the fringes

y_unfiltered = y_even.copy()             # kept for the comparison plots below
# y_even = butter_bandpass(y_even, dx)    # or: moving_average(y_even) / gaussian_smooth(y_even)
# y_even = gaussian_smooth(y_even)

# add the filtered interferogram to the "Corrected interferogram" panel (back in microsteps)
ax[2].plot(x_even / path_per_microstep, y_even, lw=0.5, color="C1", label="filtered")
ax[2].legend(loc="upper right")


#Step 6 centre the null point (zero path difference) before the FFT
# The FFT measures phase from the FIRST sample. If the null point sits elsewhere, every
# wavenumber k picks up an extra phase 2*pi*k*x_zpd (a steep ramp), so the FFT is a
# mixture of real and imaginary parts and only |FFT| is usable. Moving the null point
# to sample 0 removes the ramp: the spectrum then comes out (almost) purely real.
def centre_null_point(y):
    """Cut a window symmetric about the null point and rotate it so the null point is sample 0."""
    i0 = np.argmax(np.abs(y))                 # null point = biggest fringe
    half = min(i0, len(y) - i0)               # largest window that fits on both sides
    return np.fft.ifftshift(y[i0 - half:i0 + half]), i0

y_centred, i_zpd = centre_null_point(y_even)
print("Null point at x = %.2f um, symmetric window of %d samples"
      % (x_even[i_zpd] * 1e6, len(y_centred)))

fft_centred = np.fft.rfft(y_centred)[1:] * np.sign(y_even[i_zpd])   # sign: bright or dark central fringe
spectrum = np.abs(fft_centred)
wavelength = 1 / np.fft.rfftfreq(len(y_centred), dx)[1:]  # 1/wavenumber, in metres

in_range = (wavelength > 350e-9) & (wavelength < 800e-9)
print("FFT peak wavelength: %.1f nm" % (wavelength[in_range][np.argmax(spectrum[in_range])] * 1e9))

plt.figure("Spectrum")
plt.plot(wavelength * 1e9, spectrum, label="|FFT|")
plt.plot(wavelength * 1e9, fft_centred.real, lw=0.8, label="real part (null point centred)")
plt.xlim(350, 800)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Amplitude (a.u.)")
spec_ax = plt.gca()
spec_ax.xaxis.set_major_locator(MultipleLocator(50))  # x ticks every 50 nm
handles, labels = spec_ax.get_legend_handles_labels()

if REFERENCE_SPECTRUM_FILE:
    # Thorlabs CSV: 53 metadata lines, then wavelength(nm),intensity, then an [EndOfFile] line
    reference = pd.read_csv(REFERENCE_SPECTRUM_FILE, skiprows=53, skipfooter=1, engine='python',
                            header=None, names=['lambda/nm', 'intensity'])
    ref_ax = spec_ax.twinx()   # own y axis: spectrometer intensity is in different units
    ref_line, = ref_ax.plot(reference['lambda/nm'], reference['intensity'], color='k', lw=0.8,
                            alpha=0.7, label="spectrometer: " + os.path.basename(REFERENCE_SPECTRUM_FILE))
    ref_ax.set_ylabel("Spectrometer intensity (a.u.)")
    handles.append(ref_line)
    labels.append(ref_line.get_label())

spec_ax.legend(handles, labels, loc="upper right")
plt.tight_layout()   # keeps both y-axis labels inside the window


#Step 7 illustration: why the Butterworth band-pass barely changes the spectrum
k_all = np.fft.rfftfreq(len(y_unfiltered), dx)[1:]             # wavenumber (1/m), full range
fft_raw = np.abs(np.fft.rfft(y_unfiltered))[1:]
fft_bp = np.abs(np.fft.rfft(butter_bandpass(y_unfiltered, dx)))[1:]
sos = butter(4, [1 / 800e-9, 1 / 350e-9], btype="bandpass", fs=1 / dx, output="sos")
response = np.abs(sosfreqz(sos, worN=k_all, fs=1 / dx)[1]) ** 2  # squared: filtfilt runs twice

fig2, bx = plt.subplots(2, 2, figsize=(12, 8), num="Why the filter does little")

bx[0, 0].semilogy(k_all / 1e6, fft_raw, lw=0.6, label="before filter")
bx[0, 0].semilogy(k_all / 1e6, fft_bp, lw=0.6, label="after band-pass")
bx[0, 0].axvspan(1 / 800e-3, 1 / 350e-3, color="0.9", label="350-800 nm (plotted range)")
bx[0, 0].set_xlabel("Wavenumber (1/um)")
bx[0, 0].set_ylabel("|FFT| (log scale)")
bx[0, 0].set_title("Full spectrum: the filter only removes what lies outside the band")
bx[0, 0].legend()

wavelength_all = 1e9 / k_all                                   # nm
bx[0, 1].plot(wavelength_all, response, color="C3", label="filter response")
bx[0, 1].plot(wavelength_all, fft_raw / fft_raw.max(), lw=0.6, label="spectrum (normalised)")
bx[0, 1].set_xlim(250, 1000)
bx[0, 1].set_xlabel("Wavelength (nm)")
bx[0, 1].set_title("Response is ~1 wherever the LED emits")
bx[0, 1].legend()

bx[1, 0].plot(x_even * 1e6, y_unfiltered - butter_bandpass(y_unfiltered, dx), lw=0.5)
bx[1, 0].set_xlabel("Path difference (um)")
bx[1, 0].set_ylabel("Removed signal")
bx[1, 0].set_title("What the band-pass removed (compare: fringes are ~5e5)")

fft_shifted = np.fft.rfft(y_even)[1:]                           # null point NOT centred
bx[1, 1].plot(wavelength_all, np.angle(fft_shifted), lw=0.6, label="null point not centred")
bx[1, 1].plot(wavelength * 1e9, np.angle(fft_centred), lw=1.5, color="k", zorder=3, label="null point centred")
bx[1, 1].set_xlim(350, 800)
bx[1, 1].set_ylim(-3.5, 3.5)
bx[1, 1].set_xlabel("Wavelength (nm)")
bx[1, 1].set_ylabel("FFT phase (rad)")
bx[1, 1].set_title("Centring removes the phase ramp")
bx[1, 1].legend()
fig2.tight_layout()

plt.show()
