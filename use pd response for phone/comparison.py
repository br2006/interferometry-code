import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ---- Reference spectrum (spectrometer) ----
data = pd.read_csv("data/lab 7/iphone 13 white.csv", skiprows=53, skipfooter=1, engine='python',
                   header=None, names=['lambda/nm','intensity'])  # skipfooter drops the [EndOfFile] line

# ---- Interferogram from lab 8 (based on original/simple_fft.py) ----
if len(sys.argv) > 1:
    file = sys.argv[1]
else:
    file = "data/lab 8/20k negative run.txt"

raw = np.loadtxt(file, skiprows=2)   # skip the header and the stale first row
position = raw[:, 5][:]         # motor position (microsteps)
signal = raw[:, 1]              # ADC2 - the detector with the fringes (column 0 is just noise in lab 8)

# metres of PATH difference per microstep. This is the value calibrated in
# "photodetector response/sensitivity.py" (blue LED peak), i.e. the same one the
# sensitivity curve was built with.
path_per_microstep = 3.7633e-11
x = position * path_per_microstep
order = np.argsort(x)                # scan direction does not matter
x = x[order]
y = signal[order]
y = y - y.mean()                     # remove DC offset

dx = np.median(np.diff(x))           # FFT needs an even grid
x_even = np.arange(x[0], x[-1], dx)
y_even = np.interp(x_even, x, y)

spectrum = np.abs(np.fft.rfft(y_even))[1:]
wavenumber = np.fft.rfftfreq(len(y_even), dx)[1:]
wl_nm = 1e9 / wavenumber

# ---- Per-scan fine calibration of the step size ----
# Even with the calibrated value, individual scans are still off by 0-4%
# (depends on speed/direction, e.g. negative runs ~3%). Wavelength is proportional
# to path_per_microstep, so rescaling the wavelength axis = changing the step size.
# Take the scale that lines up the phone's blue, green and red peaks with the
# reference (median of the three, so one badly-picked peak cannot dominate).
# NOTE: this calibrates against the same reference we compare with, so it makes
# the SHAPE comparison fair but means peak positions are no longer an independent
# measurement. Set to False to see the uncalibrated result.
CALIBRATE_PER_SCAN = True
if CALIBRATE_PER_SCAN:
    def peak(wl, I, lo, hi):
        m = (wl > lo) & (wl < hi)
        return wl[m][np.argmax(I[m])]
    bands = [(440, 490), (500, 570), (590, 660)]   # blue, green, red phone peaks
    ref_wl0, ref_I0 = data['lambda/nm'].values, data['intensity'].values
    ratios = [peak(ref_wl0, ref_I0, *b) / peak(wl_nm, spectrum, *b) for b in bands]
    scale = np.median(ratios)
    wl_nm = wl_nm * scale
    print("peak ratios ref/FFT:", np.round(ratios, 4))
    print("path_per_microstep for this scan = %.4e m (scale %.4f)" % (path_per_microstep * scale, scale))

# ---- Photodiode sensitivity correction ----
sens = np.loadtxt(Path(__file__).parent / "sensitivity.txt", comments="#")
s_wl, s_rel = sens[:, 0], sens[:, 1]
# sensitivity is only known over its measured range; outside it -> NaN (not plotted)
S = np.interp(wl_nm, s_wl, s_rel, left=np.nan, right=np.nan)
corrected = spectrum / S

# ---- Datasheet (manufacturer) sensitivity correction ----
# Polynomial fit to the SFH 2200 datasheet curve (S_rel in %, valid 400-1100 nm).
# Only the shape matters: every curve is normalised afterwards.
coeffs = np.loadtxt(Path(__file__).parent.parent / "photodetector response" / "poly_coefficients.txt",
                    comments="#")
S_ds = np.where((wl_nm >= 400) & (wl_nm <= 1100), np.polyval(coeffs, wl_nm), np.nan)
corrected_ds = spectrum / S_ds

# ---- Normalise everything to its peak in the overlap range so shapes can be compared ----
def normalise(wl, I, lo=s_wl.min(), hi=s_wl.max()):
    mask = (wl >= lo) & (wl <= hi)
    return I / np.nanmax(I[mask])

raw_norm = normalise(wl_nm, spectrum)
cor_norm = normalise(wl_nm, corrected)
ds_norm = normalise(wl_nm, corrected_ds)

# ---- Choose which curves to show ----
SHOW_UNCORRECTED = True
SHOW_MEASURED_CORRECTION = True    # our measured S(lambda) from sensitivity.txt
SHOW_DATASHEET_CORRECTION = True   # manufacturer's datasheet S(lambda)

# ---- Scale the reference to match the corrected FFT ----
# (fitted to the measured-correction curve if shown, else the datasheet one, else uncorrected)
# The FFT has much coarser resolution than the spectrometer, so its peaks are
# broader and lower: matching peak heights would make the reference look too tall.
# Instead pick the single scale factor that best fits the corrected FFT (least
# squares) over the sensitivity range, comparing both on the FFT's wavelength points.
ref_wl, ref_I = data['lambda/nm'].values, data['intensity'].values
in_range = (wl_nm >= s_wl.min()) & (wl_nm <= s_wl.max())
ref_on_fft = np.interp(wl_nm[in_range], ref_wl, ref_I)
# least-squares scale factor: k minimises sum((cor - k*ref)^2)
target = cor_norm if SHOW_MEASURED_CORRECTION else ds_norm if SHOW_DATASHEET_CORRECTION else raw_norm
k = np.sum(target[in_range] * ref_on_fft) / np.sum(ref_on_fft**2)
ref_norm = k * ref_I

# ---- Plot all on the same figure ----
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(data['lambda/nm'], ref_norm, label='Spectrometer reference (iPhone 13 white)', color='k', lw=1.2)
if SHOW_UNCORRECTED:
    ax.plot(wl_nm, raw_norm, label='FFT – uncorrected', color='C0', alpha=0.7)
if SHOW_MEASURED_CORRECTION:
    ax.plot(wl_nm, cor_norm, label='FFT – corrected with measured sensitivity', color='C1', alpha=0.9)
if SHOW_DATASHEET_CORRECTION:
    ax.plot(wl_nm, ds_norm, label='FFT – corrected with datasheet sensitivity', color='C2', alpha=0.9)
ax.axvspan(s_wl.min(), s_wl.max(), color='grey', alpha=0.08, label='Sensitivity data range')

ax.set_xlim(350, 800)
ax.set_ylim(0, 1.3)   # out-of-range FFT noise can otherwise dominate the scale
ax.xaxis.set_major_locator(MultipleLocator(50))  # x ticks every 50 nm
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Normalised intensity (a.u.)')
ax.set_title('Spectrum: %s' % Path(file).name)
ax.legend()
fig.tight_layout()
plt.show()
