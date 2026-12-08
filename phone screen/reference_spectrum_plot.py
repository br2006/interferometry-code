"""
reference_spectrum_plot.py - Plot the grating-spectrometer spectrum of the iPhone 13 white
screen after a zero-phase Butterworth low-pass filter.

Usage (from the repository folder):
    python "phone screen/reference_spectrum_plot.py"
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

reference_file = "data/lab 7/iphone 13 white.csv"

WL_RANGE = (380, 740)      # nm, range plotted
FILTER_ORDER = 4           # Butterworth order
CUTOFF_NM = 2.0            # nm, features narrower than about this are smoothed out

# --- Read (53 metadata lines, data, then [EndOfFile]) ------------------------------------
ref = pd.read_csv(reference_file, skiprows=53, skipfooter=1, engine="python",
                  header=None, names=["nm", "I"])
wl = ref.nm.to_numpy()
I = ref.I.to_numpy()

# --- Butterworth low-pass on a uniform wavelength grid ----------------------------------
wl_u = np.linspace(wl[0], wl[-1], len(wl))
I_u = np.interp(wl_u, wl, I)
fs = 1 / (wl_u[1] - wl_u[0])                     # samples per nm
sos = butter(FILTER_ORDER, 1 / CUTOFF_NM, btype="low", fs=fs, output="sos")
I_filt = sosfiltfilt(sos, I_u)

# Normalise and crop
scale = I_filt.max()
I_u, I_filt = I_u / scale, I_filt / scale
keep = (wl_u >= WL_RANGE[0]) & (wl_u <= WL_RANGE[1])
wl_u, I_u, I_filt = wl_u[keep], I_u[keep], I_filt[keep]

# --- Plot -------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 5))

# ax.plot(wl_u, I_u, color="0.75", lw=0.8, zorder=2, label="raw")
ax.plot(wl_u, I_filt, color="k", lw=1.6, zorder=3,
        label="Intensity wavelength spectrum")

# Label the main peaks
for lo, hi in [(420, 500), (500, 580), (580, 680)]:
    m = (wl_u > lo) & (wl_u < hi)
    i = np.argmax(I_filt[m])
    x, y = wl_u[m][i], I_filt[m][i]
    ax.annotate("%.0f nm" % x, (x, y), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=10)

ax.set_xlim((400, 700))
ax.set_ylim(min(0, I_u.min()), 1.1)
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Normalised intensity")
ax.set_title("iPhone 13 white screen - emission spectrum")
ax.legend(frameon=False, loc="upper right")
ax.grid(alpha=0.3, zorder=0)

fig.tight_layout()
plt.show()
