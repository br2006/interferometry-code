"""
simple_fft.py - the simplest spectrum from an interferogram: one FFT.

Usage (from the repository folder):
    python claude/led/simple_fft.py "data/lab 4/blue led/3m to 0 10k.txt"
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import scipy.interpolate as spi

# Step 1: read the data
if len(sys.argv) > 1:
    file = sys.argv[1]
else:
    file = "data/lab 7/white led/-6m to -3m anson phone white 30k.txt"
    # file = "data/lab 7/white led/-6m to 0 30k.txt"

data = np.loadtxt(file, skiprows=2)   # skip the header and the stale first row
position = data[:, 5][:-1000]                 # motor position (microsteps)
signal = data[:, 0][:-1000]                   # ADC2 - the detector with the fringes

# Step 2: convert microsteps to path difference
# measured with the 532 nm laser; this is PATH difference (mirror moves half)
path_per_microstep = 3.80e-11         # metres
x = position * path_per_microstep

# sort by position so that the scan direction does not matter
order = np.argsort(x)
x = x[order]
y = signal[order]

# Step 3: remove the DC offset
y = y - y.mean()

# Step 4: the FFT needs evenly spaced points, so interpolate onto a regular grid
dx = np.median(np.diff(x))            # keep the original sample spacing
x_even = np.arange(x[0], x[-1], dx)
y_even = np.interp(x_even, x, y)
print(dx)

# Cubic Spline part - the FFT requires a regular grid on the x-axis
#N = 1000000  these are the number of points that you will resample - try changing this and look how well the resampling follows the data.
# xs = np.linspace(x[0], x[-1], N) # x-axis to resample onto
# y = y[:len(x_even)] # make sure y axis has same length as x 


# cs = spi.CubicSpline(x, y) # construct the cubic spline function
# y_even = cs(x_even)

# Step 5: Fourier transform
spectrum = np.abs(np.fft.rfft(y_even))
wavenumber = np.fft.rfftfreq(len(y_even), dx)   # cycles per metre = 1/wavelength
wavelength = 1 / wavenumber[1:]                 # skip the zero-frequency point
spectrum = spectrum[1:]

# Step 6: plot
fig, ax = plt.subplots(2, 1, figsize=(9, 7))

ax[0].plot(x * 1e6, y, lw=0.5)
# ax[0].plot(x_even * 1e6, y_interp_even)
# ax[0].plot(x_even * 1e6, y_even)
ax[0].set_xlabel("Path difference (µm)")
ax[0].set_ylabel("Signal (offset removed)")
ax[0].set_title("Interferogram: %s" % file)

ax[1].plot(wavelength * 1e9, spectrum)
ax[1].set_xlim(350, 800)
ax[1].set_xlabel("Wavelength (nm)")
ax[1].set_ylabel("Amplitude (a.u.)")
ax[1].set_title("Spectrum (FFT of the interferogram)")

peak = wavelength[np.argmax(spectrum * (wavelength > 350e-9) * (wavelength < 800e-9))]
print("Peak wavelength: %.1f nm" % (peak * 1e9))

fig.tight_layout()
plt.show()
