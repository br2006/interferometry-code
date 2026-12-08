"""
hene_local_calibration.py - local calibration of the x-axis using the HeNe fringes,
in the same way as original/apply_local_calibration.py, then a Fourier transform.

Idea: the frequency-stabilised HeNe has a known wavelength (632.8 nm). Every full
fringe (three zero crossings, e.g. crossings 0, 1, 2) means the PATH DIFFERENCE has
changed by exactly one wavelength, however fast or slow the motor was going. So we
give every crossing its true path difference and fill in the samples between them.

For comparison the same signal is also transformed with the GLOBAL calibration
(M_POS x metres per microstep), which assumes the motor speed is perfectly constant.

Usage (from the repository folder):
    python "generate speed graphs/hene_local_calibration.py" "data/lab 6/hene/hene negative to zero.txt"
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import scipy.interpolate as spi
from scipy.optimize import curve_fit

# Step 1: read the data
if len(sys.argv) > 1:
    file = sys.argv[1]
else:
    file = "data/lab 6/hene/hene negative to zero.txt"

data = np.loadtxt(file, skiprows=1)    # skip the header line
y1 = data[:, 0]                        # ADC1 - the HeNe detector (reference)
position = data[:, 5]                  # M_POS (microsteps)

lam_r = 632.8e-9                       # reference wavelength (m) - frequency-stabilised HeNe
metres_per_microstep = 3.80e-11        # global calibration (path difference), for comparison

# keep only the part where the motor is moving at its set speed
# (cuts the speed-up at the start and the slow-down at the end)
step = np.diff(position)
moving = np.where(np.abs(step / np.median(step) - 1) < 0.01)[0]
y1 = y1[moving[0]:moving[-1] + 1]
position = position[moving[0]:moving[-1] + 1]

# dummy x-axis: just the sample number
x = np.arange(len(y1))

# Step 2: Butterworth high-pass filter to remove the offset
# sosfiltfilt runs the filter forwards and backwards, so it does not shift the crossings
sos = signal.butter(2, 0.5, 'hp', fs=50, output='sos')   # 0.5 Hz cut-off, 50 Hz sampling
y1 = signal.sosfiltfilt(sos, y1)

# Step 3: find where the signal crosses zero
# "linear": straight line between the two samples either side of the crossing.
#           Fine with many samples per fringe, but the fast scan only has ~6 samples
#           per fringe, so the straight line cuts the corner of the sine wave.
# "spline": cubic spline through all the samples, crossings = roots of the spline.
# "sine":   fit A*sin(w*(x - x0)) + c to the samples within one fringe of each crossing;
#           the crossing is x0. Uses the known shape of the fringes, so most accurate.
CROSSING_METHOD = "sine"       # "linear", "spline" or "sine"


def linear_crossings(x, y):
    crossings = []
    for i in range(len(y) - 1):
        if (y[i] <= 0 and y[i + 1] > 0) or (y[i] >= 0 and y[i + 1] < 0):
            crossings.append(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return np.array(crossings)


def spline_crossings(x, y):
    roots = spi.CubicSpline(x, y).roots(extrapolate=False)
    # noise can make the spline touch zero twice very close together: keep only one
    half_fringe = np.median(np.diff(linear_crossings(x, y)))
    keep = np.concatenate([[True], np.diff(roots) > 0.3 * half_fringe])
    return roots[keep]


def sine(x, A, w, x0, c):
    return A * np.sin(w * (x - x0)) + c


def sine_crossings(x, y):
    first_guess = linear_crossings(x, y)
    half_fringe = np.median(np.diff(first_guess))          # samples per half fringe
    w_guess = np.pi / half_fringe                          # angular frequency (rad/sample)
    crossings = first_guess.copy()      # if a fit fails, keep the linear value: a crossing
                                        # must never be dropped, or every later one would be
                                        # given the wrong fringe number in Step 4
    for k, xc in enumerate(first_guess):
        near = np.abs(x - xc) <= half_fringe               # one fringe of samples around xc
        xn, yn = x[near], y[near]
        if len(xn) < 5:                                    # not enough points (ends of data)
            continue
        # the slope at the crossing tells us whether the sine is rising or falling
        i = int(xc)
        A_guess = np.sign(y[i + 1] - y[i]) * np.std(yn) * np.sqrt(2)
        try:
            p, _ = curve_fit(sine, xn, yn, p0=[A_guess, w_guess, xc, 0])
        except RuntimeError:                               # fit did not converge
            continue
        if abs(p[2] - xc) < 0.5 and p[0] * A_guess > 0:    # reject fits that jumped away
            crossings[k] = p[2]
    return crossings


finders = {"linear": linear_crossings, "spline": spline_crossings, "sine": sine_crossings}
crossing_pos = finders[CROSSING_METHOD](x, y1)
print("Crossing method: %s" % CROSSING_METHOD)
print("Found %d zero crossings (%.0f fringes)" % (len(crossing_pos), len(crossing_pos) / 2))

# Compare the methods: if the motor were perfectly steady every full fringe would take the
# same number of samples, so a smaller spread of fringe lengths = less crossing error
# (part of the spread is the real speed variation, which is the same for every method)
for name, finder in finders.items():
    fringe_lengths = np.diff(finder(x, y1)[::2])
    print("  %-6s: fringe length = %.3f +- %.3f samples (std of spacing between alternate crossings)"
          % (name, fringe_lengths.mean(), fringe_lengths.std()))

plt.figure("Find the crossing points")
plt.plot(x, y1, 'x-')
plt.plot(linear_crossings(x, y1), 0 * linear_crossings(x, y1), 'r|', ms=12, label='linear')
plt.plot(crossing_pos, 0 * crossing_pos, 'ko', label=CROSSING_METHOD)
plt.legend()
plt.xlim(0, 60)
plt.xlabel("Sample number")
plt.ylabel("ADC1 (offset removed)")

# Step 4: shift the points
# every second crossing (0, 2, 4, ...) is one full wavelength further on
# (using every second one avoids errors if the signal is not perfectly centred on zero)
full_fringes = crossing_pos[::2]
true_path = np.arange(len(full_fringes)) * lam_r
# samples in between two crossings are spread out linearly, as in apply_local_calibration.py
inside = (x >= full_fringes[0]) & (x <= full_fringes[-1])
x_corr = np.interp(x[inside], full_fringes, true_path)
y = y1[inside]

# Step 5: resample onto an even grid (the FFT needs evenly spaced points)
N = 100000
xs = np.linspace(x_corr[0], x_corr[-1], N)
cs = spi.CubicSpline(x_corr, y)
dx = xs[1] - xs[0]

plt.figure("Corrected points and resampling")
plt.plot(x_corr * 1e6, y, 'go', ms=3, label='Corrected points')
plt.plot(xs * 1e6, cs(xs), label='Cubic spline N=%i' % N)
plt.xlim(0, 10)
plt.xlabel("Path difference (µm)")
plt.legend()

# Step 6: FFT of the locally calibrated interferogram
spectrum_local = np.abs(np.fft.rfft(cs(xs)))[1:]
wavelength_local = 1 / np.fft.rfftfreq(N, dx)[1:]

# Same FFT with the global calibration, for comparison
x_glob = np.abs(position[inside] - position[inside][0]) * metres_per_microstep
xs_g = np.linspace(x_glob[0], x_glob[-1], N)
spectrum_global = np.abs(np.fft.rfft(spi.CubicSpline(x_glob, y)(xs_g)))[1:]
wavelength_global = 1 / np.fft.rfftfreq(N, xs_g[1] - xs_g[0])[1:]

print("Peak wavelength, local calibration:  %.2f nm"
      % (wavelength_local[np.argmax(spectrum_local)] * 1e9))
print("Peak wavelength, global calibration: %.2f nm"
      % (wavelength_global[np.argmax(spectrum_global)] * 1e9))

plt.figure("Spectrum FFT")
plt.title("Data from: \n%s" % file)
plt.plot(wavelength_global * 1e9, spectrum_global / spectrum_global.max(),
         label="Global calibration (%.2e m/µstep)" % metres_per_microstep)
plt.plot(wavelength_local * 1e9, spectrum_local / spectrum_local.max(),
         label="Local calibration (HeNe crossings)")
# plt.xlim(600, 670)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Intensity (normalised)")
# plt.yscale('log')
plt.xscale('log')
plt.legend()
plt.show()
