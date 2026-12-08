"""
hene_crossing_speed.py - the actual mirror (motor) speed, fringe by fringe, from the
"stretch" that the local calibration applies at each zero crossing of the HeNe signal.

Why this works
--------------
In the local calibration (apply_local_calibration.py, hene_local_calibration.py) the
samples between crossing n and crossing n+2 (one full fringe) are stretched so that
the fringe covers exactly one wavelength of path difference:

    stretch_n = lam_r / (number of samples in that fringe)      [metres of path per sample]

The ADC takes a sample every dt = 20.129 ms (from the time stamps), so

    path-difference speed  = stretch_n / dt
    mirror speed           = stretch_n / (2 dt)      (the mirror moves half the path change)

If the motor ran at a perfectly constant speed every fringe would contain the same
number of samples and every stretch would be the same. So the variation of the stretch
from fringe to fringe IS the variation of the speed. Nothing else is assumed: the HeNe
wavelength (632.8 nm, frequency stabilised) and the ADC clock set the scale. M_POS is
only used to say where the motor thought it was.

Errors
------
Each crossing is found by fitting a sine to the samples around it; curve_fit also gives
the uncertainty of each crossing, sigma_c (in samples). A fringe length is the difference
of two crossings, so the speed noise from the method is about sqrt(2)*sigma_c / length.
Comparing that with the measured spread shows how much of the spread is the real motor.

Usage (from the repository folder):
    python "generate speed graphs/hene_crossing_speed.py"
    python "generate speed graphs/hene_crossing_speed.py" "data/lab 6/hene/interferometry_data_20261126_115849.txt"
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import curve_fit

# Step 1: read the data
if len(sys.argv) > 1:
    file = sys.argv[1]
else:
    file = "data/lab 6/hene/hene negative to zero.txt"

data = np.loadtxt(file, skiprows=1)    # skip the header line
y1 = data[:, 0]                        # ADC1 - the HeNe detector
t = data[:, 2] + data[:, 3] * 1e-6     # time stamp of each sample (s)
position = data[:, 5]                  # M_POS (microsteps)

lam_r = 632.8e-9                       # HeNe wavelength (m)
metres_per_microstep = 3.80e-11        # independent calibration from the green laser
                                       # (path difference) - only used to express the
                                       # speed in microsteps/s
AVERAGE_FRINGES = 10                   # running average over this many fringes
IGNORE_START = 0.0                     # seconds at the start to leave out. In the slow
                                       # (28.6k) run the mirror is ~20 % fast for the first
                                       # ~6 s while it takes up backlash; set to 6 to get
                                       # the steady-running statistics only

# keep only the part where the motor is moving at its set speed
step = np.diff(position)
moving = np.where(np.abs(step / np.median(step) - 1) < 0.01)[0]
keep = slice(moving[0], moving[-1] + 1)
y1, t, position = y1[keep], t[keep] - t[keep][0], position[keep]
nominal = np.median(np.diff(position) / np.diff(t))       # usteps/s the motor was asked for
dt = np.median(np.diff(t))
x = np.arange(len(y1))                 # sample number

# Step 2: Butterworth high-pass filter to remove the offset (zero phase shift)
sos = signal.butter(2, 0.5, 'hp', fs=1 / dt, output='sos')
y1 = signal.sosfiltfilt(sos, y1)


# Step 3: crossing points - first linear, then refined with a local sine fit
def linear_crossings(x, y):
    crossings = []
    for i in range(len(y) - 1):
        if (y[i] <= 0 and y[i + 1] > 0) or (y[i] >= 0 and y[i + 1] < 0):
            crossings.append(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return np.array(crossings)


def sine(x, A, w, x0, c):
    return A * np.sin(w * (x - x0)) + c


def sine_crossings(x, y):
    """Returns the crossings and their uncertainties (both in samples)."""
    first_guess = linear_crossings(x, y)
    half_fringe = np.median(np.diff(first_guess))
    w_guess = np.pi / half_fringe
    crossings = first_guess.copy()      # never drop a crossing: keep the linear value
    errors = np.full(len(crossings), np.nan)
    for k, xc in enumerate(first_guess):
        near = np.abs(x - xc) <= half_fringe               # one fringe around the crossing
        xn, yn = x[near], y[near]
        if len(xn) < 5:
            continue
        i = int(xc)
        A_guess = np.sign(y[i + 1] - y[i]) * np.std(yn) * np.sqrt(2)
        try:
            p, cov = curve_fit(sine, xn, yn, p0=[A_guess, w_guess, xc, 0])
        except RuntimeError:
            continue
        if abs(p[2] - xc) < 0.5 and p[0] * A_guess > 0 and np.isfinite(cov[2, 2]):
            crossings[k] = p[2]
            errors[k] = np.sqrt(cov[2, 2])
    return crossings, errors


crossing_pos, crossing_err = sine_crossings(x, y1)

# the filter distorts the first and last fringe of the data: drop crossings within one
# fringe of either end. (Removing crossings from the ENDS is safe - every fringe below is
# built from crossings n and n+2 that are still neighbours. Removing one from the middle
# would not be.)
fringe_length = 2 * np.median(np.diff(crossing_pos))
inside = (crossing_pos > fringe_length) & (crossing_pos < len(x) - 1 - fringe_length)
# ignore the settling time at the start of the scan if asked to
inside &= np.interp(crossing_pos, x, t) >= IGNORE_START
crossing_pos, crossing_err = crossing_pos[inside], crossing_err[inside]

print("File: %s" % file)
print("Nominal motor speed %.0f usteps/s, sample interval %.3f ms" % (nominal, dt * 1e3))
print("Found %d crossings, %d refined by the sine fit, median uncertainty %.4f samples"
      % (len(crossing_pos), np.sum(np.isfinite(crossing_err)), np.nanmedian(crossing_err)))

# Step 4: the stretch at each crossing -> speed
# a full fringe goes from crossing n to crossing n+2 (using n and n+2 cancels any small
# offset left in the signal, which would make alternate half fringes unequal)
fringe_samples = crossing_pos[2:] - crossing_pos[:-2]          # samples per fringe
stretch = lam_r / fringe_samples                                # path difference per sample (m)
t_fringe = np.interp(crossing_pos[1:-1], x, t)                  # time at the middle crossing
pos_fringe = np.interp(crossing_pos[1:-1], x, position)         # M_POS at the middle crossing

# the ADC clock is very regular, so the time of each crossing comes from the time stamps
t_cross = np.interp(crossing_pos, x, t)
fringe_time = t_cross[2:] - t_cross[:-2]                        # seconds per fringe
speed = lam_r / 2 / fringe_time                                 # mirror speed (m/s)
# (identical to stretch / (2 dt) when the samples are evenly spaced in time)

# mean speed: straight line through mirror position (n * lam/4) against crossing time
mirror_pos = np.arange(len(t_cross)) * lam_r / 4               # each crossing = lam/4 of mirror
fit, fit_cov = np.polyfit(t_cross, mirror_pos, 1, cov=True)
mean_speed, mean_speed_err = fit[0], np.sqrt(fit_cov[0, 0])

deviation = (speed / mean_speed - 1) * 100                      # % deviation per fringe
running = np.convolve(speed, np.ones(AVERAGE_FRINGES) / AVERAGE_FRINGES, mode="valid")
t_running = np.convolve(t_fringe, np.ones(AVERAGE_FRINGES) / AVERAGE_FRINGES, mode="valid")

# how much spread does the crossing uncertainty alone produce?
err = np.where(np.isfinite(crossing_err), crossing_err, np.nanmedian(crossing_err))
noise_fraction = np.sqrt(err[2:]**2 + err[:-2]**2) / fringe_samples
measured_spread = np.std(speed) / mean_speed
real_spread = np.sqrt(max(measured_spread**2 - np.mean(noise_fraction**2), 0))

# Step 5: results
print("\nMean mirror speed:     %.2f +- %.2f nm/s" % (mean_speed * 1e9, mean_speed_err * 1e9))
print("  = %.0f usteps/s using %.2e m/ustep (nominal %.0f usteps/s)"
      % (2 * mean_speed / metres_per_microstep, metres_per_microstep, nominal))
print("  path difference per microstep (HeNe): %.4e m" % (2 * mean_speed / nominal))
print("Per-fringe speed: std %.2f nm/s = %.2f %%, range %.1f %% to %+.1f %%"
      % (np.std(speed) * 1e9, measured_spread * 100, deviation.min(), deviation.max()))
print("  expected from crossing uncertainty alone: %.2f %%" % (np.sqrt(np.mean(noise_fraction**2)) * 100))
print("  => real fringe-to-fringe speed variation:  %.2f %%" % (real_spread * 100))
print("%d-fringe average: std %.2f %%" % (AVERAGE_FRINGES, np.std(running) / mean_speed * 100))

# Step 6: plots
fig, ax = plt.subplots(2, 2, figsize=(13, 8), num="Mirror speed from crossings")
fig.suptitle("Mirror speed from HeNe zero crossings: %s  (nominal %.0f µsteps/s)"
             % (os.path.basename(file), nominal))

a = ax[0, 0]
a.plot(t_fringe, speed * 1e9, '.', ms=2, label="each fringe")
a.plot(t_running, running * 1e9, color="C3", label="%d-fringe average" % AVERAGE_FRINGES)
a.axhline(mean_speed * 1e9, color="k", ls="--", label="mean %.1f nm/s" % (mean_speed * 1e9))
a.set_xlabel("Time (s)")
a.set_ylabel("Mirror speed (nm/s)")
a.set_title("Speed against time")
a.legend(fontsize=8)
right = a.twinx()                               # right axis in % of the mean
lo, hi = a.get_ylim()
right.set_ylim((lo / (mean_speed * 1e9) - 1) * 100, (hi / (mean_speed * 1e9) - 1) * 100)
right.set_ylabel("Deviation from mean (%)")

a = ax[0, 1]
a.plot(pos_fringe, deviation, '.', ms=2)
a.plot(np.interp(t_running, t_fringe, pos_fringe), (running / mean_speed - 1) * 100, color="C3")
a.axhline(0, color="k", lw=0.5)
a.set_xlabel("Motor position M_POS (µsteps)")
a.set_ylabel("Deviation from mean speed (%)")
a.set_title("Speed against motor position")

a = ax[1, 0]
a.hist(deviation, bins=60)
a.set_xlabel("Deviation from mean speed (%)")
a.set_ylabel("Number of fringes")
a.set_title("Per-fringe speed: std %.2f %% (crossing noise %.2f %%)"
            % (measured_spread * 100, np.sqrt(np.mean(noise_fraction**2)) * 100))

a = ax[1, 1]
a.plot(np.interp(crossing_pos, x, position), (mirror_pos - np.polyval(fit, t_cross)) * 1e9)
a.axhline(0, color="k", lw=0.5)
a.set_xlabel("Motor position M_POS (µsteps)")
a.set_ylabel("Actual - expected position (nm)")
a.set_title("Mirror position minus constant-speed fit")

fig.tight_layout()
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"), exist_ok=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures",
                   "crossing_speed_%s.png" % os.path.splitext(os.path.basename(file))[0].replace(" ", "_"))
fig.savefig(out, dpi=150)
print("Saved %s" % out)
plt.show()
