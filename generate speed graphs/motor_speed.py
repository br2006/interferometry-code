"""
motor_speed.py - measure the real speed of the moving mirror using the HeNe fringes.

The frequency-stabilised HeNe laser has a very well known wavelength (632.8 nm), so
its interferogram works like a ruler. Every fringe (2*pi of phase) means the optical
path difference changed by one wavelength, so the MIRROR moved by lambda/2 = 316.4 nm.

Method:
    1. read ADC1 (the HeNe detector), the time stamps and the motor position M_POS
    2. keep only the part of the scan where the motor runs at its set speed
       (cut off the speed-up at the start and the slow-down at the end)
    3. high-pass filter the signal so it oscillates about zero (removes the slow drift)
    4. Hilbert transform -> phase of the fringes at every sample -> unwrap
    5. mirror position z(t) = phase / (2*pi) * lambda / 2
    6. speed = dz/dt, from a straight-line fit over a sliding window of 1 fringe
       (and 10 fringes, to show the slow changes more clearly)
    7. statistics (mean, standard deviation, % variation) and plots against time
       and against motor position

Usage (from the repository folder):
    python "generate speed graphs/motor_speed.py"                     # both HeNe runs
    python "generate speed graphs/motor_speed.py" "data/lab 6/hene/hene negative to zero.txt"
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, savgol_filter

WAVELENGTH = 632.8e-9          # m, frequency-stabilised HeNe laser
SPEED_TOLERANCE = 0.01         # keep samples where the M_POS speed is within 1 % of nominal
EDGE_FRINGES = 3               # fringes dropped at each end (Hilbert/filter edge effects)
LONG_WINDOW_FRINGES = 10       # second, longer smoothing window (in fringes)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGURE_DIR = os.path.join(HERE, "figures")

DEFAULT_FILES = [
    "data/lab 6/hene/interferometry_data_20261126_115849.txt",   # 28.6k usteps/s
    "data/lab 6/hene/hene negative to zero.txt",                 # 144.5k usteps/s
]


def odd(n):
    """Nearest odd integer >= 3 (Savitzky-Golay windows must be odd)."""
    n = max(3, int(round(n)))
    return n if n % 2 == 1 else n + 1


def analyse(file):
    name = os.path.splitext(os.path.basename(file))[0]
    print("\n=== %s ===" % file)

    # Step 1: read the data
    data = np.loadtxt(file, skiprows=1)
    signal = data[:, 0]                          # ADC1 - the HeNe detector
    t = data[:, 2] + data[:, 3] * 1e-6           # seconds
    position = data[:, 5]                        # M_POS (microsteps)
    t = t - t[0]

    # Step 2: keep only the constant-speed part of the scan
    nominal_rate = np.diff(position) / np.diff(t)            # usteps/s from M_POS
    nominal = np.median(nominal_rate)
    steady = np.abs(nominal_rate / nominal - 1) < SPEED_TOLERANCE
    good = np.where(steady)[0]
    first, last = good[0], good[-1] + 1                      # longest run is the whole middle
    t, signal, position = t[first:last + 1], signal[first:last + 1], position[first:last + 1]
    dt = np.median(np.diff(t))
    print("Nominal motor speed (from M_POS): %.0f usteps/s, sample interval %.3f ms"
          % (abs(nominal), dt * 1e3))
    print("Constant-speed section: %.1f s, %d samples" % (t[-1] - t[0], len(t)))

    # Step 3: high-pass filter to remove the slow baseline drift
    y = signal - signal.mean()
    freqs = np.fft.rfftfreq(len(y), dt)
    fringe_freq = freqs[1:][np.argmax(np.abs(np.fft.rfft(y))[1:])]   # strongest oscillation
    sos = butter(2, fringe_freq / 3, btype="highpass", fs=1 / dt, output="sos")
    y = sosfiltfilt(sos, y)
    samples_per_fringe = 1 / (fringe_freq * dt)
    print("Fringe frequency ~ %.2f Hz, %.1f samples per fringe" % (fringe_freq, samples_per_fringe))

    # Step 4: phase of the fringes at every sample
    phase = np.unwrap(np.angle(hilbert(y)))

    # drop a few fringes at each end, where the filter and Hilbert transform are unreliable
    cut = int(EDGE_FRINGES * samples_per_fringe)
    t, position, y, phase = t[cut:-cut], position[cut:-cut], y[cut:-cut], phase[cut:-cut]

    # Step 5: phase -> mirror position (one fringe = lambda/2 of mirror travel)
    z = phase / (2 * np.pi) * WAVELENGTH / 2
    z = z * np.sign(z[-1] - z[0])     # one detector cannot tell direction: make it positive

    # Step 6: speed = slope of z(t) over a sliding window
    # savgol with polyorder 1 = straight-line fit over the window; using one whole fringe
    # averages out the ripple caused by the fringes not being perfect sinusoids
    w_short = odd(samples_per_fringe)
    w_long = odd(LONG_WINDOW_FRINGES * samples_per_fringe)
    speed_short = savgol_filter(z, w_short, 1, deriv=1, delta=dt)       # m/s
    speed_long = savgol_filter(z, w_long, 1, deriv=1, delta=dt)
    h = w_long // 2                                                     # ignore window edges
    t_s, pos_s = t[h:-h], position[h:-h]
    speed_short, speed_long = speed_short[h:-h], speed_long[h:-h]

    # Step 7: statistics
    mean_speed = np.polyfit(t, z, 1)[0]          # overall average speed: straight line through z(t)
    print("Mean mirror speed: %.2f nm/s" % (mean_speed * 1e9))
    for label, v in [("1-fringe window ", speed_short),
                     ("%d-fringe window" % LONG_WINDOW_FRINGES, speed_long)]:
        dev = (v / mean_speed - 1) * 100
        print("  %s: std = %.2f nm/s (%.2f %%), min %.2f %%, max %+.2f %%"
              % (label, v.std() * 1e9, dev.std(), dev.min(), dev.max()))

    # equivalent calibration: mirror and path difference per microstep
    mirror_per_ustep = mean_speed / abs(nominal)
    print("Mirror travel per microstep: %.4e m  (path difference: %.4e m)"
          % (mirror_per_ustep, 2 * mirror_per_ustep))

    # residual of a straight-line fit: how far the real mirror strays from constant speed
    z_fit = np.polyval(np.polyfit(t, z, 1), t)

    # Step 8: plots
    fig, ax = plt.subplots(4, 1, figsize=(11, 13), num=name)
    fig.suptitle("Mirror speed from HeNe fringes: %s\n(nominal %.0f µsteps/s)"
                 % (os.path.basename(file), abs(nominal)))

    ax[0].plot(t, y, lw=0.5)
    ax[0].set_ylabel("ADC1, high-passed")
    ax[0].set_title("HeNe interferogram (constant-speed section)")
    # inset-like zoom: show only ~6 fringes so the individual samples are visible
    zoom = t < t[0] + 6 / fringe_freq
    ax_zoom = ax[0].inset_axes([0.72, 0.55, 0.27, 0.42])
    ax_zoom.plot(t[zoom], y[zoom], ".-", ms=3, lw=0.7)
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])
    ax[0].set_xlabel("Time (s)")

    for a, x, xlabel in [(ax[1], t_s, "Time (s)"), (ax[2], pos_s, "Motor position M_POS (µsteps)")]:
        a.plot(x, speed_short * 1e9, lw=0.5, color="C0", label="1-fringe window")
        a.plot(x, speed_long * 1e9, lw=1.5, color="C3",
               label="%d-fringe window" % LONG_WINDOW_FRINGES)
        a.axhline(mean_speed * 1e9, color="k", ls="--", lw=1,
                  label="mean %.1f nm/s" % (mean_speed * 1e9))
        a.set_xlabel(xlabel)
        a.set_ylabel("Mirror speed (nm/s)")
        a.legend(loc="upper right", fontsize=8)
        # second axis on the right: % deviation from the mean
        lo, hi = a.get_ylim()
        right = a.twinx()
        right.set_ylim((lo / (mean_speed * 1e9) - 1) * 100, (hi / (mean_speed * 1e9) - 1) * 100)
        right.set_ylabel("Deviation from mean (%)")
    ax[1].set_title("Mirror speed against time")
    ax[2].set_title("Mirror speed against motor position")

    ax[3].plot(position, (z - z_fit) * 1e9, lw=0.8)
    ax[3].axhline(0, color="k", lw=0.5)
    ax[3].set_xlabel("Motor position M_POS (µsteps)")
    ax[3].set_ylabel("z - straight line (nm)")
    ax[3].set_title("Mirror position minus constant-speed fit")

    fig.tight_layout()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    out = os.path.join(FIGURE_DIR, "speed_%s.png" % name.replace(" ", "_"))
    fig.savefig(out, dpi=150)
    print("Saved %s" % out)


if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else [os.path.join(ROOT, f) for f in DEFAULT_FILES]
    for f in files:
        analyse(f)
    plt.show()
