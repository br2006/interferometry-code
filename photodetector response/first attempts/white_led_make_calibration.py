"""
white_led_make_calibration.py - turn the white LED results into a calibration that can be
applied to other interferograms from this setup:

  1. x scaling:  path difference = M_POS * PATH_PER_MICROSTEP. The motor moves ~2 % further
                 per microstep going positive than going negative, so there is one constant
                 per direction (picked automatically from M_POS).
  2. FFT -> per-wavenumber spectrum, then divide by lam^2 -> per-wavelength spectrum
  3. response:   multiply the spectrum by M(lam), a polynomial that undoes the
                 photodetector's (and optics') bias towards longer wavelengths

Note: M(lam) multiplies the SPECTRUM, not the interferogram. In the interferogram all
wavelengths are mixed together; they only separate after the FFT.

The x constants come from each direction's own 457 nm crossings; M from the negative scans,
tested leave-one-out (fit on 3 scans, test on the 4th). Results: white_led_calibration.txt.

Usage (from the repository folder):
    python "photodetector response/white_led_make_calibration.py"
Then, in another script:
    from white_led_make_calibration import calibrated_spectrum
    nm, spectrum = calibrated_spectrum("data/.../some scan.txt")
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import white_led_fft_improvements as w

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "white_led_calibration.txt")
VALID = (430, 700)          # nm: where the white LED reference is > ~5 % of its peak. Below
                            # 430 nm it is ~0, so R was never measured and M is unknown there.
MULTIPLIER_DEGREE = 4       # polynomial for M = 1/R (checked below to reproduce 1/R closely)
# Options used to MEASURE the response. TWO_PEAK_AXIS is left out on purpose: it warps the
# wavelength axis to move the phosphor peak, which hides most of the detector's red bias
# inside the axis (R varies x1.17 with it, x1.87 without, same rms). The bias belongs in R.
OPTIONS = {"GLOBAL_AXIS": 1, "COHERENT_AVERAGE": 1, "JACOBIAN": 1}
POSITIVE_FILES = ["white led 5k postiive", "white led positive 10k",
                  "white led postive 20k", "white led 30k postiive"]


def scaled(nm):
    return (nm - 550) / 100     # centred and scaled so the polynomial is well conditioned


def slope(c):
    """True path / M_POS path at the 457 nm crossings of one locally calibrated scan."""
    pts, true_x = c["crossings"]
    return np.polyfit(np.interp(pts, c["n"], c["x_raw"]), true_x, 1)[0]


def load_calibration():
    lines = [l.split() for l in open(OUT) if not l.startswith("#")]
    return float(lines[0][0]), float(lines[1][0]), np.array(lines[2], float)


def make_multiplier():
    """M = 1/R, from the scans in w.cals: R = measured / reference (weighted low-order fit,
    divide_response in white_led_fft_improvements.py), then refitted as a polynomial in M so
    it can simply be multiplied. Normalised to M(550 nm) = 1 (the overall scale is arbitrary)."""
    w.run({**OPTIONS, "RESPONSE": 1})
    nm = w.grid[(w.grid >= VALID[0]) & (w.grid <= VALID[1])]
    multiplier = 1 / np.polyval(w.fitted["response"], scaled(nm))
    multiplier /= np.interp(550, nm, multiplier)
    return nm, multiplier, np.polyfit(scaled(nm), multiplier, MULTIPLIER_DEGREE)


def calibrated_spectrum(file, response=True, local=False, cal=None):
    """Apply the calibration to an interferogram file. Returns (nm, spectrum) on w.grid,
    NaN outside VALID when the response is applied.
    local=True: also correct the speed inside the fringe region with the scan's own 457 nm
    line (only for white LED scans) - otherwise only the constant for its direction is used."""
    negative, positive, coeffs = cal or load_calibration()
    data = np.loadtxt(file, skiprows=2)                 # header + stale first row
    going_up = data[-1, 5] > data[0, 5]
    order = np.argsort(data[:, 5])
    y = data[order, 1] - data[order, 1].mean()
    if local:
        c = w.local_calibration(file)
        x = w.make_axis(c, global_axis=True, hilbert=False)[0]
    else:                                               # step 1: x scaling for this direction
        x = data[order, 5] * (positive if going_up else negative)
    s = w.fft_on_grid(x, y) / w.grid ** 2               # step 2: FFT, per wavelength
    if response:                                        # step 3: undo detector bias
        inside = (w.grid >= VALID[0]) & (w.grid <= VALID[1])
        s = np.where(inside, s * np.polyval(coeffs, scaled(w.grid)), np.nan)
    return w.grid, s


def rms_vs_reference(s):
    ok = w.COMPARE & np.isfinite(s) & (w.grid >= VALID[0])
    s = s * np.sum(s[ok] * w.ref_grid[ok]) / np.sum(s[ok] ** 2)   # least-squares scale
    return s, np.sqrt(np.mean((s[ok] - w.ref_grid[ok]) ** 2))


if __name__ == "__main__":
    # ---- 1. x scaling, one constant per direction ------------------------------------------
    # each scan's local calibration gives a slope (true path / M_POS path); the constant is
    # the mean, its error the standard error between the 4 scans of that direction
    w.cals = [w.local_calibration(name) for name in w.files]
    constants = []
    for label, cals in [("negative", w.cals), ("positive", map(w.local_calibration, POSITIVE_FILES))]:
        slopes = np.array([slope(c) for c in cals])
        value = w.path_per_microstep * slopes.mean()
        error = w.path_per_microstep * slopes.std(ddof=1) / np.sqrt(len(slopes))
        constants.append((value, error))
        print("%s: slopes %s -> %.4e +- %.1e m per microstep"
              % (label, np.round(slopes, 4), value, error))

    # ---- 2. response (from all 4 negative scans) -------------------------------------------
    all_cals = w.cals
    s_before, *_ = w.run(OPTIONS)
    nm, multiplier, coeffs = make_multiplier()
    worst = np.max(np.abs(np.polyval(coeffs, scaled(nm)) / multiplier - 1))
    print("Multiplier M(lam): %.2f at %d nm -> %.2f at %d nm, polynomial within %.2f %% of 1/R"
          % (multiplier[0], VALID[0], multiplier[-1], VALID[1], worst * 100))

    with open(OUT, "w") as f:
        f.write("# White LED calibration (white_led_make_calibration.py)\n"
                "# line 1: path difference per microstep (m), NEGATIVE scans, and standard error\n"
                "# line 2: the same for POSITIVE scans\n"
                "# line 3: polynomial M(lam), highest power first, in x = (lam_nm - 550) / 100\n"
                "# Use: x = M_POS * line 1 or 2 -> |FFT| -> divide by lam^2 -> multiply by M(lam)\n"
                "# M is valid only for %d-%d nm and normalised to M(550 nm) = 1\n" % VALID)
        for value, error in constants:
            f.write("%.6e %.1e\n" % (value, error))
        f.write(" ".join("%.8e" % c for c in coeffs) + "\n")
    print("Saved", OUT)

    # ---- 3. leave-one-out test of M ---------------------------------------------------------
    # fit M from 3 negative scans, apply it to the 4th, which M has never seen. (The positive
    # scans are not used here: even locally calibrated their spectrum has a different SHAPE -
    # a 420 nm bump, filled 490 nm dip - which is a scan problem, not the detector response.)
    print("\nLeave-one-out, rms vs spectrometer over %d-700 nm (x locally calibrated):" % VALID[0])
    print("%-24s %12s %12s %16s" % ("left out", "original", "without M", "with M (other 3)"))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for i, name in enumerate(w.files):
        w.cals = [c for j, c in enumerate(all_cals) if j != i]
        coeffs_i = make_multiplier()[2]
        cal = (constants[0][0], constants[1][0], coeffs_i)
        file = "data/lab 8/%s.txt" % name
        old = calibrated_spectrum(file, False, cal=(w.path_per_microstep,) * 2 + (coeffs,))[1]
        old = old * w.grid ** 2                         # the original analysis: no 1/lam^2
        bare = calibrated_spectrum(file, False, local=True, cal=cal)[1]
        full = calibrated_spectrum(file, True, local=True, cal=cal)[1]
        (old, r0), (bare, r1), (full, r2) = map(rms_vs_reference, (old, bare, full))
        print("%-24s %12.4f %12.4f %16.4f" % (name, r0, r1, r2))
        ax[1].plot(w.grid, full, color="C%d" % i, lw=1, label="%s (rms %.3f)" % (name, r2))
        ax[1].plot(w.grid, bare, color="C%d" % i, lw=0.6, ls=":")
        ax[0].plot(nm, np.polyval(coeffs_i, scaled(nm)), color="C%d" % i, lw=0.8, ls="--")
    w.cals = all_cals

    # left: M, the measured ratio it was fitted to, and the 4 leave-one-out versions (dashed)
    ratio = w.ref_grid / np.where(w.COMPARE, s_before, np.nan)
    ratio /= np.interp(550, w.grid, ratio)
    ax[0].plot(w.grid, ratio, color="0.6", lw=1, label="reference / measured (negative scans)")
    ax[0].plot(nm, np.polyval(coeffs, scaled(nm)), "C3", lw=2,
               label="M(λ), degree %d polynomial (dashed: leave-one-out)" % MULTIPLIER_DEGREE)
    ax[0].axhline(1, color="k", lw=0.5)
    ax[0].set(xlim=(380, 720), ylim=(0, 2), xlabel="Wavelength (nm)",
              ylabel="Multiplier M(λ)", title="Response correction (multiply the spectrum)")
    ax[0].legend(fontsize=8)
    ax[1].plot(w.ref_nm, w.ref_I, "k", lw=2, label="grating spectrometer")
    ax[1].set(xlim=(350, 800), ylim=(-0.05, 1.3), xlabel="Wavelength (nm)",
              ylabel="Intensity (scaled to spectrometer)",
              title="Each scan with M fitted from the OTHER three\n"
                    "solid: x M(λ), dotted: without M")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    plt.show()
