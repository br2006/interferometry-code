"""
phone_screen_calibrated.py - apply the white LED calibration (photodetector response/
white_led_make_calibration.py) to the iPhone 13 white screen scan, and compare it with the
grating spectrometer.

Calibration used (from white_led_calibration.txt):
  x = M_POS * path per microstep for NEGATIVE scans -> |FFT| -> / lam^2 -> * M(lam)
No local calibration: the phone has no line of known wavelength to act as a ruler.

Usage (from the repository folder):
    python "phone screen/phone_screen_calibrated.py"
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "photodetector response"))
from white_led_make_calibration import calibrated_spectrum, VALID

scan = "data/lab 8/20k negative run.txt"
reference_file = "data/lab 7/iphone 13 white.csv"

# Spectrometer reference (Thorlabs CSV: 53 metadata lines, data, then [EndOfFile])
ref = pd.read_csv(reference_file, skiprows=53, skipfooter=1, engine="python",
                  header=None, names=["nm", "I"])
ref = ref[(ref.nm > 350) & (ref.nm < 800)]
ref_nm, ref_I = ref.nm.to_numpy(), (ref.I / ref.I.max()).to_numpy()

# Before: the original analysis (3.80e-11 m/microstep, per wavenumber, no response).
# After: the full calibration.
nm, before = calibrated_spectrum(scan, response=False, cal=(3.80e-11, 3.80e-11, None))
before = before * nm ** 2                    # undo the 1/lam^2, i.e. the original analysis
nm, after = calibrated_spectrum(scan)


def scale_and_rms(s):
    """Least-squares scale onto the reference over the calibrated range (VALID), so neither
    curve is set by one noisy peak point; rms of the difference measures the agreement."""
    r = np.interp(nm, ref_nm, ref_I)
    ok = (nm >= VALID[0]) & (nm <= VALID[1]) & np.isfinite(s)
    s = s * np.sum(s[ok] * r[ok]) / np.sum(s[ok] ** 2)
    return s, np.sqrt(np.mean((s[ok] - r[ok]) ** 2))


def peaks(x, y):
    """Highest point in the blue, green and red bands of the screen (nm)."""
    return [x[m][np.nanargmax(y[m])] for m in ((x > 430) & (x < 490),
                                                (x > 500) & (x < 580),
                                                (x > 580) & (x < 700))]


before, rms_before = scale_and_rms(before)
after, rms_after = scale_and_rms(after)
print("rms vs spectrometer over %d-%d nm: before %.4f, after %.4f" % (*VALID, rms_before, rms_after))
for label, (x, y) in [("spectrometer", (ref_nm, ref_I)), ("before", (nm, before)),
                      ("after", (nm, after))]:
    print("%-13s peaks: blue %.1f, green %.1f, red %.1f nm" % (label, *peaks(x, y)))

plt.figure(figsize=(9, 5))
plt.plot(ref_nm, ref_I, "k", lw=2, label="grating spectrometer")
plt.plot(nm, before, "C0", lw=0.8, ls="--", label="FFT, original (rms %.3f)" % rms_before)
plt.plot(nm, after, "C3", lw=1.2, label="FFT, calibrated (rms %.3f)" % rms_after)
plt.axvspan(*VALID, color="C2", alpha=0.07, label="calibrated range")
plt.xlim(350, 800)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Intensity (scaled to spectrometer)")
plt.title("iPhone 13 white screen: %s" % os.path.basename(scan))
plt.legend()
plt.tight_layout()
plt.show()
