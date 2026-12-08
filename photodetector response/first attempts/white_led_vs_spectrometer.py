"""
White LED spectra from the lab 8 negative scans (single FFT, as in simple_fft.py)
compared with the grating spectrometer reference. All spectra normalised to peak 1.

Usage (from the repository folder):
    .venv/Scripts/python.exe claude/led/report/white_led_vs_spectrometer.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

files = ["white led 5k negative", "white led negative 10k",
         "white led negative 20k", "white led negative 50k"]
reference_file = "data/lab 7/white led/grating white led spectra.csv"
path_per_microstep = 3.80e-11         # metres of PATH difference (532 nm laser)


def fft_spectrum(file):
    data = np.loadtxt(file, skiprows=2)
    x = data[:, 5] * path_per_microstep
    order = np.argsort(x)
    x, y = x[order], data[order, 1]
    y = y - y.mean()
    dx = np.median(np.diff(x))
    y_even = np.interp(np.arange(x[0], x[-1], dx), x, y)
    spectrum = np.abs(np.fft.rfft(y_even))[1:]
    wavelength = 1 / np.fft.rfftfreq(len(y_even), dx)[1:]
    return wavelength * 1e9, spectrum


# Thorlabs CSV: 53 metadata lines, then wavelength(nm),intensity, then [EndOfFile]
ref = pd.read_csv(reference_file, skiprows=53, skipfooter=1, engine="python",
                  header=None, names=["nm", "I"])
ref = ref[(ref.nm > 350) & (ref.nm < 800)]

grid = np.linspace(350, 800, 1000)   # common grid, so the spectra can be averaged
on_grid = []

plt.figure(figsize=(9, 5))
plt.plot(ref.nm, ref.I / ref.I.max(), "k", lw=2, label="Grating spectrometer")
for name in files:
    nm, s = fft_spectrum("data/lab 8/%s.txt" % name)
    band = (nm > 350) & (nm < 800)
    plt.plot(nm[band], s[band] / s[band].max(), lw=1, label=name)
    s_grid = np.interp(grid, nm[::-1], s[::-1])   # np.interp needs increasing x
    on_grid.append(s_grid / s_grid.max())

plt.title("White LED: FFT spectra vs spectrometer")

# Average of the normalised spectra, with the spread between files shaded
mean, std = np.mean(on_grid, axis=0), np.std(on_grid, axis=0)
plt.figure(figsize=(9, 5))
plt.plot(ref.nm, ref.I / ref.I.max(), "k", lw=2, label="Grating spectrometer")
plt.plot(grid, mean, "C3", label="FFT average of %d scans" % len(files))
plt.fill_between(grid, mean - std, mean + std, color="C3", alpha=0.3, label="±1 std between scans")
plt.title("White LED: averaged FFT spectrum vs spectrometer")
print("Peaks: average %.1f nm, spectrometer %.1f nm"
      % (grid[np.argmax(mean)], ref.nm.iloc[np.argmax(ref.I)]))

def fit_path_per_microstep(grid, mean, ref):
    """Find the path_per_microstep that best matches the averaged spectrum to the reference.

    Wavelength = 1 / (FFT frequency) and the FFT frequency scales as 1 / path_per_microstep,
    so changing path_per_microstep just stretches the wavelength axis by s = new / old.
    Fit s by least squares, then plot the stretched spectrum against the reference.
    """
    r = ref[(ref.nm > 380) & (ref.nm < 720)]          # region where both spectra are valid
    r_norm = r.I / ref.I.max()
    error = lambda s: np.sum((np.interp(r.nm, grid * s, mean) - r_norm) ** 2)
    s = minimize_scalar(error, bounds=(0.9, 1.1), method="bounded").x
    fitted = path_per_microstep * s
    print("Fitted path_per_microstep = %.4e m (was %.4e m, scale %.4f)"
          % (fitted, path_per_microstep, s))

    plt.figure(figsize=(9, 5))
    plt.plot(ref.nm, ref.I / ref.I.max(), "k", lw=2, label="Grating spectrometer")
    plt.plot(grid * s, mean, "C2", label="FFT average, fitted %.3e m/microstep" % fitted)
    plt.plot(grid, mean, "C3", lw=0.8, ls="--", label="FFT average, %.3e m/microstep" % path_per_microstep)
    plt.title("White LED: fitted calibration vs spectrometer")
    return fitted, s


fitted, s = fit_path_per_microstep(grid, mean, ref)

for n in plt.get_fignums():
    plt.figure(n)
    plt.xlim(350, 800)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Normalised intensity")
    plt.legend()
    plt.tight_layout()


ref_nm, ref_I = ref.nm.to_numpy(), (ref.I / ref.I.max()).to_numpy()




class SpectralResponse:
    """Spectral response R(lambda), defined by  measured = R(lambda) * reference,
    i.e. R = measured / reference, fitted with an nth order polynomial.

    R is only computed where the reference is at least `min_ref` of its peak: where the
    reference is close to zero, measured / reference is dominated by noise.
    """

    def __init__(self, ref_nm, ref_I, nm, measured, lo=380, hi=720, min_ref=0.05):
        measured_on_ref = np.interp(ref_nm, nm, measured)   # put both on the reference grid
        use = (ref_nm > lo) & (ref_nm < hi) & (ref_I > min_ref)
        self.ref_nm, self.ref_I, self.nm, self.measured = ref_nm, ref_I, nm, measured
        self.x = ref_nm[use]
        self.R = measured_on_ref[use] / ref_I[use]
        self.coeffs = None

    @staticmethod
    def _scaled(nm):
        """Centre and scale wavelength before fitting: raw nm^n is huge for large n,
        which makes np.polyfit badly conditioned."""
        return (nm - 550) / 100

    def fit(self, degree=3):
        self.degree = degree
        self.coeffs = np.polyfit(self._scaled(self.x), self.R, degree)
        rms = np.sqrt(np.mean((self.evaluate(self.x) - self.R) ** 2))
        print("Spectral response: degree %d polynomial, rms residual %.4f" % (degree, rms))
        print("  coefficients (highest power first, x = (nm - 550)/100):",
              np.array2string(self.coeffs, precision=4))
        return self.coeffs

    def evaluate(self, nm):
        return np.polyval(self.coeffs, self._scaled(nm))

    def plot(self):
        fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        ax[0].plot(self.x, self.R, "C0", lw=0.8, label="R = measured / reference")
        ax[0].plot(self.x, self.evaluate(self.x), "C3", lw=2, label="degree %d polynomial fit" % self.degree)
        ax[0].set_ylabel("Spectral response R($\\lambda$)")
        ax[0].set_title("Spectral response: measured = R($\\lambda$) x reference")

        # check: reference x fitted R should reproduce the measured spectrum
        ax[1].plot(self.nm, self.measured, "C2", label="FFT average (measured)")
        ax[1].plot(self.x, self.evaluate(self.x) * np.interp(self.x, self.ref_nm, self.ref_I), "k--",
                   label="reference x fitted R")
        ax[1].set_ylabel("Normalised intensity")
        ax[1].set_xlabel("Wavelength (nm)")
        ax[1].set_xlim(350, 800)
        for a in ax:
            a.legend()
        fig.tight_layout()


response = SpectralResponse(ref_nm, ref_I, grid * s, mean)
response.fit(degree=13)
response.plot()


def compare_with_datasheet(response, coeff_file="claude/led/report/poly_coefficients.txt",
                           points_file="claude/led/report/quantify response from png/extracted_points.csv",
                           band=(440, 660)):
    """Compare the fitted response R(lambda) with the detector's datasheet response.

    The datasheet curve S_rel(lambda) [%] was digitised from the datasheet PNG and fitted
    with a 13th order polynomial in raw wavelength (nm) (see
    'quantify response from png/extract_and_fit.py'); np.polyval evaluates it.
    The polynomial is only valid over the digitised range, 400-1100 nm.

    R is only known up to a constant (both spectra were peak-normalised), so R is scaled
    onto the datasheet's % axis by the least-squares factor k, fitted only inside `band`
    where R is well determined (at the edges the reference is weak and R blows up).
    """
    coeffs = np.loadtxt(coeff_file, comments="#")
    datasheet = lambda nm: np.polyval(coeffs, nm)       # S_rel in %
    nm_ds = np.linspace(400, 1100, 1000)

    x = response.x
    R = response.evaluate(x)
    S = datasheet(x)
    use = (x > band[0]) & (x < band[1])
    k = np.sum(R[use] * S[use]) / np.sum(R[use] ** 2)   # least-squares: k R ~ S
    print("Datasheet comparison: R scaled by k = %.3f (fitted %d-%d nm), "
          "rms(k R - S) in band = %.2f %%"
          % (k, band[0], band[1], np.sqrt(np.mean((k * R[use] - S[use]) ** 2))))

    fig, ax = plt.subplots(2, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [3, 2]})
    try:
        pts = np.loadtxt(points_file, delimiter=",", skiprows=1)
        ax[0].plot(pts[:, 0], pts[:, 1], "o", ms=2, color="grey", alpha=0.5,
                   label="datasheet, digitised points")
    except OSError:
        pass
    ax[0].plot(nm_ds, datasheet(nm_ds), "k", lw=2, label="datasheet, 13th order polynomial")
    ax[0].plot(x, k * response.R, "C0", lw=0.8, alpha=0.6, label="R = measured / reference (x k)")
    ax[0].plot(x, k * R, "C3", lw=2, label="degree %d fit of R (x %.1f)" % (response.degree, k))
    ax[0].axvspan(*band, color="C1", alpha=0.1, label="band used to scale R")
    ax[0].set_xlim(350, 1100)
    ax[0].set_ylim(0, 110)
    ax[0].set_xlabel("Wavelength (nm)")
    ax[0].set_ylabel("Relative response S$_{rel}$ (%)")
    ax[0].set_title("Fitted spectral response vs detector datasheet")
    ax[0].legend(loc="upper left")

    # ratio: what is left of R after dividing out the detector's own response
    ax[1].axhline(1, color="grey", lw=0.8)
    ax[1].plot(x, k * R / S, "C3")
    ax[1].axvspan(*band, color="C1", alpha=0.1)
    ax[1].set_xlim(x.min(), x.max())
    ax[1].set_ylim(0, 3)
    ax[1].set_xlabel("Wavelength (nm)")
    ax[1].set_ylabel("k R / datasheet")
    fig.tight_layout()
    return k


compare_with_datasheet(response)
plt.show()
