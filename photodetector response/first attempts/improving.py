"""
improving.py - fit the interferogram with a sum of sinusoids, using the FFT
peaks (from simple_fft.py) as the starting guesses.

The idea
--------
The FFT gives a rough spectrum. Its highest peaks tell us roughly which
wavelengths are in the light. We then fit the interferogram directly with one
"wave packet" per peak and let scipy.optimize.curve_fit refine the numbers.

Each wave packet is a sinusoid multiplied by a Gaussian envelope:

    packet(x) = A * exp(-(x - x0)^2 / (2 s^2)) * cos(2 pi k (x - x0) + phi)

    A    amplitude
    k    wavenumber = 1 / wavelength      <- the frequency we care about
    phi  phase
    s    width of the envelope (a narrower spectral line gives a wider envelope)
    x0   centre of the fringes (shared by all packets)

This is the same as a Gaussian-shaped spectral line, like add_gaussian in
Simulation.py.

Usage (from the repository folder):
    python claude/led/improving.py "data/lab 4/blue led/3m to 0 10k.txt" [number_of_peaks]
"""

import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths


# =============================================================================
# Settings
# =============================================================================

DEFAULT_FILE = "data/lab 4/blue led/3m to 0 10k.txt"
DEFAULT_NUMBER_OF_PEAKS = 2

# Only look for peaks between these wavelengths (metres)
SHORTEST_WAVELENGTH = 350e-9
LONGEST_WAVELENGTH = 800e-9

# Calibration measured with the 532 nm laser (path difference per microstep)
PATH_PER_MICROSTEP = 3.80e-11  # metres

# Peaks must be at least this far apart in wavenumber (1/m) to count separately
MINIMUM_PEAK_SEPARATION = 0.02e6

# Converts a Gaussian's FWHM into its standard deviation
FWHM_TO_SIGMA = 1 / 2.355


# =============================================================================
# Step 1: read the data and put it on an even grid (same as simple_fft.py)
# =============================================================================

def load_interferogram(file):
    """Return path difference x (m) and signal y, sorted and with the offset removed."""
    data = np.loadtxt(file, skiprows=2)  # skip the header and the stale first row
    position = data[:-4000, 5]                # motor position (microsteps)
    signal = data[:-4000, 1]                  # ADC2 - the detector with the fringes

    x = position * PATH_PER_MICROSTEP

    # sort by position so the scan direction does not matter
    order = np.argsort(x)
    x = x[order]
    y = signal[order]

    y = y - y.mean()
    return x, y


def resample_evenly(x, y):
    """The FFT needs evenly spaced points, so interpolate onto a regular grid."""
    step = np.median(np.diff(x))
    x_even = np.arange(x[0], x[-1], step)
    y_even = np.interp(x_even, x, y)
    return x_even, y_even, step


# =============================================================================
# Step 2: the FFT (same as simple_fft.py)
# =============================================================================

def fourier_transform(y_even, step):
    """
    Return the wavenumbers, the complex FFT values and their magnitude.
    The zero-frequency point is dropped.
    """
    fft_values = np.fft.rfft(y_even)[1:]
    wavenumber = np.fft.rfftfreq(len(y_even), step)[1:]  # cycles per metre
    magnitude = np.abs(fft_values)
    return wavenumber, fft_values, magnitude


# =============================================================================
# Step 3: find the highest peaks in the spectrum
# =============================================================================

def find_highest_peaks(wavenumber, magnitude, number_of_peaks):
    """
    Return the indices of the highest peaks inside the wavelength window,
    and the width (FWHM, in units of wavenumber) of each one.
    """
    wavelength = 1 / wavenumber
    inside_window = (wavelength > SHORTEST_WAVELENGTH) & (wavelength < LONGEST_WAVELENGTH)

    # set everything outside the window to zero so no peaks are found there
    spectrum_in_window = np.where(inside_window, magnitude, 0)

    wavenumber_step = wavenumber[1] - wavenumber[0]
    minimum_separation_in_points = max(1, int(MINIMUM_PEAK_SEPARATION / wavenumber_step))

    all_peaks, _ = find_peaks(spectrum_in_window, distance=minimum_separation_in_points)
    if len(all_peaks) == 0:
        sys.exit("No peaks found between %.0f and %.0f nm"
                 % (SHORTEST_WAVELENGTH * 1e9, LONGEST_WAVELENGTH * 1e9))

    # keep only the tallest ones, then put them back in order of wavenumber
    tallest_first = all_peaks[np.argsort(spectrum_in_window[all_peaks])[::-1]]
    chosen_peaks = np.sort(tallest_first[:number_of_peaks])

    # how wide is each peak? (peak_widths measures in points, so convert)
    widths_in_points = peak_widths(spectrum_in_window, chosen_peaks, rel_height=0.5)[0]
    widths_in_points = np.maximum(widths_in_points, 1)  # at least one point wide
    peak_fwhm = widths_in_points * wavenumber_step

    return chosen_peaks, peak_fwhm


# =============================================================================
# Step 4: the model we fit to the interferogram
# =============================================================================

def wave_packet(x, x0, amplitude, wavenumber, phase, envelope_width):
    """One sinusoid multiplied by a Gaussian envelope."""
    envelope = np.exp(-(x - x0) ** 2 / (2 * envelope_width ** 2))
    oscillation = np.cos(2 * np.pi * wavenumber * (x - x0) + phase)
    return amplitude * envelope * oscillation


def sum_of_wave_packets(x, x0, *packet_parameters):
    """
    Add up several wave packets.

    packet_parameters is a flat list:
        [amplitude_1, wavenumber_1, phase_1, width_1,
         amplitude_2, wavenumber_2, phase_2, width_2, ...]
    (curve_fit needs all parameters in one flat list.)
    """
    total = np.zeros_like(x)
    for amplitude, wavenumber, phase, width in np.reshape(packet_parameters, (-1, 4)):
        total += wave_packet(x, x0, amplitude, wavenumber, phase, width)
    return total


# =============================================================================
# Step 5: turn the FFT peaks into starting guesses for the fit
# =============================================================================

def find_fringe_centre(x_even, y_even):
    """The fringes are strongest where the smoothed |signal| is largest."""
    smoothing_window = np.ones(51) / 51
    smoothed = np.convolve(np.abs(y_even), smoothing_window, mode="same")
    return x_even[np.argmax(smoothed)]


def make_initial_guesses(peaks, peak_fwhm, wavenumber, fft_values, magnitude,
                         x_even, y_even, step):
    """
    Build the starting guesses and the allowed ranges (bounds) for curve_fit.
    Returns three flat lists: guesses, lower bounds, upper bounds.
    """
    x0 = find_fringe_centre(x_even, y_even)
    scan_length = x_even[-1] - x_even[0]

    # x0 is the first parameter
    guesses = [x0]
    lower_bounds = [x_even[0]]
    upper_bounds = [x_even[-1]]

    for peak, fwhm in zip(peaks, peak_fwhm):
        # --- wavenumber: where the peak is
        k = wavenumber[peak]

        # --- envelope width: a spectral line of width sigma_k gives an
        #     envelope of width 1 / (2 pi sigma_k) in path difference
        sigma_k = fwhm * FWHM_TO_SIGMA
        envelope_width = 1 / (2 * np.pi * sigma_k)

        # --- amplitude: for a Gaussian packet the FFT peak height is about
        #     A * width * sqrt(2 pi) / (2 * step), so rearrange for A.
        #     It can't be more than twice the biggest signal.
        amplitude = 2 * magnitude[peak] * step / (envelope_width * np.sqrt(2 * np.pi))
        amplitude = min(amplitude, 2 * np.abs(y_even).max())

        # --- phase: the FFT phase is measured from the start of the scan,
        #     but the model measures phase from x0, so shift it.
        phase = np.angle(fft_values[peak]) + 2 * np.pi * k * (x0 - x_even[0])
        phase = np.angle(np.exp(1j * phase))  # wrap into -pi..pi

        guesses += [amplitude, k, phase, envelope_width]

        # allowed ranges: amplitude positive, wavenumber near the peak,
        # phase anything, width between two points and the whole scan
        lower_bounds += [0, k - 5 * sigma_k, -np.inf, 2 * step]
        upper_bounds += [np.inf, k + 5 * sigma_k, np.inf, scan_length]

    return guesses, lower_bounds, upper_bounds


# =============================================================================
# Step 6: do the fit
# =============================================================================

def fit_interferogram(x, y, guesses, lower_bounds, upper_bounds):
    """
    Run curve_fit on the raw (measured) data. Unlike the FFT, a least-squares
    fit does not need evenly spaced points. If it fails, return the guesses
    with unknown errors.
    """
    try:
        best_values, covariance = curve_fit(
            sum_of_wave_packets, x, y,
            p0=guesses, bounds=(lower_bounds, upper_bounds), maxfev=20000)
        errors = np.sqrt(np.diag(covariance))
    except RuntimeError as problem:
        print("Fit failed (%s) - showing the initial guess instead" % problem)
        best_values = np.array(guesses)
        errors = np.full(len(guesses), np.nan)
    return best_values, errors


def r_squared(data, model):
    """Fraction of the signal explained by the model (1 = perfect)."""
    residuals = data - model
    return 1 - np.sum(residuals ** 2) / np.sum(data ** 2)


# =============================================================================
# Step 7: print and plot the results
# =============================================================================

def print_initial_guesses(guesses):
    print("Initial guesses from FFT peaks:")
    packets = np.reshape(guesses[1:], (-1, 4))
    for number, (amplitude, k, phase, width) in enumerate(packets, start=1):
        print("  peak %d: %.2f nm  (envelope width %.1f um)"
              % (number, 1e9 / k, width * 1e6))


def print_fit_results(best_values, errors, fit_quality):
    print("\nFitted wave packets (fringe centre x0 = %.3f um):" % (best_values[0] * 1e6))

    packets = np.reshape(best_values[1:], (-1, 4))
    packet_errors = np.reshape(errors[1:], (-1, 4))

    for number, (values, errs) in enumerate(zip(packets, packet_errors), start=1):
        amplitude, k, phase, width = values
        k_error = errs[1]

        wavelength = 1 / k
        wavelength_error = k_error / k ** 2  # error propagation for 1/k

        # spectral line width (FWHM) in wavelength, from the envelope width
        line_fwhm = (1 / FWHM_TO_SIGMA) / (2 * np.pi * width) * wavelength ** 2

        print("  %d: wavelength = %.2f +/- %.1e nm" % (number, wavelength * 1e9,
                                                       wavelength_error * 1e9))
        print("     amplitude = %.3g, envelope width = %.1f um, line FWHM ~ %.1f nm"
              % (amplitude, width * 1e6, line_fwhm * 1e9))

    print("R^2 of fit: %.4f" % fit_quality)


def plot_results(file, x, y, x_even, wavenumber, magnitude, peaks,
                 y_guess, y_fit, best_values, fit_quality):
    wavelength_nm = 1e9 / wavenumber
    fitted_packets = np.reshape(best_values[1:], (-1, 4))

    # FFT of the fitted model, to compare with the data's FFT. The FFT needs
    # evenly spaced points, so evaluate the model on the even grid for this.
    y_fit_even = sum_of_wave_packets(x_even, *best_values)
    fit_spectrum = np.abs(np.fft.rfft(y_fit_even))[1:]

    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 10))

    # --- Panel 1: the original interferogram
    top.plot(x * 1e6, y, lw=0.5, color="C0")
    top.set_xlabel("Path difference (µm)")
    top.set_ylabel("Signal (offset removed)")
    top.set_title("Original interferogram: %s" % file)

    # --- Panel 2: the FFT spectrum, the chosen peaks and the fitted wavelengths
    middle.plot(wavelength_nm, magnitude, color="C0", label="FFT of data")
    middle.plot(wavelength_nm, fit_spectrum, color="C3", lw=1, alpha=0.8,
                label="FFT of fitted model")
    middle.plot(wavelength_nm[peaks], magnitude[peaks], "kx", ms=8,
                label="peaks used as initial guesses")
    for amplitude, k, phase, width in fitted_packets:
        middle.axvline(1e9 / k, color="C3", ls="--", lw=0.8)
    middle.set_xlim(SHORTEST_WAVELENGTH * 1e9, LONGEST_WAVELENGTH * 1e9)
    middle.set_xlabel("Wavelength (nm)")
    middle.set_ylabel("Amplitude (a.u.)")
    middle.set_title("Spectrum (FFT) - dashed lines: fitted wavelengths")
    middle.legend()

    # --- Panel 3: the fitted curve on top of the data, zoomed on the fringes
    bottom.plot(x * 1e6, y, lw=0.5, color="C0", label="data")
    bottom.plot(x * 1e6, y_guess, lw=0.6, color="0.6", ls=":", label="initial guess")
    bottom.plot(x * 1e6, y_fit, lw=0.8, color="C3",
                label="fit (R² = %.3f)" % fit_quality)

    fringe_centre = best_values[0]
    widest_envelope = fitted_packets[:, 3].max()
    bottom.set_xlim((fringe_centre - 4 * widest_envelope) * 1e6,
                    (fringe_centre + 4 * widest_envelope) * 1e6)
    bottom.set_xlabel("Path difference (µm)")
    bottom.set_ylabel("Signal")
    bottom.set_title("Fitted sum of wave packets")
    bottom.legend(loc="upper right")

    fig.tight_layout()
    plt.show()


# =============================================================================
# Run everything
# =============================================================================

def main():
    file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
    number_of_peaks = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_NUMBER_OF_PEAKS

    # Steps 1-2: data and FFT
    x, y = load_interferogram(file)
    x_even, y_even, step = resample_evenly(x, y)
    wavenumber, fft_values, magnitude = fourier_transform(y_even, step)

    # Steps 3-5: peaks -> starting guesses
    peaks, peak_fwhm = find_highest_peaks(wavenumber, magnitude, number_of_peaks)
    guesses, lower_bounds, upper_bounds = make_initial_guesses(
        peaks, peak_fwhm, wavenumber, fft_values, magnitude, x_even, y_even, step)
    print_initial_guesses(guesses)

    # Step 6: fit to the raw measured points (not the resampled ones)
    best_values, errors = fit_interferogram(x, y, guesses, lower_bounds, upper_bounds)
    y_guess = sum_of_wave_packets(x, *guesses)
    y_fit = sum_of_wave_packets(x, *best_values)
    fit_quality = r_squared(y, y_fit)

    # Step 7: results
    print_fit_results(best_values, errors, fit_quality)
    plot_results(file, x, y, x_even, wavenumber, magnitude, peaks,
                 y_guess, y_fit, best_values, fit_quality)


if __name__ == "__main__":
    main()


# =============================================================================
# APPENDIX: analysis choices and their justification
# =============================================================================
#
# Numbers quoted below are for "data/lab 4/blue led/3m to 0 10k.txt":
# N = 16503 samples, scan length L = 114.0 um, median sample spacing 6.916 nm.
#
# A1. Data selection
#     - Column 1 (ADC2) is the detector that records the fringes; column 5
#       (M_POS) is the motor position in microsteps.
#     - The first data row is skipped (skiprows=2: header + one row) because the
#       first reading is stale (it is logged before the scan starts).
#
# A2. Position calibration
#     - x = M_POS * 3.80e-11 m. The constant was measured with the 532 nm laser
#       and is the OPTICAL PATH difference per microstep (the mirror moves half
#       this distance). All wavelengths scale directly with this constant, so its
#       relative uncertainty is also the minimum relative uncertainty of every
#       wavelength quoted (a 1 % calibration error gives ~5 nm at 500 nm).
#
# A3. Sorting
#     - The data are sorted by x so that scans in either direction are handled
#       identically and np.interp (which requires increasing x) is valid.
#
# A4. Offset removal
#     - The mean is subtracted. Otherwise the DC level produces a very large
#       zero-frequency FFT component whose leakage would sit under the real
#       spectrum. The zero-frequency bin is also discarded explicitly.
#     - The model therefore has no constant term, and R^2 is computed relative to
#       zero (the mean of the offset-removed data).
#
# A5. Resampling for the FFT (resample_evenly)
#     - The discrete Fourier transform assumes equal spacing, but samples are
#       taken at equal TIME intervals while the motor speed varies slightly.
#     - New spacing = median of the gaps (robust to stalls/jumps); new values by
#       linear interpolation.
#     - Justification: with ~70 samples per 480 nm fringe, linear interpolation
#       of a sinusoid is accurate to well below 0.1 %. In this file 95 % of gaps
#       are within 0.6 % of the median, so the resampling is a small correction.
#     - Nyquist limit: shortest detectable wavelength = 2 * 6.916 nm = 13.8 nm,
#       far below the 350-800 nm range of interest, so there is no aliasing.
#
# A6. Fourier transform
#     - np.fft.rfft is used because the signal is real (the negative-frequency
#       half is redundant). The magnitude |FFT| is plotted, which is insensitive
#       to the arbitrary position of the zero path difference within the scan.
#     - Wavenumber axis from rfftfreq(N, dx) is in cycles per metre = 1/lambda.
#     - Resolution: delta_k = 1/L = 8.8e3 m^-1, i.e. delta_lambda = lambda^2 / L
#       ~ 2.0 nm at 480 nm. Spectral features narrower than this cannot be
#       resolved by the FFT. The fit is not limited in this way, because it uses
#       a model, but its results are only as good as that model (see A9).
#     - No window (apodisation) is applied. The fringes have already decayed to
#       ~0 well before the ends of the scan, so the data are effectively
#       self-apodised and a window would only broaden the peaks.
#     - No zero-padding is used. It would draw a smoother curve but does not add
#       resolution; the fit, not the FFT grid, sets the final wavelengths.
#
# A7. Peak selection (initial guesses)
#     - Peaks are searched only in 350-800 nm, the range where the LEDs and the
#       detector are relevant, so noise and DC leakage outside are ignored.
#     - Peaks must be >= 0.02 um^-1 apart (~4 nm at 480 nm, i.e. about two
#       resolution elements) so a single broad feature is not counted twice.
#     - The N tallest peaks are kept (N = 3 by default). N is a modelling choice:
#       too few components cannot describe the spectrum; too many become
#       degenerate (strongly correlated parameters, unstable fit).
#
# A8. Model (wave_packet)
#     - Each component is a cosine multiplied by a Gaussian envelope. This is
#       the exact interferogram of a Gaussian-shaped spectral line: product in
#       path difference <-> convolution (broadening) in wavenumber.
#     - A pure sinusoid would mean an infinitely narrow line and fringes of
#       constant height, which is contradicted by the data (fringes vanish
#       within ~ +/-15 um of zero path difference).
#     - All components share one centre x0 (zero path difference is the same
#       for all wavelengths in a non-dispersive interferometer). Each has its
#       own amplitude A, wavenumber k, phase phi and envelope width s.
#     - Relation between envelope and line width:
#         s = 1 / (2 pi sigma_k),  line FWHM (wavelength) = 2.355 sigma_k lambda^2
#
# A9. Initial guesses and bounds
#     - k: position of the FFT peak (accurate to ~1 FFT bin, which is close
#       enough for the fit to converge to the correct fringe).
#     - s: from the measured FWHM of the FFT peak, using the relation in A8.
#     - A: from the FFT peak height, using the FFT of a Gaussian packet
#       (peak ~ A s sqrt(2 pi) / (2 dx)), capped at twice the largest signal.
#     - phi: phase of the FFT at the peak, moved from the start of the scan to
#       x0 by adding 2 pi k (x0 - x_start).
#     - x0: maximum of the smoothed |signal| (51-point moving average).
#     - Bounds: A >= 0 (sign is carried by phi); k within +/- 5 sigma_k of its
#       guess (stops a component drifting onto a different peak);
#       2 dx <= s <= L (envelope cannot be narrower than the sampling or wider
#       than the scan).
#
# A10. Fitting
#     - Unweighted non-linear least squares (scipy.optimize.curve_fit, the
#       trust-region-reflective method because bounds are given).
#     - Fitted to the RAW measured points, not the resampled ones, so that no
#       interpolation enters the final result; least squares does not need
#       even spacing.
#     - The FFT of the fitted model (evaluated on the even grid) is plotted over
#       the FFT of the data as a visual check of the fit in the spectral domain.
#     - Goodness of fit: R^2 = 1 - sum(residual^2) / sum(y^2).
#
# A11. Limitations and uncertainties
#     - The real LED spectrum is not a sum of a few Gaussians (e.g. the shoulder
#       at 520-580 nm is not reproduced with N = 3), so R^2 ~ 0.67 here. Fitted
#       wavelengths describe the main features, not an exact line shape.
#     - The covariance errors from curve_fit (~1e-9 nm) are not physical: with
#       ~16500 points and parameters on very different scales (1e-5 to 1e6) the
#       covariance matrix is badly conditioned, and the residuals are dominated
#       by model mismatch, not random noise. Realistic uncertainties should come
#       from (i) the spread over repeated scans, combined in quadrature with
#       (ii) the calibration uncertainty from A2 and (iii) the FFT resolution
#       (~2 nm) as a conservative bound.
#     - Dispersion in the beamsplitter would make the phase vary non-linearly
#       with k (a chirped envelope); the model ignores this.
