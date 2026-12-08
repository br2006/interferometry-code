"""
Digitise the spectral-response curve in 'spectral response.png' and fit an
nth-order polynomial to it.

Usage:
    python extract_and_fit.py            # default order (see DEFAULT_ORDER)
    python extract_and_fit.py -n 12      # choose the polynomial order

Outputs (written next to this script):
    extracted_points.csv    wavelength_nm, S_rel_percent
    poly_coefficients.txt   coefficients (highest power first, in raw nm)
    spectral_response_fit.png
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
PNG = HERE / "spectral response.png"
DEFAULT_ORDER = 13

# --- axis calibration -------------------------------------------------------
# Known axis values (data units); pixel positions are located automatically.
X_TICKS = np.arange(400, 1101, 100)        # nm   -> 8 vertical gridlines
Y_TICKS = np.arange(0, 101, 10)            # %    -> 11 horizontal gridlines


def find_gridlines(profile, n_expected, frac=0.6):
    """Return centres of the n_expected strongest line clusters in a 1D profile."""
    idx = np.where(profile > frac * profile.max())[0]
    groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
    centres = np.array([g.mean() for g in groups])
    if len(centres) != n_expected:
        raise RuntimeError(f"Expected {n_expected} gridlines, found {len(centres)}: {centres}")
    return centres


def calibrate(dark):
    xs_px = find_gridlines(dark.sum(axis=0), len(X_TICKS))
    ys_px = find_gridlines(dark.sum(axis=1), len(Y_TICKS))
    # linear fits pixel -> data (top row of image = 100 %)
    px2nm = np.poly1d(np.polyfit(xs_px, X_TICKS, 1))
    px2pct = np.poly1d(np.polyfit(ys_px, Y_TICKS[::-1], 1))
    box = (int(xs_px.min()), int(xs_px.max()), int(ys_px.min()), int(ys_px.max()))
    return px2nm, px2pct, box


def extract_curve(img_path):
    grey = np.asarray(Image.open(img_path).convert("L"), dtype=float)
    dark = grey < 128
    px2nm, px2pct, (x0, x1, y0, y1) = calibrate(dark)

    # The curve is ~3-4 px thick; gridlines/frame are 1-2 px. A 3x3 erosion
    # removes the grid and keeps the curve core; dilate back to recover width.
    curve = ndimage.binary_erosion(dark, structure=np.ones((3, 3)))
    curve = ndimage.binary_dilation(curve, structure=np.ones((3, 3))) & dark
    mask = np.zeros_like(curve)
    mask[y0 - 3:y1 + 4, x0 - 3:x1 + 4] = True          # plot area only
    curve &= mask

    # keep only the largest connected component (the curve itself)
    lab, n = ndimage.label(curve)
    sizes = ndimage.sum(curve, lab, range(1, n + 1))
    curve = lab == (np.argmax(sizes) + 1)

    rows, cols = np.nonzero(curve)
    xs, ys = [], []
    for c in np.unique(cols):
        r = rows[cols == c]
        # where the curve is steep a column holds a long vertical run; split runs
        # so each one contributes its own centre point
        runs = np.split(np.sort(r), np.where(np.diff(np.sort(r)) > 1)[0] + 1)
        for run in runs:
            xs.append(c)
            ys.append(run.mean())
    wl = px2nm(np.array(xs, dtype=float))
    s = px2pct(np.array(ys, dtype=float))
    order = np.argsort(wl)
    return wl[order], s[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--order", type=int, default=DEFAULT_ORDER)
    args = ap.parse_args()
    n = args.order

    wl, s = extract_curve(PNG)
    np.savetxt(HERE / "extracted_points.csv", np.column_stack([wl, s]),
               delimiter=",", header="wavelength_nm,S_rel_percent", comments="", fmt="%.3f")

    # Polynomial.fit rescales x to [-1, 1] -> well conditioned even at high order
    p = np.polynomial.Polynomial.fit(wl, s, n)
    resid = s - p(wl)
    rms = np.sqrt(np.mean(resid ** 2))

    print(f"{len(wl)} points extracted, {wl.min():.1f}-{wl.max():.1f} nm")
    print(f"order {n}: RMS residual = {rms:.3f} %, max |residual| = {np.abs(resid).max():.3f} %")
    print("RMS residual vs order:",
          ", ".join(f"{k}:{np.sqrt(np.mean((s - np.polynomial.Polynomial.fit(wl, s, k)(wl))**2)):.2f}"
                    for k in range(3, 21)))

    coeffs_raw = p.convert().coef[::-1]            # highest power first, x in nm
    with open(HERE / "poly_coefficients.txt", "w") as f:
        f.write(f"# S_rel(lambda) [%], lambda in nm, order {n}, RMS resid {rms:.3f} %\n")
        f.write("# Raw-nm coefficients, highest power first (np.polyval order).\n")
        f.write("# NOTE: for high order prefer the scaled form below (better precision):\n")
        f.write(f"#   x = (lambda - {p.domain.mean():.6g}) / {np.ptp(p.domain)/2:.6g};  "
                "S = sum c_k x^k\n")
        for c in coeffs_raw:
            f.write(f"{c:.12e}\n")
        f.write("# scaled-x coefficients c_0 ... c_n\n")
        for c in p.coef:
            f.write(f"# {c:.12e}\n")

    # --- plot ---------------------------------------------------------------
    BLUE, ORANGE = "#257de0", "#f47230"
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    xx = np.linspace(wl.min(), wl.max(), 1000)
    ax.plot(wl, s, "o", ms=3, color=BLUE, alpha=0.6, label="Extracted points")
    ax.plot(xx, p(xx), "-", lw=2, color=ORANGE, label=f"Polynomial fit (order {n})")
    ax.set_ylabel(r"$S_{\mathrm{rel}}$ (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Relative spectral response: digitised data and polynomial fit")
    ax.legend(frameon=False)
    for a in (ax, axr):
        a.grid(color="#e7e7e7", lw=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    axr.axhline(0, color="#c2c2c2", lw=1)
    axr.plot(wl, resid, "o", ms=2.5, color=BLUE, alpha=0.6)
    axr.set_ylabel("Residual (%)")
    axr.set_xlabel("Wavelength λ (nm)")
    axr.set_xlim(400, 1100)
    fig.tight_layout()
    fig.savefig(HERE / "spectral_response_fit.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
