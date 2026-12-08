"""
Melanopic DER and EDI of the iPhone 13 screen from interferograms.

Pipeline (see maths.tex and plan.md):
  1. FFT the interferogram -> spectrum vs wavenumber (from use pd response for phone/comparison.py)
  2. per-scan wavelength calibration against the spectrometer peaks
  3. convert to energy per nm (S_lambda = S_sigma * sigma^2) and correct for photodiode sensitivity
  4. DER = sum(S s_mel) / (K_m * ELR_D65 * sum(S V))
  5. E_v = L A / d^2,  EDI = DER * E_v,  EDL = DER * L

Usage (run from the "final" folder or anywhere):
  python "biological response/edi.py"                 -> all normal / night-mode pairs
  python "biological response/edi.py" "<scan>.txt"    -> one file (night mode if "night" in name)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
LAB8 = ROOT / "data" / "lab 8"
LAB7 = ROOT / "data" / "lab 7"

# ---- Constants ----
KM = 683.002            # lm/W
ELR_D65 = 1.3262e-3     # W/lm, melanopic ELR of D65 (CIE S 026)

L = 800.0               # cd/m^2 (nits), iPhone 13 typical max, assumed the same for both modes
A = 0.1398 * 0.0646     # m^2, active area (2532 x 1170 px at 460 ppi)
d = 0.30                # m, viewing distance
E_v = L * A / d**2      # lux at the eye (on-axis, d >> screen size)

path_per_microstep = 3.7633e-11   # m of path difference per microstep (photodetector response/sensitivity.py)

# Scans to compare: (normal, night mode)
PAIRS = [
    ("5k negative.txt",       "5k negative night mode.txt"),
    ("5k positive.txt",       "5k positive night mode.txt"),
    ("10k negative run.txt",  "10k negative night mode.txt"),
    ("10k positive run.txt",  "10k positive night mode.txt"),
    # ("20k negative run.txt",  "20k negative night mode.txt"),
    # excluded: blue/green peaks of the normal 20k scan are far too weak
    # (DER 0.56 vs 0.90 from the spectrometer), giving an on/off ratio > 1
]

# ---- Common wavelength grid and CIE curves (380-780 nm, 1 nm, as CIE S 026) ----
wl = np.arange(380, 781, 1.0)

def on_grid(x, y):
    order = np.argsort(x)
    return np.interp(wl, x[order], y[order], left=0.0, right=0.0)

smel_df = pd.read_csv(HERE / "S_mel_transposed.csv")
V_df = pd.read_csv(HERE / "CIE_sle_photopic.csv")      # column is called 'mel' but holds V(lambda)
s_mel = on_grid(smel_df['nm'].values, smel_df['mel'].values)
V = on_grid(V_df['nm'].values, V_df['mel'].values)

def der(S):
    """Melanopic DER of a relative spectrum S (energy per nm) on the wl grid."""
    S = np.clip(np.nan_to_num(S), 0, None)    # NaN (no correction data) and negative noise -> 0
    return np.sum(S * s_mel) / (KM * ELR_D65 * np.sum(S * V))

# ---- Spectrometer references (lab 7) ----
def load_spectrometer(name):
    df = pd.read_csv(LAB7 / name, skiprows=53, skipfooter=1, engine='python', header=None)
    return df[0].values, df[1].values

REF = {False: load_spectrometer("iphone 13 white.csv"),
       True:  load_spectrometer("iphone 13 white night shift.csv")}

# ---- Photodiode sensitivity curves ----
sens = np.loadtxt(ROOT / "use pd response for phone" / "sensitivity.txt", comments="#")
s_wl, s_rel = sens[:, 0], sens[:, 1]
coeffs = np.loadtxt(ROOT / "photodetector response" / "poly_coefficients.txt", comments="#")

def S_measured(w):
    return np.interp(w, s_wl, s_rel, left=np.nan, right=np.nan)      # only 450-668 nm

def S_datasheet(w):
    return np.where((w >= 400) & (w <= 1100), np.polyval(coeffs, w), np.nan)


def fft_spectrum(file, night):
    """Interferogram -> (wavelength nm, intensity per unit wavenumber). From comparison.py."""
    raw = np.loadtxt(file, skiprows=2)
    x = raw[:, 5] * path_per_microstep       # path difference (m)
    y = raw[:, 1]                            # ADC2 = fringe detector
    order = np.argsort(x)
    x, y = x[order], y[order]
    y = y - y.mean()

    dx = np.median(np.diff(x))
    x_even = np.arange(x[0], x[-1], dx)
    y_even = np.interp(x_even, x, y)

    spectrum = np.abs(np.fft.rfft(y_even))[1:]
    wavenumber = np.fft.rfftfreq(len(y_even), dx)[1:]
    wl_nm = 1e9 / wavenumber

    # per-scan calibration: line up blue/green/red peaks with the spectrometer
    def peak(w, I, lo, hi):
        m = (w > lo) & (w < hi)
        return w[m][np.argmax(I[m])]
    ref_wl, ref_I = REF[night]
    bands = [(440, 490), (500, 570), (590, 660)]
    scale = np.median([peak(ref_wl, ref_I, *b) / peak(wl_nm, spectrum, *b) for b in bands])
    return wl_nm * scale, spectrum, scale


def spectra_on_grid(file, night):
    """Return dict of S(lambda) (energy per nm) on wl grid for each correction."""
    wl_nm, I_sigma, scale = fft_spectrum(file, night)
    I_lambda = I_sigma / wl_nm**2            # per wavenumber -> per nm (sigma^2 = 1/lambda^2)
    S = {
        'uncorrected': on_grid(wl_nm, I_lambda),
        'measured':    on_grid(wl_nm, I_lambda / S_measured(wl_nm)),
        'datasheet':   on_grid(wl_nm, I_lambda / S_datasheet(wl_nm)),
    }
    # outside a correction's range there is no data -> 0 (does not count towards DER)
    return {k: np.nan_to_num(v) for k, v in S.items()}, scale


def ref_spectrum(night):
    return on_grid(*REF[night])


CORRECTIONS = ['uncorrected', 'measured', 'datasheet']
BLUE = (wl >= 440) & (wl <= 490)


def blue_ratio(S_on, S_off):
    """Blue peak height night/normal, each spectrum scaled to equal photopic integral (same lux)."""
    return (np.max(S_on[BLUE]) / np.sum(S_on * V)) / (np.max(S_off[BLUE]) / np.sum(S_off * V))


def report_one(file):
    night = 'night' in Path(file).name.lower()
    S, scale = spectra_on_grid(file, night)
    print(f"\n{Path(file).name}  ({'night mode' if night else 'normal'}, wavelength scale {scale:.4f})")
    print(f"E_v = {E_v:.1f} lux  (L = {L:.0f} cd/m^2, A = {A*1e4:.1f} cm^2, d = {d:.2f} m)")
    print(f"{'spectrum':<14}{'DER':>8}{'EDI (lux)':>12}{'EDL (cd/m2)':>13}")
    rows = [(c, der(S[c])) for c in CORRECTIONS] + [('spectrometer', der(ref_spectrum(night)))]
    for name, D in rows:
        print(f"{name:<14}{D:8.3f}{D * E_v:12.1f}{D * L:13.0f}")
    print("note: 'measured' correction only covers 450-668 nm (everything outside is dropped),"
          " 'datasheet' covers 400-1100 nm")
    plot_spectra({('night' if night else 'normal'): S['datasheet']}, Path(file).name)


def report_pairs():
    print(f"E_v = {E_v:.1f} lux  (L = {L:.0f} cd/m^2 both modes, A = {A*1e4:.1f} cm^2, d = {d:.2f} m)")
    results = {c: {'off': [], 'on': [], 'blue': []} for c in CORRECTIONS}
    mean_S = {'normal': [], 'night': []}
    pair_rows = []      # for the LaTeX table
    for f_off, f_on in PAIRS:
        S_off, _ = spectra_on_grid(LAB8 / f_off, night=False)
        S_on, _ = spectra_on_grid(LAB8 / f_on, night=True)
        mean_S['normal'].append(S_off['datasheet'] / np.sum(S_off['datasheet'] * V))
        mean_S['night'].append(S_on['datasheet'] / np.sum(S_on['datasheet'] * V))
        print(f"\n{f_off}  vs  {f_on}")
        print(f"{'correction':<14}{'DER off':>9}{'DER on':>9}{'EDI off':>9}{'EDI on':>9}{'on/off':>8}{'blue on/off':>13}")
        for c in CORRECTIONS:
            Doff, Don = der(S_off[c]), der(S_on[c])
            results[c]['off'].append(Doff)
            results[c]['on'].append(Don)
            B = blue_ratio(S_on[c], S_off[c])
            results[c]['blue'].append(B)
            pair_rows.append((f_off, c, Doff, Don, Don / Doff, B))
            print(f"{c:<14}{Doff:9.3f}{Don:9.3f}{Doff*E_v:9.1f}{Don*E_v:9.1f}{Don/Doff:8.3f}{B:13.3f}")

    print(f"\n==== Mean +- std over all {len(PAIRS)} pairs ====")
    print(f"{'correction':<14}{'DER off':>16}{'DER on':>16}{'EDI off (lux)':>16}{'EDI on (lux)':>16}{'on/off':>8}{'blue on/off':>16}")
    for c in CORRECTIONS:
        off, on, blue = (np.array(results[c][k]) for k in ('off', 'on', 'blue'))
        print(f"{c:<14}{off.mean():9.3f}+-{off.std(ddof=1):.3f}{on.mean():9.3f}+-{on.std(ddof=1):.3f}"
              f"{off.mean()*E_v:10.1f}+-{off.std(ddof=1)*E_v:4.1f}{on.mean()*E_v:10.1f}+-{on.std(ddof=1)*E_v:4.1f}"
              f"{on.mean()/off.mean():8.3f}{blue.mean():9.3f}+-{blue.std(ddof=1):.3f}")
    Doff, Don = der(ref_spectrum(False)), der(ref_spectrum(True))
    print(f"{'spectrometer':<14}{Doff:9.3f}{'':7}{Don:9.3f}{'':7}{Doff*E_v:10.1f}{'':5}{Don*E_v:10.1f}{'':5}{Don/Doff:8.3f}"
          f"{blue_ratio(ref_spectrum(True), ref_spectrum(False)):9.3f}")
    print("note: 'blue on/off' = ratio of blue peak heights (440-490 nm) with both spectra scaled to the same lux")
    print("note: 'measured' correction only covers 450-668 nm (everything outside is dropped),"
          " 'datasheet' covers 400-1100 nm")

    write_latex(results, pair_rows)

    plot_spectra({k: np.mean(v, axis=0) for k, v in mean_S.items()},
                 'Mean of all scans (datasheet correction)')


def write_latex(results, pair_rows, path=HERE / "edi_table.tex"):
    """Write the summary and per-pair tables as LaTeX (needs booktabs and siunitx)."""
    def pm(a, f):
        return f"${a.mean():{f}} \\pm {a.std(ddof=1):{f}}$"

    lines = [
        f"% Generated by edi.py. E_v = {E_v:.1f} lx (L = {L:.0f} cd/m^2, A = {A*1e4:.1f} cm^2, d = {d:.2f} m)",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Melanopic DER and EDI of the iPhone 13 screen with Night Shift off and on "
        f"(mean $\\pm$ standard deviation over {len(PAIRS)} interferogram pairs). "
        f"EDI assumes $L = \\SI{{{L:.0f}}}{{\\candela\\per\\square\\metre}}$ in both modes, "
        f"viewed from $d = \\SI{{{d:.2f}}}{{\\metre}}$ ($E_v = \\SI{{{E_v:.1f}}}{{\\lux}}$). "
        r"Blue on/off: ratio of blue peak heights (\SIrange{440}{490}{\nano\metre}) "
        r"with both spectra scaled to the same photopic illuminance.}",
        r"  \label{tab:edi}",
        r"  \small",
        r"  \begin{tabular}{lcccccc}",
        r"    \toprule",
        r"    Correction & DER off & DER on & EDI off (lx) & EDI on (lx) & DER on/off & Blue on/off \\",
        r"    \midrule",
    ]
    for c in CORRECTIONS:
        off, on, blue = (np.array(results[c][k]) for k in ('off', 'on', 'blue'))
        lines.append(f"    {c.capitalize()} & {pm(off, '.3f')} & {pm(on, '.3f')} & "
                     f"{pm(off * E_v, '.1f')} & {pm(on * E_v, '.1f')} & "
                     f"${on.mean() / off.mean():.3f}$ & {pm(blue, '.3f')} \\\\")
    Doff, Don = der(ref_spectrum(False)), der(ref_spectrum(True))
    B = blue_ratio(ref_spectrum(True), ref_spectrum(False))
    lines += [
        r"    \midrule",
        f"    Spectrometer & ${Doff:.3f}$ & ${Don:.3f}$ & ${Doff * E_v:.1f}$ & ${Don * E_v:.1f}$ & "
        f"${Don / Doff:.3f}$ & ${B:.3f}$ \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Melanopic DER for each pair of scans (Night Shift off and on) and each sensitivity correction.}",
        r"  \label{tab:edi_pairs}",
        r"  \begin{tabular}{llcccc}",
        r"    \toprule",
        r"    Scan & Correction & DER off & DER on & DER on/off & Blue on/off \\",
        r"    \midrule",
    ]
    for i, (f_off, c, Doff, Don, R, B) in enumerate(pair_rows):
        first = c == CORRECTIONS[0]
        if first and i > 0:
            lines.append(r"    \addlinespace")
        name = Path(f_off).stem.replace(" run", "") if first else ""
        lines.append(f"    {name} & {c.capitalize()} & ${Doff:.3f}$ & ${Don:.3f}$ & ${R:.3f}$ & ${B:.3f}$ \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"LaTeX tables written to {path}")


TAPER_LO, TAPER_HI = 420.0, 450.0   # nm


def display_taper(w):
    """Raised-cosine taper: 0 below TAPER_LO, 1 above TAPER_HI. Used only in the plot, to hide
    noise amplified by the detector's weak blue response; DER/EDI use the untapered spectra."""
    t = np.clip((w - TAPER_LO) / (TAPER_HI - TAPER_LO), 0, 1)
    return 0.5 * (1 - np.cos(np.pi * t))


def plot_spectra(spectra, title):
    """Spectra normalised to equal photopic integral (V and s_mel are plotted in plot_curves.py)."""
    fig, (ax_ref, ax_fft) = plt.subplots(2, 1, figsize=(9, 9), sharex=True, sharey=True)
    colours = {'normal': 'C0', 'night': 'C3'}
    peak = max(np.max(S / np.sum(S * V)) for S in spectra.values())
    for name, S in spectra.items():
        R = ref_spectrum(name == 'night')
        ax_ref.plot(wl, R / np.sum(R * V) / peak, color=colours[name],
                    label=f'{name} (DER = {der(R):.3f})')
        # display only: taper applied to both modes; DER in the label uses the untapered data
        ax_fft.plot(wl, S * display_taper(wl) / np.sum(S * V) / peak, color=colours[name],
                    label=f'{name} (DER = {der(S):.3f})')
    
    ax_ref.set_title('Spectrometer')
    ax_fft.set_title(f'Interferometer (FFT): {title}')
    for ax in (ax_ref, ax_fft):
        ax.set_xlim(380, 780)
        ax.set_ylim(0, 1.3)
        ax.set_ylabel('Relative intensity')
        ax.legend()
    ax_fft.set_xlabel('Wavelength (nm)')
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report_one(sys.argv[1])
    else:
        report_pairs()
