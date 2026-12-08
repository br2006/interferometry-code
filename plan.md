# Plan: melanopic DER and EDI of an iPhone 13 display from interferometer spectra

Goal: from a CSV of relative spectral intensity against wavelength, plus one brightness measurement of the screen, calculate:

- the **melanopic daylight efficacy ratio (melanopic DER)**, which depends only on the shape of the spectrum, and
- the **melanopic equivalent daylight illuminance (melanopic EDI, lux)** at the viewer's eye, which also needs the absolute brightness.

Do both for eye-saver (Night Shift) **off** and **on**, and compare them.

---

## 1. Definitions

All sums run over 380–780 nm in 1 nm steps, which is the range CIE S 026 uses.

| Symbol | Meaning | Source |
|---|---|---|
| S(λ) | measured relative spectral power distribution (arbitrary units, energy per nm) | your CSV |
| V(λ) | CIE photopic luminous efficiency function, peak 1 at 555 nm | CIE 018:2019, Table 1 |
| s_mel(λ) | CIE S 026 melanopic action spectrum, peak 1 near 490 nm (32-year-old standard observer) | CIE S 026/E:2018 |
| K_m | maximum luminous efficacy = 683.002 lm/W | SI definition of the candela |
| K_mel,v^D65 | melanopic efficacy of luminous radiation (ELR) of D65 = 1.3262 mW/lm | CIE S 026 |

**Melanopic ELR** of the test spectrum (W/lm):

    ELR = Σ S(λ) s_mel(λ) Δλ  /  ( K_m · Σ S(λ) V(λ) Δλ )

**Melanopic DER** (dimensionless):

    DER = ELR / 1.3262e-3

which simplifies to

    DER = Σ S s_mel  /  ( 683.002 × 1.3262e-3 × Σ S V )  ≈  Σ S s_mel / ( 0.9058 × Σ S V )

**Melanopic EDI** (lux) at the eye:

    EDI = DER × E_v        (E_v = photopic illuminance at the eye, lux)

**Melanopic EDL** (equivalent daylight luminance, cd/m²) of the screen surface:

    EDL = DER × L          (L = screen luminance, cd/m²)

Δλ and any overall scale factor on S(λ) cancel in DER. This is why a relative spectrum is enough for DER, and you need the absolute brightness only for EDI and EDL.

---

## 2. Reference data to obtain

1. **V(λ)**, 1 nm steps: the CIE open-access dataset "CIE spectral luminous efficiency for photopic vision", DOI 10.25039/CIE.DS.dktna2s3 (CSV from the CIE website).
2. **s_mel(λ)**, 1 nm steps: the tables come with CIE S 026/E:2018 (DOI 10.25039/S026.2018). The free **CIE S 026 α-opic Toolbox** (Excel, from the CIE website) contains the same action spectra and can be copied out. Free open-source copies are also in the **luox** platform (luox.app) and the R package **LightLogR** (`alphaopic.action.spectra`, 360–830 nm).
3. **CIE standard illuminant D65** SPD (CIE open-access dataset): used only to validate your code (step 7).
4. Optional: **CIE illuminant A** SPD, as a second validation point. The α-opic Toolbox has A built in, so you can compare your value with its value.

Save each table as a two-column CSV (`wavelength_nm, value`) in a `reference/` folder and record its source and download date.

---

## 3. Measurement protocol

For each mode (eye-saver off, eye-saver on):

1. Display a **full-screen white image** at a fixed brightness setting. Turn off auto-brightness and True Tone, and note the slider position. On an OLED the output depends on what is shown, so always use the same image.
2. Record the **interferogram** (several repeats) and a **dark/background** scan with the screen off.
3. Measure the **brightness** in the same configuration. Use whichever you have:
   - **Preferred:** photopic illuminance E_v (lux) with a lux meter at the planned eye position (for example 30 cm from the screen, facing it). This gives EDI directly.
   - **Alternative:** screen luminance L (cd/m²) with a luminance meter, or the manufacturer's figure. This gives EDL directly, and EDI through step 6b.
4. Note the room lighting. Ideally make the measurements in the dark so that E_v comes from the screen alone.

Eye-saver mode usually also **reduces luminance** at the same slider setting, so measure brightness separately for each mode rather than assuming it stays the same.

---

## 4. From interferogram to S(λ) (CSV preparation)

Do these before writing the CSV, or as the first stage of the analysis script.

1. **Fourier transform** the background-subtracted interferogram. Apply an apodisation window and phase correction as usual for your instrument.
2. **Axis:** a Michelson with a HeNe reference gives vacuum wavenumber σ (cm⁻¹). Convert with λ_nm = 10⁷ / σ.
   - If you resample S onto a wavelength grid, convert the *density*: S_λ = S_σ · σ² / 10⁷ (energy per nm from energy per cm⁻¹; the constant cancels in DER, but σ² does not).
   - Alternatively, evaluate V and s_mel at λ = 10⁷/σ and do both sums in σ-space with the same dσ. Because S_λ dλ = S_σ dσ, this gives the same DER without the σ² factor. Choose one approach and use it consistently.
   - The CIE tables are given for wavelengths in standard air; vacuum wavelengths are about 0.03% longer (≈0.15 nm at 500 nm). This is negligible for DER; note it as a check.
3. **Instrument spectral response correction:** divide by the relative response of the beam splitter, mirrors and detector, R(λ). Determine R(λ) by measuring a source of known spectrum (for example a tungsten-halogen lamp at a known colour temperature, modelled as a Planck curve, or a calibrated lamp). **This is the largest systematic error in DER**, because V and s_mel weight different parts of the spectrum.
4. **Energy vs photons:** the CIE functions weight *energy*. If your detector chain effectively counts photons, multiply by 1/λ (relative energy ∝ photon count × hc/λ) before using S.
5. **Clean-up:** set small negative values (FFT ringing, noise) to zero and restrict to 380–780 nm.
6. Write the CSV: `wavelength_nm, relative_intensity`, sorted ascending.

---

## 5. Compute DER (per spectrum)

1. Load S(λ), V(λ), s_mel(λ).
2. Build a common grid `wl = 380, 381, …, 780 nm`.
3. Interpolate S linearly onto `wl`. Set it to zero outside the measured range, and warn if the measured range does not cover about 400–700 nm, since the OLED's blue, green and red peaks must all be inside it.
4. Interpolate V and s_mel onto `wl` (they are already at 1 nm; just align them).
5. P = Σ S·V, M = Σ S·s_mel (Δλ = 1 nm, cancels).
6. DER = M / (683.002 × 1.3262e-3 × P) ≈ M / (0.9058 · P).
7. Also record, for interpretation: the blue peak wavelength and the fraction of S·s_mel below 470 nm.

---

## 6. Compute EDI (needs brightness)

**6a. You measured illuminance E_v (lux) at the eye:**

    EDI = DER × E_v

**6b. You have only luminance L (cd/m²):**

First, EDL = DER × L describes the screen surface.

For illuminance at the eye from a screen of luminance L, area A, viewed head-on at distance d, where d is large compared with the screen size:

    E_v ≈ L · A / d²

For the iPhone 13, the active area from the resolution (2532 × 1170 px at 460 ppi) is about 139.8 mm × 64.6 mm, so A ≈ 9.0 × 10⁻³ m² (rounded corners ignored). At d = 0.30 m, E_v ≈ 0.100 × L, so a white screen at 100 cd/m² gives roughly 10 lux at the eye. Then EDI = DER × E_v.

This assumes the screen emits equally in all directions (Lambertian) and is viewed on-axis. A measured E_v (6a) is more reliable.

**Benchmark:** compare EDI with the expert recommendation of **≤ 10 lux melanopic EDI** in the 3 hours before bedtime (Brown et al. 2022, PLoS Biol 20:e3001571; CIE TN 015:2023).

---

## 7. Validation (do before trusting any result)

1. **D65 test:** run the D65 SPD through the same code. DER must come out as **1.000** (to about ±0.002, depending on interpolation). If not, there is a bug or the wrong table.
2. **Illuminant A test:** compare your DER for illuminant A with the CIE α-opic Toolbox's value.
3. **One real spectrum:** paste one of your processed spectra into the CIE Toolbox or luox.app and check that DER agrees.
4. **Scale invariance:** multiply S by 10 and confirm DER does not change.

---

## 8. Uncertainty and sensitivity checks

- **Wavelength calibration:** shift S by ±1 nm and ±2 nm and recompute DER. The blue OLED peak sits on the steep short-wavelength side of s_mel, so DER is sensitive to this.
- **Response correction:** recompute with R(λ) perturbed within its uncertainty, for example a ±2% linear tilt from 400 to 700 nm.
- **Repeatability:** compute DER for each repeat scan and report mean ± standard deviation.
- **Spectral resolution:** OLED emission peaks are about 20–40 nm wide, so a resolution of a few nm is ample; check that apodisation is not broadening the peaks.
- **PWM flicker:** OLED pulse-width modulation (a few hundred Hz) modulates the detector during a slow scan and can add spurious features. Measure at high brightness and/or average many scans, and compare spectra taken at different scan speeds.
- **Brightness:** quote the lux-meter or luminance-meter uncertainty and carry it into EDI (relative error of EDI ≈ √(rel. error DER² + rel. error E_v²)).

---

## 9. Results to report

For each mode:

| Quantity | Eye-saver off | Eye-saver on | On/Off ratio |
|---|---|---|---|
| Blue peak wavelength (nm) | | | |
| Melanopic DER | | | |
| Photopic illuminance at eye E_v (lux) | | | |
| Melanopic EDI (lux) | | | |
| Screen luminance L (cd/m²), if measured | | | |
| Melanopic EDL (cd/m²) | | | |

State two effects separately:

1. **Spectral effect:** DER_on / DER_off, the change in melanopic stimulation per lux.
2. **Total effect:** EDI_on / EDI_off, which also includes any change in brightness.

Also plot S(λ) for both modes (normalised to equal photopic integral) with V(λ) and s_mel(λ) overlaid, so the mechanism is visible.

---

## 10. Reference implementation (Python sketch)

Untested; replace the file names with your own.

```python
import numpy as np
import pandas as pd

KM = 683.002          # lm/W
K_MEL_D65 = 1.3262e-3 # W/lm, melanopic ELR of D65 (CIE S 026)

def load(path):
    df = pd.read_csv(path)
    return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)

wl = np.arange(380, 781, 1.0)

def on_grid(path):
    x, y = load(path)
    order = np.argsort(x)
    return np.interp(wl, x[order], y[order], left=0.0, right=0.0)

V    = on_grid("reference/V_lambda_CIE018.csv")
smel = on_grid("reference/s_mel_CIE_S026.csv")

def der(S):
    S = np.clip(S, 0, None)
    P = np.sum(S * V)        # Δλ = 1 nm cancels
    M = np.sum(S * smel)
    return M / (KM * K_MEL_D65 * P)

# validation: must print ~1.000
print("D65 DER:", der(on_grid("reference/D65.csv")))

for mode, csv, lux in [("off", "spectrum_off.csv", None),
                       ("on",  "spectrum_on.csv",  None)]:
    d = der(on_grid(csv))
    line = f"{mode}: DER = {d:.3f}"
    if lux is not None:
        line += f", EDI = {d * lux:.1f} lx (E_v = {lux} lx)"
    print(line)
```

To get EDI, fill in `lux` with the measured E_v for each mode, or with L · A / d² from step 6b.

---

## References

- CIE S 026/E:2018, *CIE System for Metrology of Optical Radiation for ipRGC-Influenced Responses to Light*. DOI 10.25039/S026.2018. Free companion: CIE S 026 α-opic Toolbox.
- CIE 018:2019, *The Basis of Physical Photometry*, 3rd ed.; V(λ) dataset DOI 10.25039/CIE.DS.dktna2s3.
- CIE TN 015:2023 (CIE technical note summarising the melanopic EDI recommendations: daytime ≥ 250 lx, evening ≤ 10 lx).
- Brown TM et al. (2022) PLoS Biol 20(3): e3001571. doi:10.1371/journal.pbio.3001571.
- Spitschan M et al. (2021) luox: validated reference open-access and open-source web platform for calculating and sharing physiologically relevant quantities for light and lighting. Wellcome Open Res 6:69.
- Schlangen LJM, Price LLA (2021) The lighting environment, its metrology, and non-visual responses. Front Neurol 12:624861. doi:10.3389/fneur.2021.624861.
