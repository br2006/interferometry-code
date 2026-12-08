# `compare_with_datasheet()`: fitted spectral response vs detector datasheet

This note explains the function `compare_with_datasheet()` in
[`white_led_vs_spectrometer.py`](white_led_vs_spectrometer.py) and the maths behind it.
It checks whether the measured spectral response of our interferometer setup can be
explained by the photodiode's own wavelength sensitivity, as given on its datasheet.

---

## 1. The question being asked

Earlier in the script we compare two spectra of the same white LED:

- $M(\lambda)$: the **measured** spectrum, from the FFT of the interferogram (averaged over 4 scans);
- $I_{\text{ref}}(\lambda)$: the **reference** spectrum, from the grating spectrometer.

Both are normalised to a peak of 1. They do not agree exactly, so we define a
**spectral response** $R(\lambda)$ by

$$
M(\lambda) = R(\lambda)\, I_{\text{ref}}(\lambda)
\qquad\Longrightarrow\qquad
R(\lambda) = \frac{M(\lambda)}{I_{\text{ref}}(\lambda)} .
$$

$R(\lambda)$ collects everything that makes our instrument see the LED differently from the
spectrometer. One obvious candidate is the photodiode: a silicon detector is much more
sensitive in the red/near-IR than in the blue. The datasheet gives this sensitivity as a
relative response curve $S_{\text{rel}}(\lambda)$ in %.

**If the detector were the only cause, $R(\lambda)$ would have the same shape as
$S_{\text{rel}}(\lambda)$.** The function tests this.

---

## 2. Inputs

| Input | Where it comes from |
|---|---|
| `response` | a `SpectralResponse` object: the ratio $R_i = M(\lambda_i)/I_{\text{ref}}(\lambda_i)$ on the spectrometer's wavelength grid, and a degree-13 polynomial fit $\hat R(\lambda)$ to it |
| `poly_coefficients.txt` | 14 coefficients of a 13th-order polynomial fitted to the datasheet curve |
| `extracted_points.csv` | the points digitised from the datasheet image (plotted only as a visual check) |
| `band = (440, 660)` | the wavelength range (nm) used to find the scale factor $k$ (Section 5) |

---

## 3. The datasheet polynomial $S_{\text{rel}}(\lambda)$

### 3.1 Where the coefficients come from

[`quantify response from png/extract_and_fit.py`](quantify%20response%20from%20png/extract_and_fit.py)
digitises the datasheet graph `spectral response.png`:

1. **Axis calibration.** The gridlines are found as the image rows/columns that are mostly
   dark. Their pixel positions are matched to the known axis values
   (400, 500, …, 1100 nm and 0, 10, …, 100 %), and a straight line fitted to each axis
   converts pixels to data units:
   $\lambda = a_x\,p_x + b_x$, $\;S = a_y\,p_y + b_y$.
2. **Isolating the curve.** The curve is 3–4 px thick and the gridlines are 1–2 px thick.
   A $3\times3$ morphological erosion removes the gridlines and keeps the curve; a
   dilation restores its width.
3. **Sampling.** In each pixel column the centre of the curve's pixels gives one point.
   That is 419 points between 400 and 1100 nm.

### 3.2 The fit

The points $(\lambda_i, S_i)$ are fitted by least squares with a polynomial of order $n = 13$:

$$
S_{\text{rel}}(\lambda) = \sum_{j=0}^{13} a_j\, \lambda^{j},
\qquad
\min_{a_0,\dots,a_{13}} \; \sum_i \bigl(S_i - S_{\text{rel}}(\lambda_i)\bigr)^2 .
$$

The order was chosen from how the RMS residual falls as the order rises. It drops from
5.8 % at order 3 to 0.16 % at order 13, and barely improves after that. The curve's sharp
peak at about 920 nm and steep fall to 1100 nm need this many terms.

**Numerical conditioning.** With $\lambda \sim 10^3$ nm, $\lambda^{13} \sim 10^{39}$, so a fit
done directly in nm is very badly conditioned. The fit is therefore done in a rescaled
variable

$$
x = \frac{\lambda - 750}{350.7} \in [-1, 1],
$$

which keeps every power of $x$ of order 1. The result is then converted back to powers of
$\lambda$ in nm, giving the coefficients in `poly_coefficients.txt` (highest power first,
the order `np.polyval` expects). The coefficients span 37 orders of magnitude
($a_{13} \approx -1.4\times10^{-30}$ to $a_0 \approx 1.3\times10^{7}$). The big terms
nearly cancel, so some floating-point precision is lost, but the raw-nm form still
reproduces the digitised points to **0.18 % RMS** (0.16 % for the scaled form).
That is accurate enough here.

### 3.3 Evaluation in the function

```python
coeffs = np.loadtxt(coeff_file, comments="#")   # 14 numbers, header lines skipped
datasheet = lambda nm: np.polyval(coeffs, nm)   # S_rel in %
```

`np.polyval` evaluates the polynomial with Horner's method:

$$
S_{\text{rel}}(\lambda) = \bigl(\cdots\bigl((a_{13}\lambda + a_{12})\lambda + a_{11}\bigr)\lambda + \cdots\bigr)\lambda + a_0 .
$$

The polynomial is **only valid on 400–1100 nm**. Outside the data a 13th-order
polynomial diverges quickly, so it is only drawn on that range.

---

## 4. The fitted response $\hat R(\lambda)$

`SpectralResponse` computes $R_i = M(\lambda_i)/I_{\text{ref}}(\lambda_i)$ only where

- $380 < \lambda_i < 720$ nm, and
- $I_{\text{ref}}(\lambda_i) > 0.01$ (1 % of the reference peak).

The second condition matters. Errors in a ratio add in relative terms:

$$
\frac{\delta R}{R} \approx \frac{\delta M}{M} + \frac{\delta I_{\text{ref}}}{I_{\text{ref}}} ,
$$

so where $I_{\text{ref}} \to 0$ even a tiny absolute error in $I_{\text{ref}}$ (noise, an
offset in the baseline) makes $R$ blow up. This is why $R$ rises steeply at both ends of
the LED spectrum.

The ratio is then fitted with a degree-13 polynomial $\hat R(\lambda)$, again in a scaled
variable $x = (\lambda - 550)/100$ for conditioning. In the function, `response.R` is
the raw ratio and `response.evaluate(x)` gives $\hat R$.

---

## 5. The scale factor $k$

### 5.1 Why a scale factor is needed

$M$ and $I_{\text{ref}}$ were each normalised to a peak of 1, so $R = M/I_{\text{ref}}$
carries an **arbitrary overall constant**. $S_{\text{rel}}$ is in %. Only the
**shapes** can be compared, so we look for the single constant $k$ that makes
$k\hat R(\lambda)$ match $S_{\text{rel}}(\lambda)$ best.

### 5.2 Least-squares solution

Over the wavelengths $\lambda_i$ inside the band, minimise

$$
\chi^2(k) = \sum_{i \in \text{band}} \bigl(k\,\hat R_i - S_i\bigr)^2 ,
\qquad \hat R_i = \hat R(\lambda_i),\; S_i = S_{\text{rel}}(\lambda_i).
$$

This is a quadratic in $k$, so setting the derivative to zero gives the minimum directly:

$$
\frac{d\chi^2}{dk} = 2\sum_i \hat R_i\bigl(k\hat R_i - S_i\bigr) = 0
\qquad\Longrightarrow\qquad
\boxed{\,k = \frac{\sum_i \hat R_i\, S_i}{\sum_i \hat R_i^{\,2}}\,}
$$

```python
use = (x > band[0]) & (x < band[1])
k = np.sum(R[use] * S[use]) / np.sum(R[use] ** 2)
```

This is linear regression through the origin with $\hat R$ as the regressor and $S$ as
the response. (Regressing the other way, $\hat R \approx S/k$, would give a slightly
different $k$ because the residuals are measured along the other axis. Since we display
everything on the datasheet's % axis, measuring residuals in % is the natural choice.)

### 5.3 Why only 440–660 nm

Outside this band $I_{\text{ref}}$ is small, so $R$ is dominated by the error
amplification of Section 4. Least squares weights large residuals heavily, so including
the edges would let a few unreliable points set $k$. Restricting the fit to the band
where the LED is bright, and $R$ therefore well measured, gives a scale set by
reliable data.

### 5.4 Goodness of match

The printed figure of merit is the RMS difference inside the band, in % of the datasheet
scale:

$$
\text{RMS} = \sqrt{\frac{1}{N}\sum_{i\in\text{band}} \bigl(k\hat R_i - S_i\bigr)^2 } .
$$

---

## 6. The ratio plot

The lower panel shows

$$
\rho(\lambda) = \frac{k\,\hat R(\lambda)}{S_{\text{rel}}(\lambda)} .
$$

Dividing out the detector's response leaves only what it **doesn't** explain:

- $\rho = 1$: the detector fully accounts for the measured response at that wavelength;
- $\rho \neq 1$: some other wavelength-dependent effect is present (for example the grating
  spectrometer's own response, which was not corrected for, or a baseline offset in the FFT
  spectrum).

Because $k$ is a least-squares fit, $\rho$ averages to about 1 across the band by
construction. The information is in how $\rho$ **varies** with $\lambda$, not in its mean.

---

## 7. What the figure shows

**Top panel (in %, 350–1100 nm):**
- grey dots: datasheet points digitised from the image;
- black line: the 13th-order datasheet polynomial over its full 400–1100 nm range;
- blue: raw ratio $k R_i$;
- red: polynomial fit $k\hat R$;
- shaded: the band used to find $k$.

**Bottom panel:** $\rho(\lambda) = k\hat R / S_{\text{rel}}$ over the range where $R$ exists.

---

## 8. Results (current data)

```
Datasheet comparison: R scaled by k = 23.513 (fitted 440-660 nm), rms(k R - S) in band = 8.15 %
```

- **440–660 nm:** $k\hat R$ follows the datasheet's rising trend, with
  $\rho \approx 0.65$–$1.35$. So the detector's sensitivity explains the main trend of the
  measured response: the setup is more sensitive towards the red.
- **Below about 440 nm:** $\rho$ climbs above 3. The datasheet response falls off here, so
  the detector cannot cause this. It coincides with the reference spectrum's blue edge,
  where $R = M/I_{\text{ref}}$ is ill-conditioned.
- **Above about 660 nm:** $\rho$ rises to about 2.7 at 710 nm. Again the detector's response
  only rises gently here, and the reference spectrum is weak.

**Conclusion:** the photodiode's spectral response accounts for the general shape of
$R(\lambda)$ in the well-measured part of the spectrum, but not for the behaviour at the
edges. The edges are most likely caused by dividing by a weak reference signal there,
together with the spectrometer's own (uncorrected) response.

---

## 9. Limitations

- **Digitisation error.** The datasheet curve was read from an image, about 1.7 nm per
  pixel horizontally and 0.16 % per pixel vertically. The datasheet itself is a typical
  curve, not a measurement of our specific photodiode.
- **Polynomial range.** $S_{\text{rel}}$ is only valid on 400–1100 nm and must not be
  extrapolated.
- **Choice of band.** $k$, and therefore the level of $\rho$, depends on the band chosen.
  The shape of $\rho$ does not.
- **Fitted vs raw $R$.** $k$ and $\rho$ use the smooth fit $\hat R$. Any systematic error in
  that degree-13 fit (RMS residual 0.20) carries into $\rho$.
