import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# S_mel.csv is stored as two wide rows: "nm,380,381,..." and "mel,9.18e-04,..."
# Use the first column as the index, then transpose so each row is one wavelength.
# data = pd.read_csv('S_mel_transposed.csv')

data = pd.read_csv('CIE_sle_photopic.csv')


# data.columns.name = None
# data['nm'] = data['nm'].astype(int)

# # Save the transposed (long-format) version: columns nm, mel
# data.to_csv('S_mel_transposed.csv', index=False)

x = data['nm'].to_numpy(dtype=float)
y = data['mel'].to_numpy(dtype=float)


def gaussian(x, A, mu, sigma):
    """Gaussian with amplitude A, centre mu and standard deviation sigma."""
    return A * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


# Initial guesses taken from the data: peak height, peak position, rough width
p0 = [y.max(), x[np.argmax(y)], 30]
popt, pcov = curve_fit(gaussian, x, y, p0=p0)
perr = np.sqrt(np.diag(pcov))

A, mu, sigma = popt
fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma
residuals = y - gaussian(x, *popt)
r_squared = 1 - np.sum(residuals ** 2) / np.sum((y - y.mean()) ** 2)

print(f"A     = {A:.4f} ± {perr[0]:.4f}")
print(f"mu    = {mu:.2f} ± {perr[1]:.2f} nm")
print(f"sigma = {sigma:.2f} ± {perr[2]:.2f} nm")
print(f"FWHM  = {fwhm:.2f} nm")
print(f"R^2   = {r_squared:.5f}")

x_fit = np.linspace(x.min(), x.max(), 1000)
plt.plot(x, y, '.', markersize=3, label='S_mel data')
plt.plot(x_fit, gaussian(x_fit, *popt), '-',
         label=rf'Gaussian fit: $\mu$={mu:.1f} nm, $\sigma$={sigma:.1f} nm')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Melanopic sensitivity')
plt.legend()
plt.show()


# plt.plot(x, y-gaussian(x, *popt))
# plt.show()