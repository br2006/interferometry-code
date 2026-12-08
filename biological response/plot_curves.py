"""Plot the CIE photopic luminous efficiency V(lambda) and melanopic action spectrum s_mel(lambda)."""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

smel = pd.read_csv(HERE / "S_mel_transposed.csv")
V = pd.read_csv(HERE / "CIE_sle_photopic.csv")      # column is called 'mel' but holds V(lambda)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(V['nm'], V['mel'], color='C2', label=r'$V(\lambda)$ (photopic, peak 555 nm)')
ax.plot(smel['nm'], smel['mel'], color='C0', label=r'$s_{mel}(\lambda)$ (melanopic, peak 490 nm)')
ax.set_xlim(380, 780)
ax.set_ylim(0, 1.05)
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Relative sensitivity')
ax.legend()
plt.grid()
fig.tight_layout()
plt.show()
