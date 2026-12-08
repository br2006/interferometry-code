import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

data = pd.read_csv("data/lab 7/white led/grating white led spectra.csv", skiprows=53, skipfooter=1, engine='python',
                   header=None, names=['lambda/nm','intensity'])  # skipfooter drops the [EndOfFile] line

ax = data.plot(x='lambda/nm', y='intensity')
ax.xaxis.set_major_locator(MultipleLocator(50))  # x ticks every 50 nm
plt.show()