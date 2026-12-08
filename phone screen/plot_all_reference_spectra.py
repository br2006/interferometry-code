import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

for path in sorted(glob.glob("data/lab 7/*.csv")):
    data = pd.read_csv(path, skiprows=53, skipfooter=1, engine='python',
                       header=None, names=['lambda/nm', 'intensity'])  # skipfooter drops the [EndOfFile] line

    plt.figure()
    plt.plot(data['lambda/nm'], data['intensity'])
    plt.title(os.path.basename(path))
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Intensity")

plt.show()
