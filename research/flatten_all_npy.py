import numpy as np
import os

base = '/home/izzy/data/if46/day_1/results_awake cortex (texture and laser)/phy_output/'
files = ['spike_times.npy', 'spike_clusters.npy', 'spike_templates.npy', 'amplitudes.npy']

for f in files:
    path = os.path.join(base, f)
    if os.path.exists(path):
        data = np.load(path)
        if len(data.shape) > 1:
            print(f"Flattening {f}: {data.shape} -> ({data.shape[0]},)")
            data_flat = data.flatten()
            np.save(path, data_flat)
        else:
            print(f"{f} is already 1D: {data.shape}")
    else:
        print(f"{f} not found.")

print("All spike files checked and flattened if necessary.")
