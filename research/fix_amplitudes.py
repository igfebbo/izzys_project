
import numpy as np
import os

path = '/home/izzy/data/if46/day_2/results_awake cortex/phy_output/amplitudes.npy'

if os.path.exists(path):
    print(f"Loading {path}...")
    data = np.load(path)
    print(f"Original shape: {data.shape}")
    
    if data.ndim > 1:
        data_flat = data.flatten()
        print(f"New shape: {data_flat.shape}")
        np.save(path, data_flat)
        print("✅ Saved flattened amplitudes.")
    else:
        print("Already flattened.")
else:
    print(f"❌ File not found: {path}")
