import numpy as np
import os
import shutil

base = '/home/izzy/data/if46/day_1/results_awake cortex (texture and laser)/phy_output/'
amp_path = os.path.join(base, 'amplitudes.npy')

if os.path.exists(amp_path):
    data = np.load(amp_path)
    print(f"Original shape: {data.shape}")
    
    # Take absolute value (Phy often expects positive amplitudes)
    data_abs = np.abs(data)
    
    # Flatten if necessary
    if len(data_abs.shape) > 1:
        data_flat = data_abs.flatten()
    else:
        data_flat = data_abs
        
    np.save(amp_path, data_flat)
    print(f"Amplitudes processed: shape={data_flat.shape}, range=[{np.min(data_flat)}, {np.max(data_flat)}]")
else:
    print("amplitudes.npy not found.")

# Clear Phy cache
cache_dir = os.path.join(base, '.phy')
if os.path.exists(cache_dir):
    shutil.rmtree(cache_dir)
    print("Phy cache folder (.phy) cleared.")

print("Fix completed.")
