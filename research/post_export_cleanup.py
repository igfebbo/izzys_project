import numpy as np
import os
import shutil

base = '/home/izzy/data/if46/day_1/results_awake cortex (texture and laser)/phy_output/'
files_to_flatten = ['spike_times.npy', 'spike_clusters.npy', 'spike_templates.npy', 'amplitudes.npy']

def process_phy_output():
    print(f"Starting post-export cleanup in {base}")
    
    # 1. Flatten specific files
    for f in files_to_flatten:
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
            print(f"Warning: {f} not found.")

    # 2. Clear Phy cache (just in case any old state remains)
    cache_dir = os.path.join(base, '.phy')
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        print("Cleared .phy cache directory.")
    
    print("Post-export cleanup complete. Ready for Phy!")

if __name__ == "__main__":
    process_phy_output()
