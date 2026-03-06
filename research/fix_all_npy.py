
import numpy as np
import os

folder = '/home/izzy/data/if46/day_2/results_awake_cortex/phy_output'
files_to_fix = ['amplitudes.npy', 'spike_times.npy', 'spike_clusters.npy', 'spike_templates.npy', 'spike_templates.npy', 'templates_ind.npy', 'similar_templates.npy', 'channel_map.npy', 'channel_positions.npy']

# Note: similar_templates and templates are 2D/3D on purpose.
# But spike_times, spike_clusters, spike_templates, and amplitudes MUST be 1D.

core_files = ['amplitudes.npy', 'spike_times.npy', 'spike_clusters.npy', 'spike_templates.npy']

print(f"--- Fixing .npy files in {folder} ---")

for f in core_files:
    path = os.path.join(folder, f)
    if os.path.exists(path):
        data = np.load(path)
        if data.ndim > 1:
            print(f"Flattening {f} from {data.shape} to ({data.size},)")
            np.save(path, data.flatten())
        else:
            print(f"{f} is already 1D: {data.shape}")
    else:
        print(f"{f} not found.")

print("✅ Done.")
